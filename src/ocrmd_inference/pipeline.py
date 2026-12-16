"""准备单张图片、调用本地模型并保存可追溯结果。"""

import hashlib
import io
import json
import platform
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Any

from ocrmd_inference.tasks import DEFAULT_TASK, MARKDOWN_TASKS, TASKS, output_extension, project_prompt_path
from ocrmd_utils import write_json_atomic


class InferenceError(Exception):
    """推理输入、运行环境或执行结果无法满足要求。"""


@dataclass(frozen=True)
class ModelSpec:
    """本地模型目录与资源清单中的来源版本。"""

    directory: Path
    repo_id: str
    revision: str
    prompt_directory: Path | None = None

    @property
    def model_type(self) -> str | None:
        """按本地配置识别网络，无须导入深度学习依赖。"""
        return json.loads((self.directory / "config.json").read_text(encoding="utf-8")).get("model_type")


@dataclass(frozen=True)
class InferenceOptions:
    """单页推理的输入、输出和生成预算。"""

    image: Path
    output: Path
    model: ModelSpec
    device: str = "auto"
    max_new_tokens: int = 4096
    min_pixels: int = 448 * 448
    max_pixels: int = 2880 * 2880
    task: str = DEFAULT_TASK
    prompt_path: Path | None = None


@dataclass(frozen=True)
class InferenceResult:
    """已保存的推理状态和结果目录。"""

    output: Path
    status: str
    finish_reason: str


def _save_metadata(output: Path, metadata: dict[str, Any]) -> None:
    write_json_atomic(output / "metadata.json", metadata)


def _prepare_image(path: Path):
    """只接受单帧图片，校正 EXIF 方向并以白底 RGB 保留透明区域。"""
    from PIL import Image, ImageOps

    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise InferenceError("只支持单帧图片；请先将多页或动画文件拆为单张图片")
        original_size = source.size
        orientation = source.getexif().get(274, 1)
        oriented = ImageOps.exif_transpose(source)
        rgba = oriented.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    return image, {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "original_size": list(original_size),
        "exif_orientation": orientation,
        "oriented_size": list(image.size),
    }


class _ImageReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources: set[str] = set()

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.sources.update(value for key, value in attrs if key == "src" and value is not None)


def _save_crops(text: str, image, output: Path) -> tuple[list[str], list[dict[str, str]]]:
    """按输入图片坐标保存官方格式的裁剪，记录无法落盘的图片引用。"""
    references = _ImageReferences()
    references.feed(text)
    references.sources.update(re.findall(r"!\[[^\]]*\]\(([^\s)]+)\)", text))
    saved = []
    issues = []
    width, height = image.size
    for source in sorted(references.sources):
        match = re.fullmatch(r"images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg", source)
        if match:
            left, top, right, bottom = map(int, match.groups())
            box = (
                int(left * width / 1000),
                int(top * height / 1000),
                int(right * width / 1000),
                int(bottom * height / 1000),
            )
            if 0 <= left < right < 1000 and 0 <= top < bottom < 1000 and box[0] < box[2] and box[1] < box[3]:
                path = output / source
                path.parent.mkdir(exist_ok=True)
                image.crop(box).save(path, quality=95)
                saved.append(source)
                continue
        issues.append({"code": "unresolved_image_reference", "reference": source})
    return saved, issues


def infer(options: InferenceOptions, *, generator=None) -> InferenceResult:
    """在新目录中保存单页推理结果；异常和中断保留已有产物与失败状态。"""
    if options.task not in TASKS:
        raise InferenceError(f"不支持的任务：{options.task}")
    if options.device not in {"auto", "cpu", "cuda", "mps"}:
        raise InferenceError("设备必须为 auto、cpu、cuda 或 mps")
    if options.max_new_tokens < 1 or options.min_pixels < 1024 or options.max_pixels < options.min_pixels:
        raise InferenceError("生成预算必须为正数，像素范围须满足 1024 <= min_pixels <= max_pixels")
    image_path = options.image.expanduser().resolve()
    model_path = options.model.directory.expanduser().resolve()
    output = options.output.expanduser().resolve()
    if not image_path.is_file():
        raise InferenceError(f"图片不存在：{image_path}")
    if not model_path.is_dir():
        raise InferenceError(f"模型目录不存在：{model_path}")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise InferenceError(f"输出目录已存在，请指定新的目录：{output}") from exc

    started = perf_counter()
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "input": {"path": str(image_path)},
        "model": {"path": str(model_path), "repo_id": options.model.repo_id, "revision": options.model.revision},
        "generation": {
            "requested_device": options.device,
            "max_new_tokens": options.max_new_tokens,
            "min_pixels": options.min_pixels,
            "max_pixels": options.max_pixels,
            "do_sample": False,
            "enable_thinking": False,
        },
        "versions": {"python": platform.python_version()},
        "timings_seconds": {},
        "issues": [],
        "artifacts": {},
    }
    _save_metadata(output, metadata)
    try:
        for package in ("ocr-markdown", "torch", "torchvision", "transformers", "pillow"):
            try:
                metadata["versions"][package] = version(package)
            except PackageNotFoundError as exc:
                raise InferenceError("缺少推理依赖，请安装项目的 inference 可选依赖组") from exc
        model_type = options.model.model_type
        if model_type == "ocrmd_hybrid":
            from ocrmd_inference.hybrid_backend import HybridGenerator

            if options.task != "文字识别" or options.prompt_path is not None:
                raise InferenceError("混合网络仅支持无提示词的手写行文字识别")
            generator = generator or HybridGenerator()
            prompt = ""
            metadata["prompt"] = None
            metadata["generation"].update(min_pixels=None, max_pixels=None, resize_height=48)
        elif model_type == "qwen3_5":
            prompt_path = (
                options.prompt_path
                or project_prompt_path(options.task)
                or ((options.model.prompt_directory or model_path) / "prompts" / f"{TASKS[options.task]}.txt")
            )
            prompt = prompt_path.read_text(encoding="utf-8")
            if not prompt.strip():
                raise InferenceError("模型的任务提示词为空")
            (output / "prompt.txt").write_text(prompt, encoding="utf-8")
            metadata["artifacts"]["prompt"] = "prompt.txt"
            metadata["prompt"] = {
                "name": TASKS[options.task],
                "path": str(prompt_path.resolve()),
                "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            }
        else:
            raise InferenceError(f"不支持的模型架构：{model_type}")
        template_path = model_path / "chat_template.jinja"
        if template_path.is_file():
            metadata["model"]["chat_template_sha256"] = hashlib.sha256(template_path.read_bytes()).hexdigest()
        image, metadata["input"] = _prepare_image(image_path)
        image.save(output / "input.png")
        metadata["artifacts"]["input"] = "input.png"
        metadata["timings_seconds"]["prepare"] = perf_counter() - started
        from ocrmd_inference.transformers_backend import generate

        text, generation = (generator or generate)(image, prompt, model_path, options)
        metadata["timings_seconds"].update(generation.pop("timings_seconds"))
        metadata["generation"].update(generation)
        markdown = options.task in MARKDOWN_TASKS
        extension = output_extension(options.task)
        (output / f"raw.{extension}").write_text(text, encoding="utf-8")
        (output / f"output.{extension}").write_text(text, encoding="utf-8")
        metadata["artifacts"].update(raw=f"raw.{extension}", output=f"output.{extension}")
        if markdown:
            metadata["artifacts"]["markdown"] = "output.md"
        crops, issues = _save_crops(text, image, output) if markdown else ([], [])
        metadata["artifacts"]["images"] = crops
        metadata["issues"].extend(issues)
        finish_reason = generation["finish_reason"]
        if not text.strip():
            metadata["issues"].append({"code": "empty_output"})
            metadata["status"] = "failed"
        else:
            if finish_reason != "eos":
                metadata["issues"].append({"code": "token_limit" if finish_reason == "length" else "unknown_stop"})
            metadata["status"] = "partial" if metadata["issues"] else "complete"
        metadata["finish_reason"] = finish_reason
    except (Exception, KeyboardInterrupt) as exc:
        metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        metadata["finish_reason"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        metadata["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise InferenceError(f"{exc}；运行记录：{output / 'metadata.json'}") from exc
    finally:
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        metadata["timings_seconds"]["total"] = perf_counter() - started
        _save_metadata(output, metadata)
    return InferenceResult(output, metadata["status"], metadata["finish_reason"])
