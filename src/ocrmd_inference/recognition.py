"""按任务选择官方提示词，对单张图片执行识别并返回纯文本。"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from ocrmd_inference.pipeline import InferenceError
from ocrmd_inference.transformers_backend import generate

TASKS: dict[str, str] = {
    "文字识别": "plain_ocr",
    "文档转 Markdown": "document_markdown",
    "结构化文档 JSON": "document_structured",
    "版面检测": "document_layout",
    "公式识别": "formula_recognition",
    "图表解析": "chart_parsing",
    "信息提取": "kie_open",
}
DEFAULT_TASK = "文字识别"
MAX_IMAGE_SIDE = 1536


@dataclass(frozen=True)
class OcrOptions:
    """单张图片的任务、模型目录与生成预算。"""

    image: Path
    model: Path
    task: str = DEFAULT_TASK
    device: str = "auto"
    max_new_tokens: int = 4096


@dataclass(frozen=True)
class OcrResult:
    """识别文本与运行状态。"""

    text: str
    device: str
    finish_reason: str
    output_tokens: int
    seconds: float


@dataclass(frozen=True)
class _Settings:
    """通用生成后端所需的最小配置。"""

    device: str
    max_new_tokens: int
    min_pixels: int = 448 * 448
    max_pixels: int = 2880 * 2880


def _prepare_image(path: Path):
    """只接受单帧图片，校正 EXIF 方向并以白底 RGB 保留透明区域。"""
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise InferenceError("只支持单帧图片；请先将多页或动画文件拆为单张图片")
        oriented = ImageOps.exif_transpose(source)
        rgba = oriented.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return image


def _load_prompt(model: Path, task: str) -> str:
    """读取任务提示词，拒绝缺失或空白的文件。"""
    path = model / "prompts" / f"{TASKS[task]}.txt"
    try:
        prompt = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InferenceError(f"无法读取任务提示词：{path}") from exc
    if not prompt.strip():
        raise InferenceError(f"任务提示词为空：{path}")
    return prompt


def recognize(options: OcrOptions) -> OcrResult:
    """校验输入并执行一次识别；模型文本原样返回，不做清理或改写。"""
    if options.task not in TASKS:
        raise InferenceError(f"不支持的任务：{options.task}")
    if options.device not in {"auto", "cpu", "cuda", "mps"}:
        raise InferenceError("设备必须为 auto、cpu、cuda 或 mps")
    if options.max_new_tokens < 1:
        raise InferenceError("生成 token 上限必须大于零")
    image_path = options.image.expanduser().resolve()
    model_path = options.model.expanduser().resolve()
    if not image_path.is_file():
        raise InferenceError(f"图片不存在：{image_path}")
    if not model_path.is_dir():
        raise InferenceError(f"模型目录不存在：{model_path}")
    prompt = _load_prompt(model_path, options.task)
    image = _prepare_image(image_path)
    started = perf_counter()
    text, metadata = generate(
        image,
        prompt,
        model_path,
        _Settings(device=options.device, max_new_tokens=options.max_new_tokens),
    )
    return OcrResult(
        text=text,
        device=metadata["device"],
        finish_reason=metadata["finish_reason"],
        output_tokens=metadata["output_tokens"],
        seconds=perf_counter() - started,
    )
