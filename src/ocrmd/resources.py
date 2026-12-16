"""将初始化清单或本地 checkpoint 转换为功能包的资源配置。"""

import hashlib
from pathlib import Path

from ocrmd_bootstrap import DEFAULT_MODEL, InitError, check_model_files, dataset_record, load_manifest, resource_record
from ocrmd_inference import InferenceError, ModelSpec
from ocrmd_utils import resolve_within


def dataset_from_workspace(workspace: Path, name: str) -> Path:
    """按锁记录选择已就绪的数据目录，禁止路径越出工作区。"""
    record = dataset_record(load_manifest(workspace), name)
    if record.get("status") != "ready":
        raise InitError(f"数据集尚未就绪，请执行 ocrmd sync --resources {name} 或指定 --dataset")
    return resolve_within(workspace, record["local_path"])


def model_from_workspace(workspace: Path, *, baseline: bool = False) -> ModelSpec:
    """读取已就绪的模型快照；基线仅接受项目原始模型仓库。"""
    model = resource_record(load_manifest(workspace), "ovisocr3")
    if model.get("kind") != "model" or model.get("status") != "ready":
        raise InferenceError("模型尚未就绪，请先执行 ocrmd sync --resources ovisocr3")
    try:
        directory = resolve_within(workspace, model["local_path"])
        if not check_model_files(directory, model["files"]):
            raise InferenceError("模型文件缺失或大小不符，请重新执行 ocrmd sync --resources ovisocr3")
        if baseline and model["repo_id"] != DEFAULT_MODEL:
            raise InferenceError(f"基线必须使用初始化的 {DEFAULT_MODEL}")
        return ModelSpec(directory, model["repo_id"], model["resolved_revision"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InferenceError("初始化清单中的模型记录无效") from exc


def select_model(
    workspace: Path, directory: Path | None = None, *, baseline: bool = False, fallback_prompts: bool = True
) -> ModelSpec:
    """选择完整模型；本地 checkpoint 的身份由配置与权重内容确定。"""
    if directory is None:
        return model_from_workspace(workspace, baseline=baseline)
    directory = directory.expanduser().resolve()
    if (directory / "adapter_config.json").exists():
        raise InferenceError("当前仅支持完整模型 checkpoint；请先将 LoRA adapter 合并并导出完整模型")
    weights = sorted(directory.glob("model*.safetensors")) or sorted(directory.glob("pytorch_model*.bin"))
    if not (directory / "config.json").is_file() or not weights:
        raise InferenceError("--model 必须是包含 config.json 和模型权重的完整本地模型目录")
    files = sorted(set(weights + list(directory.glob("*.json")) + list(directory.glob("*.jinja"))))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    revision = "sha256:" + digest.hexdigest()
    spec = ModelSpec(directory, "local", revision, directory)
    try:
        if spec.model_type == "ocrmd_hybrid":
            return spec
    except (ValueError, AttributeError) as exc:
        raise InferenceError("本地模型配置无效") from exc
    if fallback_prompts and not (directory / "prompts").is_dir():
        prompt_directory = model_from_workspace(workspace, baseline=True).directory
        return ModelSpec(directory, "local", revision, prompt_directory)
    return spec
