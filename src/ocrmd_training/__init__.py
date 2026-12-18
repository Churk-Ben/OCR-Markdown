"""手写行从零训练与 OvisOCR3 监督微调，按需导入训练依赖。"""

import math
import tomllib
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

from ocrmd_inference import ModelSpec

__all__ = ["HybridOptions", "TrainOptions", "load_config", "train"]


@dataclass(frozen=True)
class TrainOptions:
    """单设备 LoRA SFT 的输入目录、优化参数和样本预算。"""

    model: ModelSpec
    dataset: Path
    prepared: Path
    output: Path
    device: str = "auto"
    seed: int = 42
    epochs: int = 1
    batch_size: int = 1
    accumulation_steps: int = 8
    learning_rate: float = 1e-4
    rank: int = 16
    alpha: int = 32
    max_length: int = 2048
    limit: int | None = None
    validation_limit: int | None = None
    max_steps: int | None = None
    save_steps: int = 100
    patience: int | None = None
    keep_checkpoints: int | None = None

    def __post_init__(self):
        _check_parameters({key: getattr(self, key) for key in PARAMETERS})


PARAMETERS = {field.name: field.default for field in fields(TrainOptions) if field.default is not MISSING}


@dataclass(frozen=True)
class HybridOptions:
    """独立于预训练基座的双头网络训练参数。"""

    dataset: Path
    prepared: Path
    output: Path
    device: str = "auto"
    seed: int = 42
    epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 3e-4
    limit: int | None = None
    validation_limit: int | None = None
    max_steps: int | None = None
    save_steps: int = 100
    patience: int | None = None

    def __post_init__(self):
        _check_parameters({name: getattr(self, name) for name in HYBRID_PARAMETERS})


HYBRID_PARAMETERS = {field.name for field in fields(HybridOptions) if field.default is not MISSING}


def _check_parameters(values: dict) -> None:
    for name, value in values.items():
        if name not in PARAMETERS:
            raise ValueError(f"未知训练参数：{name}")
        if value is None and PARAMETERS[name] is None:
            continue
        if name == "device":
            valid = value in ("cpu", "cuda", "auto")
        elif name == "learning_rate":
            valid = type(value) in (int, float) and math.isfinite(value) and value > 0
        elif name == "seed":
            valid = type(value) is int and 0 <= value < 2**32
        else:
            valid = type(value) is int and value > 0
        if not valid:
            raise ValueError(f"训练参数 {name} 无效：{value!r}")


def load_config(path: Path) -> dict:
    """读取 TOML 的 training 表，仅接受训练参数，资源位置由调用方传入。"""
    with path.expanduser().open("rb") as stream:
        document = tomllib.load(stream)
    if set(document) != {"training"} or not isinstance(document["training"], dict):
        raise ValueError("配置文件应只包含 [training] 表")
    _check_parameters(document["training"])
    return document["training"]


def train(options: TrainOptions | HybridOptions, *, resume: bool = False) -> dict:
    """按训练选项选择从零训练或基座微调。"""
    if isinstance(options, HybridOptions):
        from ocrmd_training.hybrid import run
    else:
        from ocrmd_training.trainer import run

    return run(options, resume=resume)


def merge_adapter(base: Path, adapter: Path, output: Path) -> None:
    """从本地基座及 LoRA 参数恢复完整推理模型，拒绝覆盖已有目录。"""
    base, adapter, output = (path.expanduser().resolve() for path in (base, adapter, output))
    if output.exists():
        raise ValueError(f"输出目录已存在：{output}")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).is_file():
            raise ValueError(f"适配器文件缺失：{adapter / name}")
    from ocrmd_training.model import export_merged

    output.parent.mkdir(parents=True, exist_ok=True)
    export_merged(base, adapter, output)
