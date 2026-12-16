"""OvisOCR3 手写行监督微调。导入公开接口时无需加载训练依赖。"""

import math
import tomllib
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

from ocrmd_inference import ModelSpec

__all__ = ["TrainOptions", "load_config", "train"]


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


def train(options: TrainOptions, *, resume: bool = False) -> dict:
    """运行训练、验证和最佳适配器的合并导出。"""
    from ocrmd_training.trainer import run

    return run(options, resume=resume)
