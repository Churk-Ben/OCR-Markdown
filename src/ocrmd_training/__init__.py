"""OvisOCR3 手写行监督微调。导入公开接口时无需加载训练依赖。"""

from dataclasses import dataclass
from pathlib import Path

from ocrmd_inference import ModelSpec

__all__ = ["TrainOptions", "train"]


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


def train(options: TrainOptions) -> dict:
    """运行训练、验证和最佳适配器的合并导出。"""
    from ocrmd_training.trainer import run

    return run(options)
