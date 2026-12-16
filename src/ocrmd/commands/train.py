"""选择本地基座、CASIA 行图和划分清单，启动监督微调。"""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ocrmd.command import Argument, Command, positive_int
from ocrmd.resources import dataset_from_workspace, model_from_workspace
from ocrmd_bootstrap import InitError
from ocrmd_evaluation import EvaluationError
from ocrmd_inference import InferenceError
from ocrmd_training import TrainOptions, train
from ocrmd_utils import get_logger

logger = get_logger("cli.train")


def run(args: argparse.Namespace) -> int:
    """完整导出后返回 0，运行失败返回 1，中断返回 130。"""
    workspace = args.workspace.expanduser().resolve()
    output = args.output or workspace / "training" / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    try:
        options = TrainOptions(
            model=model_from_workspace(workspace, baseline=True),
            dataset=(args.dataset or dataset_from_workspace(workspace, "casia")).expanduser().resolve(),
            prepared=(args.prepared or workspace / "prepared/casia").expanduser().resolve(),
            output=output,
            device=args.device,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            accumulation_steps=args.accumulation_steps,
            learning_rate=args.learning_rate,
            rank=args.rank,
            alpha=args.alpha,
            max_length=args.max_length,
            limit=args.limit,
            validation_limit=args.validation_limit,
            max_steps=args.max_steps,
        )
        logger.info("训练输出目录 %s", output)
        result = train(options)
    except ImportError as exc:
        logger.error("请检查 training 可选依赖：%s", exc)
        return 1
    except (InitError, InferenceError, EvaluationError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        logger.error("训练失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("训练已中断，已有记录保留在 %s", output)
        return 130
    print(f"完成 {result['step']} 次更新，最佳验证 CER {result['best_cer']:.4%}，完整模型位于 {output / 'merged'}")
    return 0


TRAIN_COMMAND = Command(
    name="train",
    help="在 CASIA 手写行上执行 OvisOCR3 LoRA SFT 并导出完整模型",
    handler=run,
    arguments=(
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "已同步模型的资源目录"}),
        Argument(("--dataset",), {"type": Path, "help": "本地行图目录，默认使用已同步的 CASIA"}),
        Argument(("--prepared",), {"type": Path, "help": "prepare 输出目录，默认 <workspace>/prepared/casia"}),
        Argument(("-o", "--output"), {"type": Path, "help": "新训练目录，默认在 <workspace>/training 下创建"}),
        Argument(("--device",), {"choices": ("auto", "cpu", "cuda"), "default": "auto", "help": "默认优先 CUDA"}),
        Argument(("--seed",), {"type": int, "default": 42, "help": "训练及抽样种子，默认 42"}),
        Argument(("--epochs",), {"type": positive_int, "default": 1, "help": "训练轮数，默认 1"}),
        Argument(("--batch-size",), {"type": positive_int, "default": 1, "help": "单次前向的行数，默认 1"}),
        Argument(("--accumulation-steps",), {"type": positive_int, "default": 8, "help": "梯度累积批数，默认 8"}),
        Argument(("--learning-rate",), {"type": float, "default": 1e-4, "help": "初始学习率，默认 1e-4"}),
        Argument(("--rank",), {"type": positive_int, "default": 16, "help": "LoRA 秩，默认 16"}),
        Argument(("--alpha",), {"type": positive_int, "default": 32, "help": "LoRA alpha，默认 32"}),
        Argument(("--max-length",), {"type": positive_int, "default": 2048, "help": "序列总长度上限，默认 2048"}),
        Argument(("--limit",), {"type": positive_int, "help": "随机抽取的训练行数上限，默认全部"}),
        Argument(("--validation-limit",), {"type": positive_int, "help": "固定抽取的验证行数上限，默认全部"}),
        Argument(("--max-steps",), {"type": positive_int, "help": "优化器更新次数上限，达到后执行验证和导出"}),
    ),
)
