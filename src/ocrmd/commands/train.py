"""选择训练架构、CASIA 行图和划分清单。"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ocrmd.command import Argument, Command, positive_int
from ocrmd.resources import dataset_from_workspace, model_from_workspace
from ocrmd_bootstrap import InitError
from ocrmd_evaluation import EvaluationError
from ocrmd_inference import InferenceError
from ocrmd_training import HYBRID_PARAMETERS, PARAMETERS, HybridOptions, TrainOptions, load_config, train
from ocrmd_utils import get_logger

logger = get_logger("cli.train")


def run(args: argparse.Namespace) -> int:
    """完整导出后返回 0，运行失败返回 1，中断返回 130。"""
    workspace = args.workspace.expanduser().resolve()
    output = args.output or workspace / "training" / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    try:
        params = {}
        if args.resume:
            if args.output:
                raise ValueError("--resume 使用原训练目录，不能同时指定 --output")
            output = args.resume.expanduser().resolve()
            record = json.loads((output / "training.json").read_text(encoding="utf-8"))
            if args.arch and args.arch != record.get("arch", "lora"):
                raise ValueError("续训架构与原训练不一致")
            args.arch = record.get("arch", "lora")
            saved = record["options"]
            params.update({key: saved[key] for key in PARAMETERS if key in saved})
            args.dataset = args.dataset or Path(saved["dataset"])
            args.prepared = args.prepared or Path(saved["prepared"])
        if args.config:
            params.update(load_config(args.config))
        params.update({key: value for key, value in vars(args).items() if key in PARAMETERS and value is not None})
        paths = dict(
            dataset=(args.dataset or dataset_from_workspace(workspace, "casia")).expanduser().resolve(),
            prepared=(args.prepared or workspace / "prepared/casia").expanduser().resolve(),
            output=output,
        )
        if args.arch == "hybrid":
            if unused := params.keys() - HYBRID_PARAMETERS:
                raise ValueError(f"混合网络不支持这些 LoRA 参数：{sorted(unused)}")
            options = HybridOptions(**paths, **params)
        else:
            options = TrainOptions(model=model_from_workspace(workspace, baseline=True), **paths, **params)
        logger.info("训练输出目录 %s", output)
        result = train(options, resume=args.resume is not None)
    except ImportError as exc:
        logger.error("请检查 training 可选依赖：%s", exc)
        return 1
    except (InitError, InferenceError, EvaluationError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        logger.error("训练失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("训练已中断，已有记录保留在 %s", output)
        return 130
    directory = result["best_checkpoint"] if args.arch == "hybrid" else "merged"
    print(f"完成 {result['step']} 次更新，最佳验证 CER {result['best_cer']:.4%}，完整模型位于 {output / directory}")
    return 0


TRAIN_COMMAND = Command(
    name="train",
    help="在 CASIA 手写行上微调 OvisOCR3 或从零训练混合网络",
    handler=run,
    arguments=(
        Argument(("--arch",), {"choices": ("lora", "hybrid"), "help": "默认 lora，hybrid 从零训练双头网络"}),
        Argument(("--resume",), {"type": Path, "help": "从未完成的训练目录内的 resume.pt 原地续训"}),
        Argument(("--config",), {"type": Path, "help": "训练 TOML 文件，显式命令行参数优先"}),
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "本地资源目录"}),
        Argument(("--dataset",), {"type": Path, "help": "本地行图目录，默认使用已同步的 CASIA"}),
        Argument(("--prepared",), {"type": Path, "help": "prepare 输出目录，默认 <workspace>/prepared/casia"}),
        Argument(("-o", "--output"), {"type": Path, "help": "新训练目录，默认在 <workspace>/training 下创建"}),
        Argument(("--device",), {"choices": ("auto", "cpu", "cuda"), "help": "默认优先 CUDA"}),
        Argument(("--seed",), {"type": int, "help": "训练及抽样种子，默认 42"}),
        Argument(("--epochs",), {"type": positive_int, "help": "训练轮数，默认 1"}),
        Argument(("--batch-size",), {"type": positive_int, "help": "单次前向行数，lora 默认 1，hybrid 默认 8"}),
        Argument(("--accumulation-steps",), {"type": positive_int, "help": "梯度累积批数，默认 8"}),
        Argument(("--learning-rate",), {"type": float, "help": "初始学习率，lora 默认 1e-4，hybrid 默认 3e-4"}),
        Argument(("--rank",), {"type": positive_int, "help": "LoRA 秩，默认 16"}),
        Argument(("--alpha",), {"type": positive_int, "help": "LoRA alpha，默认 32"}),
        Argument(("--max-length",), {"type": positive_int, "help": "序列总长度上限，默认 2048"}),
        Argument(("--limit",), {"type": positive_int, "help": "随机抽取的训练行数上限，默认全部"}),
        Argument(("--validation-limit",), {"type": positive_int, "help": "固定抽取的验证行数上限，默认全部"}),
        Argument(("--save-steps",), {"type": positive_int, "help": "滚动快照更新间隔，默认 100 步"}),
        Argument(("--patience",), {"type": positive_int, "help": "验证 CER 连续未改善多少轮后停止，默认关闭"}),
        Argument(("--keep-checkpoints",), {"type": positive_int, "help": "保留的适配器数，含最佳，默认保留全部"}),
        Argument(("--max-steps",), {"type": positive_int, "help": "优化器更新次数上限，达到后执行验证和导出"}),
    ),
)
