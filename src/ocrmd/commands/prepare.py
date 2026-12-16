"""从同步的 CASIA 行图生成训练和验证清单。"""

import argparse
from pathlib import Path

from ocrmd.command import Argument, Command
from ocrmd.resources import dataset_from_workspace
from ocrmd_bootstrap import InitError
from ocrmd_data import prepare
from ocrmd_utils import get_logger

logger = get_logger("cli.prepare")


def run(args: argparse.Namespace) -> int:
    """审计源数据并将清单写到独立目录。"""
    workspace = args.workspace.expanduser().resolve()
    output = args.output or workspace / "prepared/casia"
    try:
        source = args.dataset or dataset_from_workspace(workspace, "casia")
        report = prepare(source, output, seed=args.seed, validation_ratio=args.validation_ratio)
    except (InitError, OSError, ValueError, KeyError, TypeError) as exc:
        logger.error("准备数据失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("数据准备已中断")
        return 130
    splits = report["splits"]
    overlap = report["overlap"]["train_to_test"]
    print(
        f"训练 {splits['train']['rows']} 行，验证 {splits['validation']['rows']} 行，测试 {splits['test']['rows']} 行"
    )
    print(
        f"测试行与训练集整行重合 {overlap['exact_text']} 条，"
        f"共享连续 {report['window']} 字 {overlap['shared_fragment']} 条。书写者和文章独立性未核实。"
    )
    print(f"划分清单与审计报告位于 {output}")
    return 0


PREPARE_COMMAND = Command(
    name="prepare",
    help="审计 CASIA 数据并从 train 分组划出验证集",
    handler=run,
    arguments=(
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "资源目录，默认 .ocrmd"}),
        Argument(("--dataset",), {"type": Path, "help": "含 labels.tsv 的行图目录，默认使用已同步的 CASIA"}),
        Argument(("-o", "--output"), {"type": Path, "help": "新输出目录，默认 <workspace>/prepared/casia"}),
        Argument(("--seed",), {"type": int, "default": 42, "help": "划分种子，默认 42"}),
        Argument(("--validation-ratio",), {"type": float, "default": 0.1, "help": "验证集目标比例，默认 0.1"}),
    ),
)
