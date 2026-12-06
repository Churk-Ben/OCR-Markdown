"""资源同步子命令的参数声明与执行适配。"""

import argparse
import os
import sys
from pathlib import Path

from ocrmd.command import Argument, Command, positive_int
from ocrmd_bootstrap import (
    CASIA_TEST_LIMIT,
    CASIA_TRAIN_LIMIT,
    DEFAULT_DATASET_REVISION,
    DEFAULT_DATASETS,
    DEFAULT_MODEL,
    DEFAULT_OLMOCR_COMMIT,
    InitError,
    InitOptions,
    initialize,
)


def run(args: argparse.Namespace) -> int:
    """将命令参数转换为资源配置，并报告同步结果。"""
    options = InitOptions(
        workspace=args.workspace,
        only=args.only,
        model_id=args.model_id,
        model_revision=args.model_revision,
        olmocr_revision=args.olmocr_revision,
        endpoint=args.endpoint,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        dataset_revision=args.dataset_revision,
        datasets=tuple(args.datasets),
        casia_full=args.casia_full,
        casia_train_limit=args.casia_train_limit,
        casia_test_limit=args.casia_test_limit,
    )
    try:
        initialize(options)
    except (InitError, OSError) as exc:
        print(f"资源同步失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("资源同步已中断；再次执行相同命令可继续准备资源。", file=sys.stderr)
        return 130
    return 0


SYNC_COMMAND = Command(
    name="sync",
    help="同步基座模型、OmniDocBench 与 CASIA 手写数据集、olmOCR 源码，复用已就绪资源",
    handler=run,
    arguments=(
        Argument(
            ("--workspace",),
            {"type": Path, "default": Path(".ocrmd"), "help": "资源目录（默认：当前目录下 .ocrmd）"},
        ),
        Argument(
            ("--only",),
            {
                "choices": ("all", "model", "source", "dataset", "casia"),
                "default": "all",
                "help": "选择资源类别；dataset 包含所选数据集，casia 为兼容别名（默认：all）",
            },
        ),
        Argument(
            ("--datasets",),
            {
                "nargs": "+",
                "choices": DEFAULT_DATASETS,
                "default": DEFAULT_DATASETS,
                "help": "要同步的数据集列表（默认：omnidocbench casia）；配合 --only dataset 使用",
            },
        ),
        Argument(("--model-id",), {"default": DEFAULT_MODEL, "help": "Hugging Face 模型仓库"}),
        Argument(
            ("--model-revision",),
            {"default": "main", "help": "模型分支、标签或提交；首次解析后锁定实际提交"},
        ),
        Argument(
            ("--olmocr-revision",),
            {"default": DEFAULT_OLMOCR_COMMIT, "help": "olmOCR 完整的 40 位提交 SHA"},
        ),
        Argument(
            ("--dataset-revision",),
            {"default": DEFAULT_DATASET_REVISION, "help": "OmniDocBench 分支、标签或提交；默认使用固定版本"},
        ),
        Argument(
            ("--endpoint",),
            {"help": "模型与数据集下载端点；默认读取 HF_ENDPOINT 或使用 Hugging Face 官方站点"},
            default_factory=lambda: os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        ),
        Argument(
            ("--max-workers",),
            {"type": positive_int, "default": 4, "help": "模型与数据集并发下载文件数（默认：4）"},
        ),
        Argument(
            ("--casia-train-limit",),
            {"type": positive_int, "default": CASIA_TRAIN_LIMIT, "help": "CASIA 训练 split 导出行数（默认：8000）"},
        ),
        Argument(
            ("--casia-test-limit",),
            {"type": positive_int, "default": CASIA_TEST_LIMIT, "help": "CASIA 测试 split 导出行数（默认：2000）"},
        ),
        Argument(
            ("--casia-full",),
            {"action": "store_true", "help": "导出 CASIA 完整 split；可对已有子集补齐"},
        ),
        Argument(("--dry-run",), {"action": "store_true", "help": "仅显示计划，不联网、不创建目录"}),
    ),
)
