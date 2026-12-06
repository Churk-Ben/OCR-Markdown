"""资源同步子命令的参数声明与执行适配。"""

import argparse
import os
import sys
from pathlib import Path

from ocrmd.command import Argument, Command, positive_int
from ocrmd_bootstrap import (
    DEFAULT_DATASET_REVISION,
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
    help="同步基座模型、OmniDocBench 数据集和 olmOCR 源码，复用已就绪资源",
    handler=run,
    arguments=(
        Argument(
            ("--workspace",),
            {"type": Path, "default": Path(".ocrmd"), "help": "资源目录（默认：当前目录下 .ocrmd）"},
        ),
        Argument(
            ("--only",),
            {"choices": ("all", "model", "source", "dataset"), "default": "all", "help": "选择资源（默认：all）"},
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
        Argument(("--dry-run",), {"action": "store_true", "help": "仅显示计划，不联网、不创建目录"}),
    ),
)
