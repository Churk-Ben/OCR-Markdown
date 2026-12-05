"""资源初始化的命令行参数与错误报告。"""

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path

from ocr_markdown.bootstrap import (
    DEFAULT_MODEL,
    DEFAULT_OLMOCR_COMMIT,
    InitError,
    InitOptions,
    initialize,
)


def positive_int(value: str) -> int:
    """解析大于零的整数。"""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是整数") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("必须大于零")
    return number


def build_parser() -> argparse.ArgumentParser:
    """构造项目命令行。"""
    parser = argparse.ArgumentParser(prog="ocrmd", description="手写笔记 OCR 项目工具")
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('ocr-markdown')}")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="下载基座模型并准备 olmOCR 源码")
    init.add_argument("--workspace", type=Path, default=Path(".ocrmd"), help="资源目录（默认：当前目录下 .ocrmd）")
    init.add_argument("--only", choices=["all", "model", "source"], default="all", help="选择资源（默认：all）")
    init.add_argument("--model-id", default=DEFAULT_MODEL, help="Hugging Face 模型仓库")
    init.add_argument("--model-revision", default="main", help="模型分支、标签或提交；首次解析后锁定实际提交")
    init.add_argument("--olmocr-revision", default=DEFAULT_OLMOCR_COMMIT, help="olmOCR 完整的 40 位提交 SHA")
    init.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="模型下载端点；默认读取 HF_ENDPOINT 或使用 Hugging Face 官方站点",
    )
    init.add_argument("--max-workers", type=positive_int, default=4, help="模型并发下载文件数（默认：4）")
    init.add_argument("--dry-run", action="store_true", help="仅显示计划，不联网、不创建目录")
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行命令并返回退出码。"""
    args = build_parser().parse_args(argv)
    options = InitOptions(
        workspace=args.workspace,
        only=args.only,
        model_id=args.model_id,
        model_revision=args.model_revision,
        olmocr_revision=args.olmocr_revision,
        endpoint=args.endpoint,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
    )
    try:
        initialize(options)
    except (InitError, OSError) as exc:
        print(f"初始化失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("初始化已中断；再次执行相同命令可继续准备资源。", file=sys.stderr)
        return 130
    return 0
