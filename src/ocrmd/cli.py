"""项目命令行的顶层组合与分发。"""

import argparse
from collections.abc import Sequence
from importlib.metadata import version

from ocrmd.command import Argument, Command, register_commands
from ocrmd.commands import COMMANDS
from ocrmd_utils import configure_logging

GLOBAL_ARGUMENTS = (
    Argument(
        (
            "-v",
            "--version",
        ),
        {"action": "version", "version": f"%(prog)s {version('ocr-markdown')}"},
    ),
)


def build_parser(commands: Sequence[Command] = COMMANDS) -> argparse.ArgumentParser:
    """通过全局参数和子命令声明构造解析器。"""
    parser = argparse.ArgumentParser(prog="ocrmd", description="手写笔记 OCR 项目工具")
    for argument in GLOBAL_ARGUMENTS:
        argument.register(parser)
    register_commands(parser, commands, dest="command")
    return parser


def main(argv: list[str] | None = None, *, commands: Sequence[Command] = COMMANDS) -> int:
    """执行所选叶子命令并返回其退出码。"""
    args = build_parser(commands).parse_args(argv)
    configure_logging()
    return args._handler(args)
