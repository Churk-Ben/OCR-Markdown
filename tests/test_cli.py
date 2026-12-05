"""验证独立命令的参数复用、嵌套组合与执行分发。"""

import argparse
import os
from pathlib import Path

from ocr_markdown.cli import main
from ocr_markdown.command import Argument, Command, positive_int


def test_composed_commands_dispatch_with_runtime_defaults(tmp_path, monkeypatch):
    calls = []

    def inspect(args: argparse.Namespace) -> int:
        calls.append(("inspect", args.workspace, args.limit))
        return 7

    def validate(args: argparse.Namespace) -> int:
        calls.append(("validate", args.workspace, args.limit))
        return 0

    limit = Argument(
        ("--limit",),
        {"type": positive_int},
        default_factory=lambda: os.environ["OCRMD_TEST_LIMIT"],
    )
    commands = (
        Command(
            name="data",
            help="数据工具",
            arguments=(Argument(("--workspace",), {"type": Path, "required": True}),),
            subcommands=(
                Command(name="inspect", help="检查数据", arguments=(limit,), handler=inspect),
                Command(name="validate", help="校验数据", arguments=(limit,), handler=validate),
            ),
        ),
    )
    monkeypatch.setenv("OCRMD_TEST_LIMIT", "2")
    assert main(["data", "--workspace", str(tmp_path), "inspect"], commands=commands) == 7
    monkeypatch.setenv("OCRMD_TEST_LIMIT", "5")
    assert main(["data", "--workspace", str(tmp_path), "validate"], commands=commands) == 0
    assert calls == [("inspect", tmp_path, 2), ("validate", tmp_path, 5)]
