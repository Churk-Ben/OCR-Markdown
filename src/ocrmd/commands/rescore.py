"""离线重算手写行报告。"""

import argparse
import json
from pathlib import Path

from ocrmd.command import Argument, Command
from ocrmd.commands.benchmark import print_summary
from ocrmd_evaluation import EvaluationError, rescore
from ocrmd_utils import get_logger


def run(args: argparse.Namespace) -> int:
    """默认只打印汇总，指定输出时只创建新文件。"""
    try:
        report = rescore(args.report)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
    except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
        get_logger("cli.rescore").error("重算失败：%s", exc)
        return 1
    print_summary(report["summary"])
    if args.output:
        print(f"重算报告：{args.output}")
    return 0


RESCORE_COMMAND = Command(
    name="rescore",
    help="从已有文字识别报告离线重算严格 CER、加权 CER 和标点错误率",
    handler=run,
    arguments=(
        Argument(("report",), {"type": Path, "help": "已完成的原始文字识别 report.json"}),
        Argument(("-o", "--output"), {"type": Path, "help": "可选的新 JSON 文件，拒绝覆盖"}),
    ),
)
