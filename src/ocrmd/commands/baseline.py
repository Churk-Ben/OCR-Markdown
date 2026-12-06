"""基线识别命令的参数声明与文本输出适配。"""

import argparse
import sys
from pathlib import Path

from ocrmd.bootstrap import InitError
from ocrmd.command import Argument, Command, positive_int
from ocrmd.commands.infer import model_from_workspace
from ocrmd_inference import DEFAULT_TASK, TASKS, InferenceError, OcrOptions, recognize


def run(args: argparse.Namespace) -> int:
    """返回 0 表示正常结束，3 表示到达长度上限，1 表示失败，130 表示中断。"""
    workspace = args.workspace.expanduser().resolve()
    try:
        model = model_from_workspace(workspace)
        result = recognize(
            OcrOptions(
                image=args.image,
                model=model.directory,
                task=args.task,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
            )
        )
    except (InferenceError, InitError, OSError) as exc:
        print(f"识别失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("识别已中断", file=sys.stderr)
        return 130
    if not result.text.strip():
        print("识别失败：模型返回空内容", file=sys.stderr)
        return 1
    try:
        if args.output:
            args.output.write_text(result.text + "\n", encoding="utf-8")
        else:
            print(result.text)
    except OSError as exc:
        print(f"写入失败：{exc}", file=sys.stderr)
        return 1
    status = f"{result.device.upper()} · {result.seconds:.1f} 秒 · {result.output_tokens} tokens"
    if result.finish_reason == "length":
        status += " · 已达输出上限，内容可能不完整，请提高 --max-new-tokens"
    elif result.finish_reason != "eos":
        status += " · 生成未正常结束，内容可能不完整"
    print(status, file=sys.stderr)
    return 0 if result.finish_reason == "eos" else 3


BASELINE_COMMAND = Command(
    name="baseline",
    help="以基座模型按任务识别单张图片，输出纯文本",
    handler=run,
    arguments=(
        Argument(("image",), {"type": Path, "help": "单张图片路径"}),
        Argument(
            ("--task",),
            {"choices": tuple(TASKS), "default": DEFAULT_TASK, "help": f"识别任务（默认：{DEFAULT_TASK}）"},
        ),
        Argument(("-o", "--output"), {"type": Path, "help": "将识别文本保存为 UTF-8 文件；省略时写入标准输出"}),
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "初始化资源目录"}),
        Argument(
            ("--device",),
            {"choices": ("auto", "cpu", "cuda", "mps"), "default": "auto", "help": "auto 依次选择 CUDA、MPS、CPU"},
        ),
        Argument(
            ("--max-new-tokens",), {"type": positive_int, "default": 4096, "help": "生成 token 上限（默认：4096）"}
        ),
    ),
)
