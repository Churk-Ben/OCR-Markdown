"""单张图片推理命令的资源选择与参数适配。"""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ocrmd.command import Argument, Command, positive_int
from ocrmd.resources import select_model
from ocrmd_bootstrap import InitError
from ocrmd_inference import DEFAULT_TASK, TASKS, InferenceError, InferenceOptions, infer
from ocrmd_inference.tasks import project_prompt_path
from ocrmd_utils import get_logger

logger = get_logger("cli.infer")


def run(args: argparse.Namespace) -> int:
    """返回 0 表示完整生成，3 表示部分完成，1 表示失败。"""
    workspace = args.workspace.expanduser().resolve()
    output = args.output or workspace / "runs" / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    try:
        model = select_model(
            workspace, args.model, fallback_prompts=args.prompt is None and project_prompt_path(args.task) is None
        )
        logger.info("模型：%s@%s\n结果目录：%s", model.repo_id, model.revision, output)
        result = infer(
            InferenceOptions(
                image=args.image,
                output=output,
                model=model,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                task=args.task,
                prompt_path=args.prompt,
            )
        )
    except (InferenceError, InitError, OSError) as exc:
        logger.error("推理失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("推理已中断；已有运行记录保留在 %s", output)
        return 130
    print(f"推理状态：{result.status}（{result.finish_reason}）\n运行记录：{result.output / 'metadata.json'}")
    return {"complete": 0, "partial": 3, "failed": 1}[result.status]


INFER_COMMAND = Command(
    name="infer",
    help="选择本地模型与任务，对单张图片推理并保存运行记录",
    handler=run,
    arguments=(
        Argument(("--model",), {"type": Path, "help": "完整本地模型或 checkpoint 目录；默认使用初始化模型"}),
        Argument(("--prompt",), {"type": Path, "help": "自定义 UTF-8 提示词文件；优先于所选任务提示词"}),
        Argument(
            ("--task",), {"choices": tuple(TASKS), "default": DEFAULT_TASK, "help": f"识别任务，默认{DEFAULT_TASK}"}
        ),
        Argument(("image",), {"type": Path, "help": "单张图片路径"}),
        Argument(("-o", "--output"), {"type": Path, "help": "新结果目录；默认在资源目录的 runs 下创建"}),
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "初始化资源目录"}),
        Argument(
            ("--device",),
            {"choices": ("auto", "cpu", "cuda", "mps"), "default": "auto", "help": "auto 依次选择 CUDA、MPS、CPU"},
        ),
        Argument(
            ("--max-new-tokens",), {"type": positive_int, "default": 4096, "help": "生成 token 上限（默认：4096）"}
        ),
        Argument(("--min-pixels",), {"type": positive_int, "default": 448 * 448, "help": "处理器最小像素预算"}),
        Argument(("--max-pixels",), {"type": positive_int, "default": 2880 * 2880, "help": "处理器最大像素预算"}),
    ),
)
