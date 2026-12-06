"""单张图片推理命令的资源选择与参数适配。"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ocrmd.bootstrap import InitError, check_model_files, load_manifest
from ocrmd.command import Argument, Command, positive_int
from ocrmd_inference import InferenceError, InferenceOptions, ModelSpec, infer


def model_from_workspace(workspace: Path) -> ModelSpec:
    manifest = load_manifest(workspace)
    model = manifest.get("model", {})
    if model.get("status") != "ready":
        raise InferenceError("模型尚未就绪，请先执行 ocrmd init --only model")
    try:
        directory = (workspace / model["local_path"]).resolve()
        directory.relative_to(workspace)
        if not check_model_files(directory, model["files"]):
            raise InferenceError("模型文件缺失或大小不符，请重新执行 ocrmd init --only model")
        return ModelSpec(directory, model["repo_id"], model["resolved_revision"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InferenceError("初始化清单中的模型记录无效") from exc


def run(args: argparse.Namespace) -> int:
    """返回 0 表示完整生成，3 表示部分完成，1 表示失败。"""
    workspace = args.workspace.expanduser().resolve()
    output = args.output or workspace / "runs" / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    try:
        model = model_from_workspace(workspace)
        print(f"模型：{model.repo_id}@{model.revision}\n结果目录：{output}", flush=True)
        result = infer(
            InferenceOptions(
                image=args.image,
                output=output,
                model=model,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
            )
        )
    except (InferenceError, InitError, OSError) as exc:
        print(f"推理失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"推理已中断；已有运行记录保留在 {output}", file=sys.stderr)
        return 130
    print(f"推理状态：{result.status}（{result.finish_reason}）\n运行记录：{result.output / 'metadata.json'}")
    return {"complete": 0, "partial": 3, "failed": 1}[result.status]


INFER_COMMAND = Command(
    name="infer",
    help="使用本地 OvisOCR3 将单张图片转为 Markdown",
    handler=run,
    arguments=(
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
