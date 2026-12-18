"""将已同步基座和本地 LoRA 适配器合并为可直接推理的模型。"""

import argparse
import json
from pathlib import Path

from ocrmd.command import Argument, Command
from ocrmd.resources import model_from_workspace
from ocrmd_bootstrap import InitError
from ocrmd_inference import InferenceError
from ocrmd_training import merge_adapter
from ocrmd_utils import get_logger

logger = get_logger("cli.merge")


def run(args: argparse.Namespace) -> int:
    """离线在 CPU 上按 float32 合并，保留适配器和基座原件。"""
    try:
        adapter = args.adapter.expanduser()
        base = args.base
        if base is None:
            model = model_from_workspace(args.workspace.expanduser().resolve(), baseline=True)
            config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
            if config.get("revision") and config["revision"] != model.revision:
                raise ValueError("资源锁中的基座版本与适配器指定的 revision 不一致，请同步固定版本")
            base = model.directory
        merge_adapter(base, adapter, args.output)
    except (ImportError, InitError, InferenceError, OSError, ValueError, RuntimeError) as exc:
        logger.error("模型合并失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        return 130
    print(f"完整模型：{args.output.expanduser().resolve()}")
    return 0


MERGE_COMMAND = Command(
    name="merge",
    help="从固定基座和 LoRA 适配器恢复完整推理模型（需要 training 依赖）",
    handler=run,
    arguments=(
        Argument(("--adapter",), {"type": Path, "required": True, "help": "含适配器配置和权重的目录"}),
        Argument(("--base",), {"type": Path, "help": "本地基座目录；默认读取资源锁定的 OvisOCR3"}),
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "基座资源目录"}),
        Argument(("-o", "--output"), {"type": Path, "required": True, "help": "新的完整模型目录"}),
    ),
)
