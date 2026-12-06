"""资源清单及目录迁移的命令行参数适配。"""

import argparse
from pathlib import Path

from ocrmd.command import Argument, Command
from ocrmd_bootstrap import InitError, migrate_resources
from ocrmd_utils import get_logger

logger = get_logger("cli.migrate")


def run(args: argparse.Namespace) -> int:
    """显式执行或预览离线迁移，不调用下载逻辑。"""
    try:
        migrate_resources(args.workspace, dry_run=args.dry_run)
    except (InitError, OSError, ValueError, TypeError) as exc:
        logger.error("资源迁移失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("资源迁移已中断。")
        return 130
    return 0


MIGRATE_COMMAND = Command(
    name="migrate",
    help="离线迁移旧资源清单与目录，保留原清单备份",
    handler=run,
    arguments=(
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "资源目录（默认 .ocrmd）"}),
        Argument(("--dry-run",), {"action": "store_true", "help": "预检并展示迁移计划，不写文件或移动目录"}),
    ),
)
