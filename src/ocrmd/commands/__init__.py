"""项目内置子命令的显式注册表。"""

from ocrmd.commands.benchmark import BENCHMARK_COMMAND
from ocrmd.commands.infer import INFER_COMMAND
from ocrmd.commands.merge import MERGE_COMMAND
from ocrmd.commands.migrate import MIGRATE_COMMAND
from ocrmd.commands.prepare import PREPARE_COMMAND
from ocrmd.commands.rescore import RESCORE_COMMAND
from ocrmd.commands.sync import SYNC_COMMAND
from ocrmd.commands.train import TRAIN_COMMAND

COMMANDS = (
    SYNC_COMMAND,
    MIGRATE_COMMAND,
    PREPARE_COMMAND,
    INFER_COMMAND,
    BENCHMARK_COMMAND,
    RESCORE_COMMAND,
    TRAIN_COMMAND,
    MERGE_COMMAND,
)
