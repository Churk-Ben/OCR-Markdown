"""项目内置子命令的显式注册表。"""

from ocrmd.commands.benchmark import BENCHMARK_COMMAND
from ocrmd.commands.infer import INFER_COMMAND
from ocrmd.commands.sync import SYNC_COMMAND

COMMANDS = (SYNC_COMMAND, INFER_COMMAND, BENCHMARK_COMMAND)
