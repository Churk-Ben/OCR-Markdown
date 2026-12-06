"""项目内置子命令的显式注册表。"""

from ocrmd.commands.infer import INFER_COMMAND
from ocrmd.commands.init import INIT_COMMAND
from ocrmd.commands.ocr import OCR_COMMAND

COMMANDS = (INIT_COMMAND, INFER_COMMAND, OCR_COMMAND)
