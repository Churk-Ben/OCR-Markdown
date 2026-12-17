"""跨功能包的公共服务；仅依赖标准库与 Rich，不依赖 CLI 或业务包。"""

from ocrmd_utils.files import replace_atomic, write_json_atomic
from ocrmd_utils.logging import configure_logging, get_logger
from ocrmd_utils.paths import resolve_within, valid_relative_path
from ocrmd_utils.progress import progress_task

__all__ = [
    "configure_logging",
    "get_logger",
    "progress_task",
    "replace_atomic",
    "resolve_within",
    "valid_relative_path",
    "write_json_atomic",
]
