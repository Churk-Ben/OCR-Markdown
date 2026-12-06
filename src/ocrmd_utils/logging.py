"""项目命名空间下的日志服务，不配置根日志器或第三方库。"""

import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from rich.logging import RichHandler

from ocrmd_utils.console import get_console

_handler: RichHandler | None = None
_file_handler: logging.FileHandler | None = None


def get_logger(name: str) -> logging.Logger:
    """获取 ocrmd 命名空间下的功能日志器；使用标准 logging 级别和参数。"""
    return logging.getLogger(f"ocrmd.{name}")


def configure_logging(level: int = logging.INFO, *, log_dir: Path | None = None) -> None:
    """显式启用终端及可选文件日志；同目录重复调用复用处理器，None 关闭文件输出。"""
    global _handler, _file_handler
    logger = logging.getLogger("ocrmd")
    if _handler is None:
        _handler = RichHandler(console=get_console(), show_time=False, show_path=False, markup=False)
        _handler.setFormatter(logging.Formatter("%(message)s"))
    if _handler not in logger.handlers:
        logger.addHandler(_handler)
    _handler.setLevel(level)
    logger.setLevel(level)
    logger.propagate = False
    directory = log_dir.expanduser().resolve() if log_dir is not None else None
    if _file_handler is not None and Path(_file_handler.baseFilename).parent != directory:
        logger.removeHandler(_file_handler)
        _file_handler.close()
        _file_handler = None
    if directory is not None:
        if _file_handler is None:
            directory.mkdir(parents=True, exist_ok=True)
            name = f"ocrmd-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}.log"
            _file_handler = logging.FileHandler(directory / name, encoding="utf-8")
            _file_handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%Y-%m-%dT%H:%M:%S%z")
            )
        if _file_handler not in logger.handlers:
            logger.addHandler(_file_handler)
        _file_handler.setLevel(level)
