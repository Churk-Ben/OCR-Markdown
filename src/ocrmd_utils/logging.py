"""项目命名空间下的日志服务，不配置根日志器或第三方库。"""

import logging

from rich.logging import RichHandler

from ocrmd_utils.console import get_console

_handler: RichHandler | None = None


def get_logger(name: str) -> logging.Logger:
    """获取 ocrmd 命名空间下的功能日志器；使用标准 logging 级别和参数。"""
    return logging.getLogger(f"ocrmd.{name}")


def configure_logging(level: int = logging.INFO) -> None:
    """由应用入口显式启用 Rich 日志；重复调用不叠加处理器，不重复向根传播。"""
    global _handler
    logger = logging.getLogger("ocrmd")
    if _handler is None:
        _handler = RichHandler(console=get_console(), show_time=False, show_path=False, markup=False)
        _handler.setFormatter(logging.Formatter("%(message)s"))
    if _handler not in logger.handlers:
        logger.addHandler(_handler)
    _handler.setLevel(level)
    logger.setLevel(level)
    logger.propagate = False
