"""为日志与进度提供共享的标准错误终端，协调 Rich 动态显示。"""

from functools import cache

from rich.console import Console


@cache
def get_console() -> Console:
    """按需创建终端，不强制启用颜色或终端模式。"""
    return Console(stderr=True)
