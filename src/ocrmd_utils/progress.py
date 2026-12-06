"""通用任务进度展示；非终端输出不刷新动态进度条。"""

from collections.abc import Generator
from contextlib import contextmanager

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from ocrmd_utils.console import get_console


@contextmanager
def progress_task(
    description: str, total: int | None, *, completed: int = 0, unit: str = "文件", enabled: bool = True
) -> Generator[tuple[Progress, TaskID], None, None]:
    """显示真实计数、耗时及预计剩余时间；总量未知时不显示伪百分比。"""
    console = get_console()
    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}", markup=False),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn(unit, markup=False),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=not enabled or not console.is_terminal,
        redirect_stdout=False,
        redirect_stderr=False,
    ) as progress:
        task = progress.add_task(description, total=total, completed=completed)
        yield progress, task
