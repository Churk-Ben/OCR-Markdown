"""不涉及业务格式的文件持久化工具。"""

import json
import time
from pathlib import Path
from typing import Any


def replace_atomic(temporary: Path, target: Path) -> None:
    """原子替换目标文件，仅对 Windows 拒绝访问、共享冲突和锁冲突做有限重试。"""
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            temporary.replace(target)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    temporary.replace(target)


def write_json_atomic(path: Path, data: Any) -> None:
    """以 UTF-8 缩进 JSON 原子替换目标；父目录须存在，同一路径的并发写入由调用方协调。"""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    replace_atomic(temporary, path)
