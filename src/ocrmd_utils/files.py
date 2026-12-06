"""不涉及业务格式的文件持久化工具。"""

import json
from pathlib import Path
from typing import Any


def write_json_atomic(path: Path, data: Any) -> None:
    """以 UTF-8 缩进 JSON 原子替换目标；父目录须存在，同一路径的并发写入由调用方协调。"""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
