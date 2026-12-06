"""资源路径约束与文件完整性检查。"""

from pathlib import Path
from typing import Any

from ocrmd_bootstrap.config import valid_relative_path
from ocrmd_bootstrap.errors import InitError


def safe_file_path(directory: Path, name: str) -> Path:
    """拒绝绝对路径、父目录跳转及指向快照外部的链接。"""
    if not isinstance(name, str) or not valid_relative_path(name):
        raise InitError("资源文件清单包含无效的相对路径")
    path = directory.joinpath(*name.split("/"))
    if not path.resolve().is_relative_to(directory.resolve()):
        raise InitError("资源路径指向快照目录外部")
    return path


def check_model_files(directory: Path, files: list[dict[str, Any]]) -> bool:
    """按文件存在性与字节数检查快照完整性，不等同于内容哈希校验。"""
    if not files:
        return False
    for item in files:
        path = safe_file_path(directory, item["path"])
        if not path.is_file() or (item["size"] is not None and path.stat().st_size != item["size"]):
            return False
    return True
