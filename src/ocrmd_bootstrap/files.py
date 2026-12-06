"""资源路径约束与文件完整性检查。"""

from pathlib import Path
from typing import Any

from ocrmd_bootstrap.config import ResourceSpec
from ocrmd_bootstrap.errors import InitError
from ocrmd_utils import progress_task, resolve_within, valid_relative_path


def safe_file_path(directory: Path, name: str) -> Path:
    """拒绝绝对路径、父目录跳转及指向快照外部的链接。"""
    if not isinstance(name, str) or not valid_relative_path(name):
        raise InitError("资源文件清单包含无效的相对路径")
    path = directory.joinpath(*name.split("/"))
    try:
        resolve_within(directory, name)
    except ValueError as exc:
        raise InitError("资源路径指向快照目录外部") from exc
    return path


def resource_directory(workspace: Path, resource: ResourceSpec, revision: str, manifest: dict) -> Path:
    """按平台与仓库生成路径，拒绝不同资源或策略共用目录。"""
    records = manifest["resources"]
    relative = f"{resource.platform}/{resource.source}/{revision}"
    directory = safe_file_path(workspace, relative)
    for record in records.values():
        if (
            record.get("local_path")
            and safe_file_path(workspace, record["local_path"]).resolve() == directory.resolve()
        ):
            if not resource.matches_record(record) or record.get("resolved_revision") != revision:
                raise InitError(f"资源目录已用于另一种资源或下载策略：{directory}")
    return directory


def check_model_files(directory: Path, files: list[dict[str, Any]], *, progress: bool = False) -> bool:
    """按文件存在性与字节数检查快照完整性，不等同于内容哈希校验。"""
    if not files:
        return False
    with progress_task("校验文件", len(files), enabled=progress) as (bar, task):
        for item in files:
            path = safe_file_path(directory, item["path"])
            if not path.is_file() or (item["size"] is not None and path.stat().st_size != item["size"]):
                return False
            bar.advance(task)
    return True
