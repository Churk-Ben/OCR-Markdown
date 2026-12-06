"""资源锁文件的只读迁移、原子提交与旧清单备份。"""

import json
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from ocrmd_bootstrap.config import LEGACY_MANIFEST_NAME, MANIFEST_NAME
from ocrmd_bootstrap.errors import InitError


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InitError(f"无法读取 {path}，不会用旧清单覆盖损坏的锁文件") from exc
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int:
        raise InitError(f"{path} 缺少有效的格式版本")
    return data


def _upgrade(data: dict[str, Any]) -> dict[str, Any]:
    version = data["schema_version"]
    if version not in (1, 2, 3):
        raise InitError("资源清单格式版本不受支持")
    if version in (1, 2):
        if "resources" in data or (version == 1 and "datasets" in data):
            raise InitError("旧资源清单包含冲突字段")
        records = {}
        for key, name, kind, strategy in (("model", "ovisocr3", "model", "hub"), ("source", "olmocr", "source", "git")):
            if key in data:
                record = data.pop(key)
                if not isinstance(record, dict):
                    raise InitError(f"旧清单的 {key} 记录格式错误")
                records[name] = {**record, "kind": kind, "strategy": strategy}
        if version == 1:
            datasets = []
            for key, name in (("dataset", "omnidocbench"), ("casia", "casia")):
                if key in data:
                    record = data.pop(key)
                    if not isinstance(record, dict):
                        raise InitError(f"旧清单的 {key} 记录格式错误")
                    datasets.append({**record, "name": name})
        else:
            if "dataset" in data or "casia" in data:
                raise InitError("清单混用了旧版数据集字段")
            datasets = data.pop("datasets", None)
        if not isinstance(datasets, list):
            raise InitError("旧清单的 datasets 必须为列表")
        for record in datasets:
            if not isinstance(record, dict) or not isinstance(record.get("name"), str) or not record["name"]:
                raise InitError("旧清单的数据集记录缺少名称")
            name = record["name"]
            if name in records:
                raise InitError(f"清单资源名称冲突：{name}")
            records[name] = {**record, "kind": "dataset", "strategy": "parquet_lines" if name == "casia" else "hub"}
            if name == "casia":
                records[name].setdefault(
                    "export_spec",
                    {
                        "splits": {"train": "data/train.parquet", "test": "data/test.parquet"},
                        "image_column": "image",
                        "text_column": "text",
                    },
                )
        data.update(schema_version=3, resources=records)
    if any(key in data for key in ("model", "source", "datasets", "dataset", "casia")):
        raise InitError("锁文件混用了旧版资源字段")
    records = data.get("resources")
    if not isinstance(records, dict) or any(
        not name or not isinstance(record, dict) or record.get("kind") not in {"model", "dataset", "source"}
        for name, record in records.items()
    ):
        raise InitError("锁文件 resources 必须是按名称登记的资源记录")
    return data


def load_manifest(workspace: Path) -> dict[str, Any]:
    """优先读取 lock.json；无锁文件时只读升级 init.json，不移动资源或写盘。"""
    path = workspace / MANIFEST_NAME
    if not path.exists():
        path = workspace / LEGACY_MANIFEST_NAME
    if not path.exists():
        return {"schema_version": 3, "resources": {}}
    return _upgrade(_read(path))


def resource_record(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    """获取具名资源，不存在时返回空记录。"""
    return manifest["resources"].get(name, {})


def dataset_record(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    """按名称获取数据集，保持评测入口不依赖清单存储结构。"""
    record = resource_record(manifest, name)
    return record if record.get("kind") == "dataset" else {}


def save_manifest(workspace: Path, manifest: dict[str, Any]) -> None:
    """调用方须持有 .init.lock；新锁提交成功后才备份旧清单，备份不覆盖。"""
    legacy = workspace / LEGACY_MANIFEST_NAME
    backup = workspace / (LEGACY_MANIFEST_NAME + ".bak")
    if legacy.exists() and backup.exists():
        raise InitError(f"{legacy} 与 {backup} 同时存在，请先整理旧清单；不会覆盖备份")
    _upgrade(manifest)
    path = workspace / MANIFEST_NAME
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    if legacy.exists():
        legacy.rename(backup)


def migrate_manifest(workspace: Path) -> Path:
    """仅迁移清单，不联网、不下载资源；保留旧互斥锁以协调升级期间的写入。"""
    workspace = workspace.expanduser().resolve()
    if not any((workspace / name).exists() for name in (MANIFEST_NAME, LEGACY_MANIFEST_NAME)):
        raise InitError("没有可迁移的资源清单")
    try:
        with FileLock(workspace / ".init.lock", timeout=0):
            save_manifest(workspace, load_manifest(workspace))
    except Timeout as exc:
        raise InitError(f"另一个资源同步进程正在使用 {workspace}") from exc
    return workspace / MANIFEST_NAME
