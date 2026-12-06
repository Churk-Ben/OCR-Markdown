"""资源清单的版本迁移、数据集列表访问与原子保存。"""

import json
from pathlib import Path
from typing import Any

from ocrmd_bootstrap.config import MANIFEST_NAME
from ocrmd_bootstrap.errors import InitError


def load_manifest(workspace: Path) -> dict[str, Any]:
    """读取资源清单，将旧版独立数据集记录归入列表。"""
    path = workspace / MANIFEST_NAME
    if not path.exists():
        return {"schema_version": 2, "datasets": []}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InitError(f"无法读取 {path}，请检查文件内容") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") not in (1, 2):
        raise InitError(f"{path} 的格式版本不受支持")
    for name in ("model", "source", "dataset", "casia"):
        if name in manifest and not isinstance(manifest[name], dict):
            raise InitError(f"{path} 中的 {name} 记录格式错误")
    if manifest["schema_version"] == 1:
        if "datasets" in manifest:
            raise InitError(f"{path} 的旧版清单包含冲突的数据集列表")
        manifest["datasets"] = []
        for key, name in (("dataset", "omnidocbench"), ("casia", "casia")):
            if key in manifest:
                manifest["datasets"].append({**manifest.pop(key), "name": name})
        manifest["schema_version"] = 2
    if "dataset" in manifest or "casia" in manifest:
        raise InitError(f"{path} 中混用了旧版数据集记录与新版列表")
    records = manifest.get("datasets")
    if not isinstance(records, list):
        raise InitError(f"{path} 中的 datasets 必须为列表")
    names = set()
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("name"), str) or not record["name"]:
            raise InitError(f"{path} 中的数据集记录缺少有效名称")
        if record["name"] in names:
            raise InitError(f"{path} 中的数据集名称重复")
        names.add(record["name"])
    return manifest


def dataset_record(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    """按名称获取数据集记录，未同步时返回空记录。"""
    return next((record for record in manifest["datasets"] if record["name"] == name), {})


def _set_dataset_record(manifest: dict[str, Any], name: str, record: dict[str, Any]) -> None:
    record["name"] = name
    records = manifest["datasets"]
    for index, old in enumerate(records):
        if old["name"] == name:
            records[index] = record
            return
    records.append(record)


def save_manifest(workspace: Path, manifest: dict[str, Any]) -> None:
    """以原子替换方式保存资源状态。"""
    path = workspace / MANIFEST_NAME
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
