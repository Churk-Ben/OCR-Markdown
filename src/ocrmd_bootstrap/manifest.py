"""当前版本资源锁文件的读取、校验与原子提交；不执行迁移。"""

import json
from pathlib import Path
from typing import Any

from ocrmd_bootstrap.config import LEGACY_MANIFEST_NAME, MANIFEST_NAME
from ocrmd_bootstrap.errors import InitError


def read_manifest_file(path: Path) -> dict[str, Any]:
    """读取清单原始结构，不回退到其他文件或推断缺失版本。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InitError(f"无法读取 {path}，不会用旧清单覆盖损坏的锁文件") from exc
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int:
        raise InitError(f"{path} 缺少有效的格式版本")
    return data


def validate_manifest(data: dict[str, Any]) -> None:
    """只接受当前版本；旧清单须通过独立 migrate 命令升级。"""
    if data.get("schema_version") != 4:
        raise InitError("资源清单不是当前 v4 格式，请先执行 ocrmd migrate --workspace <资源目录>")
    if any(key in data for key in ("model", "source", "datasets", "dataset", "casia")):
        raise InitError("锁文件混用了旧版资源字段")
    records = data.get("resources")
    if not isinstance(records, dict) or any(
        not name or not isinstance(record, dict) or record.get("kind") not in {"model", "dataset", "source"}
        for name, record in records.items()
    ):
        raise InitError("锁文件 resources 必须是按名称登记的资源记录")


def load_manifest(workspace: Path) -> dict[str, Any]:
    """读取当前锁文件；发现旧清单时要求显式迁移，不升级也不写盘。"""
    path = workspace / MANIFEST_NAME
    if not path.exists():
        if (workspace / LEGACY_MANIFEST_NAME).exists():
            raise InitError("发现 init.json，请先执行 ocrmd migrate --workspace <资源目录>")
        return {"schema_version": 4, "resources": {}}
    data = read_manifest_file(path)
    validate_manifest(data)
    return data


def resource_record(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    """获取具名资源，不存在时返回空记录。"""
    return manifest["resources"].get(name, {})


def dataset_record(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    """按名称获取数据集，保持评测入口不依赖清单存储结构。"""
    record = resource_record(manifest, name)
    return record if record.get("kind") == "dataset" else {}


def save_manifest(workspace: Path, manifest: dict[str, Any]) -> None:
    """调用方须持有 .init.lock；原子提交当前格式，不改写旧清单或备份。"""
    validate_manifest(manifest)
    path = workspace / MANIFEST_NAME
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
