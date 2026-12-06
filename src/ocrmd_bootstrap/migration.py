"""集中迁移历史清单和资源目录，预检冲突、保留备份并在提交失败时回滚移动。"""

import re
from pathlib import Path
from urllib.parse import urlsplit

from filelock import FileLock, Timeout

from ocrmd_bootstrap.config import LEGACY_MANIFEST_NAME, MANIFEST_NAME, ResourceSpec, validate_resource
from ocrmd_bootstrap.errors import InitError
from ocrmd_bootstrap.files import resource_directory, safe_file_path
from ocrmd_bootstrap.manifest import read_manifest_file, save_manifest, validate_manifest


def _upgrade(data: dict) -> dict:
    """集中转换历史版本的记录结构、平台和策略，不修改资源内容。"""
    version = data["schema_version"]
    if version not in (1, 2, 3, 4):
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
    if version < 4:
        for record in records.values():
            if record.get("strategy") == "git":
                repository = record.get("repository", "")
                url = urlsplit(repository)
                if url.scheme != "https" or url.netloc != "github.com" or url.query or url.fragment:
                    raise InitError("旧 Git 来源不是支持的 GitHub HTTPS 仓库")
                record["platform"] = "gh"
            else:
                record["platform"] = "hf"
            if record.get("strategy") == "hub":
                record["strategy"] = "snapshot"
        data["schema_version"] = 4
    return data


def _plan(workspace: Path, data: dict) -> list[tuple[Path, Path]]:
    """解析锁定身份并预检全部移动，不创建目录，不覆盖或合并目标。"""
    moves = {}
    targets = {}
    paths = set()
    for name, record in data["resources"].items():
        revision = record.get("resolved_revision", "")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise InitError(f"{name} 缺少解析提交 SHA，无法离线迁移")
        source = record.get("repo_id", "")
        if record.get("platform") == "gh":
            source = urlsplit(record.get("repository", "")).path.strip("/").removesuffix(".git")
        export = record.get("export_spec", {})
        resource = ResourceSpec(
            name=name,
            platform=record.get("platform", ""),
            kind=record["kind"],
            strategy=record.get("strategy", ""),
            source=source,
            revision=revision,
            splits=export.get("splits", {}),
            limits={split: 1 for split in export.get("splits", {})},
            image_column=export.get("image_column", "image"),
            text_column=export.get("text_column", "text"),
        )
        validate_resource(resource)
        old_path = safe_file_path(workspace, record.get("local_path", ""))
        target_path = resource_directory(workspace, resource, revision, {"resources": {}})
        old, target = old_path.resolve(), target_path.resolve()
        if old != old_path or target != target_path:
            raise InitError("迁移路径含符号链接或目录联接，请先整理资源目录")
        paths.update((old, target))
        identity = (old, resource.kind, resource.strategy, export)
        if target in targets and targets[target] != identity:
            raise InitError(f"多个不同资源将迁移到同一目录：{target}")
        if old in moves and moves[old] != target:
            raise InitError(f"同一资源目录对应多个迁移目标：{old}")
        targets[target] = identity
        if old != target:
            if target.exists():
                raise InitError(f"迁移目标已存在，不覆盖或合并：{target}")
            if old.exists() and not old.is_dir():
                raise InitError(f"资源路径不是目录：{old}")
            moves[old] = target
        record["local_path"] = target.relative_to(workspace).as_posix()
    for path in paths:
        if any(path != other and path.is_relative_to(other) for other in paths):
            raise InitError("迁移路径存在嵌套关系，请先整理资源目录")
    return list(moves.items())


def migrate_resources(workspace: Path, *, dry_run: bool = False) -> Path:
    """离线迁移清单及已有目录；预览不写盘，普通失败回滚已完成移动。"""
    workspace = workspace.expanduser().resolve()
    path = workspace / MANIFEST_NAME
    if not path.exists():
        path = workspace / LEGACY_MANIFEST_NAME
    if not path.exists():
        raise InitError("没有可迁移的资源清单")
    if dry_run:
        _migrate(workspace, path, dry_run=True)
    else:
        try:
            with FileLock(workspace / ".init.lock", timeout=0):
                path = workspace / MANIFEST_NAME if (workspace / MANIFEST_NAME).exists() else path
                _migrate(workspace, path, dry_run=False)
        except Timeout as exc:
            raise InitError(f"另一个资源操作进程正在使用 {workspace}") from exc
    return workspace / MANIFEST_NAME


def _migrate(workspace: Path, path: Path, *, dry_run: bool) -> None:
    data = read_manifest_file(path)
    if data["schema_version"] == 4:
        validate_manifest(data)
        print("资源清单已是当前格式，无需迁移。")
        return
    original = path.read_bytes()
    data = _upgrade(data)
    moves = _plan(workspace, data)
    backup = path.with_name(path.name + ".bak")
    if backup.exists() and backup.read_bytes() != original:
        raise InitError(f"备份已存在且内容不同，不覆盖：{backup}")
    for old, target in moves:
        print(f"{'移动' if old.exists() else '更新缺失资源路径'}：{old} -> {target}")
    print(f"清单：{path} -> {workspace / MANIFEST_NAME}（v4）；备份：{backup}")
    if dry_run:
        return
    if not backup.exists():
        with backup.open("xb") as handle:
            handle.write(original)
    moved = []
    try:
        for old, target in moves:
            if old.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                old.rename(target)
                moved.append((old, target))
        save_manifest(workspace, data)
    except BaseException:
        for old, target in reversed(moved):
            target.rename(old)
        raise
    if path.name == LEGACY_MANIFEST_NAME:
        path.unlink()
