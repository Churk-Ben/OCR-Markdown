"""按配置导出 parquet 图片与文本，原子保存标签和元数据。"""

import csv
import io
import json
from pathlib import Path

from ocrmd_bootstrap.config import InitOptions, ResourceSpec
from ocrmd_bootstrap.errors import InitError
from ocrmd_bootstrap.files import resource_directory, safe_file_path
from ocrmd_bootstrap.manifest import resource_record, save_manifest
from ocrmd_bootstrap.progress import resource_progress

HEADER = ("split", "index", "image", "text")


def _read_labels(directory: Path, resource: ResourceSpec) -> tuple[dict, bool]:
    """只接纳列完整、键唯一且 PNG 可解码的行；损坏行留待源数据补齐。"""
    from PIL import Image

    path = directory / "labels.tsv"
    if not path.exists():
        return {}, False
    with path.open("rb") as handle:
        complete_tail = False
        if handle.seek(0, 2):
            handle.seek(-1, 2)
            complete_tail = handle.read(1) == b"\n"
    rows = {}
    valid = True
    last_key = None
    try:
        with (
            path.open(newline="", encoding="utf-8") as handle,
            resource_progress(f"校验 {resource.name} 行图", None, unit="行") as (progress, task),
        ):
            reader = csv.reader(handle, delimiter="\t", strict=True)
            if tuple(next(reader, ())) != HEADER:
                raise InitError(f"{path} 的表头不受支持，不会覆盖")
            for parts in reader:
                progress.advance(task)
                last_key = None
                if len(parts) != 4:
                    valid = False
                    continue
                split, number, image, text = parts
                if split not in resource.splits:
                    raise InitError(f"标签包含未配置的 split：{split}，请使用独立资源目录")
                try:
                    index = int(number)
                except ValueError:
                    valid = False
                    continue
                if index < 0 or image != f"images/{split}/{index:06d}.png":
                    valid = False
                    continue
                key = (split, index)
                if key in rows:
                    raise InitError(f"标签中存在重复样本：{split}/{index}")
                try:
                    with Image.open(safe_file_path(directory, image)) as picture:
                        picture.verify()
                except (OSError, ValueError, SyntaxError):
                    valid = False
                    continue
                rows[key] = (split, index, image, text)
                last_key = key
            progress.update(task, total=progress.tasks[task].completed, refresh=True)
    except (csv.Error, UnicodeError):
        valid = False
        last_key = None
    if not complete_tail:
        valid = False
        if last_key is not None:
            rows.pop(last_key)
    return rows, valid


def _write_labels(directory: Path, rows: dict) -> None:
    """以完整快照替换标签，进程中断不会留下半条追加记录。"""
    path = directory / "labels.tsv"
    temporary = path.with_suffix(".tsv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows[key] for key in sorted(rows))
    temporary.replace(path)


def _write_meta(directory: Path, meta: dict) -> None:
    path = directory / "meta.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _iter_rows(resource: ResourceSpec, revision: str, split: str, endpoint: str, existing: set[int], limit: int | None):
    """跳过完整的本地行组；部分缺失行组仍需远端读取，不承诺字节级续传。"""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image

    filesystem = HfFileSystem(endpoint=endpoint)
    path = f"datasets/{resource.source}@{revision}/{resource.splits[split]}"
    with filesystem.open(path, "rb", cache_type="readahead", block_size=4 * 1024 * 1024) as handle:
        parquet = pq.ParquetFile(handle)
        offset = 0
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            stop = end if limit is None else min(end, limit)
            if limit is not None and offset >= limit:
                break
            if all(index in existing for index in range(offset, stop)):
                offset = end
                continue
            index = offset
            for batch in parquet.iter_batches(
                row_groups=[group], batch_size=128, columns=[resource.image_column, resource.text_column]
            ):
                images = batch.column(resource.image_column).to_pylist()
                texts = batch.column(resource.text_column).to_pylist()
                for payload, text in zip(images, texts):
                    current = index
                    index += 1
                    if current >= stop:
                        break
                    if current in existing:
                        continue
                    payload = payload.get("bytes") if isinstance(payload, dict) else payload
                    if not isinstance(payload, bytes) or not isinstance(text, str):
                        raise InitError("parquet 行需要图片字节与字符串文本")
                    with Image.open(io.BytesIO(payload)) as picture:
                        yield current, picture, text
                if index >= stop:
                    break
            offset = end
        return parquet.metadata.num_rows


def export_lines(options: InitOptions, workspace: Path, manifest: dict, resource: ResourceSpec, revision: str) -> None:
    """复用可验证的导出结果，补齐缺行；元数据成功落盘后才提交 ready。"""
    old = resource_record(manifest, resource.name)
    directory = resource_directory(workspace, resource, revision, manifest)
    export_spec = {
        "splits": resource.splits,
        "image_column": resource.image_column,
        "text_column": resource.text_column,
    }
    same_source = resource.matches_record(old) and old.get("resolved_revision") == revision
    if not same_source:
        old = {}
    if old.get("export_spec", export_spec) != export_spec:
        raise InitError("行图导出配置发生变化，请使用新的 workspace，避免混合不同标注")
    meta_path = directory / "meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                meta = {}
        except (ValueError, OSError):
            meta = {}
        if meta.get("export_spec", export_spec) != export_spec:
            raise InitError("目标目录已有另一种行图导出配置，请使用新的 workspace")
    stored_spec = meta.get("export_spec", old.get("export_spec"))
    if (directory / "labels.tsv").exists() and stored_spec != export_spec:
        raise InitError("已有行图缺少匹配的导出配置，请先迁移旧清单或使用新的 workspace")
    rows, valid = _read_labels(directory, resource)
    counts = {split: sum(key[0] == split for key in rows) for split in resource.splits}
    available = {
        split: total
        for split, total in old.get("available", {}).items()
        if split in resource.splits and type(total) is int and total > 0
    }
    mode = "full" if options.full or old.get("mode") == "full" else "subset"
    complete_full = (
        old.get("mode") == "full"
        and old.get("status") == "ready"
        and old.get("counts") == counts
        and valid
        and all(all((split, index) in rows for index in range(count)) for split, count in counts.items())
    )
    if complete_full:
        available = counts.copy()
    enough = (
        all(
            split in available and all((split, index) in rows for index in range(available[split]))
            for split in resource.splits
        )
        if mode == "full"
        else all(
            all((split, index) in rows for index in range(min(limit, available.get(split, limit))))
            for split, limit in resource.limits.items()
        )
    )
    record = {
        "platform": resource.platform,
        "kind": resource.kind,
        "strategy": resource.strategy,
        "repo_id": resource.source,
        "requested_revision": resource.revision,
        "resolved_revision": revision,
        "endpoint": options.endpoint,
        "local_path": directory.relative_to(workspace).as_posix(),
        "mode": mode,
        "limits": None if mode == "full" else resource.limits,
        "counts": counts,
        "available": available,
        "export_spec": export_spec,
        "status": "downloading",
    }
    manifest["resources"][resource.name] = record
    save_manifest(workspace, manifest)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        if not enough:
            for split in resource.splits:
                limit = (
                    available.get(split)
                    if mode == "full"
                    else min(resource.limits[split], available.get(split, resource.limits[split]))
                )
                existing = {index for item_split, index in rows if item_split == split}
                if limit is not None and all(index in existing for index in range(limit)):
                    continue
                iterator = _iter_rows(resource, revision, split, options.endpoint, existing, limit)
                print(f"准备导出 {resource.name}/{split}…", flush=True)
                try:
                    with resource_progress(
                        f"导出 {resource.name}/{split}",
                        limit,
                        completed=sum(limit is None or index < limit for index in existing),
                        unit="行",
                    ) as (progress, task):
                        while True:
                            try:
                                index, picture, text = next(iterator)
                            except StopIteration as finished:
                                if type(finished.value) is int and finished.value > 0:
                                    available[split] = finished.value
                                    total = finished.value if limit is None else min(limit, finished.value)
                                    progress.update(task, total=total, refresh=True)
                                break
                            image_name = f"images/{split}/{index:06d}.png"
                            image_path = safe_file_path(directory, image_name)
                            image_path.parent.mkdir(parents=True, exist_ok=True)
                            temporary = image_path.with_suffix(".png.tmp")
                            picture.save(temporary, format="PNG")
                            temporary.replace(image_path)
                            rows[(split, index)] = (split, index, image_name, text)
                            progress.advance(task)
                            if len(rows) % 500 == 0:
                                _write_labels(directory, rows)
                                if progress.disable:
                                    print(f"{resource.name} 已导出 {len(rows)} 行", flush=True)
                finally:
                    iterator.close()
                    _write_labels(directory, rows)
                record["counts"] = {split: sum(key[0] == split for key in rows) for split in resource.splits}
                save_manifest(workspace, manifest)
        _write_labels(directory, rows)
        counts = {split: sum(key[0] == split for key in rows) for split in resource.splits}
        if any(count == 0 for count in counts.values()):
            raise InitError("行图来源包含空 split，未标记为就绪")
        _write_meta(
            directory,
            {
                "repo_id": resource.source,
                "requested_revision": resource.revision,
                "resolved_revision": revision,
                "mode": mode,
                "limits": record["limits"],
                "counts": counts,
                "available": available,
                "selection": "prefix",
                "export_spec": export_spec,
            },
        )
    except Exception as exc:
        raise InitError(f"{resource.name} 导出未完成，再次执行相同命令可继续：{exc}") from exc
    record.update(counts=counts, status="ready")
    save_manifest(workspace, manifest)
    print(f"{resource.name} 已就绪：{directory}\n计数：{counts}", flush=True)
