"""下载并记录固定版本的模型、数据集和上游源码。"""

import csv
import json
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from filelock import FileLock, Timeout
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from ocrmd_bootstrap.config import (
    CASIA_REPO_ID,
    MANIFEST_NAME,
    OLMOCR_REPOSITORY,
    DatasetSpec,
    InitOptions,
    selected_datasets,
    validate_options,
)
from ocrmd_bootstrap.errors import InitError
from ocrmd_bootstrap.manifest import (
    _set_dataset_record,
    dataset_record,
    load_manifest,
    save_manifest,
)


def run_command(command: list[str], *, cwd: Path | None = None) -> str:
    """执行资源管理命令，转换超时及失败信息。"""
    try:
        result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=True, timeout=300)
    except FileNotFoundError as exc:
        raise InitError(f"找不到 {command[0]}，请安装后重试") from exc
    except subprocess.TimeoutExpired as exc:
        raise InitError(f"{command[0]} 执行超过 300 秒，请检查网络后重试") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "无错误详情").strip()
        raise InitError(f"{command[0]} 执行失败：{detail}") from exc
    return result.stdout.strip()


def verify_source(directory: Path, revision: str) -> None:
    """验证上游来源、提交和工作区，保护已有修改。"""
    if not (directory / ".git").is_dir():
        raise InitError(f"{directory} 已存在但不是独立 Git 仓库，请使用其他工作目录")
    origin = run_command(["git", "remote", "get-url", "origin"], cwd=directory)
    valid_origins = {OLMOCR_REPOSITORY, OLMOCR_REPOSITORY.removesuffix(".git"), "git@github.com:allenai/olmocr.git"}
    if origin not in valid_origins:
        raise InitError(f"{directory} 的 origin 与预期 olmOCR 仓库不符")
    actual = run_command(["git", "rev-parse", "HEAD"], cwd=directory)
    if actual != revision:
        raise InitError(f"{directory} 的提交为 {actual}，与请求不符；不会自动切换已有源码")
    if run_command(["git", "status", "--porcelain", "--untracked-files=all"], cwd=directory):
        raise InitError(f"{directory} 存在修改或未跟踪文件；请先保存修改或使用其他工作目录")


def prepare_source(options: InitOptions, workspace: Path, manifest: dict[str, Any]) -> None:
    """通过 gh 获取上游源码，在独立目录检出固定提交。"""
    revision = options.olmocr_revision
    directory = workspace / "sources" / "olmocr" / revision
    if directory.exists():
        verify_source(directory, revision)
        print(f"复用 olmOCR 源码：{directory}", flush=True)
    else:
        if shutil.which("gh") is None or shutil.which("git") is None:
            raise InitError("源码同步需要 gh 和 git；请安装后重试，或使用 --only model")
        directory.parent.mkdir(parents=True, exist_ok=True)
        print(f"获取 olmOCR 源码：{revision}", flush=True)
        with tempfile.TemporaryDirectory(prefix=".clone-", dir=directory.parent) as temporary:
            checkout = Path(temporary) / "repo"
            run_command(
                ["gh", "repo", "clone", OLMOCR_REPOSITORY, str(checkout), "--", "--filter=blob:none", "--no-checkout"]
            )
            run_command(["git", "checkout", "--detach", revision], cwd=checkout)
            verify_source(checkout, revision)
            checkout.rename(directory)
        print(f"olmOCR 源码已就绪：{directory}", flush=True)
    manifest["source"] = {
        "repository": OLMOCR_REPOSITORY,
        "resolved_revision": revision,
        "local_path": directory.relative_to(workspace).as_posix(),
        "status": "ready",
    }
    save_manifest(workspace, manifest)


def safe_file_path(directory: Path, name: str) -> Path:
    """限定资源清单中的文件位于快照目录内。"""
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or ".." in relative.parts or "\\" in name or name == ".":
        raise InitError("资源文件清单包含无效的相对路径")
    return directory.joinpath(*relative.parts)


def check_model_files(directory: Path, files: list[dict[str, Any]]) -> bool:
    """按文件存在性与字节数检查快照完整性。"""
    if not files:
        return False
    for item in files:
        path = safe_file_path(directory, item["path"])
        if not path.is_file() or (item["size"] is not None and path.stat().st_size != item["size"]):
            return False
    return True


def prepare_model(options: InitOptions, workspace: Path, manifest: dict[str, Any]) -> None:
    """解析并锁定模型版本，利用 Hub 缓存恢复未完成下载。"""
    prepare_hub_snapshot(options, workspace, manifest, resource="model")


def prepare_dataset(options: InitOptions, workspace: Path, manifest: dict[str, Any]) -> None:
    """遍历所选数据集，根据登记的策略准备资源。"""
    for dataset in selected_datasets(options):
        if dataset.strategy == "snapshot":
            prepare_hub_snapshot(options, workspace, manifest, resource="dataset", dataset=dataset)
        elif dataset.strategy == "casia_lines":
            prepare_casia(options, workspace, manifest, dataset=dataset)
        else:
            raise InitError(f"不支持的数据集准备策略：{dataset.strategy}")


def _casia_rows(revision: str, split: str, endpoint: str):
    """按行读取 CASIA parquet，图片字节就地解码。"""
    import io

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image

    path = f"datasets/{CASIA_REPO_ID}@{revision}/data/{split}.parquet"
    filesystem = HfFileSystem(endpoint=endpoint)
    with filesystem.open(path, "rb", cache_type="readahead", block_size=4 * 1024 * 1024) as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=128, columns=["image", "text"]):
            images = batch.column("image").to_pylist()
            texts = batch.column("text").to_pylist()
            for image, text in zip(images, texts):
                payload = image.get("bytes") if isinstance(image, dict) else image
                if payload is None:
                    raise InitError("CASIA 行图缺少字节内容")
                yield Image.open(io.BytesIO(payload)), text


def _casia_existing_rows(path: Path) -> set[tuple[str, int]]:
    """读取已写入的 split 与行号，用于断点续传。"""
    if not path.exists():
        return set()
    rows: set[tuple[str, int]] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)
        for parts in reader:
            if len(parts) < 2:
                continue
            try:
                index = int(parts[1])
            except ValueError:
                continue
            rows.add((parts[0], index))
    return rows


def _write_casia_meta(directory: Path, meta: dict[str, Any]) -> None:
    """以原子替换方式写入 CASIA 导出记录。"""
    path = directory / "meta.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _export_casia_split(revision: str, split: str, endpoint: str, directory: Path, limit: int | None) -> int:
    """导出单个 split 的行图与文本，已存在的行直接跳过。"""
    label_path = directory / "labels.tsv"
    existing = _casia_existing_rows(label_path)
    new_file = not label_path.exists() or label_path.stat().st_size == 0
    totals = sum(1 for item_split, _ in existing if item_split == split)
    rows = _casia_rows(revision, split, endpoint)
    try:
        with label_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            if new_file:
                writer.writerow(("split", "index", "image", "text"))
            for index, (image, text) in enumerate(rows):
                if limit is not None and index >= limit:
                    break
                if (split, index) in existing:
                    continue
                image_path = directory / "images" / split / f"{index:06d}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(image_path)
                writer.writerow((split, index, image_path.relative_to(directory).as_posix(), text))
                totals += 1
                if totals % 500 == 0:
                    handle.flush()
                    print(f"CASIA {split} 已导出 {totals} 行", flush=True)
    finally:
        rows.close()
    return totals


def prepare_casia(options: InitOptions, workspace: Path, manifest: dict[str, Any], *, dataset: DatasetSpec) -> None:
    """导出 CASIA 行图子集，或在 --casia-full 时补齐完整数据。"""
    old = dataset_record(manifest, dataset.name)
    reuse = old.get("repo_id") == dataset.repo_id and old.get("requested_revision") == dataset.revision
    if reuse:
        revision = old.get("resolved_revision", "")
    else:
        print(f"解析数据集版本：{dataset.repo_id}@{dataset.revision}", flush=True)
        try:
            info = HfApi(endpoint=options.endpoint).dataset_info(dataset.repo_id, revision=dataset.revision)
        except Exception as exc:
            raise InitError(f"无法获取 CASIA 数据集信息：{exc}") from exc
        revision = info.sha
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise InitError("CASIA 数据集记录缺少有效的提交 SHA")

    limits = {"train": options.casia_train_limit, "test": options.casia_test_limit}
    mode = "full" if options.casia_full or old.get("mode") == "full" else "subset"
    directory = workspace / "datasets" / dataset.repo_id / revision
    if old.get("status") == "ready" and old.get("resolved_revision") == revision and old.get("mode") == mode:
        counts = old.get("counts", {})
        enough = options.casia_full or all(counts.get(split, 0) >= limits[split] for split in limits)
        if enough:
            print(f"复用数据集：{directory}", flush=True)
            return

    record = {
        "repo_id": dataset.repo_id,
        "requested_revision": dataset.revision,
        "resolved_revision": revision,
        "endpoint": options.endpoint,
        "local_path": directory.relative_to(workspace).as_posix(),
        "status": "downloading",
        "mode": mode,
        "limits": None if mode == "full" else limits,
        "counts": old.get("counts", {}),
    }
    _set_dataset_record(manifest, dataset.name, record)
    save_manifest(workspace, manifest)
    directory.mkdir(parents=True, exist_ok=True)
    print(f"同步数据集：{dataset.repo_id}@{revision}\n目标：{directory}", flush=True)
    counts: dict[str, int] = {}
    try:
        for split in ("train", "test"):
            limit = None if mode == "full" else limits[split]
            counts[split] = _export_casia_split(revision, split, options.endpoint, directory, limit)
    except Exception as exc:
        raise InitError(f"CASIA 数据集同步未完成，再次执行相同命令可继续：{exc}") from exc
    record["counts"] = counts
    record["status"] = "ready"
    _set_dataset_record(manifest, dataset.name, record)
    save_manifest(workspace, manifest)
    _write_casia_meta(
        directory,
        {
            "dataset": "casia-hwdb2-line",
            "repo_id": dataset.repo_id,
            "requested_revision": dataset.revision,
            "resolved_revision": revision,
            "mode": mode,
            "limits": record["limits"],
            "counts": counts,
            "selection": "prefix",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"数据集已就绪：{directory}\n计数：{counts}", flush=True)


def prepare_hub_snapshot(
    options: InitOptions,
    workspace: Path,
    manifest: dict[str, Any],
    *,
    resource: str,
    dataset: DatasetSpec | None = None,
) -> None:
    """锁定 Hub 资源版本，共用下载恢复、文件校验和就绪状态管理。"""
    is_model = resource == "model"
    label = "模型" if is_model else "数据集"
    if is_model:
        repo_id, requested_revision = options.model_id, options.model_revision
        old = manifest.get("model", {})
    else:
        if dataset is None:
            raise InitError("数据集快照缺少配置")
        repo_id = dataset.repo_id
        requested_revision = options.dataset_revision if dataset.name == "omnidocbench" else dataset.revision
        old = dataset_record(manifest, dataset.name)
    reuse = old.get("repo_id") == repo_id and old.get("requested_revision") == requested_revision
    if reuse:
        revision = old.get("resolved_revision", "")
        files = old.get("files")
    else:
        print(f"解析{label}版本：{repo_id}@{requested_revision}", flush=True)
        try:
            api = HfApi(endpoint=options.endpoint)
            get_info = api.model_info if is_model else api.dataset_info
            info = get_info(repo_id, revision=requested_revision, files_metadata=True)
        except Exception as exc:
            raise InitError(f"无法获取{label}信息：{exc}") from exc
        revision = info.sha
        files = [{"path": item.rfilename, "size": item.size} for item in info.siblings or []]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise InitError(f"{label}记录缺少有效的提交 SHA")
    if not isinstance(files, list) or not files:
        raise InitError(f"{label}记录缺少文件清单")
    for item in files:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("path"), str)
            or "size" not in item
            or (item["size"] is not None and (not isinstance(item["size"], int) or item["size"] < 0))
        ):
            raise InitError(f"{label}文件清单格式错误")

    directory = workspace / ("models" if is_model else "datasets") / repo_id / revision
    for item in files:
        safe_file_path(directory, item["path"])
    if reuse and old.get("status") == "ready" and check_model_files(directory, files):
        print(f"复用{label}：{directory}", flush=True)
        return

    record = {
        "repo_id": repo_id,
        "requested_revision": requested_revision,
        "resolved_revision": revision,
        "endpoint": options.endpoint,
        "local_path": directory.relative_to(workspace).as_posix(),
        "status": "downloading",
        "files": files,
    }
    if is_model:
        manifest["model"] = record
    else:
        _set_dataset_record(manifest, dataset.name, record)
    save_manifest(workspace, manifest)
    print(f"下载{label}完整快照：{repo_id}@{revision}\n目标：{directory}", flush=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type=resource,
            revision=revision,
            local_dir=directory,
            endpoint=options.endpoint,
            max_workers=options.max_workers,
        )
        for item in files:
            if not check_model_files(directory, [item]):
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type=resource,
                    filename=item["path"],
                    revision=revision,
                    local_dir=directory,
                    endpoint=options.endpoint,
                    force_download=True,
                )
    except Exception as exc:
        raise InitError(f"{label}下载未完成，再次执行相同命令可继续：{exc}") from exc
    if not check_model_files(directory, files):
        raise InitError(f"{label}下载后的文件清单检查失败，请重试；未标记为就绪")
    for item in files:
        if item["size"] is None:
            item["size"] = safe_file_path(directory, item["path"]).stat().st_size
    record["status"] = "ready"
    save_manifest(workspace, manifest)
    print(f"{label}已就绪：{directory}", flush=True)


def initialize(options: InitOptions) -> None:
    """在互斥锁下初始化资源，分别保存各资源的完成状态。"""
    validate_options(options)
    workspace = options.workspace.expanduser().resolve()
    if options.dry_run:
        print(f"资源目录：{workspace}")
        if options.only in {"all", "source"}:
            print(f"olmOCR：{OLMOCR_REPOSITORY}@{options.olmocr_revision}")
        if options.only in {"all", "model"}:
            print(f"模型：{options.model_id}@{options.model_revision}\n下载端点：{options.endpoint}")
        for dataset in selected_datasets(options):
            revision = options.dataset_revision if dataset.name == "omnidocbench" else dataset.revision
            detail = "完整快照"
            if dataset.strategy == "casia_lines":
                detail = (
                    "完整 split"
                    if options.casia_full
                    else f"train≤{options.casia_train_limit}，test≤{options.casia_test_limit}"
                )
            print(f"数据集：{dataset.repo_id}@{revision}\n导出：{detail}\n下载端点：{options.endpoint}")
        print("仅预览参数；未联网、未检查已有资源，也未创建目录。")
        return
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(workspace / ".init.lock", timeout=0):
            manifest = load_manifest(workspace)
            if options.only in {"all", "source"}:
                prepare_source(options, workspace, manifest)
            if options.only in {"all", "model"}:
                prepare_model(options, workspace, manifest)
            if selected_datasets(options):
                prepare_dataset(options, workspace, manifest)
            save_manifest(workspace, manifest)
    except Timeout as exc:
        raise InitError(f"另一个资源同步进程正在使用 {workspace}") from exc
    print(f"资源同步完成。资源记录：{workspace / MANIFEST_NAME}", flush=True)
