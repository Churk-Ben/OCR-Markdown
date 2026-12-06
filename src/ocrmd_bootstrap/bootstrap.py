"""按资源配置分派下载策略，在锁内记录各资源状态。"""

import fnmatch
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from filelock import FileLock, Timeout
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from ocrmd_bootstrap.config import MANIFEST_NAME, InitOptions, ResourceSpec, validate_options
from ocrmd_bootstrap.errors import InitError
from ocrmd_bootstrap.files import check_model_files, resource_directory, safe_file_path
from ocrmd_bootstrap.manifest import load_manifest, resource_record, save_manifest
from ocrmd_bootstrap.progress import resource_progress


def run_command(command: list[str], *, cwd: Path | None = None, live: bool = False) -> str:
    """执行资源管理命令；下载时实时透传 stderr，查询时捕获输出供解析。"""
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=None if live else subprocess.PIPE,
            check=True,
            timeout=300,
        )
    except FileNotFoundError as exc:
        raise InitError(f"找不到 {command[0]}，请安装后重试") from exc
    except subprocess.TimeoutExpired as exc:
        raise InitError(f"{command[0]} 执行超过 300 秒，请检查网络后重试") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or ("详情见上方命令输出" if live else "无错误详情")).strip()
        raise InitError(f"{command[0]} 执行失败：{detail}") from exc
    return result.stdout.strip()


def verify_source(directory: Path, resource: ResourceSpec) -> None:
    """验证上游来源、提交和工作区，保护已有修改。"""
    if not (directory / ".git").is_dir():
        raise InitError(f"{directory} 已存在但不是独立 Git 仓库")
    origin = run_command(["git", "remote", "get-url", "origin"], cwd=directory)
    source = resource.repository.removesuffix(".git")
    valid_origins = {source, source + ".git"}
    if source.startswith("https://github.com/"):
        valid_origins.add("git@github.com:" + source.removeprefix("https://github.com/") + ".git")
    if origin not in valid_origins:
        raise InitError(f"{directory} 的 origin 与配置不符")
    actual = run_command(["git", "rev-parse", "HEAD"], cwd=directory)
    if actual != resource.revision:
        raise InitError(f"{directory} 的提交与请求不符；不会自动切换已有源码")
    if run_command(["git", "status", "--porcelain", "--untracked-files=all"], cwd=directory):
        raise InitError(f"{directory} 存在修改或未跟踪文件；请先保存修改或使用其他工作目录")


def prepare_source(options: InitOptions, workspace: Path, manifest: dict, resource: ResourceSpec) -> None:
    """从配置的 Git 来源获取固定提交，不运行仓库中的代码。"""
    directory = resource_directory(workspace, resource, resource.revision, manifest)
    if directory.exists():
        verify_source(directory, resource)
        print(f"复用源码：{directory}", flush=True)
    else:
        required = ("git", "gh")
        if any(shutil.which(name) is None for name in required):
            raise InitError(f"源码同步需要 {'、'.join(required)}，请安装后重试")
        directory.parent.mkdir(parents=True, exist_ok=True)
        print(f"克隆 {resource.source}：{directory}", flush=True)
        with tempfile.TemporaryDirectory(prefix=".clone-", dir=directory.parent) as temporary:
            checkout = Path(temporary) / "repo"
            command = [
                "gh",
                "repo",
                "clone",
                resource.repository,
                str(checkout),
                "--",
                "--filter=blob:none",
                "--no-checkout",
            ]
            if sys.stderr.isatty():
                command.append("--progress")
            run_command(command, live=True)
            print(f"检出 {resource.revision}", flush=True)
            run_command(["git", "checkout", "--detach", resource.revision], cwd=checkout, live=True)
            verify_source(checkout, resource)
            checkout.rename(directory)
    manifest["resources"][resource.name] = {
        "platform": resource.platform,
        "kind": resource.kind,
        "strategy": resource.strategy,
        "repository": resource.repository,
        "requested_revision": resource.revision,
        "resolved_revision": resource.revision,
        "local_path": directory.relative_to(workspace).as_posix(),
        "status": "ready",
    }
    save_manifest(workspace, manifest)


def resolve_hub(options: InitOptions, resource: ResourceSpec, old: dict, *, inventory: bool = False):
    """已有匹配请求始终复用解析的 SHA，重试不追踪移动分支。"""
    reuse = resource.matches_record(old) and old.get("requested_revision") == resource.revision
    revision = old.get("resolved_revision") if reuse else None
    files = old.get("files") if reuse and old.get("allow_patterns", []) == list(resource.allow_patterns) else None
    if not reuse or (inventory and not files):
        print(f"获取 {resource.name} 的版本与资源信息…", flush=True)
        try:
            api = HfApi(endpoint=options.endpoint)
            get_info = api.model_info if resource.kind == "model" else api.dataset_info
            info = get_info(resource.source, revision=revision or resource.revision, files_metadata=inventory)
            revision = info.sha
            if inventory:
                files = [
                    {"path": item.rfilename, "size": item.size}
                    for item in info.siblings or []
                    if not resource.allow_patterns
                    or any(fnmatch.fnmatchcase(item.rfilename, pattern) for pattern in resource.allow_patterns)
                ]
        except Exception as exc:
            raise InitError(f"无法获取 {resource.name} 的 Hub 信息：{exc}") from exc
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise InitError(f"{resource.name} 缺少有效的解析提交 SHA")
    return revision, files


def prepare_hub_snapshot(options: InitOptions, workspace: Path, manifest: dict, resource: ResourceSpec) -> None:
    """按配置下载完整或筛选后的 Hub 快照，检查后才标记就绪。"""
    old = resource_record(manifest, resource.name)
    revision, files = resolve_hub(options, resource, old, inventory=True)
    if not isinstance(files, list) or not files:
        raise InitError(f"{resource.name} 没有匹配的资源文件")
    directory = resource_directory(workspace, resource, revision, manifest)
    for item in files:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("path"), str)
            or "size" not in item
            or (item["size"] is not None and (type(item["size"]) is not int or item["size"] < 0))
        ):
            raise InitError(f"{resource.name} 的文件清单格式错误")
        safe_file_path(directory, item["path"])
    record = {
        "platform": resource.platform,
        "kind": resource.kind,
        "strategy": resource.strategy,
        "repo_id": resource.source,
        "requested_revision": resource.revision,
        "resolved_revision": revision,
        "endpoint": options.endpoint,
        "allow_patterns": list(resource.allow_patterns),
        "files": files,
        "local_path": directory.relative_to(workspace).as_posix(),
        "status": "downloading",
    }
    manifest["resources"][resource.name] = record
    print(f"校验 {resource.name}：{len(files)} 个文件", flush=True)
    if old.get("status") == "ready" and check_model_files(directory, files, progress=True):
        record["status"] = "ready"
        save_manifest(workspace, manifest)
        print(f"复用 {resource.name}：{directory}", flush=True)
        return
    save_manifest(workspace, manifest)
    print(f"下载 {resource.name}@{revision}：{directory}", flush=True)
    try:
        snapshot_download(
            repo_id=resource.source,
            repo_type=resource.kind,
            revision=revision,
            local_dir=directory,
            endpoint=options.endpoint,
            max_workers=options.max_workers,
            allow_patterns=list(resource.allow_patterns) or None,
        )
        missing = []
        with resource_progress(f"检查 {resource.name}", len(files)) as (progress, task):
            for item in files:
                if not check_model_files(directory, [item]):
                    missing.append(item)
                progress.advance(task)
        for item in missing:
            print(f"修复 {resource.name}：{item['path']}", flush=True)
            hf_hub_download(
                repo_id=resource.source,
                repo_type=resource.kind,
                filename=item["path"],
                revision=revision,
                local_dir=directory,
                endpoint=options.endpoint,
                force_download=True,
            )
    except Exception as exc:
        raise InitError(f"{resource.name} 下载未完成，再次执行相同命令可继续：{exc}") from exc
    if not check_model_files(directory, files, progress=True):
        raise InitError(f"{resource.name} 下载后的文件检查失败，未标记为就绪")
    for item in files:
        if item["size"] is None:
            item["size"] = safe_file_path(directory, item["path"]).stat().st_size
    record["status"] = "ready"
    save_manifest(workspace, manifest)


def prepare_lines(options: InitOptions, workspace: Path, manifest: dict, resource: ResourceSpec) -> None:
    """将 Hub 版本解析与 parquet 行图导出连接，不在导出模块引入编排依赖。"""
    from ocrmd_bootstrap.lines import export_lines

    revision, _ = resolve_hub(options, resource, resource_record(manifest, resource.name))
    export_lines(options, workspace, manifest, resource, revision)


STRATEGIES = {
    ("gh", "git"): prepare_source,
    ("hf", "snapshot"): prepare_hub_snapshot,
    ("hf", "parquet_lines"): prepare_lines,
}


def show_plan(options: InitOptions) -> None:
    """展示计划；体积来自目录提示，不联网估算实际传输字节数。"""
    print(f"资源目录：{options.workspace.expanduser().resolve()}")
    for resource in options.resources:
        print(
            f"- {resource.name} [{resource.platform}/{resource.kind}/{resource.strategy}] "
            f"{resource.source}@{resource.revision}"
        )
        print(f"  {resource.description}\n  体积提示：{resource.size_hint}")
        if resource.strategy == "parquet_lines":
            print(f"  导出：{'完整 split（不缩减已有数据）' if options.full else resource.limits}")
    print(f"Hub 端点：{options.endpoint}")


def initialize(options: InitOptions) -> None:
    """校验完整计划，在互斥锁内逐项同步，失败保留已完成资源，不执行迁移。"""
    validate_options(options)
    show_plan(options)
    if options.dry_run:
        print("仅预览参数；未联网、未检查已有资源，也未创建目录。")
        return
    workspace = options.workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(workspace / ".init.lock", timeout=0):
            manifest = load_manifest(workspace)
            save_manifest(workspace, manifest)
            for index, resource in enumerate(options.resources, start=1):
                print(f"[{index}/{len(options.resources)}] 同步 {resource.name}", flush=True)
                STRATEGIES[(resource.platform, resource.strategy)](options, workspace, manifest, resource)
    except Timeout as exc:
        raise InitError(f"另一个资源同步进程正在使用 {workspace}") from exc
    print(f"资源同步完成。资源记录：{workspace / MANIFEST_NAME}", flush=True)
