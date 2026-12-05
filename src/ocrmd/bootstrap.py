"""下载并记录固定版本的模型和上游源码。"""

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from filelock import FileLock, Timeout
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

DEFAULT_MODEL = "ATH-MaaS/OvisOCR3"
DEFAULT_OLMOCR_COMMIT = "f7cfe4c22098b154c76b6ec950d1c0a464eecf8d"
OLMOCR_REPOSITORY = "https://github.com/allenai/olmocr.git"
MANIFEST_NAME = "init.json"


class InitError(Exception):
    """资源初始化无法安全完成。"""


@dataclass(frozen=True)
class InitOptions:
    """初始化资源的来源、版本和目标目录。"""

    workspace: Path = Path(".ocrmd")
    only: str = "all"
    model_id: str = DEFAULT_MODEL
    model_revision: str = "main"
    olmocr_revision: str = DEFAULT_OLMOCR_COMMIT
    endpoint: str = "https://huggingface.co"
    max_workers: int = 4
    dry_run: bool = False


def validate_options(options: InitOptions) -> None:
    """在创建目录前校验参数。"""
    if options.only not in {"all", "model", "source"}:
        raise InitError("资源类型必须是 all、model 或 source")
    if options.only in {"all", "source"} and not re.fullmatch(r"[0-9a-f]{40}", options.olmocr_revision):
        raise InitError("--olmocr-revision 必须是完整的 40 位小写提交 SHA")
    if options.only in {"all", "model"}:
        parts = options.model_id.split("/")
        if len(parts) != 2 or any(not re.fullmatch(r"[\w.-]+", part) or part in {".", ".."} for part in parts):
            raise InitError("--model-id 必须是 namespace/name 格式")
        if not options.model_revision.strip():
            raise InitError("模型 revision 不能为空")
        try:
            endpoint = urlsplit(options.endpoint)
            valid_endpoint = endpoint.scheme in {"http", "https"} and endpoint.hostname and endpoint.port != 0
        except ValueError as exc:
            raise InitError("--endpoint 必须是有效的 HTTP(S) 地址") from exc
        if not valid_endpoint:
            raise InitError("--endpoint 必须是有效的 HTTP(S) 地址")
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise InitError("--endpoint 不接受凭据、查询参数或片段；认证请使用 HF_TOKEN")
        if options.max_workers < 1:
            raise InitError("--max-workers 必须大于零")


def load_manifest(workspace: Path) -> dict[str, Any]:
    """读取资源状态，拒绝覆盖无法识别的记录。"""
    path = workspace / MANIFEST_NAME
    if not path.exists():
        return {"schema_version": 1}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InitError(f"无法读取 {path}，请检查文件内容") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise InitError(f"{path} 的格式版本不受支持")
    for name in ("model", "source"):
        if name in manifest and not isinstance(manifest[name], dict):
            raise InitError(f"{path} 中的 {name} 记录格式错误")
    return manifest


def save_manifest(workspace: Path, manifest: dict[str, Any]) -> None:
    """以原子替换方式保存资源状态。"""
    path = workspace / MANIFEST_NAME
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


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
            raise InitError("源码初始化需要 gh 和 git；请安装后重试，或使用 --only model")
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
    """限定模型清单中的文件位于快照目录内。"""
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or ".." in relative.parts or "\\" in name or name == ".":
        raise InitError("模型文件清单包含无效的相对路径")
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
    old = manifest.get("model", {})
    reuse = old.get("repo_id") == options.model_id and old.get("requested_revision") == options.model_revision
    if reuse:
        revision = old.get("resolved_revision", "")
        files = old.get("files")
    else:
        print(f"解析模型版本：{options.model_id}@{options.model_revision}", flush=True)
        try:
            info = HfApi(endpoint=options.endpoint).model_info(
                options.model_id, revision=options.model_revision, files_metadata=True
            )
        except Exception as exc:
            raise InitError(f"无法获取模型信息：{exc}") from exc
        revision = info.sha
        files = [{"path": item.rfilename, "size": item.size} for item in info.siblings or []]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise InitError("模型记录缺少有效的提交 SHA")
    if not isinstance(files, list) or not files:
        raise InitError("模型记录缺少文件清单")
    for item in files:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("path"), str)
            or "size" not in item
            or (item["size"] is not None and (not isinstance(item["size"], int) or item["size"] < 0))
        ):
            raise InitError("模型文件清单格式错误")

    directory = workspace / "models" / options.model_id / revision
    for item in files:
        safe_file_path(directory, item["path"])
    if reuse and old.get("status") == "ready" and check_model_files(directory, files):
        print(f"复用模型：{directory}", flush=True)
        return

    record = {
        "repo_id": options.model_id,
        "requested_revision": options.model_revision,
        "resolved_revision": revision,
        "endpoint": options.endpoint,
        "local_path": directory.relative_to(workspace).as_posix(),
        "status": "downloading",
        "files": files,
    }
    manifest["model"] = record
    save_manifest(workspace, manifest)
    print(f"下载模型完整快照：{options.model_id}@{revision}\n目标：{directory}", flush=True)
    try:
        snapshot_download(
            repo_id=options.model_id,
            revision=revision,
            local_dir=directory,
            endpoint=options.endpoint,
            max_workers=options.max_workers,
        )
        for item in files:
            if not check_model_files(directory, [item]):
                hf_hub_download(
                    repo_id=options.model_id,
                    filename=item["path"],
                    revision=revision,
                    local_dir=directory,
                    endpoint=options.endpoint,
                    force_download=True,
                )
    except Exception as exc:
        raise InitError(f"模型下载未完成，再次执行相同命令可继续：{exc}") from exc
    if not check_model_files(directory, files):
        raise InitError("模型下载后的文件清单检查失败，请重试；未标记为就绪")
    for item in files:
        if item["size"] is None:
            item["size"] = safe_file_path(directory, item["path"]).stat().st_size
    record["status"] = "ready"
    save_manifest(workspace, manifest)
    print(f"模型已就绪：{directory}", flush=True)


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
    except Timeout as exc:
        raise InitError(f"另一个初始化进程正在使用 {workspace}") from exc
    print(f"初始化完成。资源记录：{workspace / MANIFEST_NAME}", flush=True)
