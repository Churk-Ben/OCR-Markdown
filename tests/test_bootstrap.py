"""验证初始化的版本锁定、恢复、完整性与源码保护。"""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ocr_markdown import bootstrap
from ocr_markdown.bootstrap import InitError, InitOptions, initialize
from ocr_markdown.cli import main

MODEL_SHA = "a" * 40


@pytest.fixture
def model_service(monkeypatch):
    """提供可观察的下载服务，不访问网络或下载权重。"""
    files = {"config.json": b"{}", "model.safetensors": b"weights", "prompts/document_markdown.txt": b"prompt"}
    info = SimpleNamespace(
        sha=MODEL_SHA,
        siblings=[SimpleNamespace(rfilename=name, size=len(content)) for name, content in files.items()],
    )
    api = Mock()
    api.model_info.return_value = info
    monkeypatch.setattr(bootstrap, "HfApi", Mock(return_value=api))

    def download(**kwargs):
        directory = kwargs["local_dir"]
        for name, content in files.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return str(directory)

    snapshot = Mock(side_effect=download)
    monkeypatch.setattr(bootstrap, "snapshot_download", snapshot)

    def repair(**kwargs):
        path = kwargs["local_dir"] / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[kwargs["filename"]])
        return str(path)

    single = Mock(side_effect=repair)
    monkeypatch.setattr(bootstrap, "hf_hub_download", single)
    return api, snapshot, single


def test_dry_run_creates_nothing(tmp_path, monkeypatch):
    workspace = tmp_path / "resources"
    monkeypatch.setattr(bootstrap, "HfApi", Mock(side_effect=AssertionError("禁止联网")))
    monkeypatch.setattr(bootstrap, "run_command", Mock(side_effect=AssertionError("禁止执行命令")))
    assert main(["init", "--workspace", str(workspace), "--dry-run"]) == 0
    assert not workspace.exists()


def test_model_is_pinned_and_second_run_is_offline(tmp_path, model_service):
    api, download, _ = model_service
    options = InitOptions(workspace=tmp_path, only="model", endpoint="https://hf-mirror.com")
    initialize(options)
    record = json.loads((tmp_path / "init.json").read_text())["model"]
    assert record["status"] == "ready"
    assert record["resolved_revision"] == MODEL_SHA
    assert download.call_args.kwargs["revision"] == MODEL_SHA
    assert download.call_args.kwargs["endpoint"] == "https://hf-mirror.com"
    initialize(options)
    assert api.model_info.call_count == 1
    assert download.call_count == 1


def test_failed_download_retries_same_commit(tmp_path, model_service):
    api, download, _ = model_service
    successful_download = download.side_effect
    download.side_effect = RuntimeError("网络中断")
    options = InitOptions(workspace=tmp_path, only="model")
    with pytest.raises(InitError):
        initialize(options)
    record = json.loads((tmp_path / "init.json").read_text())["model"]
    assert record["status"] == "downloading"
    download.side_effect = successful_download
    api.model_info.side_effect = AssertionError("不应重新解析 main")
    initialize(options)
    assert download.call_args.kwargs["revision"] == MODEL_SHA
    assert json.loads((tmp_path / "init.json").read_text())["model"]["status"] == "ready"


def test_corrupt_file_is_force_downloaded(tmp_path, model_service):
    _, download, single = model_service
    options = InitOptions(workspace=tmp_path, only="model")
    initialize(options)
    record = json.loads((tmp_path / "init.json").read_text())["model"]
    directory = tmp_path / record["local_path"]
    (directory / "model.safetensors").write_bytes(b"truncated")
    download.side_effect = lambda **kwargs: str(kwargs["local_dir"])
    initialize(options)
    single.assert_called_once()
    assert single.call_args.kwargs["filename"] == "model.safetensors"
    assert single.call_args.kwargs["force_download"] is True
    assert (directory / "model.safetensors").read_bytes() == b"weights"


def test_failed_repair_never_marks_ready(tmp_path, model_service):
    _, download, single = model_service
    download.side_effect = lambda **kwargs: str(kwargs["local_dir"])
    single.side_effect = lambda **kwargs: None
    with pytest.raises(InitError):
        initialize(InitOptions(workspace=tmp_path, only="model"))
    assert json.loads((tmp_path / "init.json").read_text())["model"]["status"] == "downloading"


def test_model_inventory_rejects_parent_traversal(tmp_path, model_service):
    api, download, _ = model_service
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename="../escape", size=3)]
    with pytest.raises(InitError):
        initialize(InitOptions(workspace=tmp_path, only="model"))
    download.assert_not_called()


def git(directory: Path, *args: str) -> str:
    """操作隔离的本地测试仓库。"""
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


@pytest.fixture
def source_repo(tmp_path, monkeypatch):
    """准备本地上游，测试真实 Git 检出及保护行为。"""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "--quiet")
    git(upstream, "config", "user.name", "测试用户")
    git(upstream, "config", "user.email", "test@example.invalid")
    (upstream / "sample.txt").write_text("upstream\n")
    git(upstream, "add", "sample.txt")
    git(upstream, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "添加样例")
    revision = git(upstream, "rev-parse", "HEAD")
    monkeypatch.setattr(bootstrap, "OLMOCR_REPOSITORY", str(upstream))
    original_run = bootstrap.run_command
    clone_calls = []

    def local_run(command, **kwargs):
        if command[:3] == ["gh", "repo", "clone"]:
            clone_calls.append(command)
            command = ["git", "clone", "--no-checkout", command[3], command[4]]
        return original_run(command, **kwargs)

    monkeypatch.setattr(bootstrap, "run_command", local_run)
    monkeypatch.setattr(bootstrap.shutil, "which", lambda name: f"/usr/bin/{name}")
    options = InitOptions(workspace=tmp_path / "workspace", only="source", olmocr_revision=revision)
    return options, clone_calls


def test_source_checkout_reuse_and_dirty_protection(source_repo):
    options, clones = source_repo
    initialize(options)
    record = json.loads((options.workspace / "init.json").read_text())["source"]
    checkout = options.workspace / record["local_path"]
    assert git(checkout, "rev-parse", "HEAD") == options.olmocr_revision
    assert git(checkout, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    initialize(options)
    assert len(clones) == 1
    (checkout / "sample.txt").write_text("用户修改\n")
    with pytest.raises(InitError):
        initialize(options)
    assert (checkout / "sample.txt").read_text() == "用户修改\n"


def test_source_success_survives_model_failure(source_repo, model_service):
    options, _ = source_repo
    _, download, _ = model_service
    download.side_effect = RuntimeError("下载中断")
    with pytest.raises(InitError):
        initialize(InitOptions(workspace=options.workspace, olmocr_revision=options.olmocr_revision))
    manifest = json.loads((options.workspace / "init.json").read_text())
    assert manifest["source"]["status"] == "ready"
    assert manifest["model"]["status"] == "downloading"
