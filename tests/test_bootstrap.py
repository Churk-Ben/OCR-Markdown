"""验证资源目录、锁迁移、版本固定、失败恢复与本地修改保护。"""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from ocrmd.cli import main
from ocrmd_bootstrap import InitError, InitOptions, bootstrap, initialize, lines, load_catalog
from ocrmd_bootstrap import manifest as manifests

MODEL_SHA = "a" * 40
CATALOG = load_catalog()


def options(workspace, *names, **kwargs):
    return InitOptions(workspace=workspace, resources=tuple(CATALOG[name] for name in names), **kwargs)


def record(workspace, name):
    return manifests.resource_record(manifests.load_manifest(workspace), name)


def fake_rows(resource, revision, split, endpoint, existing, limit):
    total = 4 if split == "train" else 2
    for index in range(total if limit is None else min(total, limit)):
        if index not in existing:
            with Image.new("L", (3, 2), index) as picture:
                yield index, picture, f"{split}-{index}"
    return total


@pytest.fixture
def model_service(monkeypatch):
    files = {"config.json": b"{}", "model.safetensors": b"weights", "prompts/document_markdown.txt": b"prompt"}
    info = SimpleNamespace(
        sha=MODEL_SHA,
        siblings=[SimpleNamespace(rfilename=name, size=len(content)) for name, content in files.items()],
    )
    api = Mock()
    api.model_info.return_value = info
    api.dataset_info.return_value = info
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
    monkeypatch.setattr(lines, "_iter_rows", fake_rows)
    return api, snapshot, single


def test_dry_run_creates_nothing(tmp_path, monkeypatch):
    workspace = tmp_path / "resources"
    monkeypatch.setattr(bootstrap, "HfApi", Mock(side_effect=AssertionError("禁止联网")))
    monkeypatch.setattr(bootstrap, "run_command", Mock(side_effect=AssertionError("禁止执行命令")))
    assert main(["sync", "--workspace", str(workspace), "--dry-run"]) == 0
    assert not workspace.exists()


@pytest.mark.parametrize("name", ["ovisocr3", "omnidocbench"])
def test_snapshot_is_pinned_and_second_run_is_offline(tmp_path, model_service, name):
    api, download, _ = model_service
    opts = options(tmp_path, name, endpoint="https://hf-mirror.com")
    initialize(opts)
    assert record(tmp_path, name)["status"] == "ready"
    assert record(tmp_path, name)["resolved_revision"] == MODEL_SHA
    assert download.call_args.kwargs["revision"] == MODEL_SHA
    assert download.call_args.kwargs["endpoint"] == opts.endpoint
    assert download.call_args.kwargs["repo_type"] == CATALOG[name].kind
    initialize(opts)
    get_info = api.model_info if name == "ovisocr3" else api.dataset_info
    assert get_info.call_count == 1
    assert get_info.call_args.kwargs["revision"] == CATALOG[name].revision
    assert download.call_count == 1


@pytest.mark.parametrize("name", ["ovisocr3", "omnidocbench"])
def test_failed_download_retries_same_commit(tmp_path, model_service, name):
    api, download, _ = model_service
    successful_download = download.side_effect
    download.side_effect = RuntimeError("网络中断")
    opts = InitOptions(workspace=tmp_path, resources=(replace(CATALOG[name], revision="main"),))
    with pytest.raises(InitError):
        initialize(opts)
    assert record(tmp_path, name)["status"] == "downloading"
    download.side_effect = successful_download
    api.model_info.side_effect = api.dataset_info.side_effect = AssertionError("不应重新解析 main")
    initialize(opts)
    assert download.call_args.kwargs["revision"] == MODEL_SHA
    assert record(tmp_path, name)["status"] == "ready"


@pytest.mark.parametrize("name", ["ovisocr3", "omnidocbench"])
def test_corrupt_file_is_force_downloaded(tmp_path, model_service, name):
    _, download, single = model_service
    opts = options(tmp_path, name)
    initialize(opts)
    directory = tmp_path / record(tmp_path, name)["local_path"]
    (directory / "model.safetensors").write_bytes(b"truncated")
    download.side_effect = lambda **kwargs: str(kwargs["local_dir"])
    initialize(opts)
    single.assert_called_once()
    assert single.call_args.kwargs["force_download"] is True
    assert single.call_args.kwargs["repo_type"] == CATALOG[name].kind
    assert (directory / "model.safetensors").read_bytes() == b"weights"


@pytest.mark.parametrize("name", ["ovisocr3", "omnidocbench"])
def test_failed_repair_never_marks_ready(tmp_path, model_service, name):
    _, download, single = model_service
    download.side_effect = lambda **kwargs: str(kwargs["local_dir"])
    single.side_effect = lambda **kwargs: None
    with pytest.raises(InitError):
        initialize(options(tmp_path, name))
    assert record(tmp_path, name)["status"] == "downloading"


@pytest.mark.parametrize("name", ["ovisocr3", "omnidocbench"])
def test_snapshot_inventory_rejects_parent_traversal(tmp_path, model_service, name):
    api, download, _ = model_service
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename="../escape", size=3)]
    with pytest.raises(InitError):
        initialize(options(tmp_path, name))
    download.assert_not_called()


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


@pytest.fixture
def source_repo(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "--quiet")
    git(upstream, "config", "user.name", "测试用户")
    git(upstream, "config", "user.email", "test@example.invalid")
    (upstream / "sample.txt").write_text("upstream\n")
    git(upstream, "add", "sample.txt")
    git(upstream, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "添加样例")
    resource = replace(CATALOG["olmocr"], revision=git(upstream, "rev-parse", "HEAD"))
    original_run = bootstrap.run_command
    clones = []

    def local_run(command, **kwargs):
        if command[:3] == ["gh", "repo", "clone"]:
            clones.append(command)
            original_run(["git", "clone", "--no-checkout", str(upstream), command[4]])
            git(Path(command[4]), "remote", "set-url", "origin", resource.source)
            return ""
        return original_run(command, **kwargs)

    monkeypatch.setattr(bootstrap, "run_command", local_run)
    monkeypatch.setattr(bootstrap.shutil, "which", lambda name: f"/usr/bin/{name}")
    return InitOptions(workspace=tmp_path / "workspace", resources=(resource,)), clones


def test_source_checkout_reuse_and_dirty_protection(source_repo):
    opts, clones = source_repo
    initialize(opts)
    checkout = opts.workspace / record(opts.workspace, "olmocr")["local_path"]
    assert git(checkout, "rev-parse", "HEAD") == opts.resources[0].revision
    assert git(checkout, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    initialize(opts)
    assert len(clones) == 1
    (checkout / "sample.txt").write_text("用户修改\n")
    with pytest.raises(InitError):
        initialize(opts)
    assert (checkout / "sample.txt").read_text() == "用户修改\n"


def test_all_resources_resume_after_dataset_failure(source_repo, model_service):
    opts, clones = source_repo
    _, download, _ = model_service
    successful_download = download.side_effect

    def fail_dataset(**kwargs):
        if kwargs["repo_type"] == "dataset":
            raise RuntimeError("下载中断")
        return successful_download(**kwargs)

    download.side_effect = fail_dataset
    arguments = [
        "sync",
        "--all",
        "--workspace",
        str(opts.workspace),
        "--revision",
        f"olmocr={opts.resources[0].revision}",
    ]
    assert main(arguments) == 1
    assert record(opts.workspace, "olmocr")["status"] == record(opts.workspace, "ovisocr3")["status"] == "ready"
    assert record(opts.workspace, "omnidocbench")["status"] == "downloading"
    download.side_effect = successful_download
    assert main(arguments) == 0
    assert len(clones) == 1
    assert [call.kwargs["repo_type"] for call in download.call_args_list] == ["model", "dataset", "dataset"]
    assert record(opts.workspace, "casia")["status"] == "ready"


@pytest.mark.parametrize("version", [1, 2])
def test_migration_preserves_records_and_retries_pinned_download(tmp_path, model_service, version):
    api, download, _ = model_service
    model = {"status": "ready", "local_path": "models/saved", "custom": {"retain": True}}
    source = {"status": "ready", "local_path": "sources/saved"}
    casia = {"status": "downloading", "local_path": "datasets/casia", "counts": {"train": 50}}
    omni = {
        "repo_id": CATALOG["omnidocbench"].source,
        "requested_revision": CATALOG["omnidocbench"].revision,
        "resolved_revision": MODEL_SHA,
        "status": "downloading",
        "files": [{"path": "model.safetensors", "size": 7}],
    }
    legacy = {"schema_version": version, "model": model, "source": source, "custom_top": [1, 2]}
    if version == 1:
        legacy.update(dataset=omni, casia=casia)
    else:
        legacy["datasets"] = [{**casia, "name": "casia"}, {**omni, "name": "omnidocbench"}]
    path = tmp_path / "init.json"
    original = json.dumps(legacy).encode()
    path.write_bytes(original)
    loaded = manifests.load_manifest(tmp_path)
    assert loaded["schema_version"] == 3
    assert not (tmp_path / "lock.json").exists()
    assert path.read_bytes() == original
    api.dataset_info.side_effect = AssertionError("已有版本不应重新解析")
    assert main(["sync", "--workspace", str(tmp_path), "--resources", "omnidocbench"]) == 0
    download.assert_called_once()
    saved = manifests.load_manifest(tmp_path)
    for name, expected in (("ovisocr3", model), ("olmocr", source), ("casia", casia)):
        assert all(saved["resources"][name][key] == value for key, value in expected.items())
    assert saved["custom_top"] == [1, 2]
    assert not path.exists()
    assert (tmp_path / "init.json.bak").read_bytes() == original
    manifests.migrate_manifest(tmp_path)
    assert (tmp_path / "init.json.bak").read_bytes() == original
    assert record(tmp_path, "omnidocbench")["resolved_revision"] == MODEL_SHA


def test_migration_atomic_failure_and_corrupt_lock_do_not_overwrite_legacy(tmp_path, monkeypatch):
    legacy = tmp_path / "init.json"
    original = b'{"schema_version":1,"model":{"status":"ready","local_path":"saved"}}'
    legacy.write_bytes(original)
    original_replace = Path.replace

    def failed_replace(path, target):
        if path.name == "lock.json.tmp":
            raise OSError("模拟磁盘失败")
        return original_replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", failed_replace)
        with pytest.raises(OSError):
            manifests.migrate_manifest(tmp_path)
    assert legacy.read_bytes() == original
    assert not (tmp_path / "lock.json").exists()
    manifests.migrate_manifest(tmp_path)
    (tmp_path / "lock.json").write_text("{broken")
    legacy.write_bytes(original)
    with pytest.raises(InitError):
        manifests.load_manifest(tmp_path)
    assert legacy.read_bytes() == original
    assert (tmp_path / "init.json.bak").read_bytes() == original


def test_casia_resume_repairs_missing_images_and_partial_labels(tmp_path, model_service, monkeypatch):
    resource = replace(CATALOG["casia"], limits={"train": 2, "test": 1})
    opts = InitOptions(workspace=tmp_path, resources=(resource,))
    initialize(opts)
    directory = tmp_path / record(tmp_path, "casia")["local_path"]
    missing = directory / "images/train/000000.png"
    missing.unlink()
    with (directory / "labels.tsv").open("a", encoding="utf-8") as handle:
        handle.write("train\t2")
    initialize(opts)
    assert missing.is_file()
    parsed, valid = lines._read_labels(directory, resource)
    assert valid and len(parsed) == 3
    labels = directory / "labels.tsv"
    labels.write_bytes(labels.read_bytes()[:-2])
    initialize(opts)
    parsed, valid = lines._read_labels(directory, resource)
    assert valid and parsed[("train", 1)][3] == "train-1"
    initialize(replace(opts, full=True))
    assert record(tmp_path, "casia")["counts"] == {"train": 4, "test": 2}
    monkeypatch.setattr(lines, "_iter_rows", Mock(side_effect=AssertionError("不应重新读取完整数据")))
    initialize(opts)
    assert record(tmp_path, "casia")["mode"] == "full"


def test_metadata_failure_remains_pending_and_retry_completes(tmp_path, model_service, monkeypatch):
    opts = InitOptions(workspace=tmp_path, resources=(replace(CATALOG["casia"], limits={"train": 2, "test": 1}),))
    with monkeypatch.context() as patch:
        patch.setattr(lines, "_write_meta", Mock(side_effect=OSError("模拟写入失败")))
        with pytest.raises(InitError):
            initialize(opts)
    assert record(tmp_path, "casia")["status"] == "downloading"
    monkeypatch.setattr(lines, "_iter_rows", Mock(side_effect=AssertionError("已完整保存所选行")))
    initialize(opts)
    directory = tmp_path / record(tmp_path, "casia")["local_path"]
    assert json.loads((directory / "meta.json").read_text())["counts"] == {"train": 2, "test": 1}
    assert record(tmp_path, "casia")["status"] == "ready"


def test_dataset_failure_preserves_other_resource_and_resumes(tmp_path, model_service, monkeypatch):
    _, download, _ = model_service
    opts = InitOptions(
        workspace=tmp_path,
        resources=(CATALOG["omnidocbench"], replace(CATALOG["casia"], limits={"train": 2, "test": 1})),
    )

    def interrupted_rows(*args):
        for row in fake_rows(*args):
            yield row
            raise RuntimeError("导出中断")

    monkeypatch.setattr(lines, "_iter_rows", interrupted_rows)
    with pytest.raises(InitError):
        initialize(opts)
    assert record(tmp_path, "omnidocbench")["status"] == "ready"
    assert record(tmp_path, "casia")["status"] == "downloading"
    directory = tmp_path / record(tmp_path, "casia")["local_path"]
    assert (directory / "images/train/000000.png").is_file()
    monkeypatch.setattr(lines, "_iter_rows", fake_rows)
    initialize(replace(opts, resources=opts.resources[1:]))
    assert download.call_count == 1
    assert record(tmp_path, "casia")["counts"] == {"train": 2, "test": 1}
