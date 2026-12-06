"""验证配置扩展到执行的链路，以及交互取消与 parquet 行组选择。"""

import io
from dataclasses import replace
from unittest.mock import Mock

from PIL import Image

from ocrmd.cli import main
from ocrmd.commands import sync
from ocrmd_bootstrap import InitOptions, lines, load_catalog
from ocrmd_bootstrap.manifest import load_manifest


def test_catalog_only_registration_drives_download_and_pins_filtered_inventory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ocrmd_bootstrap import bootstrap

    catalog = tmp_path / "custom.toml"
    catalog.write_text(
        """schema_version = 2
[[resources]]
name = "tiny"
platform = "hf"
kind = "dataset"
strategy = "snapshot"
source = "example/tiny"
revision = "main"
allow_patterns = ["*.json"]
""",
        encoding="utf-8",
    )
    api = Mock()
    api.dataset_info.return_value = SimpleNamespace(
        sha="a" * 40,
        siblings=[SimpleNamespace(rfilename="data.json", size=2), SimpleNamespace(rfilename="large.bin", size=100)],
    )
    monkeypatch.setattr(bootstrap, "HfApi", Mock(return_value=api))

    def download(**kwargs):
        assert kwargs["repo_id"] == "example/tiny"
        assert kwargs["allow_patterns"] == ["*.json"]
        kwargs["local_dir"].mkdir(parents=True)
        (kwargs["local_dir"] / "data.json").write_bytes(b"{}")

    snapshot = Mock(side_effect=download)
    monkeypatch.setattr(bootstrap, "snapshot_download", snapshot)
    workspace = tmp_path / "resources"
    arguments = ["sync", "--catalog", str(catalog), "--resources", "tiny", "--workspace", str(workspace)]
    assert main(arguments) == 0
    assert main(arguments) == 0
    snapshot.assert_called_once()
    api.dataset_info.assert_called_once()
    saved = load_manifest(workspace)["resources"]
    assert set(saved) == {"tiny"}
    assert saved["tiny"]["platform"] == "hf"
    assert saved["tiny"]["local_path"] == f"hf/example/tiny/{'a' * 40}"
    assert saved["tiny"]["files"] == [{"path": "data.json", "size": 2}]
    catalog.write_text(catalog.read_text().replace('["*.json"]', '["*.bin"]'), encoding="utf-8")
    monkeypatch.setattr(bootstrap, "snapshot_download", Mock(side_effect=RuntimeError("暂停下载")))
    assert main(arguments) == 1
    assert api.dataset_info.call_args.kwargs["revision"] == "a" * 40
    assert load_manifest(workspace)["resources"]["tiny"]["status"] == "downloading"


def test_nonterminal_requires_selection_and_interactive_cancel_is_read_only(tmp_path, monkeypatch):
    execute = Mock()
    monkeypatch.setattr(sync, "initialize", execute)
    monkeypatch.setattr(sync.sys.stdin, "isatty", lambda: False)
    arguments = ["sync", "--workspace", str(tmp_path / "resources")]
    assert main(arguments) == 1
    execute.assert_not_called()
    monkeypatch.setattr(sync.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sync.sys.stdout, "isatty", lambda: True)
    answers = iter(["invalid", "casia", "s", "n"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert main(arguments) == 0
    execute.assert_not_called()
    assert not (tmp_path / "resources").exists()
    answers = iter(["4,2,4", "f", "y"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert main(arguments) == 0
    selected = execute.call_args.args[0]
    assert [resource.name for resource in selected.resources] == ["casia", "ovisocr3"]
    assert selected.full is True
    assert not selected.dry_run


def test_custom_parquet_columns_and_completed_row_groups_are_skipped(tmp_path, monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    payload = io.BytesIO()
    with Image.new("L", (2, 2)) as picture:
        picture.save(payload, format="PNG")
    path = tmp_path / "lines.parquet"
    pq.write_table(
        pa.table({"pixels": [payload.getvalue()] * 6, "label": [str(i) for i in range(6)]}), path, row_group_size=2
    )
    resource = replace(load_catalog()["casia"], source="example/lines", image_column="pixels", text_column="label")
    opened = []

    class LocalFilesystem:
        def open(self, remote, mode, **kwargs):
            opened.append(remote)
            return path.open(mode)

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **kwargs: LocalFilesystem())
    original = pq.ParquetFile
    groups = []

    class ObservedParquet:
        def __init__(self, handle):
            self.inner = original(handle)
            self.metadata = self.inner.metadata
            self.num_row_groups = self.inner.num_row_groups

        def iter_batches(self, **kwargs):
            groups.extend(kwargs["row_groups"])
            return self.inner.iter_batches(**kwargs)

    monkeypatch.setattr(pq, "ParquetFile", ObservedParquet)
    rows = [
        (index, picture.size, text)
        for index, picture, text in lines._iter_rows(resource, "a" * 40, "train", "https://huggingface.co", {0, 1}, 3)
    ]
    assert rows == [(2, (2, 2), "2")]
    assert groups == [1]
    assert opened == [f"datasets/example/lines@{'a' * 40}/data/train.parquet"]

    resource = replace(resource, splits={"train": "data/train.parquet"}, limits={"train": 100})
    options = InitOptions(workspace=tmp_path, resources=(resource,))
    manifest = load_manifest(tmp_path)
    lines.export_lines(options, tmp_path, manifest, resource, "a" * 40)
    assert manifest["resources"]["casia"]["counts"] == {"train": 6}
    assert manifest["resources"]["casia"]["available"] == {"train": 6}
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Mock(side_effect=AssertionError("已完整导出小数据集")))
    lines.export_lines(options, tmp_path, manifest, resource, "a" * 40)
