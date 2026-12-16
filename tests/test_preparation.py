"""模拟断行重叠与跨机器复用，检查文本分组、来源隔离和指纹校验。"""

import csv

import pytest
from PIL import Image

from ocrmd_data import DataError, load_prepared, prepare


def test_transitive_split_and_portable_manifests(tmp_path):
    left, right = "甲乙丙丁戊己庚辛壬癸子丑", "寅卯辰巳午未申酉戌亥天地"
    texts = [left, left + right, right, "短 行", "短行", "独立样本"]
    rows = []
    source = tmp_path / "source"
    for split, labels in (("train", texts), ("test", [left])):
        (source / "images" / split).mkdir(parents=True)
        for index, text in enumerate(labels):
            name = f"images/{split}/{index:06d}.png"
            image = Image.new("L", (16, 8), 255)
            image.putpixel((len(rows), 0), 0)
            image.save(source / name)
            rows.append((split, index, name, text))

    def export():
        with (source / "labels.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("split", "index", "image", "text"))
            writer.writerows(rows)

    export()
    output = tmp_path / "prepared"
    report = prepare(source, output, validation_ratio=0.5)
    assert report["grouping"]["groups"] == 3
    assert report["overlap"]["original_train_to_test"]["exact_text"] == 1
    source = source.rename(tmp_path / "moved")
    rows.reverse()
    export()
    assert prepare(source, tmp_path / "repeat", validation_ratio=0.5) == report
    splits = {}
    for split in ("train", "validation"):
        lines, _ = load_prepared(source, output, split)
        splits[split] = {line.text for line in lines}
        assert all(line.name.startswith("images/train/") for line in lines)
    assert splits["train"] | splits["validation"] == set(texts)
    assert any(set(texts[:3]) <= group for group in splits.values())
    assert any(set(texts[3:5]) <= group for group in splits.values())
    with pytest.raises(DataError):
        prepare(source, output)
    (output / "validation.jsonl").write_bytes((output / "train.jsonl").read_bytes())
    with pytest.raises(DataError):
        load_prepared(source, output, "validation")

    (source / "images/test/000000.png").write_bytes((source / "images/train/000000.png").read_bytes())
    with pytest.raises(DataError):
        prepare(source, tmp_path / "leak")
    assert not (tmp_path / "leak").exists()
