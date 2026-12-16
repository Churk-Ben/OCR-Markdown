"""按共享文本片段划分训练行，审计图片、转录及集合间重合。"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ocrmd_data.casia import DataError, Line, read_casia

WINDOW = 12
FORMAT = "casia-grouped-v1"


def _pixels(path: Path) -> str:
    """将尺寸与解码后的 RGB 像素一起散列，忽略 PNG 压缩差异。"""
    with Image.open(path) as image:
        if image.format != "PNG" or image.n_frames != 1:
            raise DataError(f"行图必须是单帧 PNG：{path}")
        rgb = image.convert("RGB")
        if all(low == high for low, high in rgb.getextrema()):
            raise DataError(f"行图为纯色，请复核：{path}")
        digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
        digest.update(rgb.tobytes())
        return digest.hexdigest()


def _fragments(text: str):
    for start in range(len(text) - WINDOW + 1):
        yield text[start : start + WINDOW]


def _groups(lines: list[Line]) -> list[list[Line]]:
    """整行相同或共享连续片段的行传递合并。短行只按整行匹配。"""
    parent = list(range(len(lines)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i, line in enumerate(lines):
        text = line.normalized
        for key in _fragments(text) if len(text) >= WINDOW else (text,):
            previous = owners.setdefault(key, i)
            parent[find(i)] = find(previous)

    groups = defaultdict(list)
    for i, line in enumerate(lines):
        groups[find(i)].append(line)
    return list(groups.values())


def _partition(lines: list[Line], seed: int, ratio: float) -> tuple[list[Line], list[Line], dict]:
    """按稳定散列顺序选取完整分组，优先接近验证行数目标。"""
    groups = _groups(lines)
    if len(groups) < 2:
        raise DataError("训练行只能组成一个文本组，无法隔离验证集")
    target = max(1, min(len(lines) - 1, round(len(lines) * ratio)))
    groups.sort(key=lambda group: hashlib.sha256(f"{seed}:{group[0].name}".encode()).digest())
    validation = set()
    for group in groups:
        remaining = target - len(validation)
        if abs(remaining - len(group)) < remaining and len(validation) + len(group) < len(lines):
            validation.update(group)
        if len(validation) >= target:
            break
    if not validation:
        validation.update(min(groups, key=len))
    train = [line for line in lines if line not in validation]
    held_out = [line for line in lines if line in validation]
    return train, held_out, {"groups": len(groups), "largest_group": max(map(len, groups)), "target": target}


def _summary(lines: list[Line], pixels: dict[str, str]) -> dict:
    texts = [line.normalized for line in lines]
    return {
        "rows": len(lines),
        "characters": sum(map(len, texts)),
        "distinct_characters": len(set("".join(texts))),
        "unique_texts": len(set(texts)),
        "unique_images": len({pixels[line.name] for line in lines}),
        "shorter_than_window": sum(len(text) < WINDOW for text in texts),
        "with_whitespace": sum(line.text != text for line, text in zip(lines, texts, strict=True)),
    }


def _overlap(source: list[Line], target: list[Line], pixels: dict[str, str]) -> dict:
    """按目标行计数，命中多个源样本或片段时只计一次。"""
    images = {pixels[line.name] for line in source}
    texts = {line.normalized for line in source}
    fragments = {part for text in texts for part in _fragments(text)}
    return {
        "identical_pixels": sum(pixels[line.name] in images for line in target),
        "exact_text": sum(line.normalized in texts for line in target),
        "shared_fragment": sum(any(part in fragments for part in _fragments(line.normalized)) for line in target),
    }


def _manifest(lines: list[Line], split: str, pixels: dict[str, str]) -> bytes:
    records = (
        {"split": split, "image": line.name, "text": line.text, "rgb_sha256": pixels[line.name]} for line in lines
    )
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode()


def prepare(source: Path, output: Path, *, seed: int = 42, validation_ratio: float = 0.1) -> dict:
    """只从本地 train 分组划出验证行，test 仅用于重合审计。"""
    root = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if not 0 < validation_ratio < 1:
        raise DataError("验证比例须在 0 与 1 之间")
    if output.exists() or output.is_relative_to(root):
        raise DataError("请在数据源目录之外指定新的输出目录")
    partitions, meta = read_casia(root / "labels.tsv", "train", "test")
    original, test = partitions["train"], partitions["test"]
    pixels = {}
    labels = {}
    for line in original + test:
        digest = _pixels(root / line.name)
        if labels.setdefault(digest, line.text) != line.text:
            raise DataError(f"相同像素具有不同标注，请复核：{line.name}")
        pixels[line.name] = digest

    train, validation, grouping = _partition(original, seed, validation_ratio)
    overlap = {
        "train_to_validation": _overlap(train, validation, pixels),
        "train_to_test": _overlap(train, test, pixels),
        "validation_to_test": _overlap(validation, test, pixels),
        "original_train_to_test": _overlap(original, test, pixels),
    }
    if any(overlap["train_to_validation"].values()) or overlap["original_train_to_test"]["identical_pixels"]:
        raise DataError("发现跨集合图片重复或训练与验证文本重合，拒绝导出")
    report = {
        "format": FORMAT,
        "source": {key: meta.get(key) for key in ("repo_id", "resolved_revision", "mode", "selection")},
        "seed": seed,
        "validation_ratio": validation_ratio,
        "window": WINDOW,
        "grouping": grouping,
        "writer_verified": False,
        "document_verified": False,
        "splits": {
            key: _summary(lines, pixels)
            for key, lines in (
                ("original_train", original),
                ("train", train),
                ("validation", validation),
                ("test", test),
            )
        },
        "overlap": overlap,
        "manifests": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        for split, lines in (("train", train), ("validation", validation)):
            raw = _manifest(lines, split, pixels)
            (staging / f"{split}.jsonl").write_bytes(raw)
            report["manifests"][split] = hashlib.sha256(raw).hexdigest()
        (staging / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return report


def load_prepared(source: Path, directory: Path, split: str) -> tuple[list[Line], str]:
    """从本机 train 还原清单，校验来源版本、内容和图像，返回清单指纹。"""
    if split not in {"train", "validation"}:
        raise DataError("仅支持训练和验证清单")
    root = source.expanduser().resolve()
    directory = directory.expanduser().resolve()
    report = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    raw = (directory / f"{split}.jsonl").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if report["format"] != FORMAT or digest != report["manifests"][split]:
        raise DataError("清单格式或指纹与审计报告不一致")
    partitions, meta = read_casia(root / "labels.tsv", "train")
    if any(report["source"][key] != meta.get(key) for key in ("repo_id", "resolved_revision")):
        raise DataError("同步目录的数据来源或版本与划分不一致")
    available = {line.name: line for line in partitions["train"]}
    selected = []
    for raw_row in raw.splitlines():
        row = json.loads(raw_row)
        line = available.pop(row["image"], None)
        if line is None or row["split"] != split or line.text != row["text"]:
            raise DataError("清单包含重复行、未知行或与 train 不符的标注")
        if _pixels(root / line.name) != row["rgb_sha256"]:
            raise DataError(f"清单图片内容变更：{line.name}")
        selected.append(line)
    if not selected or len(selected) != report["splits"][split]["rows"]:
        raise DataError("清单行数与审计报告不一致")
    return selected, digest
