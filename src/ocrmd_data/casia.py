"""读取同步目录中的 CASIA 标签，保持原始转录及来源标识。"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path


class DataError(ValueError):
    """数据格式、来源或划分不满足约束。"""


@dataclass(frozen=True)
class Line:
    """相对于同步目录的行图路径及未经清洗的标注。"""

    name: str
    text: str

    @property
    def normalized(self) -> str:
        """仅移除 Unicode 空白，与字符评分规则一致。"""
        return "".join(self.text.split())


def read_casia(annotation: Path, *splits: str) -> tuple[dict[str, list[Line]], dict]:
    """只校验选中分区的图片和标注，拒绝重复索引与路径重定向。"""
    annotation = annotation.expanduser().absolute()
    root = annotation.parent.resolve()
    if annotation.is_symlink():
        raise DataError("CASIA 标签文件不可重定向")
    selected = {split: [] for split in splits}
    seen = set()
    try:
        with annotation.open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream, delimiter="\t", strict=True)
            if next(rows, None) != ["split", "index", "image", "text"]:
                raise DataError("CASIA 标签表头应为 split、index、image、text")
            for row in rows:
                if len(row) != 4 or row[0] not in {"train", "test", "validation"}:
                    raise DataError(f"CASIA 第 {rows.line_num} 行格式或 split 无效")
                split, number, name, text = row
                if split not in selected:
                    continue
                if not number.isdecimal() or name != f"images/{split}/{int(number):06d}.png" or not text.strip():
                    raise DataError(f"CASIA 第 {rows.line_num} 行索引、图片或参考无效")
                image = root / name
                if name in seen or image.resolve() != image or not image.is_file():
                    raise DataError(f"CASIA 图片重复、缺失或路径重定向：{name}")
                seen.add(name)
                selected[split].append(Line(name, text))
    except csv.Error as exc:
        raise DataError(f"CASIA 标签解析失败：{exc}") from exc

    meta_path = root / "meta.json"
    if meta_path.is_symlink():
        raise DataError("CASIA 元数据不可重定向")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    for split, lines in selected.items():
        if not lines or (meta is not None and meta["counts"][split] != len(lines)):
            raise DataError(f"CASIA {split} 为空或与 meta.json 计数不一致")
        lines.sort(key=lambda line: line.name)
    return selected, meta or {}
