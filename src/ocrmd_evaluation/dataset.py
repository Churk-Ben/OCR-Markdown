"""读取 CASIA 测试行、本地参考清单或 OmniDocBench 中文笔记块标注。"""

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

from ocrmd_utils import resolve_within


class EvaluationError(Exception):
    """评测资源或参数不符合约定。"""


@dataclass(frozen=True)
class Sample:
    """图像输入与不经模型生成的参考文本。"""

    name: str
    image: Path
    reference: str


def _local_file(root: Path, value: str) -> Path:
    try:
        path = resolve_within(root, value)
    except ValueError as exc:
        raise EvaluationError(f"样本路径必须是数据目录内的现有文件：{value}") from exc
    if not path.is_file():
        raise EvaluationError(f"样本路径必须是数据目录内的现有文件：{value}")
    return path


def _casia_test(annotation: Path) -> tuple[list[Sample], dict]:
    """只读取 sync 导出的 test 行，核对索引、图片归属和本地总数。"""
    root = annotation.parent
    samples = []
    try:
        with annotation.open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream, delimiter="\t", strict=True)
            if next(rows, None) != ["split", "index", "image", "text"]:
                raise EvaluationError("CASIA 标签表头应为 split、index、image、text")
            for row in rows:
                if len(row) != 4 or row[0] not in {"train", "test"}:
                    raise EvaluationError(f"CASIA 第 {rows.line_num} 行格式或 split 无效")
                split, number, name, text = row
                if split != "test":
                    continue
                if not number.isdecimal() or name != f"images/test/{int(number):06d}.png" or not text.strip():
                    raise EvaluationError(f"CASIA 第 {rows.line_num} 行索引、图片或参考无效")
                image = _local_file(root, name)
                if image != root / name:
                    raise EvaluationError(f"CASIA 测试图片路径不可重定向：{name}")
                samples.append(Sample(name, image, text))
    except csv.Error as exc:
        raise EvaluationError(f"CASIA 标签解析失败：{exc}") from exc
    protocol = {"format": "casia-line-test-v1", "split": "test"}
    if (root / "meta.json").is_file():
        meta = json.loads(_local_file(root, "meta.json").read_text(encoding="utf-8"))
        if meta["counts"]["test"] != len(samples):
            raise EvaluationError("CASIA 测试行数与 meta.json 不一致，请检查同步结果")
        protocol.update(
            {key: meta[key] for key in ("repo_id", "resolved_revision", "mode", "selection") if key in meta}
        )
        protocol["upstream_test_samples"] = meta.get("available", {}).get("test")
    return samples, protocol


def load_samples(
    source: Path, limit: int | None = None, *, seed: int | None = None, plain_text: bool | None = None
) -> tuple[list[Sample], dict]:
    """按图片名排序，指定种子时无放回抽样并恢复原顺序。"""
    source = source.expanduser().resolve()
    if limit is not None and limit < 1:
        raise EvaluationError("样本上限必须大于零")
    if seed is not None and limit is None:
        raise EvaluationError("随机抽样必须指定样本上限")
    samples = []
    if source.is_dir() and (source / "labels.tsv").is_file():
        source = _local_file(source, "labels.tsv")
    if source.suffix == ".tsv":
        if plain_text is False:
            raise EvaluationError("CASIA 测试行仅适用文字识别任务")
        annotation = source
        samples, protocol = _casia_test(annotation)
    elif source.is_dir():
        if plain_text:
            raise EvaluationError("OmniDocBench 目录需显式选择 Markdown 任务")
        annotation = source / "OmniDocBench.json"
        pages = json.loads(annotation.read_text(encoding="utf-8"))
        for page in pages:
            info = page["page_info"]
            attributes = info["page_attribute"]
            if attributes.get("data_source") != "note" or attributes.get("language") != "simplified_chinese":
                continue
            blocks = [block for block in page["layout_dets"] if not block.get("ignore")]
            blocks.sort(key=lambda block: (block.get("order") is None, block.get("order") or 0))
            reference = "\n\n".join(
                block.get("text") or block.get("latex") or block.get("html") or "" for block in blocks
            )
            name = info["image_path"]
            samples.append(Sample(name, _local_file(source / "images", name), reference))
        protocol = {
            "format": "omnidocbench-note-zh-v1",
            "filter": {"data_source": "note", "language": "simplified_chinese"},
            "reference": "按 order 拼接非 ignore 块的 text/latex/html；空 order 排最后；无文本块不计入参考",
            "scope": "中文笔记标注序列的初步回归指标；不是官方分数，不等同于手写标签子集或结构准确率",
        }
    else:
        annotation = source
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            image = _local_file(source.parent, item["image"])
            reference = _local_file(source.parent, item["reference"]).read_text(encoding="utf-8")
            samples.append(Sample(item["image"], image, reference))
        if plain_text:
            protocol = {"format": "text-jsonl-v1", "scope": "参考纯文本字符序列比较"}
        else:
            protocol = {"format": "markdown-jsonl-v1", "scope": "参考 Markdown 字符序列比较；不是结构准确率"}
    samples.sort(key=lambda sample: sample.name)
    if len({sample.name for sample in samples}) != len(samples):
        raise EvaluationError("测试清单含重复图片标识")
    total = len(samples)
    if seed is not None and limit is not None:
        indices = sorted(random.Random(seed).sample(range(total), min(limit, total)))
        samples = [samples[i] for i in indices]
        protocol["seed"] = seed
    else:
        samples = samples[:limit]
    if not samples or any(not sample.reference.strip() for sample in samples):
        raise EvaluationError("测试集为空或包含空参考；空参考样本须另行评测")
    protocol.update(source=str(annotation), available_samples=total, selected_samples=len(samples), limit=limit)
    return samples, protocol
