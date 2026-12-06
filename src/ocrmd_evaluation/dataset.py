"""读取本地参考 Markdown 清单或 OmniDocBench 中文笔记块标注。"""

import json
from dataclasses import dataclass
from pathlib import Path

from ocrmd_utils import resolve_within


class EvaluationError(Exception):
    """评测资源或参数不符合约定。"""


@dataclass(frozen=True)
class Sample:
    """单页输入与不经模型生成的参考文本。"""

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


def load_samples(source: Path, limit: int | None = None) -> tuple[list[Sample], dict]:
    """固定文件顺序；JSONL 相对路径基于清单，目录按官方中文笔记分类筛选。"""
    source = source.expanduser().resolve()
    if limit is not None and limit < 1:
        raise EvaluationError("样本上限必须大于零")
    samples = []
    if source.is_dir():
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
        protocol = {"format": "markdown-jsonl-v1", "scope": "参考 Markdown 字符序列比较；不是结构准确率"}
    samples.sort(key=lambda sample: sample.name)
    if len({sample.name for sample in samples}) != len(samples):
        raise EvaluationError("测试清单含重复图片标识")
    total = len(samples)
    samples = samples[:limit]
    if not samples or any(not sample.reference.strip() for sample in samples):
        raise EvaluationError("测试集为空或包含空参考；空参考样本须另行评测")
    protocol.update(source=str(annotation), available_samples=total, selected_samples=len(samples), limit=limit)
    return samples, protocol
