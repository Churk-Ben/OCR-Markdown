"""从本地 CASIA 评测记录生成论文配图所需的对照行。"""

import json
import re
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESOURCES = HERE.parents[1] / ".ocrmd"
DATASET = RESOURCES / "hf/Teklia/CASIA-HWDB2-line/2974a15ceab0657047a28d2a71b76bd7544d4663"
RUNS = (
    RESOURCES / "benchmarks/casia-base-validation-800",
    RESOURCES / "training/casia-sft/checkpoint-1800/validation",
)
PROTOCOL = "567b0d02e4568ae59073e665402d198b6a1f121a8e0014d8d36ed2b7aac4307c"
CASES = (
    ("003611", "Extra text after the target line", 7, 0),
    ("005777", "Two omissions in a repeated name", 2, 0),
    ("002335", "A corrected first character", 1, 0),
    ("004606", "The same substitution in both readings", 1, 1),
    ("003997", "A new substitution after adaptation", 0, 1),
)


def marked(reference: str, prediction: str, edits: int) -> str:
    """仅为选定样例标出差异，标记数量必须与评测记录一致。"""
    parts = []
    count = 0
    for kind, i, j, start, end in SequenceMatcher(None, reference, prediction).get_opcodes():
        fragment = prediction[start:end]
        if kind == "equal":
            parts.append(fragment)
        else:
            count += max(j - i, end - start)
            parts.append(r"\wrong{" + fragment + "}" if fragment else r"\gap{}" * (j - i))
    if count != edits:
        raise ValueError("展示差异与评测编辑数不一致")
    return "".join(parts)


def build() -> str:
    reports = [json.loads((run / "report.json").read_text("utf-8")) for run in RUNS]
    if any(report["protocol_sha256"] != PROTOCOL or report["status"] != "complete" for report in reports):
        raise ValueError("需要同一协议下完整的基座与第 1800 步评测")
    samples = reports[0]["protocol"]["samples"]
    if samples != reports[1]["protocol"]["samples"]:
        raise ValueError("两次评测的输入或标注不一致")
    indices = {item["name"]: i for i, item in enumerate(samples)}
    panels = []
    for line, title, before, after in CASES:
        name = f"images/train/{line}.png"
        index = indices[name]
        sample = samples[index]
        image = DATASET / name
        if sha256(image.read_bytes()).hexdigest() != sample["image_sha256"]:
            raise ValueError(f"{line} 原图与评测记录不一致")
        readings = []
        for run, report, edits in zip(RUNS, reports, (before, after), strict=True):
            row = report["results"][index]
            if row["name"] != name or row["edits"] != edits:
                raise ValueError(f"{line} 评测结果与所选样例不符")
            reference = (run / f"references/{index:05d}.txt").read_bytes()
            if sha256(reference).hexdigest() != sample["reference_sha256"]:
                raise ValueError(f"{line} 标注与评测记录不一致")
            text = "".join(reference.decode().split())
            pred = "".join((run / row["output"] / "output.txt").read_text("utf-8").split())
            if not re.fullmatch(r"[\u4e00-\u9fff。”,]+", text + pred):
                raise ValueError(f"{line} 含有未支持的排版字符")
            readings.append(marked(text, pred, edits))
        path = image.relative_to(HERE, walk_up=True).as_posix()
        fields = (title, line, before, after, path, text, *readings)
        panels.append(r"\casiaCase" + "".join(f"{{{field}}}" for field in fields))
    return "\n".join(panels) + "\n"


if __name__ == "__main__":
    (HERE / "casia-local.tex").write_text(build(), encoding="utf-8")
