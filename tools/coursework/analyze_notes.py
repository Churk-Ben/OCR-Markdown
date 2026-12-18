"""核对笔记迁移评测的协议、原始参考与分组计数，输出报告用汇总。"""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from ocrmd_evaluation.metrics import normalize, score, summarize
from ocrmd_evaluation.rescore import rescore


def analyze(dataset: Path, base: Path, merged: Path) -> dict:
    raw = (dataset / "samples.jsonl").read_bytes()
    records = {row["image"]: row for row in map(json.loads, raw.decode().splitlines())}
    reports = [rescore(path) for path in (base, merged)]
    if reports[0]["protocol_sha256"] != reports[1]["protocol_sha256"]:
        raise ValueError("两份报告的输入或生成协议不同")
    for report in reports:
        if {row["name"] for row in report["results"]} != records.keys():
            raise ValueError("评测样本与完整裁行清单不一致")
        for sample in report["protocol"]["samples"]:
            record = records[sample["name"]]
            for key, field in (("image_sha256", "image"), ("reference_sha256", "reference")):
                actual = hashlib.sha256((dataset / record[field]).read_bytes()).hexdigest()
                if actual != sample[key] or actual != record[key]:
                    raise ValueError("图像或参考内容发生漂移")
    groups = {}
    for key in ("cohort", "category", "source_page"):
        groups[key] = {
            value: [
                summarize([row for row in report["results"] if records[row["name"]][key] == value])
                for report in reports
            ]
            for value in sorted({row[key] for row in records.values()})
        }
    diagnostic = []
    for path, report in zip((base, merged), reports, strict=True):
        rows = []
        for i, row in enumerate(report["results"]):
            reference = (path.parent / f"references/{i:05d}.txt").read_text(encoding="utf-8")
            prediction = (
                (path.parent / f"samples/{i:05d}/output.txt").read_text(encoding="utf-8")
                if row["status"] != "failed"
                else ""
            )
            rows.append(
                dict(
                    status=row["status"],
                    **score(reference.replace("\\propto", "∝"), prediction.replace("\\propto", "∝")),
                )
            )
        diagnostic.append(summarize(rows))
    old_rows, new_rows = (report["results"] for report in reports)
    return {
        "dataset_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "protocol_sha256": reports[0]["protocol_sha256"],
        "reference_status": "ai_draft",
        "writer_independence_verified": False,
        "scope": "CASIA 训练后的跨数据集迁移；固定测试页的探索性扩充，非新的盲测。",
        "summary": [report["summary"] for report in reports],
        "groups": groups,
        "paired": {
            "improved": sum(b["edits"] < a["edits"] for a, b in zip(old_rows, new_rows, strict=True)),
            "tied": sum(b["edits"] == a["edits"] for a, b in zip(old_rows, new_rows, strict=True)),
            "regressed": sum(b["edits"] > a["edits"] for a, b in zip(old_rows, new_rows, strict=True)),
        },
        "formula_spelling_diagnostic": {
            "rule": "两侧仅将字面量 \\propto 替换为 ∝，其余评分规则不变；事后诊断，不用于选模或替代正式评分。",
            "summary": diagnostic,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--model-report", type=Path, required=True)
    parser.add_argument("--casia-train", type=Path, help="额外核对 CASIA 训练清单的文本重合")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.dataset, args.base_report, args.model_report)
    if args.casia_train:
        training = [json.loads(line) for line in args.casia_train.read_text(encoding="utf-8").splitlines()]
        texts = {normalize(row["text"]) for row in training}
        fragments = {text[i : i + 12] for text in texts for i in range(max(0, len(text) - 11))}
        rows = [json.loads(line) for line in (args.dataset / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
        notes = {
            row["sample_id"]: normalize((args.dataset / row["reference"]).read_text(encoding="utf-8")) for row in rows
        }
        result["training_text_overlap"] = {
            "exact_ids": [name for name, text in notes.items() if text in texts],
            "shared_12_char_ids": [
                name
                for name, text in notes.items()
                if any(text[i : i + 12] in fragments for i in range(max(0, len(text) - 11)))
            ],
            "scope": "文本碰撞检查，不证明书写者独立。",
        }
        pixels = {row["rgb_sha256"] for row in training}
        overlap = []
        for row in rows:
            with Image.open(args.dataset / row["image"]) as image:
                rgb = image.convert("RGB")
                fingerprint = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
            if fingerprint in pixels:
                overlap.append(row["sample_id"])
        result["training_image_overlap_ids"] = overlap
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in result["summary"]:
        print(row)


if __name__ == "__main__":
    main()
