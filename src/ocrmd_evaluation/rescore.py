"""从已完成的文字识别报告重算手写行指标，不加载模型。"""

import hashlib
import json
from pathlib import Path

from ocrmd_evaluation.dataset import EvaluationError
from ocrmd_evaluation.metrics import HANDWRITING_VERSION, score, summarize
from ocrmd_utils import resolve_within


def rescore(source: Path) -> dict:
    """校验原始报告的协议、参考及严格编辑计数，生成不含旧对照差值的独立报告。"""
    source = source.expanduser().resolve()
    report = json.loads(source.read_text(encoding="utf-8"))
    protocol = report["protocol"]
    if report["status"] != "complete" or protocol["task"] != "plain_ocr" or "source_report" in report:
        raise EvaluationError("请提供已完成的文字识别原始报告")
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if protocol["version"] != "sequence-edit-v1" or digest != report["protocol_sha256"]:
        raise EvaluationError("原始评分协议版本或指纹异常")
    samples = protocol["samples"]
    if not samples or len(samples) != len(report["results"]) or len(samples) != report["summary"]["samples"]:
        raise EvaluationError("清单、逐行记录和汇总的样本数不一致")

    rows = []
    for i, (sample, original) in enumerate(zip(samples, report["results"], strict=True)):
        name, status = sample["name"], original["status"]
        if name != original["name"] or original["output"] != f"samples/{i:05d}":
            raise EvaluationError(f"样本路径或顺序异常：{name}")
        reference = resolve_within(source.parent, f"references/{i:05d}.txt").read_text(encoding="utf-8")
        if hashlib.sha256(reference.encode()).hexdigest() != sample["reference_sha256"]:
            raise EvaluationError(f"参考文本指纹不一致：{name}")
        if status == "failed":
            prediction = ""
        elif status in {"complete", "partial"}:
            prediction = resolve_within(source.parent, f"samples/{i:05d}/output.txt").read_text(encoding="utf-8")
        else:
            raise EvaluationError(f"未知样本状态：{status}")
        metrics = score(reference, prediction)
        if any(
            metrics[key] != original[key]
            for key in ("reference_chars", "prediction_chars", "substitutions", "deletions", "insertions", "edits")
        ):
            raise EvaluationError(f"重算的严格指标与原始记录不符：{name}")
        rows.append(dict(name=name, status=status, finish_reason=original["finish_reason"], **metrics))

    summary = summarize(rows)
    if any(
        summary[k] != report["summary"][k]
        for k in ("reference_chars", "edits", "sequence_cer", "complete", "partial", "failed")
    ):
        raise EvaluationError("原始汇总与逐行计数不符")
    return {
        **{
            key: report[key]
            for key in ("schema_version", "baseline", "model", "dataset", "protocol", "protocol_sha256")
        },
        "source_report": str(source),
        "status": "complete",
        "handwriting_version": HANDWRITING_VERSION,
        "results": rows,
        "summary": summary,
    }
