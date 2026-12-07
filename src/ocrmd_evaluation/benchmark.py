"""复用单页推理链路，逐页保存结果并原子更新评测报告。"""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ocrmd_evaluation.dataset import EvaluationError, load_samples
from ocrmd_evaluation.metrics import normalize, score
from ocrmd_inference import DEFAULT_TASK, TASKS, InferenceError, InferenceOptions, ModelSpec, infer
from ocrmd_inference.tasks import MARKDOWN_TASKS, project_prompt_path
from ocrmd_inference.transformers_backend import TransformersGenerator
from ocrmd_utils import get_logger, write_json_atomic

logger = get_logger("evaluation")


@dataclass(frozen=True)
class BenchmarkOptions:
    """显式传入模型、样本来源、固定提示词和生成预算。"""

    model: ModelSpec
    dataset: Path
    output: Path
    prompt_path: Path | None = None
    baseline: bool = False
    device: str = "auto"
    max_new_tokens: int = 4096
    min_pixels: int = 448 * 448
    max_pixels: int = 2880 * 2880
    limit: int | None = None
    compare_to: Path | None = None
    task: str = DEFAULT_TASK


def _save(output: Path, report: dict) -> None:
    write_json_atomic(output / "report.json", report)


def evaluate(options: BenchmarkOptions, *, generator=None) -> dict:
    """评测全部选中样本；失败计为空预测，不通过丢弃失败页抬高分数。"""
    if options.max_new_tokens < 1 or options.min_pixels < 1024 or options.max_pixels < options.min_pixels:
        raise EvaluationError("生成预算无效")
    if options.device not in {"auto", "cpu", "cuda", "mps"}:
        raise EvaluationError("设备无效")
    if options.task not in MARKDOWN_TASKS:
        raise EvaluationError("评测仅支持 Markdown 任务")
    samples, dataset = load_samples(options.dataset, options.limit)
    prompt_path = (
        options.prompt_path
        or project_prompt_path(options.task)
        or ((options.model.prompt_directory or options.model.directory) / "prompts" / f"{TASKS[options.task]}.txt")
    )
    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise EvaluationError("评测提示词为空")
    sample_records = []
    for sample in samples:
        if not normalize(sample.reference):
            raise EvaluationError("归一化后的参考序列不能为空")
        with sample.image.open("rb") as stream:
            image_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        sample_records.append(
            {
                "name": sample.name,
                "image_sha256": image_hash,
                "reference_sha256": hashlib.sha256(sample.reference.encode()).hexdigest(),
            }
        )
    protocol = {
        "version": "sequence-edit-v1",
        "dataset_format": dataset["format"],
        "samples": sample_records,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "task": TASKS[options.task],
        "normalization": "remove-unicode-whitespace-only",
        "max_new_tokens": options.max_new_tokens,
        "min_pixels": options.min_pixels,
        "max_pixels": options.max_pixels,
        "requested_device": options.device,
        "do_sample": False,
        "enable_thinking": False,
        "failure_policy": "empty-prediction; partial-output-is-scored; unprocessed-is-not-scored",
    }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    comparison = None
    if options.compare_to:
        comparison = json.loads(options.compare_to.read_text(encoding="utf-8"))
        if comparison.get("status") != "complete" or comparison.get("protocol_sha256") != fingerprint:
            raise EvaluationError("对比报告未完成或样本、提示词、生成设置、评分协议不一致，拒绝直接比较")
    output = options.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise EvaluationError(f"结果目录已存在：{output}") from exc
    (output / "prompt.txt").write_text(prompt, encoding="utf-8")
    report = {
        "schema_version": 1,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "baseline": options.baseline,
        "model": {
            "path": str(options.model.directory),
            "repo_id": options.model.repo_id,
            "revision": options.model.revision,
        },
        "dataset": dataset,
        "protocol": protocol,
        "protocol_sha256": fingerprint,
        "results": [],
        "summary": None,
    }
    _save(output, report)
    generator = generator or TransformersGenerator()
    try:
        for index, sample in enumerate(samples):
            logger.info("[%s/%s] %s", index + 1, len(samples), sample.name)
            run_output = output / "samples" / f"{index:05d}"
            row = {"name": sample.name, "output": run_output.relative_to(output).as_posix()}
            prediction = ""
            try:
                result = infer(
                    InferenceOptions(
                        sample.image,
                        run_output,
                        options.model,
                        device=options.device,
                        max_new_tokens=options.max_new_tokens,
                        min_pixels=options.min_pixels,
                        max_pixels=options.max_pixels,
                        prompt_path=output / "prompt.txt",
                        task=options.task,
                    ),
                    generator=generator,
                )
                row.update(status=result.status, finish_reason=result.finish_reason)
                prediction = (run_output / "output.md").read_text(encoding="utf-8")
            except (InferenceError, OSError) as exc:
                row.update(status="failed", finish_reason="error", error=str(exc))
            row.update(score(sample.reference, prediction))
            report["results"].append(row)
            reference_path = output / "references" / f"{index:05d}.md"
            reference_path.parent.mkdir(exist_ok=True)
            reference_path.write_text(sample.reference, encoding="utf-8")
            _save(output, report)
        rows = report["results"]
        count = len(rows)
        report["summary"] = {
            "samples": count,
            "complete": sum(row["status"] == "complete" for row in rows),
            "partial": sum(row["status"] == "partial" for row in rows),
            "failed": sum(row["status"] == "failed" for row in rows),
            "sequence_cer": sum(row["edits"] for row in rows) / sum(row["reference_chars"] for row in rows),
            "mean_normalized_edit_distance": sum(row["normalized_edit_distance"] for row in rows) / count,
            "exact_match_rate": sum(row["exact_match"] for row in rows) / count,
        }
        report["summary"]["completion_rate"] = report["summary"]["complete"] / count
        if comparison:
            report["comparison"] = {
                "report": str(options.compare_to.resolve()),
                "sequence_cer_delta": report["summary"]["sequence_cer"] - comparison["summary"]["sequence_cer"],
                "mean_normalized_edit_distance_delta": report["summary"]["mean_normalized_edit_distance"]
                - comparison["summary"]["mean_normalized_edit_distance"],
            }
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["finished_at"] = datetime.now(UTC).isoformat()
        _save(output, report)
    return report
