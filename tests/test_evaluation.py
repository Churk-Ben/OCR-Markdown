"""模拟多页完成、截断、失败与中断，验证指标分母和对比协议。"""

import json
from dataclasses import replace

import pytest

from ocrmd_evaluation import BenchmarkOptions, EvaluationError, evaluate, load_samples, rescore
from ocrmd_evaluation.metrics import score
from ocrmd_inference import ModelSpec, pipeline


@pytest.fixture
def benchmark_options(tmp_path, monkeypatch):
    image = pytest.importorskip("PIL.Image")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3_5"}')
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("transcribe")
    entries = []
    for index in range(3):
        image.new("RGB", (20, 20)).save(tmp_path / f"{index}.png")
        (tmp_path / f"{index}.md").write_text("abcd")
        entries.append(json.dumps({"image": f"{index}.png", "reference": f"{index}.md"}))
    dataset = tmp_path / "test.jsonl"
    dataset.write_text("\n".join(entries))
    monkeypatch.setattr(pipeline, "version", lambda _: "test")
    return BenchmarkOptions(ModelSpec(model, "test", "revision"), dataset, tmp_path / "run", prompt)


def test_failed_pages_count_and_comparison_requires_identical_protocol(benchmark_options):
    calls = []

    def generator(*args):
        calls.append(args)
        if len(calls) % 3 == 0:
            raise RuntimeError()
        text, reason = ("abcd", "eos") if len(calls) % 3 == 1 else ("ab", "length")
        return text, {"finish_reason": reason, "timings_seconds": {}}

    report = evaluate(benchmark_options, generator=generator)
    assert report["status"] == "complete"
    summary = report["summary"]
    assert (summary["samples"], summary["complete"], summary["partial"], summary["failed"]) == (3, 1, 1, 1)
    assert summary["sequence_cer"] == summary["mean_normalized_edit_distance"] == 0.5
    assert summary["weighted_cer"] == 0.5
    assert summary["punctuation_error_rate"] is None
    assert (summary["substitutions"], summary["deletions"], summary["insertions"]) == (0, 6, 0)
    assert len((benchmark_options.output / "errors.jsonl").read_text().splitlines()) == 2
    assert summary["completion_rate"] == pytest.approx(1 / 3)
    assert rescore(benchmark_options.output / "report.json")["summary"] == summary
    compared = replace(
        benchmark_options,
        output=benchmark_options.output.parent / "compare",
        compare_to=benchmark_options.output / "report.json",
    )
    comparison = evaluate(compared, generator=generator)["comparison"]
    assert comparison["sequence_cer_delta"] == comparison["weighted_cer_delta"] == 0
    mismatch = replace(compared, output=compared.output.parent / "mismatch", max_new_tokens=1)
    with pytest.raises(EvaluationError):
        evaluate(mismatch, generator=generator)
    assert not mismatch.output.exists()


def test_interruption_retains_completed_rows_without_final_score(benchmark_options):
    count = 0

    def generator(*args):
        nonlocal count
        count += 1
        if count == 2:
            raise KeyboardInterrupt()
        return "abcd", {"finish_reason": "eos", "timings_seconds": {}}

    with pytest.raises(KeyboardInterrupt):
        evaluate(benchmark_options, generator=generator)
    report = json.loads((benchmark_options.output / "report.json").read_text())
    assert report["status"] == "interrupted"
    assert len(report["results"]) == 1
    assert report["summary"] is None


def test_omnidocbench_filter_order_and_ignore(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "page.png").write_bytes(b"image")
    page = {
        "page_info": {
            "image_path": "page.png",
            "page_attribute": {"data_source": "note", "language": "simplified_chinese"},
        },
        "layout_dets": [
            {"order": 2, "latex": "x^2"},
            {"order": 1, "text": "甲"},
            {"order": 0, "text": "ignored", "ignore": True},
        ],
    }
    other = {"page_info": {"page_attribute": {"data_source": "book", "language": "simplified_chinese"}}}
    (tmp_path / "OmniDocBench.json").write_text(json.dumps([other, page]))
    samples, protocol = load_samples(tmp_path)
    assert len(samples) == 1
    assert samples[0].reference == "甲\n\nx^2"
    assert protocol["selected_samples"] == 1
    page["page_info"]["image_path"] = "../OmniDocBench.json"
    (tmp_path / "OmniDocBench.json").write_text(json.dumps([page]))
    with pytest.raises(EvaluationError):
        load_samples(tmp_path)


def test_sequence_metrics_preserve_insertions_and_markup():
    assert score("甲 乙\n丙", "甲乙丁")["substitutions"] == 1
    assert score("甲", "甲乙丙")["insertions"] == 2
    assert score("甲", "甲乙丙")["sequence_cer"] == 2
    assert score("甲", "")["normalized_edit_distance"] == 1
    assert score("标题", "# 标题")["exact_match"] is False


def test_handwriting_alignment_distinguishes_width_gaps_and_technical_symbols():
    metrics = score("甲，乙、丙。", "甲,乙，丙.")
    assert metrics["edits"] == metrics["punctuation_edits"] == 3
    assert metrics["weighted_edits"] == 0.75
    assert metrics["weighted_cer"] == 0.75 / 6
    assert metrics["punctuation_error_rate"] == 1
    assert not metrics["exact_match"]
    assert score("甲，乙", "甲乙，")["weighted_edits"] == 1
    assert score("，甲。", "")["weighted_edits"] == 2
    assert score("甲", "，甲。")["weighted_edits"] == 1
    for ref, pred in [("3.14", "314"), ("a,b", "a，b"), ("x>0", "x0"), ("`甲,乙`", "`甲，乙`"), ("甲", "，")]:
        assert score(ref, pred)["weighted_edits"] == 1


def test_rescore_legacy_report_with_mixed_punctuation(benchmark_options):
    root = benchmark_options.output.parent
    (root / "0.md").write_text("甲，乙", encoding="utf-8")
    predictions = iter(["甲,乙", "abcd。", "abcd"])

    def generator(*args):
        return next(predictions), {"finish_reason": "eos", "timings_seconds": {}}

    report = evaluate(benchmark_options, generator=generator)
    assert report["summary"]["weighted_cer"] == 0.5 / 11
    assert report["summary"]["punctuation_error_rate"] == 2
    original = report["summary"].copy()
    del report["handwriting_version"]
    for row in [report["summary"], *report["results"]]:
        for key in (
            "weighted_edits",
            "weighted_cer",
            "reference_punctuation",
            "punctuation_edits",
            "punctuation_error_rate",
        ):
            del row[key]
    legacy = benchmark_options.output / "report.json"
    legacy.write_text(json.dumps(report), encoding="utf-8")
    assert rescore(legacy)["summary"] == original
    (benchmark_options.output / "references/00000.txt").write_text("甲,乙", encoding="utf-8")
    with pytest.raises(EvaluationError):
        rescore(legacy)


@pytest.mark.parametrize("markdown", [False, True])
def test_benchmark_selects_dataset_and_output_by_task(benchmark_options, monkeypatch, markdown):
    from ocrmd.cli import main
    from ocrmd.commands import benchmark
    from ocrmd_evaluation import benchmark as evaluation

    workspace = benchmark_options.output.parent
    omni = {"kind": "dataset", "platform": "hf", "status": "ready", "local_path": benchmark_options.dataset.name}
    casia = {"kind": "dataset", "platform": "hf", "status": "ready", "local_path": "casia-lines"}
    root = workspace / casia["local_path"]
    (root / "images/test").mkdir(parents=True)
    (root / "images/test/000000.png").write_bytes((workspace / "0.png").read_bytes())
    (root / "labels.tsv").write_text(
        "split\tindex\timage\ttext\ntrain\t0\timages/train/000000.png\tother\ntest\t0\timages/test/000000.png\tabcd\n"
    )
    records = [("omnidocbench", omni), ("casia", casia)]
    if markdown:
        records.reverse()
    (workspace / "lock.json").write_text(json.dumps({"schema_version": 4, "resources": dict(records)}))
    monkeypatch.setattr(benchmark, "select_model", lambda *args, **kwargs: benchmark_options.model)
    prompts = benchmark_options.model.directory / "prompts"
    prompts.mkdir()
    (prompts / "plain_ocr.txt").write_text("transcribe")

    def generator(*args):
        return "abcd", {"finish_reason": "eos", "timings_seconds": {}}

    monkeypatch.setattr(evaluation, "TransformersGenerator", lambda: generator)
    args = ["benchmark", "--baseline", "--workspace", str(workspace), "-o", str(benchmark_options.output)]
    if markdown:
        args.extend(["--task", "笔记转 Markdown"])
    assert main(args) == 0
    report = json.loads((benchmark_options.output / "report.json").read_text())
    assert report["summary"]["samples"] == (3 if markdown else 1)
    assert report["summary"]["edits"] == 0
    assert ("weighted_cer" in report["summary"]) is not markdown
    assert report["protocol"]["task"] == ("notes-to-markdown-v1" if markdown else "plain_ocr")
    assert report["protocol"]["max_new_tokens"] == (4096 if markdown else 512)
    ext = "md" if markdown else "txt"
    assert (benchmark_options.output / f"references/00000.{ext}").is_file()
    assert (benchmark_options.output / f"samples/00000/output.{ext}").is_file()
