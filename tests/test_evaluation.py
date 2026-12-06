"""模拟多页完成、截断、失败与中断，验证指标分母和对比协议。"""

import json
from dataclasses import replace

import pytest

from ocrmd_evaluation import BenchmarkOptions, EvaluationError, evaluate, load_samples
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
    assert summary["completion_rate"] == pytest.approx(1 / 3)
    compared = replace(
        benchmark_options,
        output=benchmark_options.output.parent / "compare",
        compare_to=benchmark_options.output / "report.json",
    )
    assert evaluate(compared, generator=generator)["comparison"]["sequence_cer_delta"] == 0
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
    assert score("甲 乙\n丙", "甲乙丁")["edits"] == 1
    assert score("甲", "甲乙丙")["sequence_cer"] == 2
    assert score("甲", "")["normalized_edit_distance"] == 1
    assert score("标题", "# 标题")["exact_match"] is False


@pytest.mark.parametrize("schema_version", [1, 2])
def test_benchmark_selects_omnidocbench_from_manifest(benchmark_options, monkeypatch, schema_version):
    from ocrmd.cli import main
    from ocrmd.commands import benchmark

    workspace = benchmark_options.output.parent
    omni = {"status": "ready", "local_path": benchmark_options.dataset.name}
    casia = {"status": "ready", "local_path": "casia-lines"}
    manifest = (
        {"schema_version": 1, "dataset": omni, "casia": casia}
        if schema_version == 1
        else {"schema_version": 2, "datasets": [{**casia, "name": "casia"}, {**omni, "name": "omnidocbench"}]}
    )
    (workspace / "init.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(benchmark, "select_model", lambda *args, **kwargs: benchmark_options.model)

    def fake_evaluate(options):
        assert options.dataset == benchmark_options.dataset
        return {
            "summary": {
                "sequence_cer": 0,
                "mean_normalized_edit_distance": 0,
                "completion_rate": 1,
                "complete": 1,
                "samples": 1,
            }
        }

    monkeypatch.setattr(benchmark, "evaluate", fake_evaluate)
    assert (
        main(
            [
                "benchmark",
                "--baseline",
                "--workspace",
                str(workspace),
                "--prompt",
                str(benchmark_options.prompt_path),
            ]
        )
        == 0
    )
