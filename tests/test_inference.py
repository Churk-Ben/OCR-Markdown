"""用小型替身验证回答边界、输出状态与图片坐标，不加载模型权重。"""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ocrmd_inference import InferenceError, InferenceOptions, ModelSpec, infer, pipeline, transformers_backend

Image = pytest.importorskip("PIL.Image")


@pytest.fixture
def options(tmp_path):
    model = tmp_path / "model"
    (model / "prompts").mkdir(parents=True)
    (model / "config.json").write_text('{"model_type": "qwen3_5"}')
    (model / "prompts/plain_ocr.txt").write_text("transcribe")
    (model / "chat_template.jinja").write_text("template")
    image = Image.new("RGB", (100, 200), "red")
    image.paste("blue", (0, 100, 100, 200))
    exif = Image.Exif()
    exif[274] = 6
    image.save(tmp_path / "input.png", exif=exif)
    return InferenceOptions(
        tmp_path / "input.png", tmp_path / "result", ModelSpec(model, "test/model", "a" * 40), max_new_tokens=2
    )


@pytest.mark.parametrize(
    ("text", "reason", "status", "issue_codes"),
    [
        ('<img src="images/bbox_0_0_500_500.jpg" />', "eos", "complete", set()),
        ('<img src="../../outside.jpg" />', "length", "partial", {"unresolved_image_reference", "token_limit"}),
        ("", "eos", "failed", {"empty_output"}),
    ],
)
def test_persist_oriented_image_crops_and_status(options, monkeypatch, text, reason, status, issue_codes):
    monkeypatch.setattr(pipeline, "version", lambda _: "test")

    def generate(image, prompt, model_path, settings):
        assert image.size == (200, 100)
        assert image.getpixel((20, 20)) == (0, 0, 255)
        return text, {"finish_reason": reason, "timings_seconds": {"generate": 0.01}}

    monkeypatch.setattr(transformers_backend, "generate", generate)
    options = replace(options, task="笔记转 Markdown")
    result = infer(options)
    metadata = json.loads((result.output / "metadata.json").read_text())
    assert result.status == metadata["status"] == status
    assert metadata["input"]["exif_orientation"] == 6
    assert {issue["code"] for issue in metadata["issues"]} == issue_codes
    assert (result.output / "raw.md").read_text() == (result.output / "output.md").read_text() == text
    if status == "complete":
        with Image.open(result.output / metadata["artifacts"]["images"][0]) as crop:
            assert crop.size == (100, 50)
            assert crop.getpixel((20, 20))[2] > 250
    before = (result.output / "metadata.json").read_bytes()
    with pytest.raises(InferenceError):
        infer(options)
    assert (result.output / "metadata.json").read_bytes() == before
    assert not (options.output.parent / "outside.jpg").exists()


@pytest.mark.parametrize("error", [RuntimeError(), KeyboardInterrupt()])
def test_generation_failure_and_interrupt_preserve_metadata(options, monkeypatch, error):
    monkeypatch.setattr(pipeline, "version", lambda _: "test")

    def generate(*args):
        raise error

    monkeypatch.setattr(transformers_backend, "generate", generate)
    expected = KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else InferenceError
    with pytest.raises(expected):
        infer(options)
    metadata = json.loads((options.output / "metadata.json").read_text())
    assert metadata["status"] == ("interrupted" if expected is KeyboardInterrupt else "failed")
    assert metadata["error"]["type"] == type(error).__name__
    assert (options.output / "input.png").is_file()
    assert not (options.output / "output.txt").exists()


@pytest.mark.parametrize("answer_ids, reason", [([7, 99], "eos"), ([7, 8], "length")])
def test_backend_decodes_only_answer_and_prioritizes_eos(options, monkeypatch, answer_ids, reason):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import BatchFeature

    calls = {}

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            calls["template"] = kwargs
            return "prompt"

        def __call__(self, **kwargs):
            calls["processor"] = kwargs
            return BatchFeature(
                {
                    "input_ids": torch.tensor([[1, 2, 3]]),
                    "image_grid_thw": torch.tensor([[1, 14, 14]]),
                }
            )

        def decode(self, ids, **kwargs):
            calls["decoded"] = ids
            return "answer"

    class Model:
        generation_config = SimpleNamespace(eos_token_id=[99], bos_token_id=99, pad_token_id=99)

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls["generation"] = kwargs["generation_config"]
            return torch.tensor([[1, 2, 3, *answer_ids]])

    def load_processor(path, **kwargs):
        calls["processor_load_count"] = calls.get("processor_load_count", 0) + 1
        calls["processor_load"] = kwargs
        return Processor()

    def load_model(path, **kwargs):
        calls["model_load_count"] = calls.get("model_load_count", 0) + 1
        calls["model_load"] = kwargs
        return Model()

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", load_processor)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", load_model)
    generator = transformers_backend.TransformersGenerator()
    _, metadata = generator(Image.new("RGB", (100, 100)), "transcribe", Path("unused"), replace(options, device="cpu"))
    assert calls["decoded"] == answer_ids
    assert metadata["finish_reason"] == reason
    assert metadata["input_tokens"] == 3
    assert metadata["output_tokens"] == 2
    assert calls["generation"].do_sample is False
    assert calls["template"]["enable_thinking"] is False
    assert calls["processor"]["images_kwargs"]["max_pixels"] == options.max_pixels
    assert calls["model_load"]["local_files_only"] is True
    assert calls["processor_load"]["trust_remote_code"] is False
    generator(Image.new("RGB", (100, 100)), "another prompt", Path("unused"), replace(options, device="cpu"))
    assert calls["processor_load_count"] == calls["model_load_count"] == 1


def test_checkpoint_prompt_fallback_and_task_output(options, monkeypatch):
    """完整 checkpoint 无 prompts 时沿用基座任务模板，权重变化改变身份。"""
    from ocrmd.resources import select_model

    root = options.output.parent
    checkpoint = root / "checkpoint-10"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type": "qwen3_5"}')
    (checkpoint / "model.safetensors").write_bytes(b"first")
    assert select_model(root, checkpoint, fallback_prompts=False).directory == checkpoint
    (options.model.directory / "prompts/formula_recognition.txt").write_text("formula")
    (root / "lock.json").write_text(
        json.dumps(
            {
                "schema_version": 4,
                "resources": {
                    "ovisocr3": {
                        "platform": "hf",
                        "kind": "model",
                        "strategy": "snapshot",
                        "status": "ready",
                        "repo_id": "ATH-MaaS/OvisOCR3",
                        "resolved_revision": "a" * 40,
                        "local_path": "model",
                        "files": [{"path": "config.json", "size": None}],
                    }
                },
            }
        )
    )
    model = select_model(root, checkpoint)
    assert model.prompt_directory == options.model.directory
    (checkpoint / "model.safetensors").write_bytes(b"second")
    assert select_model(root, checkpoint).revision != model.revision
    monkeypatch.setattr(pipeline, "version", lambda _: "test")

    def generate(image, prompt, model_path, settings):
        assert model_path == checkpoint
        assert prompt == "formula"
        return "x^2", {"finish_reason": "eos", "timings_seconds": {}}

    result = infer(replace(options, model=model, task="公式识别"), generator=generate)
    assert result.status == "complete"
    assert (result.output / "output.txt").read_text() == "x^2"
    assert not (result.output / "output.md").exists()
