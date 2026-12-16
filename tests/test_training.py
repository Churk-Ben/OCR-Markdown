"""核对回答投影的损失与梯度，以及中断恢复后的更新序列。"""

from types import SimpleNamespace

import pytest


def test_answer_projection_matches_full_causal_loss_and_gradients():
    torch = pytest.importorskip("torch")
    from ocrmd_training.batch import answer_loss

    labels = torch.tensor([[-100, -100, 1, 2, -100, -100, -100], [-100, -100, -100, -100, -100, 3, 2]])
    logits = torch.linspace(-1, 1, 2 * 7 * 4).reshape(2, 7, 4).requires_grad_()

    def model(*, use_cache, logits_to_keep):
        assert not use_cache
        assert logits_to_keep.tolist() == [1, 2, 4, 5]
        return SimpleNamespace(logits=logits[:, logits_to_keep])

    total, count = answer_loss(model, {"labels": labels})
    assert count == 4
    expected = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 4), labels[:, 1:].reshape(-1))
    torch.testing.assert_close(total / count, expected)
    actual_grad = torch.autograd.grad(total / count, logits)[0]
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize("stop_at", [1, 2, 3, 5])
def test_resume_matches_uninterrupted_updates(tmp_path, monkeypatch, stop_at):
    """在轮中、验证前和验证后中断，核对随机采样、尾批、调度、选模和早停。"""
    import random
    from dataclasses import replace

    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from ocrmd_inference import ModelSpec
    from ocrmd_training import TrainOptions, train, trainer

    class TinyModel(torch.nn.Module):
        generation_config = SimpleNamespace(eos_token_id=[2])

        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(0.03))

        def save_pretrained(self, directory, **kwargs):
            directory.mkdir()
            (directory / "adapter_model.safetensors").touch()

    def load_lines(dataset, prepared, split):
        return [SimpleNamespace(name=f"{split}{i}") for i in range(5)], split

    def collate(lines):
        return {"input_ids": torch.tensor([int(line.name[-1]) + 1 for line in lines])}

    def loss(model, batch):
        x = batch["input_ids"]
        return (model.value * x - torch.rand(()) * random.random()).square().sum(), len(x)

    def validate(*args):
        return {
            "dataset": {"manifest_sha256": "validation"},
            "protocol_sha256": "fixed",
            "summary": {"sequence_cer": 0.1},
        }

    monkeypatch.setattr(trainer, "load_prepared", load_lines)
    monkeypatch.setattr(trainer.AutoProcessor, "from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer, "load_base", lambda *args: TinyModel())
    monkeypatch.setattr(trainer, "prepare_lora_model", lambda m, opts: (m, dict(m.named_parameters())))
    monkeypatch.setattr(trainer, "LineCollator", lambda *args: collate)
    monkeypatch.setattr(trainer, "answer_loss", loss)
    monkeypatch.setattr(trainer, "_validate", validate)
    monkeypatch.setattr(trainer, "export_merged", lambda base, adapter, output: output.mkdir())
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/plain_ocr.txt").write_text("识别", encoding="utf-8")
    (tmp_path / "chat_template.jinja").touch()
    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    options = TrainOptions(
        ModelSpec(tmp_path, "model", "revision"),
        tmp_path,
        tmp_path,
        full,
        device="cpu",
        batch_size=2,
        accumulation_steps=2,
        epochs=4,
        patience=1,
        keep_checkpoints=1,
    )
    train(options)
    options = replace(options, output=interrupted)
    save = trainer.save_snapshot
    saves = 0

    def interrupt(*args):
        nonlocal saves
        save(*args)
        saves += 1
        if saves == stop_at:
            raise KeyboardInterrupt

    with monkeypatch.context() as context:
        context.setattr(trainer, "save_snapshot", interrupt)
        with pytest.raises(KeyboardInterrupt):
            train(options)
    log = interrupted / "steps.jsonl"
    with log.open("ab") as stream:
        stream.write(b'{"step":')
    with pytest.raises(ValueError):
        train(replace(options, rank=8), resume=True)
    assert log.read_bytes().endswith(b'{"step":')
    result = train(options, resume=True)
    assert (result["step"], result["samples_seen"], result["early_stopped"]) == (4, 10, True)
    assert result["best_checkpoint"] == "checkpoint-2"
    assert (interrupted / "checkpoint-2/adapter_model.safetensors").is_file()
    assert not (interrupted / "checkpoint-4/adapter_model.safetensors").exists()
    assert log.read_bytes() == (full / "steps.jsonl").read_bytes()
    weights = [torch.load(path / "resume.pt", weights_only=True)["weights"]["value"] for path in (full, interrupted)]
    assert torch.equal(*weights)
