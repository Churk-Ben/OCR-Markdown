"""检查双头监督、因果约束和变长行对齐。"""

import pytest


def test_hybrid_alignment_and_gradients():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from ocrmd_models import HybridOCR, batch_images, batch_labels, build_tokenizer

    texts = ["人人 A", "a"]
    tokenizer = build_tokenizer(texts)
    ids = [tokenizer.encode(text).ids for text in texts]
    assert [tokenizer.decode(row) for row in ids] == texts
    with pytest.raises(ValueError):
        batch_labels(ids[:1], torch.tensor([4]))

    rows = [torch.ones(48, 51), torch.ones(48, 17)]
    images, lengths = batch_images(rows)
    targets = batch_labels(ids, lengths)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = HybridOCR(tokenizer.get_vocab_size()).eval()
    loss, ctc, attention = model(images, lengths, targets)
    torch.testing.assert_close(loss, 0.3 * ctc + 0.7 * attention)
    loss.backward()
    for layer in (model.backbone.project[0], model.ctc, model.attention):
        norm = layer.weight.grad.norm()
        assert torch.isfinite(norm) and norm > 0

    with torch.no_grad():
        memory, padding = model.encode(images, lengths)
        single, _ = model.encode(*batch_images(rows[1:]))
        torch.testing.assert_close(single[0], memory[1, :3], atol=1e-5, rtol=1e-4)
        prefix = model.decode(memory, padding, targets[:, :2])
        full = model.decode(memory, padding, targets[:, :-1])
        torch.testing.assert_close(prefix, full[:, :2], atol=1e-5, rtol=1e-4)
