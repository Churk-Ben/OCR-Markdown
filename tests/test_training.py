"""用不同回答起点的变长样本，核对稀疏词表投影的损失及反向梯度。"""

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
