"""共享视觉特征的 CTC 和自回归字符识别模型。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ocrmd_models.backbone import MiniResNet
from ocrmd_models.batch import MAX_WIDTH, STRIDE
from ocrmd_models.tokenizer import BOS, EOS, PAD

MODEL_TYPE = "ocrmd_hybrid"
MAX_TOKENS = 128


def _positions(length: int, dim: int) -> torch.Tensor:
    angle = torch.arange(length)[:, None] * torch.exp(torch.arange(0, dim, 2) * (-math.log(10000) / dim))
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)


class HybridOCR(nn.Module):
    """随机初始化的行识别网络，输入张量和有效长度须位于同一设备。"""

    def __init__(self, vocab_size: int):
        super().__init__()
        dim = 256
        self.backbone = MiniResNet(dim)
        self.register_buffer("positions", _positions(MAX_WIDTH // STRIDE, dim), persistent=False)
        params = dict(d_model=dim, nhead=8, dim_feedforward=1024, dropout=0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**params), 4, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**params), 3)
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.ctc = nn.Linear(dim, vocab_size)
        self.attention = nn.Linear(dim, vocab_size)
        for stack in (self.encoder, self.decoder):
            for parameter in stack.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    def encode(self, images, lengths):
        sequence = self.backbone(images, lengths)
        width = sequence.size(1)
        padding = torch.arange(width, device=images.device) >= lengths[:, None]
        memory = self.encoder(sequence + self.positions[:width], src_key_padding_mask=padding)
        return memory, padding

    def decode(self, memory, padding, prefix):
        size = prefix.size(1)
        causal = torch.ones(size, size, device=prefix.device, dtype=torch.bool).triu(1)
        hidden = self.decoder(
            self.embedding(prefix) + self.positions[:size],
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=prefix.eq(PAD),
            memory_key_padding_mask=padding,
        )
        logits = self.attention(hidden)
        logits[..., :EOS] = -torch.inf
        return logits

    def forward(self, images, lengths, targets):
        """教师强制输入前缀，CTC 监督只覆盖原文字符。"""
        if targets.size(1) - 1 > MAX_TOKENS:
            raise ValueError(f"标注含结束符超过 {MAX_TOKENS} 个字符")
        memory, padding = self.encode(images, lengths)
        logits = self.decode(memory, padding, targets[:, :-1])
        att_loss = F.cross_entropy(logits.flatten(0, 1), targets[:, 1:].flatten(), ignore_index=PAD)
        ctc_logits = self._ctc_logits(memory)
        ctc_loss = F.ctc_loss(
            ctc_logits.log_softmax(-1).transpose(0, 1),
            targets[:, 1:-1].contiguous(),
            lengths,
            targets.ne(PAD).sum(1) - 2,
            blank=PAD,
        )
        return 0.3 * ctc_loss + 0.7 * att_loss, ctc_loss, att_loss

    def _ctc_logits(self, memory):
        logits = self.ctc(memory).float()
        logits[..., BOS : EOS + 1] = torch.finfo(torch.float32).min
        return logits

    @torch.inference_mode()
    def predict_ctc(self, images, lengths) -> list[list[int]]:
        """仅解码辅助头，先合并连续重复编号，再移除空白。"""
        memory, _ = self.encode(images, lengths)
        paths = self._ctc_logits(memory).argmax(-1)
        result = []
        for path, length in zip(paths, lengths.tolist(), strict=True):
            ids = path[:length].unique_consecutive()
            result.append(ids[ids != PAD].tolist())
        return result

    @torch.inference_mode()
    def predict(self, images, lengths, max_tokens: int = MAX_TOKENS) -> list[tuple[list[int], bool]]:
        """贪心解码，逐行返回字符编号和是否生成结束符。"""
        if max_tokens < 1:
            raise ValueError("生成预算必须为正")
        memory, padding = self.encode(images, lengths)
        ids = torch.full((len(images), 1), BOS, device=images.device)
        finished = torch.zeros(len(images), device=images.device, dtype=torch.bool)
        for _ in range(min(max_tokens, MAX_TOKENS)):
            token = self.decode(memory, padding, ids)[:, -1].argmax(-1)
            ids = torch.cat((ids, token[:, None]), dim=1)
            finished |= token.eq(EOS)
            if finished.all():
                break
        return [(row[: row.index(EOS)], True) if EOS in row else (row, False) for row in ids[:, 1:].tolist()]
