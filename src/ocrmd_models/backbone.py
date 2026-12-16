"""保留横向顺序的轻量残差卷积网络。"""

import torch
from torch import nn

from ocrmd_models.batch import HEIGHT


class ResidualStage(nn.Module):
    """下采样后提取局部笔画，卷积前后屏蔽右侧补齐区域。"""

    def __init__(self, inputs: int, channels: int, stride: int):
        super().__init__()
        self.down = nn.Conv2d(inputs, channels, 3, stride=(2, stride), padding=1, bias=False)
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )

    def forward(self, x, widths):
        x = self.down(x)
        mask = torch.arange(x.size(-1), device=x.device) < widths[:, None]
        mask = mask[:, None, None, :]
        x = x * mask
        return nn.functional.gelu(x + self.residual(x)) * mask


class MiniResNet(nn.Module):
    """高度降为 3，按列投影到 Transformer 隐藏空间。"""

    def __init__(self, dim: int):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                ResidualStage(1, 32, 2),
                ResidualStage(32, 64, 2),
                ResidualStage(64, 128, 2),
                ResidualStage(128, 256, 1),
            ]
        )
        self.project = nn.Sequential(nn.Linear(256 * (HEIGHT // 16), dim), nn.LayerNorm(dim))

    def forward(self, images, lengths):
        x = images
        for stage, scale in zip(self.stages, (4, 2, 1, 1), strict=True):
            x = stage(x, lengths * scale)
        return self.project(x.flatten(1, 2).transpose(1, 2))
