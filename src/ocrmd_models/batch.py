"""行图等比缩放、右侧补白，以及双头共用的训练标签。"""

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from ocrmd_models.tokenizer import BOS, EOS, PAD

HEIGHT = 48
STRIDE = 8
MAX_WIDTH = 4096


def line_tensor(image: Image.Image) -> torch.Tensor:
    """白底映射为零，返回 [高度, 宽度] 的灰度行图。"""
    width = max(1, round(image.width * HEIGHT / image.height))
    if width > MAX_WIDTH:
        raise ValueError(f"缩放后行宽超过 {MAX_WIDTH} 像素，请拆分长行")
    gray = image.convert("L").resize((width, HEIGHT), Image.Resampling.BILINEAR)
    pixels = torch.frombuffer(bytearray(gray.tobytes()), dtype=torch.uint8)
    return 1 - pixels.view(HEIGHT, width).float() / 255


def batch_images(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 [批量, 1, 高, 宽] 与各行有效的编码时间步数。"""
    lengths = torch.tensor([(row.size(1) + STRIDE - 1) // STRIDE for row in rows])
    images = pad_sequence([row.T for row in rows], batch_first=True).transpose(1, 2)
    images = torch.nn.functional.pad(images, (0, -images.size(-1) % STRIDE))
    return images.unsqueeze(1), lengths


def batch_labels(labels: list[list[int]], lengths: torch.Tensor) -> torch.Tensor:
    """相邻重复字符间至少要有一个 CTC 空白时间步。"""
    targets = []
    for ids, steps in zip(labels, lengths.tolist(), strict=True):
        required = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
        if not ids or required > steps:
            raise ValueError(f"字符序列为空或 CTC 无法对齐，至少需要 {required} 步，实际 {steps} 步")
        targets.append(torch.tensor([BOS, *ids, EOS]))
    return pad_sequence(targets, batch_first=True, padding_value=PAD)
