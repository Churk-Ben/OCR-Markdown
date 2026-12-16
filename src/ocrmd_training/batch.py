"""适配 allenai/olmocr 的 QwenDataCollator，处理变长 OvisOCR3 行图与回答。

来源为 Apache-2.0 的 olmocr/train/train.py，提交 f7cfe4c22098b154c76b6ec950d1c0a464eecf8d。
"""

from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from ocrmd_data import DataError, Line
from ocrmd_inference.transformers_backend import generation_prefix


class LineCollator:
    """按样本顺序拼接图像 patch，文本右填充，仅监督原文和结束符。"""

    def __init__(self, processor, root: Path, prompt: str, eos_ids: list[int], max_length: int):
        self.processor = processor
        self.root = root
        self.prefix = generation_prefix(processor, prompt)
        self.max_length = max_length
        tokenizer = processor.tokenizer
        self.pad = tokenizer.pad_token_id
        self.end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self.pad is None or self.end not in eos_ids:
            raise DataError("OvisOCR3 填充或回答结束标记无效")
        self.special_ids = set(tokenizer.all_special_ids)

    def __call__(self, lines: list[Line]) -> dict[str, torch.Tensor]:
        images, texts, targets = [], [], []
        for line in lines:
            with Image.open(self.root / line.name) as image:
                images.append(image.convert("RGB"))
            ids = self.processor.tokenizer.encode(line.text, add_special_tokens=False)
            if not ids or self.special_ids.intersection(ids):
                raise DataError(f"转录为空或包含模型特殊标记：{line.name}")
            targets.append(torch.tensor([*ids, self.end]))
            texts.append(self.prefix + line.text + "<|im_end|>")
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            images_kwargs={"min_pixels": 448 * 448, "max_pixels": 2880 * 2880},
        )
        # processor 决定视觉 token 的展开数量，逐行核对回答与实际编码的后缀。
        tokens, types, labels = [], [], []
        for i, target in enumerate(targets):
            valid = inputs["attention_mask"][i].bool()
            ids = inputs["input_ids"][i][valid]
            if len(ids) > self.max_length:
                raise DataError(f"{lines[i].name} 共 {len(ids)} token，超出上限 {self.max_length}")
            if len(ids) <= len(target) or not torch.equal(ids[-len(target) :], target):
                raise DataError(f"回答与聊天模板的 token 边界不一致：{lines[i].name}")
            tokens.append(ids)
            types.append(inputs["mm_token_type_ids"][i][valid])
            label = torch.full_like(ids, -100)
            label[-len(target) :] = target
            labels.append(label)
        return {
            "input_ids": pad_sequence(tokens, batch_first=True, padding_value=self.pad),
            "attention_mask": pad_sequence([torch.ones_like(ids) for ids in tokens], batch_first=True),
            "mm_token_type_ids": pad_sequence(types, batch_first=True),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
        }


def answer_loss(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int]:
    """只计算回答前一位置的词表投影，按有效 token 累加因果交叉熵。"""
    inputs = dict(batch)
    labels = inputs.pop("labels")[:, 1:]
    positions = (labels != -100).any(dim=0).nonzero(as_tuple=True)[0]
    targets = labels.index_select(1, positions)
    logits = model(**inputs, use_cache=False, logits_to_keep=positions).logits
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction="sum")
    return loss, int((targets != -100).sum())
