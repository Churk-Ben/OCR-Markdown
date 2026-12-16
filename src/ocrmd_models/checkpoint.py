"""独立保存与重载行识别模型和字符表。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_model, save_model
from tokenizers import Tokenizer

from ocrmd_models.model import MODEL_TYPE, HybridOCR
from ocrmd_models.tokenizer import SPECIAL


def save_checkpoint(directory: Path, model: HybridOCR, tokenizer: Tokenizer) -> None:
    """只发布完整目录，拒绝覆盖已有模型。"""
    config = {"model_type": MODEL_TYPE, "version": 1, "vocab_size": tokenizer.get_vocab_size()}
    if config["vocab_size"] != model.embedding.num_embeddings:
        raise ValueError("字符表与模型输出维度不符")
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / "model"
        staging.mkdir()
        (staging / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        tokenizer.save(str(staging / "tokenizer.json"))
        save_model(model, str(staging / "model.safetensors"))
        staging.rename(directory)


def load_checkpoint(directory: Path, device: str = "cpu") -> tuple[HybridOCR, Tokenizer]:
    """只读取本地字符表、配置和 safetensors 权重。"""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config["model_type"] != MODEL_TYPE or config["version"] != 1:
        raise ValueError("不支持的混合网络模型格式")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    if tokenizer.get_vocab_size() != config["vocab_size"] or any(
        tokenizer.id_to_token(i) != token for i, token in enumerate(SPECIAL)
    ):
        raise ValueError("模型字符表无效")
    model = HybridOCR(config["vocab_size"])
    load_model(model, str(directory / "model.safetensors"))
    return model.to(device).eval(), tokenizer
