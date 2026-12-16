"""适配 allenai/olmocr 的 prepare_lora_model 与 merge_lora_adapter_checkpoint。

来源为 Apache-2.0 的 olmocr/train/{train,prepare_checkpoint}.py，
提交 f7cfe4c22098b154c76b6ec950d1c0a464eecf8d。仅使用本地 Qwen3.5 权重和处理器。
"""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText

from ocrmd_training import TrainOptions


def load_base(directory: Path, dtype: torch.dtype):
    """用与推理一致的 Transformers 架构和注意力实现加载模型。"""
    model = AutoModelForImageTextToText.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, dtype=dtype, attn_implementation="sdpa"
    )
    if model.config.model_type != "qwen3_5":
        raise ValueError("训练仅支持 OvisOCR3 的 qwen3_5 架构")
    return model


def prepare_lora_model(model, options: TrainOptions):
    """限定语言模型的注意力投影层，冻结视觉编码器、连接层和基座。"""
    targets = []
    for i, layer_type in enumerate(model.config.text_config.layer_types):
        prefix = f"model.language_model.layers.{i}."
        if layer_type == "linear_attention":
            names = ("linear_attn.in_proj_qkv", "linear_attn.out_proj")
        elif layer_type == "full_attention":
            names = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
        else:
            raise ValueError(f"未知注意力层：{layer_type}")
        for name in names:
            if not isinstance(model.get_submodule(prefix + name), torch.nn.Linear):
                raise ValueError(f"LoRA 目标不是线性层：{prefix}{name}")
            targets.append(prefix + name)
    lora_config = LoraConfig(
        r=options.rank,
        lora_alpha=options.alpha,
        lora_dropout=0.0,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if len(trainable) != 2 * len(targets) or not trainable or any(".lora_" not in name for name in trainable):
        raise ValueError("可训练参数与预期的 LoRA 投影层不一致")
    return model, trainable


def export_merged(base: Path, adapter: Path, output: Path) -> None:
    """在 CPU 上用原始基座重载最佳适配器，完整保存后才发布模型目录。"""
    model = load_base(base, torch.float32)
    adapted = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    merged = adapted.merge_and_unload(safe_merge=True)
    # 贪心解码不使用采样温度，Transformers 严格校验禁止同时指定 temperature=0。
    if not merged.generation_config.do_sample:
        merged.generation_config.temperature = None
    with TemporaryDirectory(dir=output.parent) as directory:
        staging = Path(directory) / "merged"
        merged.save_pretrained(staging)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "LICENSE",
        ):
            if (base / name).is_file():
                shutil.copyfile(base / name, staging / name)
        shutil.copytree(base / "prompts", staging / "prompts")
        staging.rename(output)
