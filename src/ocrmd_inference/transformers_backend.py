"""使用 Transformers 离线加载 OvisOCR3 并执行确定性生成。"""

from pathlib import Path
from time import perf_counter
from typing import Protocol

from ocrmd_inference.pipeline import InferenceError


class GenerationSettings(Protocol):
    """生成所需设备、长度与图像预算，由调用方显式提供。"""

    device: str
    max_new_tokens: int
    min_pixels: int
    max_pixels: int


def generate(image, prompt: str, model_path: Path, settings: GenerationSettings) -> tuple[str, dict]:
    """仅解码回答 token，以结束 token 和生成预算区分完成与截断。"""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    started = perf_counter()
    device = "cuda" if settings.device == "auto" and torch.cuda.is_available() else settings.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise InferenceError("请求了 CUDA，但当前 PyTorch 环境没有可用的 CUDA 设备")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False, dtype=dtype, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    formatted = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(
        text=[formatted],
        images=[image],
        return_tensors="pt",
        images_kwargs={"min_pixels": settings.min_pixels, "max_pixels": settings.max_pixels},
    ).to(device)
    input_tokens = inputs["input_ids"].shape[1]
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    if not eos_ids:
        raise InferenceError("模型缺少生成结束 token 配置")
    generation_config = GenerationConfig(
        max_new_tokens=settings.max_new_tokens,
        do_sample=False,
        use_cache=True,
        eos_token_id=eos_ids,
        pad_token_id=model.generation_config.pad_token_id,
        bos_token_id=model.generation_config.bos_token_id,
    )
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    loaded = perf_counter()
    with torch.inference_mode():
        sequences = model.generate(**inputs, generation_config=generation_config)
    if device == "cuda":
        torch.cuda.synchronize()
    generated = perf_counter()
    answer_ids = sequences[0, input_tokens:].tolist()
    text = processor.decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    finish_reason = (
        "eos"
        if answer_ids and answer_ids[-1] in eos_ids
        else ("length" if len(answer_ids) >= settings.max_new_tokens else "unknown")
    )
    return text, {
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "dtype": str(dtype),
        "backend": "transformers",
        "attention_implementation": "sdpa",
        "input_tokens": input_tokens,
        "output_tokens": len(answer_ids),
        "image_grid_thw": inputs["image_grid_thw"].tolist(),
        "finish_reason": finish_reason,
        "eos_token_ids": eos_ids,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "timings_seconds": {"load_and_preprocess": loaded - started, "generate": generated - loaded},
    }
