"""使用 Transformers 离线加载 OvisOCR3 并执行确定性生成。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

from ocrmd_inference.pipeline import InferenceError

if TYPE_CHECKING:
    import torch


class GenerationSettings(Protocol):
    """生成所需设备、长度与图像预算，由调用方显式提供。"""

    device: str
    max_new_tokens: int
    min_pixels: int
    max_pixels: int


def _resolve_device(requested: str, torch) -> str:
    """解析 auto 的设备优先级，并拒绝当前环境不可用的显式设备。"""
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise InferenceError("请求了 CUDA，但当前 PyTorch 环境没有可用的 CUDA 设备")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise InferenceError("请求了 MPS，但当前 PyTorch 环境没有可用的 MPS 设备")
    return requested


def _select_dtype(device: str, torch) -> torch.dtype:
    """在支持 bfloat16 的加速设备上使用该精度，其余使用 float32。"""
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device == "mps" and torch.backends.mps.is_macos_or_newer(14, 0):
        return torch.bfloat16
    return torch.float32


def generation_prefix(processor, prompt: str) -> str:
    """训练与生成共用的图文顺序及非思考回答前缀。"""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


class TransformersGenerator:
    """在一次批量运行内复用模型与 processor，不共享跨运行全局缓存。"""

    def __init__(self):
        self.key = None
        self.processor = None
        self.model = None

    def __call__(self, image, prompt: str, model_path: Path, settings: GenerationSettings) -> tuple[str, dict]:
        """仅解码回答 token，以结束 token 和生成预算区分完成与截断。"""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        started = perf_counter()
        device = _resolve_device(settings.device, torch)
        dtype = _select_dtype(device, torch)
        key = (model_path.resolve(), device)
        if self.key != key:
            self.processor = AutoProcessor.from_pretrained(
                str(model_path), local_files_only=True, trust_remote_code=False
            )
            self.model = (
                AutoModelForImageTextToText.from_pretrained(
                    str(model_path),
                    local_files_only=True,
                    trust_remote_code=False,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
                .to(device)
                .eval()
            )
            self.key = key
        return generate_loaded(self.model, self.processor, image, prompt, settings, started=started)


def generate_loaded(model, processor, image, prompt: str, settings: GenerationSettings, *, started=None):
    """对已加载的基座或训练中的适配模型执行同一贪心生成协议。"""
    import torch
    from transformers import GenerationConfig

    started = perf_counter() if started is None else started
    device = _resolve_device(settings.device, torch)
    dtype = _select_dtype(device, torch)
    formatted = generation_prefix(processor, prompt)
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
        "device_name": torch.cuda.get_device_name() if device == "cuda" else device,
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


def generate(image, prompt: str, model_path: Path, settings: GenerationSettings) -> tuple[str, dict]:
    """使用独立模型实例执行一次生成。"""
    return TransformersGenerator()(image, prompt, model_path, settings)
