"""按模型和设备复用从零训练的行识别网络。"""

from time import perf_counter

from ocrmd_inference.transformers_backend import _resolve_device


class HybridGenerator:
    """对单行图贪心生成，不向解码器传入任务指令。"""

    def __init__(self):
        self.key = None

    def __call__(self, image, prompt, model_path, settings):
        import torch

        from ocrmd_models import batch_images, line_tensor, load_checkpoint
        from ocrmd_models.model import MAX_TOKENS

        started = perf_counter()
        device = _resolve_device(settings.device, torch)
        key = (model_path, device)
        if key != self.key:
            self.model, self.tokenizer = load_checkpoint(model_path, device)
            self.key = key
        images, lengths = batch_images([line_tensor(image)])
        ((ids, ended),) = self.model.predict(images.to(device), lengths.to(device), settings.max_new_tokens)
        return self.tokenizer.decode(ids), {
            "finish_reason": "eos" if ended else "length",
            "generated_tokens": len(ids) + int(ended),
            "effective_max_new_tokens": min(settings.max_new_tokens, MAX_TOKENS),
            "device": device,
            "dtype": "torch.float32",
            "timings_seconds": {"generate": perf_counter() - started},
        }
