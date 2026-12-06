"""单张图片的 OvisOCR3 推理、任务识别与结果保存。"""

from ocrmd_inference.pipeline import InferenceError, InferenceOptions, InferenceResult, ModelSpec, infer
from ocrmd_inference.recognition import DEFAULT_TASK, TASKS, OcrOptions, OcrResult, recognize

__all__ = [
    "DEFAULT_TASK",
    "TASKS",
    "InferenceError",
    "InferenceOptions",
    "InferenceResult",
    "ModelSpec",
    "OcrOptions",
    "OcrResult",
    "infer",
    "recognize",
]
