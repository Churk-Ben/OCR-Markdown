"""固定样本上的批量推理、序列编辑距离与可追溯报告。"""

from ocrmd_evaluation.benchmark import BenchmarkOptions, evaluate
from ocrmd_evaluation.dataset import EvaluationError, Sample, load_samples

__all__ = ["BenchmarkOptions", "EvaluationError", "Sample", "evaluate", "load_samples"]
