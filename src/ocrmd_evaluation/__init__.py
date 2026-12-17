"""固定样本上的批量推理、序列编辑距离与可追溯报告。"""

from ocrmd_evaluation.benchmark import BENCHMARK_TASKS, BenchmarkOptions, evaluate
from ocrmd_evaluation.dataset import EvaluationError, Sample, load_samples
from ocrmd_evaluation.rescore import rescore

__all__ = ["BENCHMARK_TASKS", "BenchmarkOptions", "EvaluationError", "Sample", "evaluate", "load_samples", "rescore"]
