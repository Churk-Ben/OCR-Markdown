"""选择评测资源并执行固定协议的批量推理。"""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ocrmd.command import Argument, Command, positive_int
from ocrmd.resources import model_from_workspace, select_model
from ocrmd_bootstrap import InitError, dataset_record, load_manifest
from ocrmd_evaluation import BenchmarkOptions, EvaluationError, evaluate
from ocrmd_inference import DEFAULT_TASK, InferenceError
from ocrmd_inference.tasks import MARKDOWN_TASKS
from ocrmd_utils import get_logger, resolve_within

logger = get_logger("cli.benchmark")


def run(args: argparse.Namespace) -> int:
    """0 表示所有样本完整完成，3 表示存在失败或部分结果，1 表示运行失败。"""
    if args.baseline == (args.model is not None):
        logger.error("必须且只能选择 --baseline 或 --model")
        return 2
    workspace = args.workspace.expanduser().resolve()
    output = args.output or workspace / "benchmarks" / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    try:
        model = select_model(workspace, args.model, baseline=args.baseline, fallback_prompts=False)
        dataset = args.dataset
        if dataset is None:
            record = dataset_record(load_manifest(workspace), "omnidocbench")
            if record.get("status") != "ready":
                raise EvaluationError("数据集尚未就绪，请执行 ocrmd sync --resources omnidocbench 或指定 --dataset")
            dataset = resolve_within(workspace, record["local_path"])
        prompt = args.prompt
        if prompt is None and args.task == "文档转 Markdown":
            base = model_from_workspace(workspace, baseline=True)
            prompt = base.directory / "prompts/document_markdown.txt"
        report = evaluate(
            BenchmarkOptions(
                model=model,
                dataset=dataset,
                output=output,
                prompt_path=prompt,
                task=args.task,
                baseline=args.baseline,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                limit=args.limit,
                compare_to=args.compare_to,
            )
        )
    except (EvaluationError, InferenceError, InitError, OSError, ValueError, KeyError, TypeError) as exc:
        logger.error("评测失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("评测已中断；已有记录保留在 %s", output)
        return 130
    summary = report["summary"]
    print(
        f"序列 CER：{summary['sequence_cer']:.4f}；平均归一化编辑距离："
        f"{summary['mean_normalized_edit_distance']:.4f}；完整完成率：{summary['completion_rate']:.1%}"
    )
    print(f"项目序列指标，非 OmniDocBench 官方总分。报告：{output / 'report.json'}")
    return 0 if summary["complete"] == summary["samples"] else 3


BENCHMARK_COMMAND = Command(
    name="benchmark",
    help="选择模型批量评测 Markdown 字符序列，保存逐页结果与报告（非官方总分）",
    handler=run,
    arguments=(
        Argument(("--baseline",), {"action": "store_true", "help": "使用初始化的原始 OvisOCR3；与 --model 互斥"}),
        Argument(("--model",), {"type": Path, "help": "完整本地模型或 checkpoint；与 --baseline 二选一"}),
        Argument(("--dataset",), {"type": Path, "help": "OmniDocBench 目录或参考 Markdown JSONL 清单"}),
        Argument(("--prompt",), {"type": Path, "help": "固定 Markdown 提示词文件；优先于所选任务提示词"}),
        Argument(
            ("--task",), {"choices": MARKDOWN_TASKS, "default": DEFAULT_TASK, "help": f"评测任务，默认{DEFAULT_TASK}"}
        ),
        Argument(("--limit",), {"type": positive_int, "help": "按图片路径排序后取前 N 页；仅用于小规模验证"}),
        Argument(("--compare-to",), {"type": Path, "help": "已完成的 report.json；只比较协议完全相同的报告"}),
        Argument(("-o", "--output"), {"type": Path, "help": "新结果目录；默认在资源目录的 benchmarks 下创建"}),
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "初始化资源目录"}),
        Argument(
            ("--device",),
            {"choices": ("auto", "cpu", "cuda", "mps"), "default": "auto", "help": "auto 依次选择 CUDA、MPS、CPU"},
        ),
        Argument(("--max-new-tokens",), {"type": positive_int, "default": 4096, "help": "生成 token 上限"}),
        Argument(("--min-pixels",), {"type": positive_int, "default": 448 * 448, "help": "处理器最小像素预算"}),
        Argument(("--max-pixels",), {"type": positive_int, "default": 2880 * 2880, "help": "处理器最大像素预算"}),
    ),
)
