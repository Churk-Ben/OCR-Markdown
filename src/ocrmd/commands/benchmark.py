"""选择评测资源并执行固定协议的批量推理。"""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ocrmd.command import Argument, Command, positive_int
from ocrmd.resources import dataset_from_workspace, model_from_workspace, select_model
from ocrmd_bootstrap import InitError
from ocrmd_evaluation import BENCHMARK_TASKS, BenchmarkOptions, EvaluationError, evaluate
from ocrmd_inference import DEFAULT_TASK, TASKS, InferenceError
from ocrmd_inference.tasks import project_prompt_path
from ocrmd_utils import get_logger

logger = get_logger("cli.benchmark")


def print_summary(summary: dict) -> None:
    """展示严格评分和适用于当前任务的辅助指标。"""
    print(
        f"样本数：{summary['samples']}；严格 CER：{summary['sequence_cer']:.4%}；"
        f"完全匹配率：{summary['exact_match_rate']:.2%}；平均归一化编辑距离："
        f"{summary['mean_normalized_edit_distance']:.4f}；完整完成率：{summary['completion_rate']:.1%}"
    )
    if "weighted_cer" in summary:
        rate = summary["punctuation_error_rate"]
        punctuation = f"{rate:.2%}" if rate is not None else "无参考标点"
        print(
            f"加权 CER：{summary['weighted_cer']:.4%}；标点错误率：{punctuation}"
            f"（{summary['punctuation_edits']} 次编辑，{summary['reference_punctuation']} 个参考标点）"
        )


def run(args: argparse.Namespace) -> int:
    """0 表示所有样本完整完成，3 表示存在失败或部分结果，1 表示运行失败。"""
    if args.baseline == (args.model is not None):
        logger.error("必须且只能选择 --baseline 或 --model")
        return 2
    workspace = args.workspace.expanduser().resolve()
    output = args.output or workspace / "benchmarks" / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    try:
        model = select_model(workspace, args.model, baseline=args.baseline, fallback_prompts=False)
        dataset = args.dataset or ("casia" if args.task == "文字识别" else "omnidocbench")
        if dataset in {"casia", "omnidocbench"}:
            dataset = dataset_from_workspace(workspace, dataset)
        else:
            dataset = Path(dataset)
        prompt = args.prompt
        if prompt is None and model.model_type != "ocrmd_hybrid" and project_prompt_path(args.task) is None:
            base = model if args.baseline else model_from_workspace(workspace, baseline=True)
            prompt = base.directory / "prompts" / f"{TASKS[args.task]}.txt"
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
                seed=args.seed,
                validation=args.validation,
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
    print_summary(summary)
    if args.compare_to and "weighted_cer" in summary and "weighted_cer_delta" not in report["comparison"]:
        print("对照报告缺少同版本加权评分，仅比较严格指标。可用 rescore 重算对照报告。")
    print(f"项目字符序列指标。报告：{output / 'report.json'}")
    return 0 if summary["complete"] == summary["samples"] else 3


BENCHMARK_COMMAND = Command(
    name="benchmark",
    help="批量评测文字识别，默认使用 CASIA 测试行",
    handler=run,
    arguments=(
        Argument(("--baseline",), {"action": "store_true", "help": "使用初始化的原始 OvisOCR3；与 --model 互斥"}),
        Argument(("--model",), {"type": Path, "help": "完整本地模型或 checkpoint；与 --baseline 二选一"}),
        Argument(
            ("--dataset",),
            {"help": "casia（文字识别默认）、omnidocbench（Markdown 默认）、数据目录、labels.tsv 或 JSONL"},
        ),
        Argument(("--validation",), {"type": Path, "help": "使用 prepare 输出目录的验证集，替代 CASIA test"}),
        Argument(("--prompt",), {"type": Path, "help": "固定提示词文件；优先于所选任务提示词"}),
        Argument(
            ("--task",), {"choices": BENCHMARK_TASKS, "default": DEFAULT_TASK, "help": f"评测任务，默认{DEFAULT_TASK}"}
        ),
        Argument(("--limit",), {"type": positive_int, "help": "取前 N 个样本；搭配 --seed 时随机抽样"}),
        Argument(("--seed",), {"type": int, "help": "配合 --limit 使用的无放回抽样种子"}),
        Argument(("--compare-to",), {"type": Path, "help": "已完成的 report.json；只比较协议完全相同的报告"}),
        Argument(("-o", "--output"), {"type": Path, "help": "新结果目录；默认在资源目录的 benchmarks 下创建"}),
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "初始化资源目录"}),
        Argument(
            ("--device",),
            {"choices": ("auto", "cpu", "cuda", "mps"), "default": "auto", "help": "auto 依次选择 CUDA、MPS、CPU"},
        ),
        Argument(
            ("--max-new-tokens",),
            {"type": positive_int, "help": "生成 token 上限，文字识别默认 512，Markdown 默认 4096"},
        ),
        Argument(("--min-pixels",), {"type": positive_int, "default": 448 * 448, "help": "处理器最小像素预算"}),
        Argument(("--max-pixels",), {"type": positive_int, "default": 2880 * 2880, "help": "处理器最大像素预算"}),
    ),
)
