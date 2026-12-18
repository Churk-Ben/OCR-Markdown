"""将固定实验的代码、数据、预测和最终模型整理为本地课设交付目录。"""

import argparse
import hashlib
import html
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
BASE_REVISION = "5b252386ba615bd464a5a26597560eaba87dae5c"
DATA_REVISION = "2974a15ceab0657047a28d2a71b76bd7544d4663"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_tree(source: Path, target: Path) -> None:
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", ".cache"))


def copy_report(source: Path, target: Path) -> None:
    """保留离线评分所需的原始记录，图片由数据目录统一提供。"""
    report = read_json(source / "report.json")
    if report["status"] != "complete":
        raise ValueError(f"报告尚未完成：{source}")
    for name in ("report.json", "prompt.txt", "errors.jsonl"):
        if (source / name).is_file():
            copy_file(source / name, target / name)
    copy_tree(source / "references", target / "references")
    for row in report["results"]:
        for name in ("output.txt", "raw.txt", "metadata.json"):
            path = source / row["output"] / name
            if path.is_file():
                copy_file(path, target / row["output"] / name)


def make_review(output: Path) -> None:
    """生成独立转录页面，确认状态只能由使用者操作产生。"""
    relative = "data/notes/full-test" if (output / "data/notes/full-test").exists() else "data/notes/lines/test"
    source = output / relative
    rows = [json.loads(line) for line in (source / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["image_sha256"] = digest(source / row["image"])
        row["ai_draft"] = (source / row["reference"]).read_text(encoding="utf-8")
        row["image"] = relative + "/" + row["image"]
        row["page"] = f"data/notes-original/test/images/{row['source_page']}.jpg"
        if (source / "coverage").exists():
            row["coverage"] = f"{relative}/coverage/{row['source_page']}.jpg"
        row.pop("reference")
    template = (ROOT / "tools/coursework/review.html").read_text(encoding="utf-8")
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    template = (
        template.replace("__ROWS__", payload)
        .replace("__COUNT__", str(len(rows)))
        .replace("__FINGERPRINT__", json.dumps(hashlib.sha256(payload.encode()).hexdigest()))
    )
    (output / "review-notes.html").write_text(template, encoding="utf-8")


def make_gallery(output: Path) -> None:
    """展示已冻结的改善和退步案例，明确参考仍为 AI 草稿。"""
    case_ids = ("p022-18", "p022-20", "p026-01", "p025-05", "p022-14")
    evidence = output / "evidence/benchmarks"
    base = read_json(evidence / "notes-v02-line-base/report.json")
    merged = read_json(evidence / "notes-v02-line-merged/report.json")
    if base["protocol_sha256"] != merged["protocol_sha256"]:
        raise ValueError("笔记案例对照协议不一致")
    sections = []
    for case_id in case_ids:
        index = next(i for i, row in enumerate(base["results"]) if Path(row["name"]).stem == case_id)
        reference = (evidence / f"notes-v02-line-base/references/{index:05d}.txt").read_text(encoding="utf-8")
        columns = [("参考稿（AI 初稿，未人工确认）", reference)]
        for label, name in (("原始基座", "base"), ("最终合并模型", "merged")):
            prediction = (evidence / f"notes-v02-line-{name}/samples/{index:05d}/output.txt").read_text(
                encoding="utf-8"
            )
            columns.append((label, prediction))
        content = "".join(f"<h3>{label}</h3><pre>{html.escape(value)}</pre>" for label, value in columns)
        sections.append(
            f'<section><h2>{case_id}</h2><img src="data/notes/lines/test/images/{case_id}.png" '
            f'alt="{case_id} 原图">{content}</section>'
        )
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>手写行识别案例</title>
<style>body{max-width:1000px;margin:30px auto;padding:0 20px;font:16px/1.7 system-ui;color:#203b34}
section{border-top:1px solid #ccd9d1;margin:30px 0;padding-top:15px}img{max-width:100%;max-height:220px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f5f2;padding:12px;font:18px/1.7 monospace}</style>
<h1>手写行识别案例</h1><p>固定选取改善与退步案例，不能代表全部样本。参考为 AI 初稿；
人工确认前，差异只能解释为与该稿的一致性变化。人工作答请使用独立校对页。</p>"""
    (output / "examples.html").write_text(document + "".join(sections) + "</html>", encoding="utf-8")


def compare_export(workspace: Path, final_report: Path) -> dict:
    """逐行核对合并模型与选中适配器的原始输出及计分结果。"""
    adapter_path = workspace / "training/casia-sft/checkpoint-1800/validation/report.json"
    adapter, merged = read_json(adapter_path), read_json(final_report)
    if merged["status"] != "complete" or merged["summary"]["samples"] != 800:
        raise ValueError("需要已完成的完整 800 行合并模型报告")
    if adapter["protocol_sha256"] != merged["protocol_sha256"]:
        raise ValueError("适配器与合并模型协议不一致")
    changed, score_changed, differences = [], [], []
    for old, new in zip(adapter["results"], merged["results"], strict=True):
        if old["name"] != new["name"]:
            raise ValueError("逐行顺序不同")
        if (adapter_path.parent / old["output"] / "output.txt").read_bytes() != (
            final_report.parent / new["output"] / "output.txt"
        ).read_bytes():
            changed.append(old["name"])
        if any(old[key] != new[key] for key in ("edits", "substitutions", "deletions", "insertions", "status")):
            score_changed.append(old["name"])
            differences.append(
                {
                    "name": old["name"],
                    "adapter_edits": old["edits"],
                    "merged_edits": new["edits"],
                    "edits_delta": new["edits"] - old["edits"],
                }
            )
    return {
        "protocol_sha256": merged["protocol_sha256"],
        "model": merged["model"],
        "adapter_summary": adapter["summary"],
        "summary": merged["summary"],
        "raw_output_changed": changed,
        "strict_score_or_status_changed": score_changed,
        "differences": differences,
    }


def build(
    output: Path,
    final_report: Path,
    *,
    include_merged: bool = False,
    include_casia: bool = False,
    notes_test: Path | None = None,
) -> None:
    workspace = ROOT / ".ocrmd"
    verification = compare_export(workspace, final_report)
    output.mkdir(parents=True, exist_ok=False)
    files = (
        subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    for name in sorted(set(files)):
        if name and Path(name).name != ".DS_Store" and (ROOT / name).is_file():
            copy_file(ROOT / name, output / "source" / name)
    print("复制适配器、实验数据与记录", flush=True)
    if include_merged:
        copy_tree(workspace / "training/casia-sft/merged", output / "model")
    if include_casia:
        copy_tree(workspace / f"hf/Teklia/CASIA-HWDB2-line/{DATA_REVISION}", output / "data/casia")
    copy_tree(workspace / "prepared/casia", output / "data/casia-prepared")
    for name in ("lines", "reviewed-v2", "pilot-v1"):
        copy_tree(workspace / "prepared/notes-v0.2" / name, output / "data/notes" / name)
    copy_tree(ROOT / "tmp/notes-v0.2/notes-v0.2", output / "data/notes-original")
    reports = [
        "benchmarks/casia-base-validation-800",
        "training/casia-sft/checkpoint-900-attempt-3/validation",
        "training/casia-sft/checkpoint-1800/validation",
        "training/casia-sft/checkpoint-2700/validation",
        "benchmarks/notes-v02-line-base",
        "benchmarks/notes-v02-line-merged",
        "benchmarks/notes-v02-train-line-base",
        "benchmarks/notes-v02-train-line-merged",
        *[
            f"benchmarks/notes-v02-pilot-v1/{phase}-{data}"
            for phase in ("before", "after")
            for data in ("notes", "casia")
        ],
    ]
    for relative in reports:
        copy_report(workspace / relative, output / "evidence" / relative)
    if notes_test:
        copy_tree(notes_test, output / "data/notes/full-test")
        for variant in ("base", "merged"):
            copy_report(
                workspace / f"benchmarks/{notes_test.name}-{variant}",
                output / f"evidence/benchmarks/notes-full-{variant}",
            )
    copy_report(final_report.parent, output / "evidence/final-merged-validation-800")
    for run in ("casia-sft", "notes-v02-pilot-v1", "hybrid-casia-30e-20261217", "hybrid-overfit32-20261217"):
        for path in (workspace / "training" / run).iterdir():
            if path.is_file() and path.suffix in {".json", ".jsonl", ".txt", ".svg", ".py"}:
                copy_file(path, output / "evidence/training" / run / path.name)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        copy_file(workspace / "training/casia-sft/checkpoint-1800" / name, output / "adapter" / name)
    config_path = output / "adapter/adapter_config.json"
    config = read_json(config_path)
    config.update(base_model_name_or_path="ATH-MaaS/OvisOCR3", revision=BASE_REVISION)
    write_json(config_path, config)
    write_json(
        output / "adapter/restore.json",
        {
            "base_model": "ATH-MaaS/OvisOCR3",
            "revision": BASE_REVISION,
            "merge_dtype": "float32",
            "adapter_weight_sha256": digest(output / "adapter/adapter_model.safetensors"),
            "expected_merged_weight_sha256": digest(workspace / "training/casia-sft/merged/model.safetensors"),
            "command": "uv run --no-sync python -m ocrmd merge --adapter ../adapter -o ../model",
            "requires": "主交付包源码与 training 依赖；先按固定 revision 同步基座。",
        },
    )
    write_json(output / "export-verification.json", verification)
    write_json(
        output / "delivery.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_includes_worktree": True,
            "model_base_revision": BASE_REVISION,
            "dataset_revision": DATA_REVISION,
            "checkpoint": "casia-sft/checkpoint-1800",
            "includes_merged": include_merged,
            "includes_casia_images": include_casia,
            "notes_test_samples": read_json(notes_test / "audit.json")["samples"] if notes_test else 56,
            "notes_test_reference_status": "ai_draft",
            "scope": "适配器与固定基座恢复最终模型、主要对照报告离线复算；省略的公开资源按固定版本下载。",
            "original_absolute_paths": "evidence 内原始路径仅为来源记录；重算使用随报告保存的相对路径。",
        },
    )
    make_review(output)
    make_gallery(output)
    guide = (ROOT / "docs/coursework-delivery.md").read_text(encoding="utf-8")
    (output / "使用说明.md").write_text(guide.replace("../reports/", "source/reports/"), encoding="utf-8")
    print("计算交付文件 SHA-256", flush=True)
    paths = sorted(path for path in output.rglob("*") if path.is_file())
    hashes = {path.relative_to(output).as_posix(): digest(path) for path in paths}
    write_json(output / "SHA256SUMS.json", hashes)
    print(f"交付目录：{output}（{len(paths)} 个文件）", flush=True)


def verify(output: Path) -> None:
    """校验整个交付目录，拒绝路径越界和缺失或变更的文件。"""
    hashes = read_json(output / "SHA256SUMS.json")
    for name, expected in hashes.items():
        path = (output / name).resolve()
        if not path.is_relative_to(output) or digest(path) != expected:
            raise ValueError(f"交付文件校验失败：{name}")
    print(f"{len(hashes)} 个文件的 SHA-256 均一致", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="新的交付目录；已有目录仅允许校验或压缩")
    parser.add_argument("--validation-report", type=Path, help="最终合并模型的完整 800 行报告")
    parser.add_argument("--include-merged", action="store_true", help="附带完整合并权重；默认仅提交适配器")
    parser.add_argument("--include-casia", action="store_true", help="附带 CASIA 图片；默认按固定版本下载")
    parser.add_argument(
        "--notes-test",
        type=Path,
        default=ROOT / ".ocrmd/prepared/notes-v02-full-test-v2",
        help="按五页完整盘点的裁行目录，附带同名基座与合并模型评测",
    )
    parser.add_argument("--verify", action="store_true", help="仅校验交付目录")
    parser.add_argument("--zip", action="store_true", help="校验后压缩已有交付目录")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.verify or args.zip:
        verify(output)
        if args.zip:
            archive = output.with_suffix(".zip")
            with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
                for path in sorted(output.rglob("*")):
                    if path.is_file():
                        bundle.write(path, path.relative_to(output.parent))
            print(f"压缩包：{archive}")
    else:
        if args.validation_report is None:
            parser.error("构建需要 --validation-report")
        build(
            output,
            args.validation_report.resolve(),
            include_merged=args.include_merged,
            include_casia=args.include_casia,
            notes_test=args.notes_test,
        )


if __name__ == "__main__":
    main()
