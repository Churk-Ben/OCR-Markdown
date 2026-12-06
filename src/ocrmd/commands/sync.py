"""配置驱动同步的命令参数适配，交互与业务执行由 bootstrap 提供。"""

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from ocrmd.command import Argument, Command, positive_int
from ocrmd_bootstrap import InitError, InitOptions, initialize, load_catalog, migrate_manifest
from ocrmd_bootstrap.config import validate_options
from ocrmd_bootstrap.interactive import choose_resources, confirm_plan, display_catalog


def _catalog(args):
    catalog = load_catalog(args.catalog)
    overrides = list(args.revision or ())
    for name, value in (
        ("ovisocr3", args.model_revision),
        ("olmocr", args.olmocr_revision),
        ("omnidocbench", args.dataset_revision),
    ):
        if value is not None:
            overrides.append(f"{name}={value}")
    if args.model_id is not None:
        catalog["ovisocr3"] = replace(catalog["ovisocr3"], source=args.model_id)
    for entry in overrides:
        name, separator, revision = entry.partition("=")
        if not separator or name not in catalog or not revision:
            raise InitError("--revision 使用 资源名=版本，资源名必须已登记")
        catalog[name] = replace(catalog[name], revision=revision)
    limits = list(args.limit or ())
    for split, value in (("train", args.casia_train_limit), ("test", args.casia_test_limit)):
        if value is not None:
            limits.append(f"casia:{split}={value}")
    for entry in limits:
        target, separator, count = entry.partition("=")
        name, colon, split = target.partition(":")
        if not separator or not colon or name not in catalog or split not in catalog[name].splits:
            raise InitError("--limit 使用 资源名:split=正整数，split 必须已登记")
        try:
            count = int(count)
        except ValueError as exc:
            raise InitError("--limit 的行数必须为正整数") from exc
        if count < 1:
            raise InitError("--limit 的行数必须为正整数")
        catalog[name] = replace(catalog[name], limits={**catalog[name].limits, split: count})
    return catalog


def _selection(args, catalog):
    if sum((bool(args.resources), args.all, args.only is not None)) > 1:
        raise InitError("--resources、--all、--only 不能混用")
    if args.datasets and (args.resources or args.all or args.only not in {None, "dataset", "all"}):
        raise InitError("--datasets 只能单用或配合 --only dataset/all")
    if args.resources:
        names = args.resources
    elif args.datasets:
        unknown = [name for name in args.datasets if name not in catalog or catalog[name].kind != "dataset"]
        if unknown:
            raise InitError(f"未知数据集：{', '.join(unknown)}")
        names = [
            name
            for name, spec in catalog.items()
            if (args.only == "all" and spec.kind != "dataset") or name in args.datasets
        ]
    elif args.all or args.only == "all":
        names = list(catalog)
    elif args.only:
        names = [
            name
            for name, spec in catalog.items()
            if (name == "casia" if args.only == "casia" else spec.kind == args.only)
        ]
    else:
        return None
    unknown = [name for name in names if name not in catalog]
    if unknown:
        raise InitError(f"未知资源：{', '.join(unknown)}；请使用 --list 查看目录")
    return tuple(catalog[name] for name in dict.fromkeys(names))


def run(args: argparse.Namespace) -> int:
    """无选择时使用终端交互；非终端必须明确指定资源，不隐式下载。"""
    try:
        if args.migrate_lock:
            if args.list or args.resources or args.all or args.only or args.datasets or args.interactive:
                raise InitError("--migrate-lock 不与资源选择或列表操作混用")
            if args.dry_run:
                from ocrmd_bootstrap import load_manifest

                load_manifest(args.workspace.expanduser().resolve())
                print("仅预览锁文件迁移；未写入文件、未联网。")
            else:
                print(f"资源清单已迁移：{migrate_manifest(args.workspace)}")
            return 0
        catalog = _catalog(args)
        options = InitOptions(
            workspace=args.workspace,
            endpoint=args.endpoint,
            max_workers=args.max_workers,
            dry_run=args.dry_run,
            full=args.full or args.casia_full,
        )
        if args.list:
            display_catalog(catalog, options)
            return 0
        selected = _selection(args, catalog)
        interactive = args.interactive or (selected is None and not args.dry_run)
        if interactive:
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise InitError("交互选择需要终端；自动化请使用 --resources 名称... 或 --all，查看目录用 --list")
            candidates = catalog if selected is None else {spec.name: spec for spec in selected}
            options = choose_resources(candidates, options)
            if options is None:
                print("已取消；未下载或迁移资源。")
                return 0
            validate_options(options)
            if not args.yes and not args.dry_run and not confirm_plan(options):
                print("已取消；未下载或迁移资源。")
                return 0
        else:
            options = replace(options, resources=tuple(catalog.values()) if selected is None else selected)
        initialize(options)
    except EOFError:
        print("输入结束，已取消；未开始同步。")
        return 0
    except (InitError, OSError) as exc:
        print(f"资源同步失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("资源同步已中断；重跑所选资源可继续。", file=sys.stderr)
        return 130
    return 0


SYNC_COMMAND = Command(
    name="sync",
    help="从配置目录交互选择模型、数据集与源码，锁定版本并同步",
    handler=run,
    arguments=(
        Argument(("--workspace",), {"type": Path, "default": Path(".ocrmd"), "help": "资源目录（默认 .ocrmd）"}),
        Argument(("--catalog",), {"type": Path, "help": "扩展或覆盖内置目录的 TOML 文件"}),
        Argument(("--list",), {"action": "store_true", "help": "列出资源、体积提示和本地锁记录，不联网"}),
        Argument(("--resources",), {"nargs": "+", "help": "明确选择资源名称，适用于脚本"}),
        Argument(("--all",), {"action": "store_true", "help": "明确同步目录中的全部资源"}),
        Argument(("--interactive", "-i"), {"action": "store_true", "help": "在候选资源中交互选择（无选择参数时默认）"}),
        Argument(("--yes", "-y"), {"action": "store_true", "help": "跳过交互选择后的执行确认，不自动全选"}),
        Argument(("--revision",), {"action": "append", "metavar": "NAME=REV", "help": "覆盖具名资源版本，可重复"}),
        Argument(("--limit",), {"action": "append", "metavar": "NAME:SPLIT=N", "help": "覆盖行图 split 上限，可重复"}),
        Argument(("--full",), {"action": "store_true", "help": "对所选行图数据导出完整 split"}),
        Argument(("--migrate-lock",), {"action": "store_true", "help": "仅将旧清单迁移到 lock.json，不下载资源"}),
        Argument(
            ("--endpoint",),
            {"help": "Hub 下载端点（默认 HF_ENDPOINT 或官方站点）"},
            default_factory=lambda: os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        ),
        Argument(("--max-workers",), {"type": positive_int, "default": 4, "help": "Hub 快照并发文件数（默认 4）"}),
        Argument(("--dry-run",), {"action": "store_true", "help": "仅预览，不联网、不写文件；未选择时预览整个目录"}),
        Argument(
            ("--only",),
            {
                "choices": ("all", "model", "source", "dataset", "casia"),
                "help": "兼容资源类别选择；建议改用 --resources",
            },
        ),
        Argument(("--datasets",), {"nargs": "+", "help": "兼容数据集名称选择"}),
        Argument(("--model-id",), {"help": argparse.SUPPRESS}),
        Argument(("--model-revision",), {"help": argparse.SUPPRESS}),
        Argument(("--olmocr-revision",), {"help": argparse.SUPPRESS}),
        Argument(("--dataset-revision",), {"help": argparse.SUPPRESS}),
        Argument(("--casia-train-limit",), {"type": positive_int, "help": argparse.SUPPRESS}),
        Argument(("--casia-test-limit",), {"type": positive_int, "help": argparse.SUPPRESS}),
        Argument(("--casia-full",), {"action": "store_true", "help": argparse.SUPPRESS}),
    ),
)
