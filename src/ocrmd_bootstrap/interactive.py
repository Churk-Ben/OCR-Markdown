"""终端资源目录展示与显式选择，不执行下载或写入清单。"""

from dataclasses import replace

from ocrmd_bootstrap.bootstrap import show_plan
from ocrmd_bootstrap.config import InitOptions, ResourceSpec
from ocrmd_bootstrap.manifest import load_manifest, resource_record


def display_catalog(catalog: dict[str, ResourceSpec], options: InitOptions) -> None:
    """状态仅来自锁记录，实际文件在同步阶段校验。"""
    manifest = load_manifest(options.workspace.expanduser().resolve())
    print("可同步资源（体积为提示；状态为锁记录，尚未校验文件）：")
    for number, resource in enumerate(catalog.values(), 1):
        record = resource_record(manifest, resource.name)
        state = record.get("status", "未登记")
        if record and (
            not resource.matches_record(record)
            or record.get("requested_revision", record.get("resolved_revision")) != resource.revision
        ):
            state = "配置已变化"
        mode = f" / {record['mode']}" if record.get("mode") else ""
        print(f"{number}. {resource.name} [{resource.platform}/{resource.kind}/{resource.strategy}] {state}{mode}")
        print(f"   {resource.description}\n   {resource.size_hint}")
        print(f"   {resource.source}@{resource.revision}")


def choose_resources(catalog: dict[str, ResourceSpec], options: InitOptions) -> InitOptions | None:
    """输入序号或名称多选；空输入、q 或 EOF 取消，不默认选择大文件。"""
    display_catalog(catalog, options)
    resources = tuple(catalog.values())
    while True:
        answer = input("选择资源（序号/名称，以空格或逗号分隔；all 全选；回车/q 取消）：").strip()
        if not answer or answer.lower() == "q":
            return None
        if answer.lower() == "all":
            selected = resources
            break
        names = []
        try:
            for token in answer.replace(",", " ").replace("，", " ").split():
                if token.isdecimal():
                    number = int(token)
                    if not 1 <= number <= len(resources):
                        raise ValueError
                    token = resources[number - 1].name
                if token not in catalog:
                    raise ValueError
                if token not in names:
                    names.append(token)
            if not names:
                raise ValueError
        except ValueError:
            print("选择无效，请使用上方的资源序号或名称。")
            continue
        selected = tuple(catalog[name] for name in names)
        break
    full = options.full
    if any(resource.strategy == "parquet_lines" for resource in selected) and not full:
        while True:
            answer = input("行图范围：s 按配置上限 / f 完整 split（默认 s；已有完整数据不会缩减）：").strip().lower()
            if answer in {"", "s", "f"}:
                full = answer == "f"
                break
            print("请输入 s 或 f。")
    return replace(options, resources=selected, full=full)


def confirm_plan(options: InitOptions) -> bool:
    """下载前确认完整计划；只接受明确的肯定输入。"""
    show_plan(options)
    answer = input("执行以上同步计划？[y/N]：").strip().lower()
    return answer in {"y", "yes"}
