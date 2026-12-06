"""从 TOML 资源目录读取同步规格，不执行配置中的代码。"""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from ocrmd_bootstrap.errors import InitError

MANIFEST_NAME = "lock.json"
LEGACY_MANIFEST_NAME = "init.json"
CATALOG_PATH = Path(__file__).with_name("resources.toml")


@dataclass(frozen=True)
class ResourceSpec:
    """资源身份、下载策略与展示信息；名称是锁文件的稳定键。"""

    name: str
    platform: str
    kind: str
    strategy: str
    source: str
    revision: str
    description: str = ""
    size_hint: str = "未知；同步前请核对上游大小"
    allow_patterns: tuple[str, ...] = ()
    splits: dict[str, str] = field(default_factory=dict)
    limits: dict[str, int] = field(default_factory=dict)
    image_column: str = "image"
    text_column: str = "text"

    @property
    def repository(self) -> str:
        """返回平台对应的下载地址或仓库标识。"""
        return f"https://github.com/{self.source}.git" if self.platform == "gh" else self.source

    def matches_record(self, record: dict) -> bool:
        """匹配平台、仓库、用途与策略，不比较请求版本或本地状态。"""
        source = record.get("repo_id", record.get("repository", ""))
        expected = self.repository
        if self.platform == "gh" and isinstance(source, str):
            source, expected = source.removesuffix(".git"), expected.removesuffix(".git")
        return (
            record.get("platform") == self.platform
            and record.get("kind") == self.kind
            and record.get("strategy") == self.strategy
            and source == expected
        )


@dataclass(frozen=True)
class InitOptions:
    """明确选定的资源及同步环境；不隐式下载整个目录。"""

    resources: tuple[ResourceSpec, ...] = ()
    workspace: Path = Path(".ocrmd")
    endpoint: str = "https://huggingface.co"
    max_workers: int = 4
    dry_run: bool = False
    full: bool = False


def valid_relative_path(value: str) -> bool:
    """同时拒绝 POSIX 和 Windows 路径逃逸。"""
    return (
        bool(value)
        and not PurePosixPath(value).is_absolute()
        and not any(part in {".", "..", ""} for part in value.split("/"))
        and not any(char in value for char in '\\:*?"<>|')
    )


def validate_resource(resource: ResourceSpec) -> None:
    """在联网或创建目录前拒绝不支持、矛盾或不安全的配置。"""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", resource.name):
        raise InitError("资源名称须为小写字母、数字、下划线或连字符")
    if resource.kind not in {"model", "dataset", "source"}:
        raise InitError(f"{resource.name} 的 kind 必须为 model、dataset 或 source")
    allowed = {
        ("hf", "snapshot"): {"model", "dataset"},
        ("gh", "git"): {"source"},
        ("hf", "parquet_lines"): {"dataset"},
    }
    if resource.kind not in allowed.get((resource.platform, resource.strategy), set()):
        raise InitError(f"{resource.name} 的 platform、strategy 与 kind 组合不受支持")
    if not resource.revision.strip():
        raise InitError(f"{resource.name} 的 revision 不能为空")
    parts = resource.source.split("/")
    if len(parts) != 2 or any(
        not re.fullmatch(r"[\w.-]+", part) or part in {".", ".."} or part.endswith(".") for part in parts
    ):
        raise InitError(f"{resource.name} 的 source 必须是 namespace/name，不包含 URL 或 .git 后缀")
    if resource.platform == "gh":
        if resource.source.endswith(".git"):
            raise InitError(f"{resource.name} 的 source 不应包含 .git 后缀")
        if not re.fullmatch(r"[0-9a-f]{40}", resource.revision):
            raise InitError(f"{resource.name} 的 Git revision 必须是完整的 40 位小写 SHA")
    if not isinstance(resource.allow_patterns, (tuple, list)) or any(
        not isinstance(pattern, str) or not pattern for pattern in resource.allow_patterns
    ):
        raise InitError(f"{resource.name} 的 allow_patterns 必须为非空字符串列表")
    if resource.allow_patterns and resource.strategy != "snapshot":
        raise InitError("allow_patterns 仅用于 Hub 快照")
    if resource.strategy == "parquet_lines":
        if not resource.splits or any(
            not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", split) or not valid_relative_path(path)
            for split, path in resource.splits.items()
        ):
            raise InitError(f"{resource.name} 需要合法的 split 名称和 parquet 相对路径")
        if set(resource.limits) != set(resource.splits) or any(
            type(limit) is not int or limit < 1 for limit in resource.limits.values()
        ):
            raise InitError(f"{resource.name} 必须为每个 split 指定正整数行数上限")
        if not resource.image_column or not resource.text_column or resource.image_column == resource.text_column:
            raise InitError("图片列与文本列必须非空且不同")
    elif resource.splits or resource.limits:
        raise InitError("splits、limits 仅用于 parquet_lines")


def _read_catalog(path: Path) -> dict[str, ResourceSpec]:
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        if set(data) != {"schema_version", "resources"} or data["schema_version"] != 2:
            raise ValueError("目录需要 schema_version = 2 和 [[resources]]；旧目录需增加 platform 并更新策略与来源")
        records = data["resources"]
        if not isinstance(records, list):
            raise ValueError("resources 必须为表数组")
        result = {}
        for record in records:
            spec = ResourceSpec(**record)
            for key in (
                "name",
                "platform",
                "kind",
                "strategy",
                "source",
                "revision",
                "description",
                "size_hint",
                "image_column",
                "text_column",
            ):
                if not isinstance(getattr(spec, key), str):
                    raise ValueError(f"{key} 必须为字符串")
            if not isinstance(spec.splits, dict) or not isinstance(spec.limits, dict):
                raise ValueError("splits 和 limits 必须为表")
            if any(not isinstance(value, str) for value in spec.splits.values()):
                raise ValueError("split 路径必须为字符串")
            validate_resource(spec)
            if spec.name in result:
                raise ValueError(f"资源名称重复：{spec.name}")
            result[spec.name] = spec
        return result
    except (OSError, ValueError, TypeError) as exc:
        raise InitError(f"无法读取资源目录 {path}：{exc}") from exc


def load_catalog(path: Path | None = None) -> dict[str, ResourceSpec]:
    """加载内置目录；显式配置按名称扩展或完整替换内置条目。"""
    catalog = _read_catalog(CATALOG_PATH)
    if path is not None:
        catalog.update(_read_catalog(path.expanduser()))
    return catalog


def validate_options(options: InitOptions) -> None:
    """验证完整计划，确保失败发生在任何资源落盘之前。"""
    if not options.resources:
        raise InitError("未选择资源；请交互选择或使用 --resources / --all")
    names = set()
    for resource in options.resources:
        validate_resource(resource)
        if resource.name in names:
            raise InitError(f"资源重复：{resource.name}")
        names.add(resource.name)
    try:
        endpoint = urlsplit(options.endpoint)
        valid = endpoint.scheme in {"http", "https"} and endpoint.hostname and endpoint.port != 0
    except ValueError as exc:
        raise InitError("--endpoint 必须是有效的 HTTP(S) 地址") from exc
    if not valid or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
        raise InitError("--endpoint 必须是不含凭据、查询参数或片段的 HTTP(S) 地址")
    if options.max_workers < 1:
        raise InitError("--max-workers 必须大于零")


DEFAULT_MODEL = load_catalog()["ovisocr3"].source
