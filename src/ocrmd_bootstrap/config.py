"""资源默认配置、数据集目录与选项校验。"""

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ocrmd_bootstrap.errors import InitError

DEFAULT_MODEL = "ATH-MaaS/OvisOCR3"
DEFAULT_DATASET = "opendatalab/OmniDocBench"
DEFAULT_DATASET_REVISION = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
DEFAULT_OLMOCR_COMMIT = "f7cfe4c22098b154c76b6ec950d1c0a464eecf8d"
OLMOCR_REPOSITORY = "https://github.com/allenai/olmocr.git"
MANIFEST_NAME = "init.json"

CASIA_REPO_ID = "Teklia/CASIA-HWDB2-line"
CASIA_REVISION = "2974a15ceab0657047a28d2a71b76bd7544d4663"
CASIA_TRAIN_LIMIT = 8000
CASIA_TEST_LIMIT = 2000


@dataclass(frozen=True)
class DatasetSpec:
    """数据集标识、固定版本与准备策略。"""

    name: str
    repo_id: str
    revision: str
    strategy: str


DATASETS = (
    DatasetSpec("omnidocbench", DEFAULT_DATASET, DEFAULT_DATASET_REVISION, "snapshot"),
    DatasetSpec("casia", CASIA_REPO_ID, CASIA_REVISION, "casia_lines"),
)
DEFAULT_DATASETS = tuple(dataset.name for dataset in DATASETS)


@dataclass(frozen=True)
class InitOptions:
    """初始化资源的来源、版本和目标目录。"""

    workspace: Path = Path(".ocrmd")
    only: str = "all"
    model_id: str = DEFAULT_MODEL
    model_revision: str = "main"
    olmocr_revision: str = DEFAULT_OLMOCR_COMMIT
    endpoint: str = "https://huggingface.co"
    max_workers: int = 4
    dry_run: bool = False
    dataset_revision: str = DEFAULT_DATASET_REVISION
    datasets: tuple[str, ...] = DEFAULT_DATASETS
    casia_full: bool = False
    casia_train_limit: int = CASIA_TRAIN_LIMIT
    casia_test_limit: int = CASIA_TEST_LIMIT


def validate_options(options: InitOptions) -> None:
    """在创建目录前校验参数。"""
    if options.only not in {"all", "model", "source", "dataset", "casia"}:
        raise InitError("资源类型必须是 all、model、source、dataset 或 casia")
    datasets = selected_datasets(options)
    if any(dataset.strategy == "casia_lines" for dataset in datasets) and (
        options.casia_train_limit < 1 or options.casia_test_limit < 1
    ):
        raise InitError("--casia-train-limit 与 --casia-test-limit 必须大于零")
    if options.only in {"all", "source"} and not re.fullmatch(r"[0-9a-f]{40}", options.olmocr_revision):
        raise InitError("--olmocr-revision 必须是完整的 40 位小写提交 SHA")
    if options.only in {"all", "model"}:
        parts = options.model_id.split("/")
        if len(parts) != 2 or any(not re.fullmatch(r"[\w.-]+", part) or part in {".", ".."} for part in parts):
            raise InitError("--model-id 必须是 namespace/name 格式")
        if not options.model_revision.strip():
            raise InitError("模型 revision 不能为空")
    if any(dataset.name == "omnidocbench" for dataset in datasets) and not options.dataset_revision.strip():
        raise InitError("数据集 revision 不能为空")
    if options.only in {"all", "model", "dataset", "casia"}:
        try:
            endpoint = urlsplit(options.endpoint)
            valid_endpoint = endpoint.scheme in {"http", "https"} and endpoint.hostname and endpoint.port != 0
        except ValueError as exc:
            raise InitError("--endpoint 必须是有效的 HTTP(S) 地址") from exc
        if not valid_endpoint:
            raise InitError("--endpoint 必须是有效的 HTTP(S) 地址")
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise InitError("--endpoint 不接受凭据、查询参数或片段；认证请使用 HF_TOKEN")
        if options.max_workers < 1:
            raise InitError("--max-workers 必须大于零")


def selected_datasets(options: InitOptions) -> tuple[DatasetSpec, ...]:
    """按目录顺序选择数据集；casia 保留为旧命令的选择别名。"""
    if options.only not in {"all", "dataset", "casia"}:
        return ()
    names = ("casia",) if options.only == "casia" else options.datasets
    if not names or any(name not in DEFAULT_DATASETS for name in names):
        raise InitError(f"数据集列表须从 {', '.join(DEFAULT_DATASETS)} 中选择")
    return tuple(dataset for dataset in DATASETS if dataset.name in names)
