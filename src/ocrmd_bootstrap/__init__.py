"""下载并记录固定版本的模型、数据集和上游源码。"""

from ocrmd_bootstrap.bootstrap import check_model_files, initialize
from ocrmd_bootstrap.config import (
    CASIA_REPO_ID,
    CASIA_REVISION,
    CASIA_TEST_LIMIT,
    CASIA_TRAIN_LIMIT,
    DEFAULT_DATASET,
    DEFAULT_DATASET_REVISION,
    DEFAULT_DATASETS,
    DEFAULT_MODEL,
    DEFAULT_OLMOCR_COMMIT,
    InitOptions,
)
from ocrmd_bootstrap.errors import InitError
from ocrmd_bootstrap.manifest import dataset_record, load_manifest

__all__ = [
    "CASIA_REPO_ID",
    "CASIA_REVISION",
    "CASIA_TEST_LIMIT",
    "CASIA_TRAIN_LIMIT",
    "DEFAULT_DATASET",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_DATASETS",
    "DEFAULT_MODEL",
    "DEFAULT_OLMOCR_COMMIT",
    "InitError",
    "InitOptions",
    "check_model_files",
    "dataset_record",
    "initialize",
    "load_manifest",
]
