"""下载并记录固定版本的模型、数据集和上游源码。"""

from ocrmd_bootstrap.bootstrap import (
    DEFAULT_DATASET,
    DEFAULT_DATASET_REVISION,
    DEFAULT_MODEL,
    DEFAULT_OLMOCR_COMMIT,
    InitError,
    InitOptions,
    check_model_files,
    initialize,
    load_manifest,
)

__all__ = [
    "DEFAULT_DATASET",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_MODEL",
    "DEFAULT_OLMOCR_COMMIT",
    "InitError",
    "InitOptions",
    "check_model_files",
    "initialize",
    "load_manifest",
]
