"""配置驱动的资源同步、版本锁定与清单迁移。"""

from ocrmd_bootstrap.bootstrap import initialize, show_plan
from ocrmd_bootstrap.config import DEFAULT_MODEL, InitOptions, ResourceSpec, load_catalog
from ocrmd_bootstrap.errors import InitError
from ocrmd_bootstrap.files import check_model_files
from ocrmd_bootstrap.manifest import dataset_record, load_manifest, resource_record
from ocrmd_bootstrap.migration import migrate_resources

__all__ = [
    "DEFAULT_MODEL",
    "InitError",
    "InitOptions",
    "ResourceSpec",
    "check_model_files",
    "dataset_record",
    "initialize",
    "load_catalog",
    "load_manifest",
    "migrate_resources",
    "resource_record",
    "show_plan",
]
