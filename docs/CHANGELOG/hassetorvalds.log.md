# hassetorvalds 的变更与验收记录

## 2026-12-06

### 资源初始化包拆分

- 将 `src/ocrmd/bootstrap.py` 迁移到并列包 `src/ocrmd_bootstrap/`，`__init__.py` 提供资源常量、`InitOptions`、`initialize`、`load_manifest` 与 `check_model_files` 等公开接口，实现仍位于 `bootstrap.py`。
- 初始化、推理与基线命令改用 `ocrmd_bootstrap` 导入；测试同步调整，不改变初始化、下载、版本锁定和失败恢复行为。
- 在根 `pyproject.toml` 的构建包列表中纳入 `ocrmd_bootstrap`，确保源码包与 wheel 均包含该包；实施指导补充包位置说明。

### 验收

- `uv run --no-sync ruff check src tests` 与 `ruff format --check src tests` 通过。
- `uv run --no-sync pytest -q`：15 项通过，1 项按依赖条件跳过。
- `uv lock --check`、`uv build` 通过；检查 wheel 包含 `ocrmd`、`ocrmd_inference` 与 `ocrmd_bootstrap`。
- `ocrmd --help` 与 `ocrmd init --dry-run` 正常；未重新下载模型或运行真实推理，未验证 GPU。
