# Churk_Ben 的变更与验收记录

## 2026-12-06

### 按 Git author 拆分变更记录

- 更新 [AGENTS.md](../../AGENTS.md)，将变更说明和验收记录改为写入 `docs/CHANGELOG/<name>.log.md`；明确 author 取名、文件名兼容、日期顺序及只维护本人日志的约定，不新增共享索引。
- 按 Git 历史署名将原有记录拆分到 `Churk-Ben.log.md`、`Churk_Ben.log.md` 和 `billow-css.log.md`，保留不同署名及全部历史正文；同步[实施指导](../implementation-guide.md)入口。
- 删除旧路径入口页，不保留兼容文件；[README](../../README.md) 的变更记录链接直接指向新目录。
- 验收：原有 20 个小节逐节比较一致；检查文档相对链接、Markdown 围栏及 `git diff --check`。本次仅迁移文档，未新增或运行代码测试；按 author 拆分可减少跨作者冲突，不消除同一 author 的并行编辑冲突。

### OmniDocBench 数据集初始化

- `ocrmd init` 默认在源码、模型之后下载完整 `opendatalab/OmniDocBench` 快照；新增 `--only dataset` 和 `--dataset-revision`，共用下载端点及并发配置。
- 默认锁定 `aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec`，与 `tmp` 中中文手写子集的来源一致；保留全部官方图片、标注和说明，不筛选或改写内容。
- 下载目录为 `.ocrmd/datasets/opendatalab/OmniDocBench/<提交>/`，在 `init.json` 中独立保存 `dataset` 状态；复用模型的版本锁定、缓存恢复、文件存在性与大小校验、异常文件重新下载和离线复用机制。
- Hub 下载职责仍集中于 `ocrmd.bootstrap`，模型和数据集共用快照准备函数；未引入新依赖或独立功能包。同步实施指导，并纳入工作区已有的 `tmp/` 忽略规则，避免临时数据与实验产物进入提交。

### 数据集初始化验收

- 22 项行为测试通过；将已有下载恢复测试参数化用于模型和数据集，并模拟默认初始化中数据集失败后重试，确认已完成源码、模型的状态保留且不会重复下载。
- Ruff 检查、格式检查、CLI 帮助、全部资源及单独数据集的初始化预览、`git diff --check` 通过。
- 官方 Hub API 实测确认固定版本包含 1,662 个文件，共 1,550,688,430 字节（约 1.55 GB / 1.44 GiB）。
- 使用 Hub 快照下载接口实际获取官方说明和一张中文手写图片，共 295,963 字节；与保存的官方文件元数据核对大小及 Git blob/LFS 哈希，另验证说明文件强制重下成功。实测文件位于 `.ocrmd/validation/omnidocbench-download/`，不纳入 Git。
- 未执行完整 1.55 GB 快照下载、真实网络中断续传或数据集评测；初始化常规完整性检查仍为存在性和大小检查，不是内容哈希校验。
