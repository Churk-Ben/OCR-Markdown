# Churk_Ben 的变更与验收记录

## 2026-12-06

### 将资源同步改为配置驱动并迁移资源锁

- 在现有 `ocrmd_bootstrap` 内使用 `resources.toml` 登记模型、数据集和源码；提供具名资源规格、TOML 扩展/覆盖、Hub 快照筛选、HTTPS Git 固定提交及通用 parquet 行图策略，不新增功能包或第三方依赖。
- 无参数 `sync` 在终端交互选择并确认，展示用途、体积提示和未经文件校验的锁记录；默认不勾选大文件。提供 `--resources`、`--all`、`--list`、`--catalog`、具名版本与行数覆盖；非终端必须明确选择，旧选择参数仍兼容。
- 将 v1/v2 `init.json` 迁移为 v3 `lock.json`，统一按资源 ID 记录；保留版本、路径、自定义字段和未选资源，原子提交新锁后才保留 `init.json.bak`，拒绝覆盖备份。只读操作只在内存迁移，新锁损坏时不回退旧记录；继续使用 `.init.lock` 协调写入。提供不联网的 `--migrate-lock`。
- 行图复用验证标签和 PNG，原子保存图片、完整标签及元数据，补齐缺图/坏图/截断标签，元数据成功后才提交就绪；记录真实 split 行数，支持上限超过实际行数的小数据离线复用。跳过完整行组，但部分行组可能重读，不声称持久化 parquet 缓存或字节级续传。
- 验收：使用现有推理依赖加隔离 parquet 依赖运行全部 37 项测试通过；工作树内仅安装锁定基础/开发依赖后 35 项通过、2 项因无 PyTorch 跳过。覆盖配置登记到执行、固定版本与筛选变更、真实小型 parquet 行组选择、迁移原子失败、坏锁保护、导出恢复及交互选择/取消；不对展示文案作断言。
- Ruff 检查与格式检查、离线锁文件检查、源码包/wheel 构建通过；在无推理依赖环境安装 wheel 验证资源列表和预览，确认内置 TOML 随包分发。编辑器诊断工具未返回结果，采用 Ruff 与运行测试验证。
- 使用本机真实 v1 清单的临时副本演练迁移：三项资源与原目录保持一致，37 个模型文件通过原路径检查，备份字节一致；未迁移原工作区实际清单、未修改原 CUDA 环境。未执行大型下载、真实网络中断、训练或模型质量评测；PTY 创建被工具的进程权限限制，真实终端键盘操作未验证，交互行为使用输入替身验证。

### 验证可选 fast path 并撤回专用适配

- 在 RTX 5070、torch 2.11.0+cu130 上试装 FLA 0.6.1 与 Triton Windows 3.9.0.post30，使用同一图片、提示词、默认像素预算和 64-token 上限进行对照；普通 CUDA 路径的两次预热后生成耗时为 2.99/2.41 秒，仅启用 FLA 时为 2.07/1.88 秒，本样本输出哈希一致。样本量不足以作为通用加速比结论，首次 Triton 编译耗时不计入预热后比较。
- 官方 causal-conv1d 缺少适配当前环境的 Windows 轮子；尝试 FLA 卷积布局与缓存适配后，虽小型卷积数值验证通过，但真实模型输出出现重复内容回归。因此未交付该适配，也不通过屏蔽警告伪装完整 fast path。
- 根据用户对复杂度及跨平台一致性的反馈，撤回本次算子代码、测试和可选依赖声明，卸载新装的四个实验依赖；保留标准 PyTorch CUDA 路径，未改动锁文件。安装前后的对照产物保留于 `.ocrmd/validation/fast-path/`，不纳入 Git。
- 回退后 `uv pip check` 通过，三次 CUDA 推理的输出哈希均与实验前一致；torch 仍为 2.11.0+cu130。未在 Linux/MPS 上验证本次可选算子，未运行正式质量评测；后续加速优先采用上游直接支持的可选后端，不维护项目专用跨平台算子层。

### 切换本机 CUDA 推理环境

- 将项目虚拟环境从 CPU 分发切换为 `torch 2.11.0+cu130`、`torchvision 0.26.0+cu130`，保持基础版本不变。普通依赖使用清华 PyPI 镜像，CUDA 轮子从 PyTorch 官方 cu130 源获取；未修改全局镜像、项目依赖声明或锁文件，后续使用 `uv run --no-sync` 保留该环境。
- 安装前确认两页 CPU 评测已结束；未中断评测，也未覆盖原报告。`uv pip check` 通过；CUDA 13.0 可用，识别 RTX 5070（计算能力 12.0），CUDA 矩阵乘法和 torchvision NMS 验证通过。
- 用默认像素预算运行 `benchmark --baseline --limit 1 --device cuda --max-new-tokens 64`，实际设备为 CUDA、精度为 bfloat16，生成 64 tokens 后以 partial/length 结束，退出码 3；生成阶段约 18.2 秒，CUDA 峰值已分配显存约 2.53 GiB。产物位于 `.ocrmd/validation/cuda-install-cu130/`，不纳入 Git。
- 本次仅验证环境和单图执行链路，未运行完整质量评测或测定加速比；未安装可选 fast-path 扩展，原有加速算子与 temperature 警告仍可能出现，不影响本次 CUDA 验证。未新增测试或更改推理代码。

### 同步项目文档与命令职责

- 经用户授权，将 [README](../../README.md) 的当前命令示例统一为 `sync`，补充 `infer --model`、`benchmark --baseline/--model`、结果目录及完整 checkpoint 限制，区分资源同步与 `uv sync` 依赖安装。
- 同步 [AGENTS.md](../../AGENTS.md) 的三个命令职责、资源清单说明和当前实际入口；[实施指导](../implementation-guide.md) 统一使用资源同步表述。历史记录中的旧命令名保留，不改变当时的验收事实。
- 验收：核对命令注册表、参数声明及项目脚本入口，当前使用文档无旧 `init` CLI 引用；文档相对链接、Markdown 围栏及 `git diff --check` 通过。仅修改文档，未新增或运行代码测试。

### 将资源命令更名为 sync

- 将 `ocrmd init` 更名为 `ocrmd sync`，命令模块更名为 `commands/sync.py`，注册常量改为 `SYNC_COMMAND`；不保留旧 CLI 别名。
- 同步模型与数据集未就绪时的操作提示、资源同步状态文案和[实施指导](../implementation-guide.md)；下载参数、版本锁定、缓存复用及退出码保持不变。`sync` 按选定版本准备资源，不自动追踪远端最新版本。
- 保留现有 `init.json`、`.init.lock` 及 bootstrap 库接口，已有资源不需要迁移。历史日志保留当时命令名；README 的命令示例更新单独请求确认。
- 验收：15 项既有资源与 CLI 测试、Ruff 检查及格式检查通过；顶层帮助、`sync --help`、`sync --dry-run` 和旧命令拒绝检查通过，源码包/wheel 构建与模块清单检查通过。纯改名未新增测试、未重新下载资源或运行推理。

### 统一模型推理入口与批量基线评测

- `infer` 新增 `--model` 选择完整本地 checkpoint，默认使用初始化模型；将原 `baseline` 的七种任务迁入 `--task`，默认仍为文档转 Markdown，`-o` 统一表示新结果目录。移除旧命令及重复识别管线，共用 EXIF 校正、白底 RGB、像素预算和运行记录，保留 CPU/CUDA/MPS 设备行为。
- 本地模型对权重、根目录 JSON 和模板计算 SHA-256 身份；checkpoint 缺少 prompts 时，单页推理复用初始化原始模型的任务提示词。当前只支持 OvisOCR3/qwen3_5 完整模型导出，不直接加载 LoRA adapter。
- 新增 `benchmark`，必须在 `--baseline` 与 `--model` 中二选一；支持 OmniDocBench 目录、自备参考 Markdown JSONL、固定提示词、确定性样本上限和同协议报告比较。默认固定基座提示词，整次运行只加载一次模型。
- 新增并列包 `ocrmd_evaluation`，负责读取样本、序列编辑距离、批量编排和原子报告更新，通过 `BenchmarkOptions`、`evaluate`、`load_samples` 提供接口；依赖 `ocrmd_inference`，不依赖 CLI/初始化清单，已纳入根项目构建列表，无新增第三方依赖。
- 默认选取固定 OmniDocBench 中 70 页简体中文笔记，按官方块序号拼接 text/latex/html。报告明确这是初步字符序列回归指标，不是官方总分或 handwriting 标签子集；序列 CER、平均归一化编辑距离、精确匹配率及完整完成率分别报告。失败按空预测计分、截断按已有输出计分，均保留分母；中断保留已完成样本，不生成最终分数。
- 同步[实施指导](../implementation-guide.md)的模型选择、任务迁移、评测接口、数据格式、指标定义、职责边界与限制。README 和 AGENTS 未修改。

### 推理与评测入口验收

- 27 项测试通过；新增针对 checkpoint 提示词回退和身份变化、多页失败/截断计分、报告协议一致性、中断保留、官方标注筛选排序和路径限制的模拟验证，并扩展既有后端测试确认模型仅加载一次。不新增普通参数枚举或展示文案断言。
- Ruff 检查与格式检查、CLI 帮助和参数互斥检查通过；`uv lock --check`、源码包/wheel 构建、文档相对链接与 `git diff --check` 通过，wheel 包含评测包，不包含已移除的 baseline/recognition 模块。
- 本机 CPU 离线实测：固定原模型的两页 benchmark，像素预算 200704、每页上限 8 tokens，两页均记录 partial/length，CLI 返回 3。首张加载与预处理约 1.54 秒，次张约 0.02 秒，确认模型复用；这些耗时只用于功能验证，不是性能基准。
- 将同一原模型目录作为显式 `--model` 再运行两页并对比报告，两项编辑距离指标差值均为 0；另以 `infer --model ... --task 公式识别 --max-new-tokens 2` 验证文本任务落盘和截断状态，返回 3。实测产物位于 `.ocrmd/validation/`，不纳入 Git。
- 未运行全部 70 页正式基线、真实微调 checkpoint、CUDA/MPS 或官方评分器；短输出冒烟分数不得作为模型质量结论。尚不支持 LoRA adapter 直接加载、断点续跑及结构指标。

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
