# billow-css 的变更与验收记录

## 2026-12-21

### 将无页眉的三人合并稿纳入主仓库

- 更新 TeX 默认入口、贡献表、版式、编译说明与共享 PDF，保留个人版入口。公开版按分工顺序使用匿名标识，本地署名配置与编译产物由 Git 忽略。
- 使用 Tectonic 和 BibTeX 分别编译无本地配置的公开版、完整署名版及三份个人版，均为 14 页。核对公开版首页、文本与 PDF 作者信息，署名版逐页渲染与交付稿一致。未重跑模型实验或上传学习通。

### 按人工智能课程设计要求重排英文报告

- 直接修订原有 TeX，改为 A4 课程报告。补充应用场景、相关工作、双头训练示例、监督范围、实现流程与验收记录。保留 6 幅矢量图，评分补充说明、文本重合与参考稿敏感性分析列入附录。
- 按小组分工及仓库记录编写三段个人贡献。共享版本保留职责概述，个人版使用独立的 student.tex 文件提供姓名、学号与贡献选项。个人信息和单独交付的压缩包不纳入仓库。
- 根据本机 OvisOCR3 对应版本的权重形状核对 60 个目标矩阵与 4,030,464 个可训练参数。附录 6 条 ocrmd 命令通过参数解析。Tectonic 与 BibTeX 编译共享版和三份个人版，每份 14 页。核对首页身份和贡献、分页、图表与链接，从各自源码包解压重编后逐页渲染一致。未上传学习通或 Overleaf，未重训模型或重新运行识别。

## 2026-12-18

### 编写手写行识别英文预印本并复核文本划分

- 新增[英文论文](../../reports/OvisOCR3-preprint.pdf)与[单栏 LaTeX 源码](../../reports/english-preprint/main.tex)，依据 12 月 17 日的评估报告和验收记录整理模型、误差类型及校对影响。附 Python 绘图、划分审计脚本及汇总数据；未改动原报告和训练代码。
- 用本地 CASIA 前 8,000 条训练行及 2,000 条测试行重建分组，训练与验证清单哈希均与原记录一致。100 次随机留出 800 行时，平均 758.52 行命中文本重合规则；实际分组验证集命中 0 行。仅复核数据重合，未重训模型、运行推理或重新校对笔记。
- 两个 Python 脚本通过 Ruff 检查与格式检查。重复生成的审计数据及 6 幅矢量图逐字节一致。用 pdfLaTeX 和 BibTeX 编译 11 页，核验字体嵌入、页边界、图表编号和内部链接；从源码压缩包独立编译后逐页渲染一致。未在 Overleaf 或 arXiv 上上传或发布。

## 2026-12-06

### 按审核建议统一数据集列表

- 将 OmniDocBench、CASIA 登记为统一数据集目录，bootstrap 按所选列表遍历并分派快照下载或行图导出策略；`--only dataset` 默认同步两者，新增 `--datasets omnidocbench casia` 支持选择列表，`--only casia` 保留为兼容别名。
- 在现有 `ocrmd_bootstrap` 包内分离 `config.py`（默认配置、数据集目录与选项校验）、`manifest.py`（列表访问、迁移与原子写入）及 `errors.py`（公共异常），下载与编排保留在 `bootstrap.py`；未新增功能包或依赖。
- 清单升级为 `schema_version: 2`，数据集统一保存在带名称的 `datasets` 列表；读取 v1 时保留原 `dataset`、`casia` 的版本、状态和路径并归入列表，只读不写盘，同步时在锁内保存。迁移为单向升级，旧程序不能读取新版清单。默认评测按名称选择 OmniDocBench，不依赖列表顺序。
- 验收：32 项测试、Ruff 检查与格式检查、离线锁文件检查、源码包和 wheel 构建及 `git diff --check` 通过；扩展既有资源测试并补充清单迁移、未选数据集保留、跨数据集失败恢复和新旧清单默认评测选择的模拟验证。
- 本机使用 `sync --only dataset --datasets casia`，在受限网络环境下将已下载的 10,000 行 CASIA 旧清单成功迁移并复用，确认新版记录仍为 8,000 训练行与 2,000 测试行、状态为 `ready`；检查 wheel 包含新增模块。未重复下载完整数据集或运行真实模型评测；README、AGENTS 与用户的 `.DS_Store` 修改未纳入本次变更。

### 同步远端并验收 CASIA 默认子集

- 获取远端 `main` 至 `f5ae78c`，将 CASIA 功能分支的三个提交重放到最新主线；解决 `pyproject.toml` 依赖列表冲突，保留主线配置和 CASIA 所需的 `pillow`、`pyarrow` 基础依赖。未推送远端。
- 本机实际执行 `python -m ocrmd sync --only casia`，从 Hugging Face 官方端点导出固定提交 `2974a15ceab0657047a28d2a71b76bd7544d4663` 的 8,000 条训练行和 2,000 条测试行，退出码为 0；产物位于 `.ocrmd/datasets/Teklia/CASIA-HWDB2-line/<提交>/`，不纳入 Git。
- 在受限网络环境重复执行同一命令，成功复用现有数据，未重新访问远端。逐张使用 Pillow 验证全部 10,000 张 PNG，确认标签键唯一、文本非空、图片数正确，且 `init.json`、`meta.json` 与标签中的 split 计数一致，资源状态为 `ready`。
- 同步后 28 项既有测试、Ruff 检查与格式检查、离线 `uv lock --check` 及 `git diff --check` 通过；未新增测试，未执行完整 split 下载、真实中断恢复或训练。README 与 AGENTS 未新增修改。

### CASIA 同步实施指导

- 实施指导第 13 节补充 `--only casia`、`--casia-full`、默认 8,000 条训练行加 2,000 条测试行、CASIA 目录与 `labels.tsv`/`meta.json` 格式、断点续跑及各资源状态说明，并注明 `pyarrow` 与 `pillow` 位于基础依赖。
- 验收：仅文档改动，`pytest` 28 项与 Ruff 检查通过。

### CASIA 同步文档

- README 补充 CASIA 资源同步说明：`--only casia`、默认 8,000 条训练行加 2,000 条测试行、导出目录与 `--casia-full`，并在来源与许可中标注 CASIA-HWDB2-line。
- 验收：仅文档改动，`pytest` 28 项与 Ruff 检查通过。

### CASIA 手写行图同步

- 在 `ocrmd_bootstrap` 登记 `Teklia/CASIA-HWDB2-line`（固定提交 `2974a15ceab0657047a28d2a71b76bd7544d4663`），`ocrmd sync` 增加 `--only casia`、`--casia-full`、`--casia-train-limit`（默认 8000）与 `--casia-test-limit`（默认 2000）。
- 通过 `HfFileSystem` + `pyarrow` 只读取所需 row group，导出 `images/{split}/NNNNNN.png`、`labels.tsv` 与 `meta.json`；`init.json` 的 `casia` 记录保存版本、模式与计数，按行号断点续跑，`--casia-full` 补齐完整 split。
- 基础依赖增加 `pyarrow` 与 `pillow`，不引入 `datasets` 或 pandas。
- 验收：28 项测试、Ruff 与格式检查通过；在 `/tmp` 实测 `--only casia --casia-train-limit 3 --casia-test-limit 2` 导出 3+2 张行图与标签后正常退出，未执行 1 万行正式同步。

### 基线识别命令

- 新增 `ocrmd baseline`，按 `--task` 选择七个官方任务提示词之一，输出纯文本，支持 `-o` 保存为 UTF-8 文件。
- 识别能力放在 `ocrmd_inference.recognition`，复用 `transformers_backend.generate`；该后端参数由 `InferenceOptions` 放宽为 `GenerationSettings` 协议，`infer` 的调用与行为不变。
- 命令行只负责解析初始化清单、转换参数和输出：`_model_from_workspace` 更名为 `model_from_workspace` 并供两个命令共用，`commands/baseline.py` 不与模型实现耦合。
- 以退出码 0/3/1/130 区分正常结束、到达长度上限、失败与用户中断；不创建结果目录，可追溯产物仍由 `infer` 提供。
- 实施指导补充命令行注册说明与 15.4 小节。

### 基线识别验收

- 在仓库外临时工作区手工写入 `init.json` 并用硬链接挂载真实 OvisOCR3 权重，实测 `文字识别`：输出「OvisOCR3 本地部署测试 / Invoice Total: 123.45」，20 个 token 正常结束，CPU 47.7 秒（含加载），退出码 0。
- 实测 `--task 公式识别 --max-new-tokens 4`：返回 4 个 token 的 LaTeX 前缀并提示到达上限，退出码 3。
- 缺少初始化记录时返回 1，并提示先执行 `ocrmd init --only model`。
- 16 项既有行为测试、Ruff 检查与格式检查通过；本次未新增测试，未验证 CUDA 与手写笔记质量。

### 命令改名

- 将 `ocrmd ocr` 改名为 `ocrmd baseline`：工具名与子命令不再重复，并与 `infer` 按产物区分（基座模型文本 / 带溯源的结果目录）。
- 同步命令模块文件名、注册表常量、实施指导 15.4 小节及本日先前条目中的命令名；参数、行为与退出码不变。
- 验收：`ocrmd baseline --help` 列出新命令，缺少初始化记录时仍返回 1；16 项既有测试、Ruff 与格式检查通过，纯改名未重复运行模型。

### 设备选择支持 MPS

- `--device` 增加 `mps`，`auto` 改为依次选择 CUDA、MPS、CPU；`infer` 与 `baseline` 同步。
- 生成后端抽出设备解析与精度选择：显式请求不可用设备时报错；CUDA 支持 bfloat16 时使用该精度，macOS 14 及以上的 MPS 同样使用 bfloat16，其余使用 float32。
- 元数据中的 `device_name` 对 MPS 记录设备名而非固定 `cpu`。
- 修正 `pipeline.py` 与 `recognition.py` 两处设备校验，避免命令行选项与实际校验不一致。

### 设备选择验收

- 本机 macOS、PyTorch 2.11.0、Transformers 5.10.1 实测：`baseline --device auto` 解析为 MPS，同一冒烟图 20 个 token 耗时 20.0 秒（此前 CPU 47.7 秒），输出与 CPU 一致，退出码 0。
- `infer --device mps --max-new-tokens 16` 实测成功，`metadata.json` 记录 `device: mps`、`device_name: mps`、`dtype: torch.bfloat16`，按上限结束返回 3。
- 22 项行为测试、Ruff 与格式检查通过；未验证 CUDA，未验证长输出下 bfloat16 与 float32 的差异。
