# Churk-Ben 的变更与验收记录

## 2026-12-16

### 实现 OvisOCR3 LoRA 训练、逐轮验证和最佳权重导出

- `ocrmd_training.train(TrainOptions(...))` 与 `ocrmd train` 使用 prepared 目录的 train 与 validation 清单，不以 test 选模型。复用 Apache-2.0 下 allenai/olmocr 固定提交 `f7cfe4c22098b154c76b6ec950d1c0a464eecf8d` 的 LoRA 配置、逐轮采样、梯度累积与裁剪、调度和合并思路，代码文件注明来源。适配 Qwen3.5 混合注意力、按有效回答 token 归一化和本地完整导出。
- 核对 7,200 条训练转录的文本 token 前缀及回答边界。CPU 首次试跑 5 行、批量 2、累积 2，更新分别包含 4 行和 1 行。验证成功后，基座的贪心生成配置因 temperature=0 未通过 Transformers 严格保存校验。导出时移除无效温度，保留贪心设置和结束 token。
- CPU 复测 `ocrmd train --device cpu --batch-size 2 --limit 3 --accumulation-steps 2 --epochs 2 --max-steps 2 --validation-limit 2 -o .ocrmd/training/cpu-sft-02`。默认秩 16，可训练参数 4,030,464，两步梯度范数约 0.25384 和 0.02303。两轮验证均为 5 次编辑 / 67 字符，按同分取较早轮次选中 checkpoint-1。以 `benchmark --model` 重载 merged 对照两条相同验证行，输出逐字节相同。逐一核对 60 个投影矩阵满足最佳适配器合并公式，其余 413 个张量与转换为 float32 的基座相同。
- 变长回答的稀疏投影损失和梯度与完整因果交叉熵对照通过。45 项测试、Ruff、格式、依赖及离线 wheel 构建检查通过。仅确认单机 CPU 小样本训练链路，未验证 CUDA 显存、正式训练、泛化提升或断点恢复。未执行测试集推理。

### 适配 OvisOCR3 手写行 SFT 批处理

- 新增并列包 `ocrmd_training`，以 `training` 可选依赖组复用推理依赖和 PEFT 0.22.0。按 Apache-2.0 保留来源，参考固定提交的 [olmOCR QwenDataCollator](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/train/train.py)，使用 OvisOCR3 processor 组织变长视觉 patch、网格和文本。训练与推理共用非思考前缀。
- 本机 CPU 用 train/000001、000002 验证合批，序列长度 466 和 317，22 个回答与结束 token 参与监督。`answer_loss` 的平均损失及模型内置完整投影损失均约 0.000316745，数值对照通过。锁文件、Ruff 和单图推理 8 项测试通过，尚未在 GPU 核验。

### 接入数据准备命令与独立验证集评测

- 新增 `ocrmd prepare` 和 `benchmark --validation DIR`。默认评测仍读取 CASIA test，验证协议单独记录完整验证清单指纹。更新命令行手册与实施指导。
- 本机在默认同步目录执行 prepare，输出 `.ocrmd/prepared/casia/`。原始 8,000 行训练样本分成 770 组，最大组 196 行。训练集 7,200 行、184,843 个计分字符，验证集 800 行、19,857 个计分字符。原测试 2,000 行不变，其中 308 行与划分后训练集整行重合、1,681 行共享连续 12 字。源标签及 lock.json 哈希未变。
- 重新加载全部训练及验证清单，独立核对并集等于原 train、无交集和共享 12 字片段。两次划分的训练清单 SHA-256 为 `35ed10e34d4e91ae5598bfa32db8dcf32024d9965881fe9b5be99c3c5e74e93b`，验证清单为 `1824015052f8d1b51d9df545df228ab32d8b5bf4a321c6524b523fe0d5245659`。
- 本机 CPU 运行 `benchmark --baseline --validation .ocrmd/prepared/casia --limit 5 --seed 42 --device cpu`，5 条验证行均正常结束。回放原 20 条 test 输出与旧报告对比，CER 差值为零，验证集与测试集报告交叉比较被拒绝。小样本仅验证入口。
- 以种子 42 抽取 32 条训练行，使用真实 processor 核对非思考前缀、逐字解码与 EOS（248046）。前缀占 314～554 token，回答含结束符 4～31 token。对其中 train/002054 遮蔽前缀后，真实模型单条 CPU float32 无梯度前向得到有限 loss（约 0.00278）。未训练或更新权重，未验收变长 batch、反向传播、跨机实测和完整 GPU 评测。
- 44 项测试、Ruff、格式检查、Git 空白检查、文档相对路径与离线 wheel 构建通过，wheel 包含数据包与新命令。

### 按手写行文本重合分组并审计划分

- 新增并列包 `ocrmd_data`，依赖标准库与 Pillow，纳入统一构建。评测与数据准备共用 `read_casia`，`prepare` 从原始 train 中分出验证集，`load_prepared` 对照本机标签、版本、清单与像素指纹加载，支持迁移到另一台机器。
- 核对[固定版本数据卡](https://huggingface.co/datasets/Teklia/CASIA-HWDB2-line/blob/2974a15ceab0657047a28d2a71b76bd7544d4663/README.md)及 Parquet 结构。上游另有 validation，未纳入本地同步。只读取该分区转录列与本地原始 8,000 条训练行比较，8,318 条中 997 条整行重合、5,506 条共享连续 12 字。图文列未提供显式书写者和文章标识。
- 本地试划分按种子 42、目标 10% 得到 7,200 训练行与 800 验证行，整行、连续 12 字与像素均无跨训练/验证重合。模拟断行传递分组、清单迁移、被替换清单及跨集合图片重复，相关 7 项测试和 Ruff 通过。不能据此保证文章或书写者隔离，未人工核验全部转录。

### 将推理与基线切换为手写文字识别

- `infer`、`benchmark --baseline` 和 `benchmark --model` 默认选择文字识别，批量评测默认读取 CASIA test，沿用基座 plain_ocr、512 token 上限和原像素预算。显式 Markdown 任务保留独立数据与输出格式。同步更新命令行手册、实施指导和资源描述。
- 评测保存原始纯文本、测试清单、聊天模板哈希、分项错误与 `errors.jsonl`，支持 `--limit` 配合 `--seed` 抽样、按协议逐行比较及汇总改善和退化数。
- 本机 CPU float32 运行 `uv run --no-sync ocrmd benchmark --baseline --limit 20 --seed 20261211`，默认 auto 选中 CPU。OvisOCR3 版本 `5b252386ba615bd464a5a26597560eaba87dae5c`，CASIA 版本 `2974a15ceab0657047a28d2a71b76bd7544d4663`。20 行全部正常结束，553 个参考字符，替换 2、删除 1、插入 0，CER 0.5425%，整行匹配 17/20。样本仅用于流程验证。
- 用 `--model` 指向相同权重，显式指定 `--dataset casia` 和 `--compare-to` 复跑同 20 行。逐行结果一致，汇总差值为零。核对两份报告的输入和参考哈希、提示词和聊天模板、原始输出、逐行评分与错误清单。结果位于 `.ocrmd/benchmarks/20261216-casia-cpu-20` 和同名 `-control` 目录。默认 `infer` 实测 test/000000 正常结束，原始与最终文本相同。
- 既有测试调整后 43 项通过，Ruff、格式、Git 空白、文档相对链接与离线 wheel 构建通过。未在 CPU 上运行全部 2,000 行，GPU 基线、上游完整 test、真实微调及泛化效果待验证。未改动 README 或 AGENTS。

### 接入 CASIA 测试行与字符错误分类

- 评测包直接读取行图目录或 TSV，只接受 test 行作为样本，核对路径、索引及元数据计数。支持确定性无放回抽样和纯文本参考清单，分解替换、删除、插入。
- 本地 2,000 行共 51,170 个计分字符，种子 20261211 抽 200 行得到 5,141 字符，与历史记录一致。以独立距离实现核对 16,002 组短文本的距离和分项恒等式。评测测试 6 项及 Ruff 通过。未执行完整模型评测。

### 确定中文手写行识别后训练方向

- 将实施指导主线调整为 OvisOCR3 纯文本转录、CASIA 基线、数据隔离、LoRA SFT 和独立泛化验收。Markdown 仅作历史任务参考。
- 本地核对 8,000 条 train 与 2,000 条 test。去 Unicode 空白后有 352 条测试行与训练文本整行相同，PNG 文件 SHA-256 跨集合无重合。单行 CPU 显式文字识别正常结束。Git 空白检查通过。
- 未确认文章或书写者独立性，未训练。按用户要求仅做 CPU 小样本验证，完整基线留待 GPU 环境。

## 2026-12-05

### README 命令行简介

- 添加约十行的 `ocrmd` 命令行介绍，包含环境要求、推理依赖安装、资源初始化、单图推理、结果位置及帮助入口。
- 同步当前状态与版本记录说明，移除命令行仍为占位程序等过时描述。
- 核对命令与现有参数声明一致，检查文档链接及 Markdown 围栏，`git diff --check` 通过；纯文档变更未运行模型或新增测试。

### 单张图片推理

- 新增并列包 `ocrmd_inference`，提供 `ModelSpec`、`InferenceOptions` 与 `infer` 接口；主包通过 `ocrmd infer IMAGE` 接入，业务包不依赖 CLI。
- 从初始化清单选择已就绪的固定模型版本，使用 Transformers 本地加载 OvisOCR3，采用官方 Markdown 提示词、非思考模板与贪心生成。
- 添加 `inference` 可选依赖组，锁定 Transformers 5.10.1、PyTorch 2.11.0 与 torchvision 0.26.0；构建列表纳入推理包，初始化与帮助命令保持可在无推理依赖的环境运行。
- 支持 CPU/CUDA 设备选择、生成长度和像素预算，校正 EXIF 方向、处理透明背景并拒绝多帧输入。
- 在独立结果目录保存处理后输入、提示词、原始 Markdown、输出 Markdown、有效图片裁剪及运行元数据；拒绝覆盖已有目录，不改写模型文本。
- 区分正常结束、截断、空回答、无效图片引用、异常与用户中断，保存版本、哈希、token 数、耗时及结束原因；部分完成返回 3，失败返回 1。
- 在实施指导中补充安装、调用、库边界、产物、退出状态和验证范围；CPU 安装使用 `+cpu` 分发，后续以 `--no-sync` 保留环境。

### 单张图片推理验收

- 16 项行为测试通过，其中新增 7 项针对回答 token 截取、EOS/长度边界、EXIF 后裁剪、原始输出保留、覆盖保护及异常/中断落盘的模拟场景；不加载模型权重，不断言自然语言识别结果。
- Ruff 检查、格式检查、`uv lock --check`、`git diff --check` 与源码包/wheel 构建通过。wheel 包含主包和推理包，未包含下载资源或评测空包。
- 在无 PyTorch 的隔离 wheel 环境验证导入、帮助、初始化预览，以及缺少推理依赖时的失败记录。
- 本机 Intel Core Ultra 7 155H、Python 3.12.13、PyTorch 2.11.0+cpu、torchvision 0.26.0+cpu、Pillow 12.3.0，设置 `OMP_NUM_THREADS=4` 和 `HF_HUB_OFFLINE=1`，使用已下载模型 revision `5b252386ba615bd464a5a26597560eaba87dae5c` 实测。
- 使用公开 [OCR 图片样例](https://huggingface.co/datasets/hf-internal-testing/fixtures_ocr/tree/main) 中的 `iam_picture.jpeg`（248×76）生成 2 个 token 并以 EOS 结束，总耗时约 6.8 秒；将预算设为 1 后保留输出并记录 `partial/length`，退出码为 3。
- 同源 `SROIE-receipt.jpeg`（463×463）生成 296 个 token，保存 Markdown/HTML 表格及 1 个有效图片裁剪，记录 `complete/eos`，总耗时约 25.0 秒。上述时间为单次功能实测，包含加载开销，不是性能基准。
- 实测产物位于 `.ocrmd/runs/iam-cpu-02/`、`.ocrmd/runs/iam-cpu-truncated/` 与 `.ocrmd/runs/receipt-cpu/`，不纳入 Git。GPU、整页中文手写笔记质量、正式评测和训练尚未验证；正常结束不代表识别准确。

### 主包命名与并列包布局

- 将主包从 `src/ocr_markdown/` 更名为 `src/ocrmd/`，同步业务代码、测试导入和实施指导中的路径。
- 在根目录 `pyproject.toml` 显式配置构建包列表；分发名称仍为 `ocr-markdown`，`ocrmd` 与兼容命令 `ocr_markdown` 均指向 `ocrmd:main`，模块入口改为 `python -m ocrmd`。
- 修订 `AGENTS.md`：功能按需抽离为 `src/` 下使用 `ocrmd_` 前缀的并列包，共用根目录依赖与构建配置；推理和评测包在实现功能时再创建。
- 整理 CLI 参数声明的格式。

### 包布局验收

- `uv sync --locked`、9 项既有行为测试、Ruff 检查与格式检查通过，未新增测试。
- 源码包及从源码包构建的 wheel 均成功生成；检查 wheel 包含主包全部 Python 文件、正确命令入口，且不包含旧导入包或未实现的功能包。
- 在仓库外验证 `ocrmd`、`ocr_markdown` 和 `python -m ocrmd` 的帮助、版本及初始化预览，预览未创建文件。
- 在隔离环境离线安装 wheel，执行 `python -I -m ocrmd init --dry-run` 成功；`git diff --check` 通过。

### 项目级提示与模块化约定

- 在 `AGENTS.md` 追加项目目标、技术路线、重建原则、开发环境、命令注册方式和资源管理约定。
- 鼓励按职责与复用需要抽离独立 module，统一使用 `ocrmd-` 项目或分发名称前缀，Python 导入包使用对应的 `ocrmd_` 前缀。
- 明确模块接口、依赖方向及适度拆分原则，避免循环依赖和过度拆分。

### 项目级提示验收

- 核对基础信息与项目配置、CLI 组织及实施指导一致，文档相对链接有效。
- `git diff --check` 通过；本次仅修改文档，未新增或运行测试。

### 资源初始化

- 实现 `ocrmd init`，默认下载 OvisOCR3 完整模型快照，并通过 `gh` 获取固定提交的 olmOCR 源码。
- 支持资源选择、自定义目录、模型 revision、下载端点、并发数和不联网的计划预览。
- 使用原子资源清单与文件锁；模型版本解析后锁定提交，支持下载恢复、文件大小校验及损坏文件重下。
- 已有源码的来源、提交或工作区状态不符合要求时停止，保护本地修改。
- 添加下载依赖、开发检查配置及锁文件，忽略资源目录并移除已跟踪的 Python 字节码。
- 在 `implementation-guide.md` 补充初始化命令、资源布局、版本与失败恢复语义。

### 验收

- 离线模拟验证模型版本锁定、失败后使用同一提交重试、文件完整性和分阶段状态保留；临时本地 Git 仓库验证检出、复用及修改保护。
- 模拟测试未验证真实字节级断点续传、GitHub 认证或网络故障恢复；原同进程持锁检查不能证明真实多进程竞争行为。
- Ruff 检查、包构建、CLI 帮助及模块入口验证通过；构建产物未包含下载资源或字节码。
- 实际获取 olmOCR 提交 `f7cfe4c22098b154c76b6ec950d1c0a464eecf8d`，重复初始化成功复用。
- 通过 `hf-mirror.com` 完整下载 OvisOCR3 提交 `5b252386ba615bd464a5a26597560eaba87dae5c`，37 个文件约 1.61 GiB，清单检查通过。
- 使用 `HF_HUB_OFFLINE=1` 再次运行全部资源初始化，源码与模型均成功复用。
- `uv lock --check`、`git diff --check` 及指导文档链接检查通过；尚未执行模型推理或训练兼容性验证。

### 测试精简

- 根据新增测试约束保留版本、重试、完整性、源码保护、分阶段状态、预览无副作用和代表性路径越界行为测试。
- 删除普通参数枚举、直观校验分支及同进程持锁测试；参数化展开后的测试数由 21 项减少为 8 项。
- 移除展示文案和异常消息匹配，保留退出码、异常类型、状态协议、文件内容和外部调用的断言。
- 将模拟下载恢复表述明确为失败后按同一提交重试，并在指导文档中说明模拟测试和网络实测的边界。

### 测试精简验收

- 8 项行为测试通过，Ruff 检查、格式检查及 `git diff --check` 通过。
- 本次只调整测试与文档，未重复下载模型或运行训练、推理。

### 命令行组合

- 使用 `Argument` 声明参数配置，支持构造解析器时求值的默认值和参数声明复用。
- 使用 `Command` 独立描述叶子命令或命令组，通过显式注册表递归组合子命令。
- 将初始化参数及执行适配迁移至 `commands/init.py`，顶层 CLI 只负责全局参数、解析与分发。
- 保持 `init` 的选项、默认值和退出码行为，在指导文档中补充新模块的接入方式。
- 增加一项组合行为测试，验证嵌套命令、共享参数、运行时默认值和退出码传递，不断言展示文案。

### 命令行组合验收

- 9 项行为测试及 Ruff 检查通过。
- 验证顶层与 `init` 帮助、初始化计划预览、模块入口及包构建。
- 本次为 CLI 结构调整，未重新下载资源或运行训练、推理。

## 2026-12-04

### 文档

- 新增 `implementation-guide.md`，细化 olmOCR 训练与推理复用边界、OvisOCR3 适配、重建契约、数据标注、评测及阶段验收。
- 区分已确认要求、上游源码事实与建议方案，记录调研提交和待验证条件。
- 编写不超过 100 行的 `README.md`，说明项目目标、技术路线、当前状态与文档入口。
- 本次仅调整文档，未实现模型接入或训练功能。

### 验收

- README 共 52 行，满足不超过 100 行的要求。
- Markdown 围栏、相对文件链接和 15 项来源索引检查通过。
- 文档状态表述与现有代码骨架一致，未将规划写成已完成能力。
- `git diff --check` 通过；文档变更不运行模型训练或推理测试。
