# 命令行手册

本手册说明当前已实现的命令；模型适配、输出契约和评分定义见[实施指导](implementation-guide.md)，实际验收范围见[变更记录](CHANGELOG/)。

## 1. 安装与入口

需要 Python `>=3.12` 和 `uv`，在项目根目录运行。安装 Python 依赖用 `uv sync`；准备模型、数据集等资源用 `ocrmd sync`，二者职责不同。

```bash
uv sync --locked                          # 只安装基础与开发依赖
uv sync --locked --extra inference        # 需要推理、评测时安装推理依赖
uv sync --locked --extra training         # 训练环境，包含推理依赖和 PEFT
uv run --no-sync ocrmd --help
uv run --no-sync ocrmd --version
uv run --no-sync ocrmd sync --help
uv run --no-sync ocrmd migrate --help
uv run --no-sync ocrmd prepare --help
uv run --no-sync ocrmd train --help
uv run --no-sync ocrmd infer --help
uv run --no-sync ocrmd benchmark --help
uv run --no-sync ocrmd rescore --help
```

安装后也可激活环境运行 `ocrmd`，或使用 `python -m ocrmd`。全局版本选项为 `-v/--version`，各子命令均支持 `-h/--help`。相对路径基于当前执行目录；使用别处的资源时显式传入 `--workspace`。

运行阶段、错误及中断提示通过统一日志写入标准错误，并持久化到当前执行目录的 `logs/ocrmd-<UTC 时间>-<进程号>.log`。每个进程独立文件，同进程同目录重复初始化复用文件；UTF-8 日志包含时间、级别、来源和消息，不包含 Rich 进度条。资源列表、预览计划和最终结果摘要仍在标准输出，不将其或第三方原生下载输出复制到日志。帮助、版本、`--list` 及 `--dry-run` 不创建日志文件；日志目录不可写时返回错误，不执行命令。`logs/` 已加入 Git 忽略规则，历史日志不自动删除。重定向输出时不强制颜色或动态刷新。

Windows x64 上，`inference` 和 `training` 都从 PyTorch 官方 CUDA 13.0 源安装 `torch` 和 `torchvision`。其他依赖和平台仍使用默认源。版本选择取决于平台，不检测显卡。只需 CPU 版时按下节安装。

**更新训练环境时请保留 `--extra training`**。单独运行 `uv sync` 会移除推理和训练依赖，重新运行 `uv sync --locked --extra training` 即可恢复。只更新基础依赖并保留额外安装的包时使用 `uv sync --locked --inexact`。

### 1.1 CPU 环境

```bash
uv sync --locked
uv pip install --no-sources --torch-backend cpu -e '.[inference]'
uv run --no-sync ocrmd infer notes.jpg --device cpu
```

`--no-sources` 忽略项目指定的 CUDA 源，`--torch-backend cpu` 选择 CPU 版。该安装方式单独解析传递依赖。后续用 `uv run --no-sync` 保留 CPU 环境，避免按项目锁文件切回默认版本。

如需限制 CPU 线程数，先设置 `OMP_NUM_THREADS`（例如 PowerShell 中 `$env:OMP_NUM_THREADS = "4"`），再执行命令；这不是通用最优设置。

## 2. sync：选择与同步资源

`ocrmd sync` 从资源目录中选择模型、数据集及上游源码。无选择参数时进入终端交互：展示名称、用途、体积提示和本地锁记录，输入序号或名称多选，确认计划后执行；默认不选择任何资源，回车、EOF 或拒绝确认均不写文件。状态展示不代表文件已经校验，实际校验发生在同步阶段。

资源同步只需基础依赖，不需要 PyTorch；当前支持 `gh`（GitHub）和 `hf`（Hugging Face），GitHub 源码使用 `gh` 与 `git`。不会执行下载仓库中的代码。

同步时显示当前资源序号和阶段：终端中的文件校验、行图校验及导出使用 Rich 进度条，展示真实计数、耗时和可估算的剩余时间；恢复导出从已完成行数开始，总量未知时不显示百分比。HF 下载保留库自带进度，Git 克隆和检出实时透传原生命令输出。重定向输出时，项目进度条关闭，保留阶段与周期日志。

```bash
uv sync --locked --inexact                               # 保留已安装的推理和训练依赖
uv run --no-sync ocrmd sync                              # 交互选择，不默认下载全部
uv run --no-sync ocrmd sync --list                       # 查看目录和锁记录，不联网
uv run --no-sync ocrmd sync --resources ovisocr3 casia
uv run --no-sync ocrmd sync --resources casia             # 默认行数上限
uv run --no-sync ocrmd sync --resources casia --full      # 补齐完整 split
uv run --no-sync ocrmd sync --all                        # 明确下载全部登记资源
uv run --no-sync ocrmd sync --catalog resources.local.toml --resources notes
uv run --no-sync ocrmd sync --resources casia --limit casia:train=100 --limit casia:test=20
uv run --no-sync ocrmd sync --resources omnidocbench --dry-run
uv run --no-sync ocrmd migrate --dry-run                # 预检旧清单及目录迁移，不写盘
uv run --no-sync ocrmd migrate                          # 离线迁移清单与已有资源目录
```

已有 CUDA/CPU 专用环境使用 `--no-sync`，避免重新安装项目默认推理依赖。模块入口 `python -m ocrmd` 提供相同功能。

| 参数 | 用途 |
| --- | --- |
| `--catalog PATH` | 加载 TOML 扩展目录；同名条目完整替换内置条目，不隐式合并字段 |
| `--resources NAME ...` | 按名称选择资源，适合脚本；显式选择直接执行，不再弹出确认 |
| `--all` | 明确同步当前目录全部资源，包括自定义登记项 |
| `--interactive / -i` | 在所有或显式指定的候选资源中交互选择 |
| `--yes / -y` | 跳过交互选择后的执行确认，不自动全选；不使无选择的非终端调用开始下载 |
| `--list` | 列出目录、体积提示及本地锁记录，不联网或迁移 |
| `--workspace PATH` | 资源目录，默认当前执行目录下的 `.ocrmd` |
| `--revision NAME=REV` | 覆盖所选资源版本，可重复；Git 来源要求完整 40 位小写 SHA |
| `--limit NAME:SPLIT=N` | 覆盖行图 split 的导出上限，可重复；已有较大子集不缩减 |
| `--full` | 对所选行图资源导出完整 split；已有完整数据保持完整模式 |
| `--endpoint URL` | Hub 下载端点，默认 `HF_ENDPOINT` 或官方站点 |
| `--max-workers N` | Hub 快照文件下载并发数，默认 4；不用于 parquet 行图导出 |
| `--dry-run` | 预览所选计划，不联网或写盘；无选择时预览全部，不实际下载 |

非终端环境无资源选择时返回错误，不读取管道答案、不默认下载全部。`--resources` 与 `--all` 互斥。资源选择、版本和行数统一使用具名参数，不再保留旧的类别选择、模型/数据集专用 revision 或 CASIA 专用参数；修改来源仓库使用 `--catalog`。旧清单与已有资源必须先执行独立的 `migrate`，不再支持 `sync --migrate-lock` 或其他入口的隐式迁移。

认证使用 Hub 登录状态或 `HF_TOKEN`，端点不接受嵌入凭据；锁文件不保存 token。体积提示来自资源目录，不是精确下载量或空间配额；未知大小不会显示为零。

### 2.1 登记自定义资源

内置目录为 [resources.toml](../src/ocrmd_bootstrap/resources.toml)，通过 `--catalog` 加载项目外的扩展目录也可登记资源。资源无最小体积限制；新增同类资源无需修改 CLI、清单结构或下载分派代码。以下为占位仓库示例，使用前替换来源：

```toml
schema_version = 2

[[resources]]
name = "notes"
platform = "hf"
kind = "dataset"
strategy = "snapshot"
source = "your-org/handwritten-notes"
revision = "main"
description = "人工核验的页图与 Markdown 配对"
size_hint = "待核对上游体积"
allow_patterns = ["images/**", "labels.jsonl"]
```

| 平台与下载方式 | 配置与边界 |
| --- | --- |
| `hf + snapshot` | `kind = "model"` 或 `"dataset"`；`source` 为 `namespace/name`；省略 `allow_patterns` 下载完整快照，指定时只下载匹配文件；零匹配报错 |
| `gh + git` | `kind = "source"`；`source` 为 `owner/repo`（如 `allenai/olmocr`），不包含 URL 或 `.git` 后缀；固定完整 SHA；不自动切换或覆盖脏工作区 |
| `hf + parquet_lines` | `kind = "dataset"`；`source` 为 `namespace/name`；`splits = { train = "data/train.parquet" }` 和 `limits = { train = 8000 }`；每个 split 对应一个 parquet 文件；默认列名为 `image`、`text`，可用 `image_column`、`text_column` 覆盖 |

`platform` 决定平台身份，`strategy` 决定下载或导出方式，按二者组合分派；`kind` 描述资源用途，不参与目录命名。资源目录统一为 `<workspace>/<platform>/<namespace>/<name>/<解析 SHA>/`。不支持的组合在联网前拒绝；不同类别或策略不能共用同一物理目录，应使用不同 workspace。

旧扩展 TOML 需手动改为 `schema_version = 2`，增加 `platform`，将 `hub` 改为 `snapshot`、GitHub URL 改为 `owner/repo`；`migrate` 只处理锁文件及资源目录，不修改用户配置文件。

行图策略支持二进制图片列，或含 `bytes` 的图片结构列；文本列必须为字符串。不支持仅外部图片路径、任意压缩包或任意配置脚本，新的传输格式需增加明确的下载策略。CASIA 是该策略的一项内置配置，不再有专用下载分支。

`name` 是锁记录键。默认模型为 `ovisocr3`，文字识别评测使用 `casia`。其他模型通过 `--model` 指定本地目录。CASIA-HWDB2-line 仅限非商业科研，使用前请核对原始条款。

### 2.2 锁文件与恢复

```text
.ocrmd/
├── lock.json
├── init.json.bak / lock.json.bak        # 对应迁移前清单的原始备份
├── .init.lock                         # 跨版本共用的进程互斥锁
├── hf/<组织或作者>/<仓库或模型>/<解析提交>/
│   ├── images/<split>/*.png            # 行图策略产物
│   ├── labels.tsv
│   └── meta.json
└── gh/<组织或作者>/<仓库>/<固定提交>/
```

`lock.json` 为 `schema_version: 4`，统一使用 `resources` 对象按资源名称登记平台、来源、请求版本、解析 SHA、目录、策略、类别和状态。快照保存文件清单及筛选条件；行图保存导出配置、上限、计数和已知实际 split 行数。

- 普通读取只接受 v4，遇到旧清单提示执行 `ocrmd migrate --workspace DIR`。该命令集中处理 v1/v2 `init.json` 和 v3 `lock.json`：旧 `model`、`source` 分别映射为 `ovisocr3`、`olmocr`，数据集保留原名称；解析平台并规范化策略，将清单登记的资源目录移动到新布局，更新 `local_path`。不扫描或移动未登记的历史目录，不重新解析版本、不联网、不下载。
- `migrate --dry-run` 预检并打印计划，不创建锁、备份或目录。实际迁移在 `.init.lock` 内预检所有资源，拒绝目标已存在、不同资源目标冲突、路径越界、嵌套或链接；缺少仓库身份或解析 SHA 时停止。源目录已缺失的记录只更新路径，不凭空生成文件；资源完整性仍由同步校验。
- 移动前保存原始清单为同名 `.bak`；不同内容的备份不覆盖，同内容备份允许失败后重试。目录移动完成后原子提交 v4 清单；普通异常或键盘中断时回滚已完成移动，保留备份。成功迁移旧 `init.json` 后删除原文件，其内容可从备份恢复。进程强杀或断电不属于异常回滚保证，需结合备份及实际目录恢复后重试。已是 v4 时重复迁移不做修改。
- 新锁存在时优先使用它；损坏或未知版本的新锁报错，不回退旧记录覆盖新状态。升级为单向操作，旧程序不能读取新锁；不要用旧版本继续操作同一资源目录。
- Hub 分支/标签首次解析后复用同一 SHA；重试不追踪分支。更改筛选规则时重新获取固定 SHA 的文件清单；显式修改 revision 可选择另一版本，历史目录不删除。
- 快照复用前检查文件存在性及大小，损坏时重新获取；这不是内容哈希验证。Git 来源检查 origin、提交及工作区，保留用户修改。
- 行图复用前核对标签结构和 PNG 可解码性；缺图、坏图或半条标签重新补齐。图片、标签和元数据均原子替换，元数据保存成功后才标记 `ready`。修改图片列、文本列或 split 路径需要新的 workspace，避免混合不同标注。
- 行图恢复跳过已完整导出的行组；部分缺失的行组可能重复读取，文件元数据也可能重新请求。这是按样本恢复，不承诺持久化 parquet 缓存或字节级断点续传。行数小于配置上限的 split 按实际行数复用。
- 后续资源失败不撤销前面完成的资源；未完成项保持 `downloading`。下载目录、权重与实验产物不提交 Git，自定义目录建议位于仓库外。
- `sync` 只准备资源，不验证模型训练/推理兼容性，不进行内容润色或标注转换。

成功或用户在交互中取消返回 0，资源/配置错误返回 1，参数解析错误返回 2，键盘中断返回 130。

### 2.3 prepare：准备手写行训练集和验证集

`prepare` 在 CPU 上读取本地 CASIA，按文本重合分组。仅从 train 划出验证行，test 保持原样。命令不会下载模型、训练或修改同步目录。

```bash
uv run --no-sync ocrmd sync --resources casia
uv run --no-sync ocrmd prepare
uv run --no-sync ocrmd prepare --seed 42 --validation-ratio 0.1 -o .ocrmd/prepared/casia-repeat
```

| 参数 | 行为 |
| --- | --- |
| `--workspace DIR` | 默认 `.ocrmd`，从锁文件读取已就绪的 casia 资源 |
| `--dataset DIR` | 显式指定含 labels.tsv 和 images 的同步目录，可脱离锁文件使用 |
| `--seed N` | 划分种子，默认 42。数据与参数固定时不依赖 TSV 行顺序 |
| `--validation-ratio R` | 目标比例，默认 0.1，须大于 0 且小于 1。按完整组分配，实际数量以报告为准 |
| `-o/--output DIR` | 默认 `<workspace>/prepared/casia`，须为数据源外的新目录。复用已有划分时直接传给评测 |

输出目录包含 `train.jsonl`、`validation.jsonl` 和 `audit.json`。清单记录用途、相对同步目录的图片路径、原始文本及 RGB 指纹。审计报告记录版本、分组参数、数量、清单 SHA-256 和各集合间的重合行数。短行只检查整行相等。方法与局限见[实施指导](implementation-guide.md#73-数据划分与增强)。

另一台机器可用相同版本、同步行数和参数重新生成清单，对照 `audit.json` 的 `manifests`。也可在已同步相同数据的机器上直接复用整个输出目录。清单不含图片，属于本地实验产物，不提交 Git。

验证集用于选模型。模型就绪后可用以下命令先检查小样本，再运行验证集评测。

```bash
uv run --no-sync ocrmd benchmark --baseline --validation .ocrmd/prepared/casia --limit 5 --seed 42 --device cpu
uv run --no-sync ocrmd benchmark --baseline --validation .ocrmd/prepared/casia --device cuda -o .ocrmd/benchmarks/val-base
```

`--validation` 接收含审计报告的目录。不要把训练清单或验证清单当作 `--dataset` 的自有参考 JSONL。使用自定义数据源时，评测也需通过 `--dataset` 指定对应的 CASIA 同步目录。评测的 `--seed` 仅控制当前分区内的抽样，不重新划分。

## 3. infer：单张图片推理

```bash
uv run --no-sync ocrmd sync --resources ovisocr3
uv run --no-sync ocrmd infer notes.jpg
uv run --no-sync ocrmd infer notes.jpg --model experiments/checkpoint-1000
uv run --no-sync ocrmd infer formula.png --task "公式识别" -o .ocrmd/runs/formula-01
uv run --no-sync ocrmd infer notes.jpg --device cuda --max-new-tokens 4096
uv run --no-sync ocrmd infer line.png --prompt my-ocr-prompt.txt
uv run --no-sync ocrmd infer notes.jpg --task "笔记转 Markdown"
uv run --no-sync ocrmd infer notes.jpg --task "文档转 Markdown"
```

| 参数 | 行为 |
| --- | --- |
| `image` | 单帧图片路径；多页 PDF、动画须先拆成单张图片 |
| `--model DIR` | 完整本地模型或 checkpoint；省略时使用资源锁中的 `ovisocr3` |
| `--task NAME` | 默认 `文字识别`（`plain_ocr`），含空格的任务名须加引号 |
| `--prompt FILE` | 覆盖任务提示词；仍按 `--task` 决定输出格式。显式提供提示词时不再为本地 checkpoint 回退查找基座 prompts |
| `-o/--output DIR` | 新结果目录；省略时自动创建于 `<workspace>/runs/`，拒绝覆盖已有目录 |
| `--workspace DIR` | 默认 `.ocrmd`；读取 v4 锁文件，旧资源先执行 `migrate` |
| `--device auto/cpu/cuda/mps` | 默认 `auto`，依次选择 CUDA、MPS、CPU；显式请求不可用设备时报错 |
| `--max-new-tokens N` | 默认 4096，必须大于零；到达上限保留已有输出并报告部分完成 |
| `--min-pixels N` | 默认 200704（448 × 448），不得小于 1024 |
| `--max-pixels N` | 默认 8294400（2880 × 2880），不得小于最小预算 |

任务名为：`笔记转 Markdown`、`文字识别`、`文档转 Markdown`、`结构化文档 JSON`、`版面检测`、`公式识别`、`图表解析`、`信息提取`。

模型只从本地加载；完整 checkpoint 需包含配置、权重及 tokenizer/processor。默认使用模型的 `prompts/plain_ocr.txt`。选择官方任务、未指定 `--prompt` 且缺少 prompts 时，单页推理复用已同步原始模型的提示词。暂不直接加载 LoRA adapter，需先合并导出；使用完整、自包含的本地模型时不要求资源清单。

默认保存 `input.png`、`prompt.txt`、`raw.txt`、`output.txt` 和 `metadata.json`。显式选择 Markdown 任务时保存 `raw.md`、`output.md` 和有效图片裁剪。内容不默认润色、纠错或重写。`complete` 只表示执行完成，不证明识别准确。详细输出协议见[推理结果与失败语义](implementation-guide.md#152-结果状态与失败语义)。

### 3.1 笔记结构重建提示词

复查旧实验可显式指定 `--task "笔记转 Markdown"`，使用项目的 [notes-to-markdown-v1.txt](../src/ocrmd_inference/prompts/notes-to-markdown-v1.txt)。`--task "文档转 Markdown"` 使用模型官方文档提示词。单独传入提示词不会切换输出格式。任务约定见[实施指导](implementation-guide.md#23-当前笔记任务约定)。

## 4. benchmark：批量评测

`benchmark` 默认以 `文字识别` 任务评测 CASIA-HWDB2-line。基座和完整本地模型均使用已同步基座的 `plain_ocr.txt`，可以用 `--prompt` 固定其他指令。执行比较时保持样本、提示词、聊天模板、设备和生成预算一致。

### 4.1 准备资源和运行基线

```bash
uv run --no-sync ocrmd sync --resources ovisocr3 casia
uv run --no-sync ocrmd benchmark --baseline --limit 20 --seed 20261211 --device cpu
uv run --no-sync ocrmd benchmark --baseline --device cuda -o .ocrmd/benchmarks/casia-base
```

第二条命令只做小样本检查。第三条命令遍历本地已同步的全部 test 行。默认同步取上游 train 前 8,000 行、test 前 2,000 行，评测跳过 train。若曾指定其他上限或 `--full`，请核对报告中的 `dataset.available_samples` 和 `dataset.upstream_test_samples`。要固定本地前 2,000 行可加 `--limit 2000`，不足时仅评测已有行。切换数据规模后重新建立基线。

### 4.2 比较模型与选择数据

```bash
uv run --no-sync ocrmd benchmark --model experiments/merged --device cuda --compare-to .ocrmd/benchmarks/casia-base/report.json
uv run --no-sync ocrmd benchmark --baseline --dataset casia --limit 200 --seed 20261211
uv run --no-sync ocrmd benchmark --baseline --dataset testset/labels.tsv
uv run --no-sync ocrmd benchmark --baseline --dataset testset/samples.jsonl
uv run --no-sync ocrmd benchmark --baseline --task "笔记转 Markdown" --dataset omnidocbench
```

| 参数 | 行为 |
| --- | --- |
| `--baseline` 或 `--model DIR` | 必选其一。原始 OvisOCR3 或完整本地模型，adapter 需先合并 |
| `--dataset NAME或PATH` | 内置资源名 `casia` 或 `omnidocbench`，也可传同步目录、行图 TSV 或自有 JSONL 文件 |
| `--validation DIR` | 使用 prepare 输出的验证集，省略时 CASIA 读取 test。两者报告不能直接比较 |
| `--task NAME` | 默认 `文字识别`，默认数据为 CASIA。显式选择 `笔记转 Markdown` 或 `文档转 Markdown` 时默认使用 OmniDocBench |
| `--prompt FILE` | 覆盖任务提示词。自有模型、数据路径与提示词可脱离锁文件使用 |
| `--limit N` | 按图片名排序取前 N 个样本，省略时处理全部 |
| `--seed N` | 与 `--limit` 合用，从排序后的本地样本无放回抽样，再按图片名排序。样本池变化时同种子可能选中不同样本 |
| `--max-new-tokens N` | 文字识别默认 512，Markdown 默认 4096 |
| `--compare-to FILE` | 已完成、相同协议的 report.json，差值均为本次减参考 |
| `-o/--output DIR` | 新目录，默认自动创建于 `<workspace>/benchmarks/`，拒绝覆盖 |
| `--workspace`、`--device`、`--min-pixels`、`--max-pixels` | 与 `infer` 相同 |

行图 TSV 使用 `sync` 的四列表头 `split`、`index`、`image`、`text`，测试图片路径形如 `images/test/000123.png`。自有 JSONL 每行提供图片与参考文件，路径相对清单目录且必须位于其内。纯文本任务示例如下，Markdown 任务使用对应的 Markdown 参考文件。

```json
{"image": "images/line-001.jpg", "reference": "references/line-001.txt"}
```

### 4.3 结果与错误复核

- `report.json` 包含模型身份、样本清单、协议指纹、逐样本状态和汇总。主指标为 `sequence_cer`，同时统计整行匹配率、替换、删除、插入和完整完成率。比较时查看逐行 `edits_delta` 及汇总 `improved`、`regressed`。
- `errors.jsonl` 保存转录有差异或执行未完整结束的样本，含原始参考、预测、错误计数和推理目录。没有差异或失败时文件为空。
- `prompt.txt` 保存实际指令，`samples/` 和 `references/` 保存逐样本结果及参考。失败按空预测、截断按已有输出计分，均保留在分母中。中断时保留已完成条目，无最终汇总，暂不支持断点续跑。

评分仅移除 Unicode 空白，保留大小写和标点。Markdown 序列距离还包括结构标记差异。详细定义见[批量评测说明](implementation-guide.md#155-批量评测与基线)。

### 4.4 手写行标点评分

文字识别报告同时给出严格 CER（`sequence_cer`）、加权 CER（`weighted_cer`）和标点错误率（`punctuation_error_rate`）。训练选模、整行匹配、错误清单和 Markdown 评分沿用严格规则。两种 CER 都以去除 Unicode 空白后的参考字符总数为分母，分别累加各行的最短编辑距离。加权分数不会改写原文或预测。

| 手写行编辑 | 代价 |
| --- | ---: |
| `，．：；！？（）` 与对应的 `,.:;!?()` 仅宽度不同 | 0 |
| `、` 和中英文逗号互换 | 0.25 |
| `。` 和半角或全角点号互换 | 0.5 |
| 上述标点的插入或删除 | 0.5 |
| 其他编辑，包括标点与汉字互换 | 1 |

版本 `handwriting-punctuation-v1` 在去空白后分别检查参考和预测。成对反引号或美元符号包围的片段、紧跟 ASCII 字母数字或下划线的单层圆括号、数字前的小数点以及 ASCII 字母数字或下划线之间的逗号、顿号、点号、句号、冒号和分号，均严格计分。例如 `3.14` 漏点和 `a,b` 改为 `a，b` 各计 1。规则无法识别全部代码和公式，技术内容请同时查看严格 CER。

标点错误率按严格对齐中涉及上述标点的编辑次数除以参考标点总数，每次替换至多计一次。分母为零时记录 `null`，误插入仍计入全局编辑数。该指标可能超过 100%。报告以独立字段 `handwriting_version` 标识规则，保留原有严格协议指纹。`--compare-to` 仅在双方加权版本一致时额外给出加权编辑数差、加权 CER 差、加权改善和退步行数、标点错误率差。

### 4.5 rescore：离线重算文字识别报告

```bash
uv run --no-sync ocrmd rescore .ocrmd/benchmarks/casia-base/report.json
uv run --no-sync ocrmd rescore .ocrmd/benchmarks/casia-base/report.json -o .ocrmd/benchmarks/casia-base-weighted.json
```

输入为已完成的文字识别原始报告，保留同目录的 `references/` 和 `samples/`。重算读取已保存的参考与预测，核对协议指纹、参考哈希和严格编辑计数，无需加载模型或重新推理。失败样本仍按空预测计分，截断样本使用已保存的部分输出。旧报告没有预测文件哈希，严格计数相同无法保证文件内容完全相同。

省略 `-o` 时仅打印汇总。指定输出时写入新的 JSON 文件，拒绝覆盖。该文件包含当前版本的逐样本分数和汇总，可用于 `benchmark --compare-to`。不会复制推理产物或沿用旧模型差值。再次重算请使用原始报告。

## 5. train：手写行 LoRA 监督微调

训练使用已同步的 OvisOCR3、`plain_ocr.txt` 和 `prepare` 生成的清单。每轮对独立划出的 validation 做贪心生成，以字符错误率最低的适配器导出完整模型。默认测试集不参与训练和选模。

### 5.1 准备与小样本检查

在新环境安装训练依赖并同步资源。若已有专用 PyTorch 环境，可先用 `uv sync --locked --extra training --dry-run` 核对是否会替换现有分发。仅使用 CPU 的环境可按第 1.1 节安装，将其中的 `.[inference]` 换为 `.[training]`。

```bash
uv sync --locked --extra training
uv run --no-sync ocrmd sync --resources ovisocr3 casia
uv run --no-sync ocrmd prepare
```

已有 `.ocrmd/prepared/casia` 时直接复用，核对其 `audit.json` 的来源与清单指纹。首次在 GPU 上建议先用以下命令检查前向、反向、验证与合并所需的资源。

```bash
uv run --no-sync ocrmd train --device cuda --limit 32 --validation-limit 8 --max-steps 4 -o .ocrmd/training/smoke
uv run --no-sync ocrmd benchmark --model .ocrmd/training/smoke/merged --validation .ocrmd/prepared/casia --device cuda --limit 8 --seed 42 --compare-to .ocrmd/training/smoke/checkpoint-4/validation/report.json
```

上述示例假设至少有 32 条训练行，批量 1、累积 8、训练 1 轮。其他配置以 `training.json` 的 `best_checkpoint` 为准。合并前后计算精度可能有差异，应核对逐行预测。CPU 快速检查可选 `--device cpu --limit 2 --validation-limit 1 --max-steps 1`。仅指定 `--max-steps` 不会限制验证集大小。

### 5.2 正式训练和对照

```bash
uv run --no-sync ocrmd train --config configs/casia-lora.toml --device cuda -o .ocrmd/training/casia-sft
uv run --no-sync ocrmd infer line.png --model .ocrmd/training/casia-sft/merged
uv run --no-sync ocrmd benchmark --model .ocrmd/training/casia-sft/merged --device cuda --compare-to .ocrmd/benchmarks/casia-base/report.json
```

最后一条命令需要第 4.1 节的同协议 test 基线。实验前固定数据版本和拆分，训练期间使用 validation 选择超参数，最终配置确定后再比较 test。默认 CUDA 可用且支持 BF16 时使用 BF16 基座，其他情况使用 float32。最终合并在 CPU 上使用 float32，当前基座的完整模型约需 3.2 GiB 磁盘，另需适配器及逐轮评测空间。

| 参数 | 默认值及行为 |
| --- | --- |
| `--workspace DIR` | `.ocrmd`，读取基座和 CASIA 锁记录 |
| `--dataset DIR`、`--prepared DIR` | 默认使用锁定的 CASIA 目录和 `<workspace>/prepared/casia`。自定义路径须指向对应的同步目录和划分目录 |
| `-o/--output DIR` | 默认在 `<workspace>/training/` 下创建，拒绝覆盖已有目录 |
| `--device auto/cpu/cuda` | auto 优先 CUDA，否则使用 CPU。指定 cuda 且不可用时退出 |
| `--epochs N`、`--max-steps N` | 默认 1 轮，更新次数可额外设上限。达到上限时验证并导出 |
| `--batch-size N`、`--accumulation-steps N` | 默认每批 1 行，累积 8 批更新一次。每轮最后不足一组时也执行更新 |
| `--learning-rate R` | AdamW 初始学习率 0.0001，线性衰减，梯度范数上限 1 |
| `--rank N`、`--alpha N` | LoRA 默认秩 16，alpha 32 |
| `--seed N` | 默认 42，控制参数初始化、训练和验证抽样、逐轮打乱，不改变 prepare 的原始划分 |
| `--limit N`、`--validation-limit N` | 分别限制训练与验证样本数，默认各自全部。验证子集跨轮固定，清单仍完整校验 |
| `--max-length N` | 默认 2048，包含图像、指令、回答及结束符。超长时报错，不截断监督目标 |
| `--config FILE` | 使用 TOML 中的训练参数，显式命令行参数优先 |
| `--resume DIR` | 从未完成的训练目录原地恢复，不能同时指定 `-o` |
| `--save-steps N` | 每 N 次优化器更新保存一次快照，默认 100。首步和验证前后额外保存 |
| `--patience N` | 连续 N 轮验证 CER 未严格下降时停止并导出最佳模型，默认关闭 |
| `--keep-checkpoints N` | 默认保留全部。设限时在已验证的适配器中保留最佳及最近的其他权重，共至多 N 份。设为 1 只保留最佳。保留各轮验证报告 |

### 5.3 配置与断点续训

[示例配置](../configs/casia-lora.toml)使用 3 轮，不加载配置时默认 1 轮。配置文件只接受 `[training]` 表，使用上表中训练参数对应的下划线名称，例如 `batch_size` 和 `learning_rate`。资源位置、输出目录和续训目录通过命令行指定。临时调整参数可使用 `--config configs/casia-lora.toml --epochs 2`。

若第 5.2 节的训练中断，在同一工作区运行以下命令，无需重传原配置。

```bash
uv run --no-sync ocrmd train --resume .ocrmd/training/casia-sft
```

- 保留完整训练目录和原资源。续训读取 `training.json` 的参数，核对快照中的基座版本、训练与验证清单、提示词、模板、训练参数、实际设备和精度。更改超参数或增加训练轮数时须新建实验。
- 从最近一次写完的 `resume.pt` 继续。快照之后的更新会重算，`steps.jsonl` 先回退到快照位置。验证中断时重新验证，原有目录保留，新目录带 `-attempt-N` 后缀。仅导出中断时可重试导出。
- 首次快照尚未写完、旧版仅有适配器、已有 `merged/` 或其他进程正在使用目录时，均不支持续训。只加载可信的本地训练产物。

### 5.4 训练产物

- `training.json` 保存状态、参数、版本、数据与提示词指纹、可训练参数名、验证摘要和最佳 checkpoint。CUDA 路径记录训练阶段峰值已分配显存。
- `selection.txt` 为入选的训练样本池，`prompt.txt` 为实际提示词，`steps.jsonl` 逐次记录更新步、已用样本数、有效回答 token 数、平均损失、裁剪前梯度范数与学习率。
- `resume.pt` 是滚动覆盖的训练快照，保存当前 LoRA 权重、优化器、学习率调度器、随机状态、采样进度及指标。可从 `training.json` 的 `saved_step` 查看已保存步数。
- `curves.svg` 随快照刷新，浏览器可直接打开。横轴为优化器更新步数，训练损失、学习率和裁剪前梯度范数按步记录，验证 CER 仅在完成验证的步数上绘点。
- `checkpoint-<步数>/` 默认包含 LoRA 适配器及 `validation/report.json` 等逐行评测结果。验证中若出现失败样本，停止选模并保留错误记录。截断按实际输出计分。CER 同分取较早轮次。
- `merged/` 是可传给 `infer` 或 `benchmark` 的完整模型。训练仅支持单设备。推理不能直接使用适配器目录或训练快照。

### 5.5 从零训练 CNN + Transformer 手写行模型

指定 `--arch hybrid` 时，训练只需 CASIA 行图和第 2.3 节生成的划分。安装 `inference` 或 `training` 依赖组均可，无需同步 OvisOCR3。省略架构时沿用 LoRA。

以下命令用 4 行训练、2 行验证，完成两次更新并保存一个可独立重载的模型。请使用新输出目录，并把 `line.png` 换成一张横向手写行图。

```bash
uv run --no-sync python -m ocrmd train --arch hybrid --limit 4 --batch-size 2 --validation-limit 2 -o .ocrmd/training/hybrid-demo
uv run --no-sync python -m ocrmd infer line.png --model .ocrmd/training/hybrid-demo/checkpoint-2
uv run --no-sync python -m ocrmd benchmark --model .ocrmd/training/hybrid-demo/checkpoint-2 --validation .ocrmd/prepared/casia --limit 2 --seed 42
```

- 正式实验请去掉两个抽样上限。词表只包含选中训练行的字符和四个特殊符号，保留大小写、标点及空白。模型无法直接输出词表外的字符。
- 行图转灰度并等比缩放至高 48 像素，宽度上限 4096。水平每 8 像素对应一个编码位置，CTC 要求位置数至少等于字符数加相邻重复次数。标注含结束符最多 128 个位置。超限报错，保留原始标注。
- 默认批量 8、1 轮、AdamW 初始学习率 0.0003，按余弦衰减。损失为 0.3 倍 CTC 加 0.7 倍自回归交叉熵。支持第 5.2 节中的设备、学习率、批量、轮数、抽样、步数、快照和早停选项。不要传入 `rank`、`alpha`、`accumulation_steps`、`max_length` 或 `keep_checkpoints`。
- 每轮保存完整的 `checkpoint-<步数>/`，内含 `config.json`、`tokenizer.json` 和 `model.safetensors`。按验证 CER 选择最佳目录，见 `training.json` 的 `best_checkpoint`。训练中断后用 `ocrmd train --resume 训练目录` 继续，程序自动识别架构。
- 验证、推理和评测使用 Transformer 贪心解码，仅支持无提示词的文字识别。固定行高，不使用 OvisOCR3 的像素预算。`--max-new-tokens` 最多生效 128 步。未生成结束符时，非空预测按截断计分。可在 Python 中另用 `HybridOCR.predict_ctc` 检查辅助头。

### 5.5 从 LoRA 适配器恢复完整模型

只分发适配器时，接收者需准备相同版本的基座和 `training` 依赖。`merge` 在 CPU 上以 float32 重载基座、合并适配器并保存推理所需的处理器、分词器和提示词，不重新训练。

```powershell
uv sync --locked --extra training
uv run --no-sync ocrmd sync --resources ovisocr3 --revision ovisocr3=5b252386ba615bd464a5a26597560eaba87dae5c
uv run --no-sync ocrmd merge --adapter path/to/adapter -o .ocrmd/models/restored
uv run --no-sync ocrmd infer sample.png --model .ocrmd/models/restored --device cuda
```

`--adapter` 和 `-o/--output` 必填；基座默认从 `--workspace`（默认 `.ocrmd`）的资源锁读取，也可通过 `--base DIR` 显式指定。输出目录必须不存在。CPU 合并仍需要足够内存与磁盘空间，输出完整权重的大小不会因分发的是 LoRA 而缩小。推理和批量评测的 `--model` 继续接受完整模型目录，不直接接受适配器目录。

## 6. 退出码与常见处理

| 退出码 | 含义 |
| --- | --- |
| 0 | 同步成功或交互取消、数据准备成功、推理完整完成；评测全部样本完整完成、训练成功导出模型 |
| 1 | 配置、资源或运行错误 |
| 2 | 命令行解析错误，或 benchmark 的模型选择不满足二选一 |
| 3 | 推理部分完成，或评测中存在失败/部分结果 |
| 130 | 用户键盘中断 |

- 无终端运行 `sync`：使用 `--resources NAME ...` 或 `--all`，不要仅传 `--yes`。
- 资源损坏或下载中断：重跑相同选择，复用已解析版本；不要手动把锁记录改成 `ready`。
- 清单尚未迁移：先执行 `migrate --dry-run` 检查，再执行 `migrate`；不要用旧版本程序操作升级后的同一目录。
- 推理或评测输出目录已存在：省略 `-o` 自动创建，或指定另一新目录。
- 自定义 checkpoint 缺少提示词：单页推理先同步基座；评测可显式提供固定 `--prompt`。
- 短输出返回 3：检查运行元数据，按需要提高 token 预算；不能将部分输出当作完整结果。
