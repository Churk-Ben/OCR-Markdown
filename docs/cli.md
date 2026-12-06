# 命令行手册

本手册说明当前已实现的命令；模型适配、输出契约和评分定义见[实施指导](implementation-guide.md)，实际验收范围见[变更记录](CHANGELOG/)。

## 1. 安装与入口

需要 Python `>=3.12` 和 `uv`，在项目根目录运行。安装 Python 依赖用 `uv sync`；准备模型、数据集等资源用 `ocrmd sync`，二者职责不同。

```bash
uv sync --locked                          # 只安装基础与开发依赖
uv sync --locked --extra inference        # 需要推理、评测时安装推理依赖
uv run --no-sync ocrmd --help
uv run --no-sync ocrmd --version
uv run --no-sync ocrmd sync --help
uv run --no-sync ocrmd infer --help
uv run --no-sync ocrmd benchmark --help
```

安装后也可激活环境运行 `ocrmd`，或使用 `python -m ocrmd`。全局版本选项为 `-v/--version`，各子命令均支持 `-h/--help`。相对路径基于当前执行目录；使用别处的资源时显式传入 `--workspace`。

### 1.1 CPU 环境

```bash
uv sync --locked
uv pip install --torch-backend cpu -e '.[inference]'
uv run --no-sync ocrmd infer notes.jpg --device cpu
```

这会选用 PyTorch CPU 分发，其他传递依赖由该次安装解析，并非完全复现锁文件的 PyPI 分发。已有 CPU/CUDA 专用环境后续使用 `--no-sync` 保留，不要为调用命令再次同步环境。同步和帮助不依赖推理 extra。

如需限制 CPU 线程数，先设置 `OMP_NUM_THREADS`（例如 PowerShell 中 `$env:OMP_NUM_THREADS = "4"`），再执行命令；这不是通用最优设置。

## 2. sync：选择与同步资源

`ocrmd sync` 从资源目录中选择模型、数据集及上游源码。无选择参数时进入终端交互：展示名称、用途、体积提示和本地锁记录，输入序号或名称多选，确认计划后执行；默认不选择任何资源，回车、EOF 或拒绝确认均不写文件。状态展示不代表文件已经校验，实际校验发生在同步阶段。

资源同步只需基础依赖，不需要 PyTorch；GitHub 源码使用 `gh` 与 `git`，其他 HTTPS Git 来源使用 `git`。不会执行下载仓库中的代码。

```bash
uv sync --locked
uv run --no-sync ocrmd sync                              # 交互选择，不默认下载全部
uv run --no-sync ocrmd sync --list                       # 查看目录和锁记录，不联网
uv run --no-sync ocrmd sync --resources ovisocr3 omnidocbench
uv run --no-sync ocrmd sync --resources casia             # 默认行数上限
uv run --no-sync ocrmd sync --resources casia --full      # 补齐完整 split
uv run --no-sync ocrmd sync --all                        # 明确下载全部登记资源
uv run --no-sync ocrmd sync --catalog resources.local.toml --resources notes
uv run --no-sync ocrmd sync --resources casia --limit casia:train=100 --limit casia:test=20
uv run --no-sync ocrmd sync --resources omnidocbench --dry-run
uv run --no-sync ocrmd sync --migrate-lock               # 仅迁移旧清单，无资源下载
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
| `--migrate-lock` | 单独迁移清单，不下载、移动或验证资源文件 |

非终端环境无资源选择时返回错误，不读取管道答案、不默认下载全部。旧的 `--only`、`--datasets`、模型/数据集 revision 和 CASIA 参数仍兼容，推荐迁移到具名资源参数；`--only dataset` 仍选择目录中的全部数据集。`--resources`、`--all`、`--only` 互斥，`--datasets` 可单独使用或配合 `--only dataset/all`。

认证使用 Hub 登录状态或 `HF_TOKEN`，端点不接受嵌入凭据；锁文件不保存 token。体积提示来自资源目录，不是精确下载量或空间配额；未知大小不会显示为零。

### 2.1 登记自定义资源

内置目录为 [resources.toml](../src/ocrmd_bootstrap/resources.toml)，通过 `--catalog` 加载项目外的扩展目录也可登记资源。资源无最小体积限制；新增同类资源无需修改 CLI、清单结构或下载分派代码。以下为占位仓库示例，使用前替换来源：

```toml
schema_version = 1

[[resources]]
name = "notes"
kind = "dataset"
strategy = "hub"
source = "your-org/handwritten-notes"
revision = "main"
description = "人工核验的页图与 Markdown 配对"
size_hint = "待核对上游体积"
allow_patterns = ["images/**", "labels.jsonl"]
```

| 下载方式 | 配置与边界 |
| --- | --- |
| `hub` | `kind = "model"` 或 `"dataset"`；`source` 为 Hub 仓库；省略 `allow_patterns` 下载完整快照，指定时只下载匹配文件；零匹配报错 |
| `git` | `kind = "source"`；`source` 为无凭据的 HTTPS Git 地址；固定完整 SHA；不自动切换或覆盖脏工作区 |
| `parquet_lines` | `kind = "dataset"`；`source` 为 Hub 仓库；`splits = { train = "data/train.parquet" }` 和 `limits = { train = 8000 }`；每个 split 对应一个 parquet 文件；默认列名为 `image`、`text`，可用 `image_column`、`text_column` 覆盖 |

行图策略支持二进制图片列，或含 `bytes` 的图片结构列；文本列必须为字符串。不支持仅外部图片路径、任意压缩包或任意配置脚本，新的传输格式需增加明确的下载策略。CASIA 是该策略的一项内置配置，不再有专用下载分支。

`name` 是稳定的锁记录键，修改名称会产生另一条记录；同名覆盖必须提供完整规格。推理仍以 `ovisocr3` 为默认模型，默认评测仍使用 `omnidocbench`；登记其他模型不会自动改变这两个业务角色，其他模型可通过推理的 `--model` 指定本地目录。CASIA 用于辅助行级文字识别，前缀子集不代表整页结构监督或正式实验抽样方案，当前 benchmark 不直接读取其 TSV。

### 2.2 锁文件与恢复

```text
.ocrmd/
├── lock.json
├── init.json.bak                       # 首次从旧清单迁移时保留
├── .init.lock                         # 跨版本共用的进程互斥锁
├── models/<Hub 仓库>/<解析提交>/
├── datasets/<Hub 仓库>/<解析提交>/
│   ├── images/<split>/*.png            # 行图策略产物
│   ├── labels.tsv
│   └── meta.json
└── sources/<资源名>/<固定提交>/
```

`lock.json` 为 `schema_version: 3`，统一使用 `resources` 对象按资源名称登记来源、请求版本、解析 SHA、目录、策略、类别和状态。快照保存文件清单及筛选条件；行图保存导出配置、上限、计数和已知实际 split 行数。

- 无新锁时，读取 v1 或 v2 的 `init.json` 并在内存升级；旧 `model`、`source` 分别映射为 `ovisocr3`、`olmocr`，数据集保留原名称。已有版本、路径、状态、自定义字段及未选择资源均保留，不移动下载目录。
- 同步或 `--migrate-lock` 在互斥锁内先原子提交新锁，再将旧清单改名为 `init.json.bak`。新锁提交失败时原清单仍在；备份不覆盖，旧清单与既有备份同时存在时停止并要求整理。推理、评测、列表及预览只读，不触发磁盘迁移。
- 新锁存在时优先使用它；损坏或未知版本的新锁报错，不回退旧记录覆盖新状态。升级为单向操作，旧程序不能读取新锁；不要用旧版本继续操作同一资源目录。
- Hub 分支/标签首次解析后复用同一 SHA；重试不追踪分支。更改筛选规则时重新获取固定 SHA 的文件清单；显式修改 revision 可选择另一版本，历史目录不删除。
- 快照复用前检查文件存在性及大小，损坏时重新获取；这不是内容哈希验证。Git 来源检查 origin、提交及工作区，保留用户修改。
- 行图复用前核对标签结构和 PNG 可解码性；缺图、坏图或半条标签重新补齐。图片、标签和元数据均原子替换，元数据保存成功后才标记 `ready`。修改图片列、文本列或 split 路径需要新的 workspace，避免混合不同标注。
- 行图恢复跳过已完整导出的行组；部分缺失的行组可能重复读取，文件元数据也可能重新请求。这是按样本恢复，不承诺持久化 parquet 缓存或字节级断点续传。行数小于配置上限的 split 按实际行数复用。
- 后续资源失败不撤销前面完成的资源；未完成项保持 `downloading`。下载目录、权重与实验产物不提交 Git，自定义目录建议位于仓库外。
- `sync` 只准备资源，不验证模型训练/推理兼容性，不进行内容润色或标注转换。

成功或用户在交互中取消返回 0，资源/配置错误返回 1，参数解析错误返回 2，键盘中断返回 130。

## 3. infer：单张图片推理

```bash
uv run --no-sync ocrmd sync --resources ovisocr3
uv run --no-sync ocrmd infer notes.jpg
uv run --no-sync ocrmd infer notes.jpg --model experiments/checkpoint-1000
uv run --no-sync ocrmd infer formula.png --task "公式识别" -o .ocrmd/runs/formula-01
uv run --no-sync ocrmd infer notes.jpg --device cuda --max-new-tokens 4096
```

| 参数 | 行为 |
| --- | --- |
| `image` | 单帧图片路径；多页 PDF、动画须先拆成单张图片 |
| `--model DIR` | 完整本地模型或 checkpoint；省略时使用资源锁中的 `ovisocr3` |
| `--task NAME` | 默认 `文档转 Markdown`，含空格的任务名须加引号 |
| `-o/--output DIR` | 新结果目录；省略时自动创建于 `<workspace>/runs/`，拒绝覆盖已有目录 |
| `--workspace DIR` | 默认 `.ocrmd`；读取新锁或兼容旧清单 |
| `--device auto/cpu/cuda/mps` | 默认 `auto`，依次选择 CUDA、MPS、CPU；显式请求不可用设备时报错 |
| `--max-new-tokens N` | 默认 4096，必须大于零；到达上限保留已有输出并报告部分完成 |
| `--min-pixels N` | 默认 200704（448 × 448），不得小于 1024 |
| `--max-pixels N` | 默认 8294400（2880 × 2880），不得小于最小预算 |

任务名为：`文字识别`、`文档转 Markdown`、`结构化文档 JSON`、`版面检测`、`公式识别`、`图表解析`、`信息提取`。

模型只从本地加载；完整 checkpoint 需包含配置、权重及 tokenizer/processor。若缺少 prompts，单页推理复用已同步原始模型的提示词。暂不直接加载 LoRA adapter，需先合并导出；使用完整、自包含的本地模型时不要求资源清单。

Markdown 任务保存 `input.png`、`prompt.txt`、`raw.md`、`output.md`、`metadata.json` 和有效图片裁剪；其他任务保存 `raw.txt`、`output.txt`，不保证模型文本是有效 JSON。内容不默认润色、纠错或重写。`complete` 只表示执行完成，不证明识别准确。详细输出协议见[推理结果与失败语义](implementation-guide.md#152-结果状态与失败语义)。

## 4. benchmark：批量评测

必须且只能选择 `--baseline` 或 `--model DIR`。默认使用固定 OmniDocBench 中的 70 页简体中文笔记，当前字符序列指标不是官方总分，也不等同于手写标签子集或结构准确率。

```bash
uv run --no-sync ocrmd sync --resources ovisocr3 omnidocbench
uv run --no-sync ocrmd benchmark --baseline --limit 2 --device cpu --max-new-tokens 64
uv run --no-sync ocrmd benchmark --baseline -o .ocrmd/benchmarks/base
uv run --no-sync ocrmd benchmark --model experiments/checkpoint-1000 --compare-to .ocrmd/benchmarks/base/report.json
uv run --no-sync ocrmd benchmark --baseline --dataset testset/samples.jsonl
```

第二条命令仅验证流程；短输出、小样本的分数不能作为正式效果结论。用于对比的两次正式运行需采用相同数据、提示词和生成参数。

| 参数 | 行为 |
| --- | --- |
| `--baseline` | 选择资源锁中的原始 OvisOCR3；与 `--model` 二选一 |
| `--model DIR` | 完整本地模型或 checkpoint，不直接加载 adapter |
| `--dataset PATH` | OmniDocBench 目录或参考 Markdown JSONL；省略时读取 `omnidocbench` 资源 |
| `--prompt FILE` | 固定 Markdown 提示词；默认使用已同步基座提示词，而非 checkpoint 自带提示词 |
| `--limit N` | 按图片相对路径排序后取前 N 页，不随机抽样 |
| `--compare-to FILE` | 已完成的报告；样本/内容哈希、提示词、评分协议和生成参数必须一致 |
| `-o/--output DIR` | 新目录；默认自动创建于 `<workspace>/benchmarks/`，拒绝覆盖 |
| `--workspace`、`--device`、`--max-new-tokens`、`--min-pixels`、`--max-pixels` | 含义及默认值与 `infer` 相同 |

JSONL 每行指定图片和人工核验的参考 Markdown，路径相对于清单目录且必须位于其内：

```json
{"image": "images/page-001.jpg", "reference": "references/page-001.md"}
```

CASIA 导出的 TSV 不能直接作为 benchmark 输入。采用自有完整模型、自有 JSONL 和 `--prompt` 时可独立于默认资源运行。

结果包含 `report.json`、固定提示词、逐页推理结果和参考文本。失败页按空预测计分，截断页按已生成内容计分，不剔除分母；中断保留已完成条目，但不生成最终汇总，也不支持断点续跑。评分公式、协议与比较边界见[批量评测说明](implementation-guide.md#155-批量评测与基线)。

## 5. 退出码与常见处理

| 退出码 | 含义 |
| --- | --- |
| 0 | 同步成功或交互取消；推理完整完成；评测全部页完整完成 |
| 1 | 配置、资源或运行错误 |
| 2 | 命令行解析错误，或 benchmark 的模型选择不满足二选一 |
| 3 | 推理部分完成，或评测中存在失败/部分结果 |
| 130 | 用户键盘中断 |

- 无终端运行 `sync`：使用 `--resources NAME ...` 或 `--all`，不要仅传 `--yes`。
- 资源损坏或下载中断：重跑相同选择，复用已解析版本；不要手动把锁记录改成 `ready`。
- 清单尚未迁移：可直接使用新命令同步，或单独执行 `sync --migrate-lock`；不要用旧版本程序操作升级后的同一目录。
- 推理或评测输出目录已存在：省略 `-o` 自动创建，或指定另一新目录。
- 自定义 checkpoint 缺少提示词：单页推理先同步基座；评测可显式提供固定 `--prompt`。
- 短输出返回 3：检查运行元数据，按需要提高 token 预算；不能将部分输出当作完整结果。
