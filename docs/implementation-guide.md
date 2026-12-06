# 手写笔记到 Markdown：框架复用与模型适配指导

本文面向 OCR-Markdown 课设的后续设计、实现和实验。项目目标是复用 olmOCR 的训练与推理基础设施，对 OvisOCR3 进行手写笔记领域微调，提高内容识别和结构重建质量。

本文是实施指导，不代表所有规划功能已经完成。当前已实现资源同步 `ocrmd sync`、可选择本地模型与任务的单页推理 `ocrmd infer`，以及批量序列评测 `ocrmd benchmark`；支持结果保存、状态记录和同协议报告比较。尚未完成训练、LoRA adapter 直接加载、官方 OmniDocBench 评分或正式效果评测。

## 1. 要求、建议与证据范围

### 1.1 已确认的项目要求

- 使用 OvisOCR3 作为微调对象，借鉴或复用 olmOCR 的训练和推理基础设施。
- 重建应忠实保留原笔记内容与组织关系，不默认润色、摘要或补写。
- 对表达结构的标记允许适当改写，使输出符合 Markdown 约定，例如补齐缩进、调整序号样式。
- 内容准确性与结构质量均属于目标，不能只以文字提取成功作为完成标准。

### 1.2 本文建议的首阶段范围

首阶段采用本地批量推理、单页训练样本、SFT 微调与固定测试集评测，保留文档和页码信息。训练方式先评估 LoRA，是否全量微调根据数据规模、显存和实验结果决定。

复杂跨页重建、GRPO、多机/S3 调度、量化与界面展示作为后续扩展，不作为首阶段默认前提。下文的模块划分、数据字段及输出格式均为建议，尚未形成已实现的接口。

### 1.3 调研基线

| 对象 | 本文依据 | 使用边界 |
| --- | --- | --- |
| olmOCR | 提交 `f7cfe4c22098b154c76b6ec950d1c0a464eecf8d` 的源码 | 文末链接固定到该提交，不能将结论自动外推到其他版本 |
| OvisOCR3 | 官方模型卡、`config.json` 和任务提示词 | 链接指向可变的 `main`；实施时应固定模型 revision |
| 本地项目 | 现有 `pyproject.toml`、资源同步与推理工具和 `AGENTS.md` | Python 要求为 `>=3.12`；下载、推理与开发依赖已锁定，训练依赖待确定 |
| 兼容性与效果 | 静态源码审阅及单张图片 CPU 推理实测 | 已验证本地模型加载和生成；尚未验证 GPU、训练梯度、正式吞吐和微调收益 |

实施时记录上游 commit、模型 revision、依赖版本、数据版本、提示词版本和规范化规则版本。不能将模型配置中的版本字符串直接当成最低兼容版本承诺。

## 2. 重建契约

### 2.1 内容、关系与语法

内容包括文字、数字、公式、表格单元格、注释和引用。组织关系包括标题层级、列表父子关系、阅读顺序、表格行列关系，以及注释或引用指向的对象。Markdown 是这些内容和关系的表达方式。

允许的规范化必须以已经识别出的内容和关系为依据。不能用“让文档更通顺”替代忠实转录，也不能仅凭输出文本猜测原图中的层级。

| 原笔记情况 | 允许的转换 | 不允许默认执行的处理 |
| --- | --- | --- |
| 缩进表示子条目 | 添加合法列表缩进及必要空行 | 将子条目提升为同级，或按主题重新分组 |
| `1）`、`2）` 等编号 | 转换列表分隔符，保留编号含义 | 自动连续重编号，改变题号或被引用的编号 |
| 标题、段落 | 转换成对应标题级别和段落边界 | 补写标题、概括段落、按内容自行改标题 |
| 引用文字 | 在关系明确时使用引用块或引用标记 | 把所有旁注都变成引用，补写来源 |
| 旁注、脚注 | 保留文字及明确的指向关系 | 将不确定的注释绑定到某一正文段落 |
| 手绘表格 | 保留行列、表头及合并关系 | 猜测缺失单元格内容，凭空增加表头文字 |
| 公式 | 转成对应的 LaTeX 表达 | 改正原式、补全推导、统一原本不同的变量 |
| 页顶或页底文字 | 保留课程名、日期和有意义的内容 | 因位置像页眉页脚就直接删除 |
| 原文中的错字或不完整句子 | 按可辨认内容保留 | 自动纠错、补完语句 |

序号格式转换需考虑实际渲染结果。部分 Markdown 渲染器会按连续列表展示编号；若原文是非连续题号或编号被交叉引用，应选择能保留显示编号的表达，不能只检查源码中的数字。

### 2.2 建议的 Markdown 范围

建议将基础 Markdown、数学公式、表格、脚注及图片的支持范围单独约定，并固定一个验收渲染器。不同渲染器对公式、脚注和 HTML 的支持并不完全相同。

- 标题、段落、列表和引用块采用常规 Markdown 表达。
- 公式采用 LaTeX；行内和独立公式的分隔符统一，并在训练、推理和评测中保持一致。
- 简单表格可使用管道表格；合并单元格、无明确表头等情况优先保留 HTML 表格，避免强行转换改变结构。
- 脚注语法仅用于原图明确存在的脚注关系；引用编号不能擅自转换成新的脚注编号。
- 图片与难以文本化的图形保留页面裁剪及相对引用，图像资源是输出的一部分。

OvisOCR3 的官方 Markdown 提示词采用 Markdown、LaTeX、HTML 表格与图片引用的组合。沿用该输出习惯可以减少额外格式迁移，但仍需用本项目样例验证。[S10]

### 2.3 尚需用样例确定的规则

划线删除、插入符号、箭头、彩色强调、无法辨认的字迹，以及关系不明确的旁注，需要在正式标注前约定。建议优先保留原图证据，对不确定内容记录问题标记，不把猜测写成确定转录。

统一的不可辨认标记是否进入 Markdown 正文、删除线内容是否保留、哪些颜色属于语义信息，均需通过样例确定。不得把这些建议当成用户已经确认的格式要求。

## 3. 推荐的系统边界

```mermaid
flowchart TD
    A[PDF 或笔记照片] --> B[页面读取、方向处理与图像准备]
    B --> C[任务队列与批量调度]
    C --> D[OvisOCR3 模型适配]
    D --> E[原始输出与完成状态]
    E --> F[结构校验与确定性规范化]
    F --> G[Markdown、图像资源及页级元数据]
    E --> H[固定测试集评测]
    G --> H
    I[人工核验标注] --> J[训练数据处理与 SFT]
    J --> K[模型导出与重新加载验证]
    K --> D
```

| 边界 | 职责 | 不应承担的职责 |
| --- | --- | --- |
| 通用基础设施 | 文件读取、队列、并发、日志、保存、恢复 | 决定某条旁注属于哪一段 |
| 模型适配 | 加载、processor、聊天模板、请求构造、响应解析 | 隐式套用其他模型的输出字段 |
| 笔记任务规则 | 标注规范、提示词、结构约定、质量检查 | 按知识常识改写笔记内容 |
| 规范化 | 已知结构的确定性语法转换 | 从缺少证据的文本中重新推断版式 |
| 评测 | 内容、结构、完整性与资源开销比较 | 用 Markdown 可解析替代内容正确 |

优先按模块复用上游，保持修改边界清楚。开始借用代码时记录来源文件及提交，保留相关许可与署名信息，并在课设报告中说明复用部分和本项目工作。

## 4. 推理框架复用清单

这里的“基本可复用”表示逻辑与模型架构关联较小，不表示已完成本地兼容性测试。

| 上游位置或机制 | 判断 | 本项目处理 |
| --- | --- | --- |
| `work_queue.py`：队列、任务锁、完成记录 | 基本可复用 | 首阶段使用本地后端；区分实验工作目录 |
| `data/renderpdf.py`：PDF 渲染、PNG 编码 | 基本可复用 | 参数化分辨率，保留原图 |
| `pipeline.py`：异步 worker、并发限制、网络退避 | 机制可复用 | 按资源限制配置并发，不直接沿用大规模默认值 |
| OpenAI 兼容接口请求 | 通信方式可复用 | 调整提示词、模板参数和图像参数 |
| `build_page_query()` | 必须适配 | 替换 olmOCR 提示词和固定 token 预算 |
| `try_single_page()`、`PageResponse` | 必须适配 | 解除 YAML front matter 依赖，独立记录运行元数据 |
| `process_page()` 的旋转与质量重试 | 必须适配 | 区分网络故障、方向错误、截断和内容异常 |
| `make_fallback_result()` | 不沿用原有成功语义 | 不把 `pdftotext` 空结果当作手写识别成功 |
| 文档组装与 Markdown 保存 | 部分复用 | 保留页级结果、资源路径和失败页位置 |
| S3、Beaker 与多机调度 | 可选 | 首阶段不引入集群专用配置 |

依据：队列、页面渲染和推理源码。[S1][S2][S3]

### 4.1 输入与图像准备

PDF 渲染函数可复用。照片读取应保留原始分辨率，处理 EXIF 方向，并按样例评估透视校正、裁边及去阴影；处理结果不得截掉页边注释或细笔画。

olmOCR 此版本流水线默认最长边为 1288。该值是否适合小字、上下标和密集笔记需要实测，不能作为固定最佳值。原图先被缩小后再放大，无法恢复已经丢失的细节。

初期以整页识别为主。若增加局部裁剪重试，需要保存裁剪坐标、页面变换信息、全局阅读顺序及去重规则；不能简单拼接多个局部输出。

### 4.2 请求与输出协议

olmOCR 请求使用其专用提示词，解析器要求语言、旋转、表格和图示等页元数据。旋转重试又依赖模型返回的旋转字段。OvisOCR3 的 Markdown 模式没有这一输出契约，必须拆开处理。[S2][S4]

建议首阶段使用 OvisOCR3 的文档 Markdown 模式，并保持训练和推理的提示词、图像顺序、模板及非思考模式一致。输出元数据由程序管理，不要求模型额外生成 olmOCR 的 YAML 字段。[S10]

OvisOCR3 另有结构化模式，返回带 `bbox`、`category`、`content` 的记录。它可以用于定位和分析，但该格式没有直接提供完整的列表父子关系或注释引用图；引入它仍需设计关系恢复与监督，不是天然解决结构重建。[S12]

### 4.3 重试与失败状态

| 情况 | 建议处理 | 必须保存的信息 |
| --- | --- | --- |
| 连接超时或临时服务错误 | 有上限的退避重试 | 错误类型、次数与耗时 |
| 图片方向错误 | 校正方向后重试，或进入人工检查 | 实际变换及对应图像 |
| 输出达到 token 上限 | 记录为部分完成；调整预算或分区重试 | 原始输出、结束原因及缺失风险 |
| 明显重复或格式异常 | 定向重试或标记待检查 | 各次响应与选取依据 |
| 重试耗尽 | 标记失败，保留页面与已有结果 | 页面 ID、错误及原始输入 |

网络重试机制与内容重试策略分开。原有提高温度、并发多次生成并接受首个有效响应的策略需要重新评估；格式有效不等于忠实识别。首阶段可使用确定性生成建立可比较基线。

原流程在失败后使用 `pdftotext`，并可能因失败页占比丢弃整份文档。无文字层的手写扫描不能依赖该回退。项目应保留成功页、失败页位置及总体状态，不静默漏页。[S2]

### 4.4 输出与断点续跑

建议保留页级原始响应、规范化 Markdown、裁剪图片及 JSON 元数据。元数据至少包含输入 ID、页码、模型与提示词版本、结束原因、重试记录和问题列表；不将未经校准的数值称为识别置信度。

OvisOCR3 的图片路径描述需要从输入图像生成的裁剪，不代表模型已经写出文件。输出时应实际保存裁剪，采用文档和页码命名空间，避免多页相同 bbox 文件名冲突。不能直接沿用删除图片引用的清理行为。[S10]

olmOCR 队列哈希主要基于路径。不同权重、提示词或图像配置的实验需使用独立工作目录，或增加包含这些版本的实验标识。替换同路径输入时也应避免错误复用完成记录。[S1]

## 5. SFT 训练框架复用清单

| 上游部分 | 判断 | 适配要求 |
| --- | --- | --- |
| YAML 配置与 `PipelineStep` | 框架可复用 | 增加模型和任务步骤，明确参数含义 |
| `BaseMarkdownPDFDataset` | 入口需适配 | 支持图片与 Markdown，不强制单页 PDF |
| 模型加载分支 | 必须修改 | 根据配置识别 Qwen3.5 架构 |
| 训练循环、梯度累积、裁剪、调度、日志 | 大部分可复用 | 检查设备、精度、样本计数及恢复行为 |
| 标签构造与 loss masking | 思路可复用，实现需核对 | 正确标记回答边界、padding 与结束 token |
| `QwenDataCollator` | 需要适配 | 处理变长文本和不同视觉 token 数 |
| LoRA 接入 | 机制可复用 | 核对目标模块、冻结策略和梯度 |
| 数据增强 | 部分可复用 | 保持字迹与标签一致，增加真实拍照场景 |
| checkpoint 保存、恢复 | 机制可复用 | 检查优化器是否绑定恢复后的参数，验证恢复结果 |
| `prepare_checkpoint.py`、量化配置 | 必须核对并适配 | 保留 OvisOCR3 的处理器、模板和架构配置 |

依据：训练、数据处理、配置及导出源码。[S5][S6][S7][S8]

### 5.1 模型加载与 LoRA

当前 `train.py` 包含 Qwen2-VL、Qwen2.5-VL 和 Qwen3-VL 分支，以及 LoRA 接入，但按模型名称匹配选择加载类，未包含 OvisOCR3 的 Qwen3.5 架构。直接替换模型路径会落入未实现分支。[S5]

OvisOCR3 配置指定 `Qwen3_5ForConditionalGeneration`，文本模型包含线性注意力和全注意力层。不能以“都是 Qwen”认定兼容。[S11]

建议基于模型配置选择加载方式。LoRA 的目标模块必须根据实际模型树确认，不能默认 `q_proj/k_proj/v_proj/o_proj` 已覆盖全部期望训练部分。先记录注入模块、可训练参数量、冻结范围和非零梯度，再判断是否需要扩大范围或采用全量微调。

### 5.2 数据处理与标签

上游默认扫描同名 `.md` 与单页 `.pdf`，并校验 PDF 和锚文本处理能力；内部的 `PipelineStep` 则允许组合处理步骤。建议保留步骤抽象，替换输入约束及任务特定步骤。[S6]

建议链路：读取图片和标注 → 可选图像增强 → 构造图文消息 → 应用 OvisOCR3 processor 与模板 → 构造回答监督 → 整理 batch。

训练输入包含图像和任务指令，监督目标为符合重建契约的内容。提示词、图像占位和 padding 不参与回答损失；结束 token 和回答边界按实际模板确定。模板不能意外打开思考模式，产生与推理不一致的前缀。

### 5.3 Batch、长度与训练循环

上游 `QwenDataCollator` 主要使用 `torch.stack()`，不能视为已支持任意变长多模态 batch。需验证文本 padding、attention mask、labels、图像 patch 及 `image_grid_thw` 的形状和排列。[S5]

长度策略应覆盖图像 token、提示词和回答的总预算。不要仅按字符数估计，也不要直接截断回答后仍把缺失的表格尾部当成完整监督。超长样本可过滤、重新组织或裁剪，但任何裁剪都必须同步生成对应标注。

当前 SFT 入口主要是单设备手写循环。梯度累积和 checkpoint 机制值得复用，但不应宣传为已具备通用多卡训练支持。多卡能力应在需求明确后单独验证或补充。[S5]

### 5.4 模型导出

上游 `prepare_checkpoint.py` 会按架构映射下载指定 Qwen 基座的 tokenizer 等文件，不适合原样用于 OvisOCR3。导出应保存实际训练使用的 tokenizer、processor、聊天模板、配置及任务提示词，并记录基座 revision。[S8]

LoRA 导出需区分 adapter 形式与合并权重形式，明确推理端实际加载的基座。保存后分别验证重新加载、样例生成和目标推理服务加载；仅存在权重文件不算导出成功。量化待未量化链路稳定后再评估，保留质量与资源占用对照。

## 6. 依赖与运行环境

olmOCR 调研提交的 GPU 依赖锁定 `transformers==4.57.3`、`vllm==0.11.2`；OvisOCR3 官方推理示例采用 `vllm==0.22.1`，并指定非思考模式及图像像素参数。两者不能直接拼接成已验证环境。[S9][S10]

| 环境 | 主要用途 | 首次验证内容 |
| --- | --- | --- |
| 数据与调度环境 | 文件处理、页面渲染、批处理与评测 | PDF/图片读取、队列、输出和评测依赖 |
| 训练环境 | Transformers、PEFT、PyTorch 等 | 模型加载、processor、前向、反向与保存恢复 |
| 推理环境 | vLLM 等服务后端 | 架构支持、图像输入、模板参数、导出权重加载 |

建议至少将训练和推理依赖隔离，通过模型产物衔接。版本选择以实际兼容性检查为准，不在首次实现前承诺显存需求、训练时长或吞吐。

## 7. 数据与标注方案

### 7.1 建议的数据记录

| 字段 | 用途 | 要求 |
| --- | --- | --- |
| `sample_id` | 唯一样本标识 | 稳定且不依赖绝对路径 |
| `document_id`、`page_index` | 文档关联与页序 | 支持跨页追溯和分组拆分 |
| `image_path`、`target_path` | 图像和 Markdown 标注 | 相对数据根目录定位 |
| `writer_id`、`notebook_id` | 分组与泄漏检查 | 可使用匿名标识；未知时显式记录 |
| `split` | 训练、验证或测试 | 固定并版本化 |
| `tags` | 语言、公式、表格、旁注、拍照等 | 用于分项采样与评测 |
| `annotation_version`、`review_status` | 标注规范及审核状态 | 区分人工确认与待审核伪标注 |
| `source_hash` | 输入版本检查 | 识别替换、重复与派生样本 |

首阶段可以使用页图与 Markdown 配对，不要求每个样本具备 bbox。若引入区域定位、裁剪或结构化监督，再增加相应字段；不要为尚未使用的能力制造大量标注负担。

### 7.2 标注流程

1. 选择覆盖主要困难类型的小批真实笔记，形成统一的标注样例。
2. 按第 2 节规则标注内容、结构和不确定情况。
3. 可用模型生成初稿，但须对照原图核验；评测金标不能直接采用未经核验的伪标注。
4. 检查表格、公式、编号、旁注及图片引用，解决标注人员之间的分歧。
5. 固定标注版本和数据划分，再开展基线与微调实验。

olmOCR 的部分银标提示词要求删除页眉页脚；笔记任务需移除这类默认内容删除规则。PDF 文字层锚文本对无文字层扫描可能没有帮助，也可能引入已有 OCR 错误；首阶段不将其设为必需输入。[S4]

### 7.3 数据划分与增强

优先按书写者分组，至少按笔记本或文档分组，避免相邻页、同页裁剪和增强版本跨集合。若书写者数量不足，应明确测试只衡量已有书写风格内的表现，不能声称泛化到新书写者。

增强只作用于训练集，可评估轻度模糊、曝光、阴影、透视、压缩及纸张底纹。每类增强需确认内容仍可辨认，避免产生“图像不可读但标签完整”的监督。印刷字体加噪声不能替代真实手写数据。

测试集保留真实困难样例，不能因模型表现差而事后删除。新增规则或数据清洗需记录版本，并说明结果是否仍可与旧实验直接比较。

## 8. 规范化与文档组装

建议规范化过程满足以下性质：同样输入得到同样输出；重复执行不继续改变结果；能保留原始响应并解释实际变换。

| 可确定性执行的处理 | 需要图像或明确结构证据的处理 |
| --- | --- |
| 已识别列表的缩进与空行整理 | 判断某段是否属于子列表 |
| 已确认编号的分隔符转换 | 重排编号或恢复缺失编号 |
| 普通文本中特殊字符的必要转义 | 判断符号是公式、文字还是结构标记 |
| 已知表格结构的序列化 | 推断合并单元格或补齐缺失行列 |
| 已存在图片引用的路径重写 | 决定图形能否被文字完整替代 |

不得全局删除空白、粗暴替换标点或统一数学符号。公式、代码和表格内部应按各自语法处理。疑似生成重复可作为检测信号，但不能把笔记中的合法重复练习直接删去。

首阶段按显式页序组装文档并保留页级来源。跨页列表、表格和脚注若无明确续接证据，应保留边界和问题记录；后续再增加专门的续接步骤。图片文件名、脚注标识及局部编号需避免跨页冲突，同时保留原始引用含义。

## 9. 评测设计

### 9.1 可复用部分与必须调整的默认值

olmOCR-bench 提供文本存在/缺失、阅读顺序、表格、公式、格式和脚注测试，可复用其测试记录、执行与结果汇总机制。现有 `FormatTest` 主要检查标题、粗体和斜体，不能代替完整的标题层级和列表嵌套检查。[S13]

该版本 `BaselineTest` 默认会拒绝中文等字符；中文或混合语言任务必须调整。可选 PDF 过滤器也默认偏向英文，不能直接继承筛选策略。[S13][S14]

部分文本测试会归一化空白，适合内容比对，却无法发现缩进关系错误。内容指标和结构指标应分别计算，不能共享会抹掉结构信息的预处理。

### 9.2 指标与证据

| 维度 | 建议指标或检查 | 解释边界 |
| --- | --- | --- |
| 文字准确性 | CER：字符替换、删除、插入数除以参考字符数 | 固定文本提取和归一化规则；空参考单独处理 |
| 完整性 | 漏段、漏页、异常重复、内容凭空增加 | 结合金标和人工核查，不能只看长度 |
| 标题与列表 | 标题级别、列表父子关系、编号对应 | 对照结构标注或 Markdown 语法树检查 |
| 阅读顺序 | 指定内容对的先后关系 | 单独覆盖旁注、多栏和插入内容 |
| 表格 | 单元格文字、行列及合并关系 | 可加入 TEDS 等指标，但需固定实现 |
| 公式 | 规范化 LaTeX 比对与渲染检查 | 可渲染不等于数学内容一致 |
| 注释与引用 | 标识存在、目标存在、指向正确 | 不能只检查编号是否出现在全文 |
| Markdown 与资源 | 解析、渲染、图片路径可用 | 语法通过不等于内容正确 |
| 运行质量 | 成功/部分完成/失败比例、耗时、峰值显存 | 固定硬件、分辨率、并发和生成设置 |

针对规范化，分别保存原始输出和最终输出的结果。允许的语法变化不应计成内容识别错误，但错误的层级或引用关系必须进入结构错误统计。结构指标需明确分子、分母、匹配方法和不适用样本的处理方式。

### 9.3 实验对照

| 实验 | 目的 |
| --- | --- |
| 原始 OvisOCR3 + 官方提示词 | 建立模型原始能力基线 |
| 原始 OvisOCR3 + 笔记任务提示词 | 分离提示词调整的影响 |
| 微调 OvisOCR3 + 相同笔记任务提示词 | 衡量训练带来的变化 |
| 各实验规范化前后对照 | 分离后处理收益与模型收益 |
| 可选：原始 olmOCR | 提供额外参照，不代替 OvisOCR3 自身对照 |

使用同一测试集和可比的输入、生成配置；若改变分辨率或 token 预算，应作为独立变量报告。调参使用验证集，测试集用于最终比较。按书写者或文档汇总错误类型，并报告样本量，避免只展示最好看的页面。

验收阈值需在看过基线、明确数据规模和课设要求后设定，并在最终测试前固定。不能提前承诺具体准确率，也不能只凭训练 loss 下降宣称识别提升。

## 10. GRPO 与后续扩展

olmOCR 的 `grpo_train.py` 使用 TRL，并提供文档测试、编辑距离、页元数据、EOS 等奖励相关实现。可复用“用可验证文档测试提供奖励”的思路，但模型加载、数据组织、推理服务和奖励都需要适配。[S15]

仅在 SFT、数据和评测稳定后评估 GRPO。奖励应同时考虑内容、结构和完整性；仅奖励合法 Markdown 可能鼓励空输出或短输出，仅奖励长度可能鼓励重复。原有 front matter 奖励不适用于本项目的默认输出协议。

训练奖励样本与最终测试集保持隔离。新增奖励时检查空输出、重复输出、只保留标题和补写内容等反例，确认无法靠这些行为获得不合理高分。

S3 集群、量化、结构化中间表示和跨页表格重建都需有单独的收益比较。它们不是证明首阶段微调有效的必要条件。

## 11. 实施阶段与退出条件

| 阶段 | 主要交付物 | 进入下一阶段的条件 |
| --- | --- | --- |
| P0：任务与样例 | 标注规则、代表样例、初始数据划分、环境信息 | 主要结构有可执行约定，未决规则已列出 |
| P1：原模型基线 | OvisOCR3 推理适配、原始输出、状态和初始评测 | 图片/PDF 可处理，截断与失败可追溯，无静默漏页 |
| P2：训练最小闭环 | 数据适配、labels、batch、微调与导出 | 小样本前后向正常、梯度有效、保存后可重新生成 |
| P3：正式 SFT | 固定配置、模型产物、训练与验证记录 | 数据无跨集合泄漏，结果可追溯，验证集用于选择模型 |
| P4：结构规范化与比较 | 最终 Markdown、结构评测、消融与错误分析 | 原始/微调及规范化前后均有可比结果 |
| P5：可选扩展 | GRPO、跨页、量化或集群实验 | 相对于 P4 有明确收益与成本证据 |

P2 的小样本过拟合检查仅用于发现训练接线问题，不用于证明泛化。P4 若未获得预期改善，应如实保留结果并分析数据、分辨率、模板和监督问题，不能只挑选成功案例。

建议的针对性检查包括：不同尺寸图像组成 batch、回答与 padding 的 loss mask、长输出截断、LoRA 注入与导出重载、训练恢复、中文字符、嵌套列表、非连续题号、跨页资源冲突和合法重复内容。纯文档调整无需运行模型测试。

## 12. 开始实现前需要明确的条件

| 条件 | 影响 | 当前状态 |
| --- | --- | --- |
| GPU 型号、数量与显存 | batch、分辨率、LoRA/全量训练 | 待明确 |
| 数据量、语言和书写者数量 | 划分方式、泛化结论和评测覆盖 | 待明确 |
| 手机照片与扫描 PDF 的比例 | 预处理和图像增强 | 待明确 |
| 公式、表格、旁注等内容占比 | 标注投入和分项指标 | 待明确 |
| 目标 Markdown 渲染器及 HTML/脚注支持 | 输出格式与验收 | 待明确 |
| 删除线、箭头、不可辨认内容等规则 | 标注与重建契约 | 待样例确定 |
| 课设截止时间及展示要求 | 阶段优先级和交付范围 | 待明确 |

这些条件不影响先整理规则和准备样例，但正式训练配置、性能预算及最终验收阈值应在条件明确后确定。

## 13. 资源同步（已实现）

### 13.1 使用方式

`ocrmd sync` 从资源目录中选择模型、数据集及上游源码。无选择参数时进入终端交互：展示名称、用途、体积提示和本地锁记录，输入序号或名称多选，确认计划后执行；默认不选择任何资源，回车、EOF 或拒绝确认均不写文件。状态展示不代表文件已经校验，实际校验发生在同步阶段。

同步业务位于 [ocrmd_bootstrap](../src/ocrmd_bootstrap/)，CLI 仅适配参数。基础依赖即可使用同步功能，不需要安装 PyTorch；GitHub 源码使用 `gh` 与 `git`，其他 HTTPS Git 来源使用 `git`。不会执行下载仓库中的代码。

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

### 13.2 新增资源配置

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

所有包仍属于同一个分发项目，无新增功能包或第三方依赖。`config.py` 读取和验证目录，`bootstrap.py` 分派 Hub/Git/行图策略，`lines.py` 负责行图格式和恢复，`manifest.py` 负责锁文件迁移，`interactive.py` 负责终端选择；可复用库入口为 `load_catalog`、`ResourceSpec`、`InitOptions(resources=...)`、`initialize`。

### 13.3 锁文件、迁移与恢复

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

### 13.4 开发检查

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
uv build
```

自动化测试使用临时本地 Git 仓库和模拟模型服务，验证版本锁定、失败后按同一提交重试、文件完整性与源码修改保护，不需要 GPU 或下载真实模型。断言针对退出码、异常类型、持久化状态、文件内容及外部接口调用，不依赖展示或报错文案。

模拟下载失败只验证版本记录与重试调用，不验证 Hub 的真实字节级断点续传。本地 Git 测试验证实际检出和文件保护，但替换了 `gh` 克隆调用，不验证 GitHub 认证或网络行为。当前测试也不包含真实多进程竞争。网络实测结果与局限记录在[各作者变更记录](CHANGELOG/)。

## 14. 命令行扩展（已实现）

命令行使用声明式参数和显式注册表组合。新增模块通过独立命令声明接入，顶层入口不包含按命令名称分支的业务逻辑。

| 位置 | 职责 |
| --- | --- |
| `src/ocrmd/command.py` | `Argument` 参数声明、`Command` 命令或命令组及递归注册 |
| `src/ocrmd/commands/sync.py` | 资源同步参数、`InitOptions` 转换与同步错误处理 |
| `src/ocrmd/commands/__init__.py` | 通过 `COMMANDS` 元组显式组合内置命令 |
| `src/ocrmd/cli.py` | 全局参数、解析器构造和所选命令的分发 |

`Argument` 的 `names` 声明位置参数或选项名称，`options` 传递 `argparse.add_argument` 支持的配置。需要读取环境变量等运行时状态时使用 `default_factory`，它在每次构造解析器时求值；同一参数声明可以复用于多个命令，注册过程不会修改声明数据。

`Command` 有两种组合方式：叶子命令提供 `handler`；命令组提供 `subcommands`。两者不可同时声明，命令组要求显式选择子命令。组级参数放在子命令名称之前，例如未来命令可采用 `ocrmd data --workspace PATH inspect` 的调用形式。

接入新模块时：

1. 在 `commands/` 中创建独立模块，声明参数和返回整数退出码的处理函数。
2. 通过 `Command` 将名称、帮助信息、参数及处理函数组合成命令对象。
3. 将对象加入 `COMMANDS`；需要分组时将多个命令放入父命令的 `subcommands`。
4. 在处理函数中转换业务配置并处理该模块的异常，顶层入口直接返回处理函数的退出码。

当前注册 `sync`、`infer` 与 `benchmark`；数据、模型检查等命令尚未实现。`build_parser(commands=...)` 与 `main(..., commands=...)` 支持传入命令集合，供组合入口使用。开发中保留一项组合行为测试，检查嵌套路由、共享参数、运行时默认值和退出码传递；普通参数声明不逐项增加覆盖测试。

## 15. 单张图片推理（已实现）

### 15.1 安装与调用

推理逻辑位于与主包并列的 `src/ocrmd_inference/`，不依赖 CLI；`src/ocrmd/commands/infer.py` 负责转换参数，`src/ocrmd/resources.py` 负责选择初始化模型或本地 checkpoint。所有包统一通过根目录 `pyproject.toml` 构建。库接口为 `infer(InferenceOptions(...))`，模型位置与来源由 `ModelSpec` 显式传入。

推理使用 Transformers 后端，锁定 Transformers `5.10.1`、PyTorch `2.11.0` 和 torchvision `0.26.0`。torchvision 是模型 processor 加载所需的依赖。资源同步及帮助命令不导入这些推理依赖。

```bash
# 按锁文件安装推理依赖；Linux 的 PyPI PyTorch 分发包含 CUDA 依赖
uv sync --locked --extra inference

# 使用 lock.json（兼容旧 init.json）中已就绪的模型快照；生成结果目录必须不存在
uv run --no-sync ocrmd infer notes.jpg --output .ocrmd/runs/notes-01

# 限制生成长度并指定设备
uv run --no-sync ocrmd infer notes.jpg --device cuda --max-new-tokens 4096
```

仅使用 CPU 时，可用 uv 的 PyTorch CPU 安装方式，避免下载 CUDA 依赖：

```bash
uv sync --locked
uv pip install --torch-backend cpu -e '.[inference]'
OMP_NUM_THREADS=4 uv run --no-sync ocrmd infer notes.jpg --device cpu
```

CPU 安装选择对应的 `+cpu` 分发，未使用锁文件中的 PyPI CUDA 分发；其他传递依赖由该次 `uv pip install` 解析。实际版本记录在每次运行的元数据中。后续使用 `--no-sync` 保留该环境；普通 `uv sync` 会按所选 extra 重新同步依赖。CPU 线程数示例用于控制本机运行开销，不代表通用最优值。后端安装方式见 [uv 的 PyTorch 指导](https://docs.astral.sh/uv/guides/integration/pytorch/)。

| 参数 | 行为 |
| --- | --- |
| `image` | 单帧图片路径，支持 Pillow 可读取的常见图片；拒绝多帧文件 |
| `-o/--output DIR` | 新结果目录；省略时在 `<workspace>/runs/` 下创建带时间及随机标识的目录 |
| `--workspace DIR` | 资源目录，默认 `.ocrmd`；默认模型读取 `lock.json`（兼容旧清单）并检查文件大小与存在性 |
| `--model DIR` | 完整本地模型或 checkpoint；省略时使用初始化模型 |
| `--task NAME` | 七个官方任务之一，默认 `文档转 Markdown` |
| `--device auto/cpu/cuda/mps` | 默认 `auto`，依次优先 CUDA、MPS，否则 CPU；显式请求不可用的设备时失败 |
| `--max-new-tokens N` | 新生成 token 的上限，默认 4096 |
| `--min-pixels N` | 处理器最小像素预算，默认 `448 * 448`，不得小于 1024 |
| `--max-pixels N` | 处理器最大像素预算，默认 `2880 * 2880`，不得小于最小预算 |

处理器会按模型 patch 网格调整图像尺寸，实际网格记录为 `image_grid_thw`。高分辨率图片和长输出会增加 CPU 耗时及内存占用。默认使用官方 `document_markdown` 提示词，也可选择其他任务；使用非思考模板和贪心生成；不执行重复尾部清理、润色或 Markdown 重写。CPU 使用 float32；CUDA 与 macOS 14 及以上的 MPS 在支持 bfloat16 时使用该精度，否则使用 float32。CUDA 路径尚未经过本机实测；MPS 路径已在本机实测。

模型和 processor 只从本地加载，禁用远端自定义代码。默认资源须先运行 `sync`；指定自包含的完整模型目录时不要求初始化清单。checkpoint 须包含 config、权重及 Transformers 所需的 tokenizer/processor；缺少 prompts 目录时复用初始化原始 OvisOCR3 的任务提示词。尚不直接支持 LoRA adapter，请先合并并导出完整模型；不接入 vLLM、PDF、并发队列或训练。

显式本地模型按权重、根目录 JSON 配置和 Jinja 模板计算 SHA-256 指纹，用于区分同一路径下不同 checkpoint；大模型首次选择需读取权重计算哈希。初始化模型沿用已解析的仓库 revision。

### 15.2 结果、状态与失败语义

```text
<output>/
├── input.png       # 校正 EXIF 方向并处理透明背景后的 RGB 图片
├── prompt.txt      # 实际任务提示词
├── raw.md          # 仅解码回答 token 得到的原始 Markdown
├── output.md       # 当前与 raw.md 相同，保留模型输出和图片引用
├── metadata.json   # 版本、输入哈希、生成设置、耗时、状态及问题
└── images/         # 有有效图片引用时生成裁剪
```

上述目录为默认 Markdown 任务；其他任务保存 `raw.txt` 和 `output.txt`，不解释模型输出为合法 JSON，也不生成图片裁剪。所有任务共用 EXIF 校正、白底 RGB 和处理器像素预算，不再额外缩小到 1536 像素。

图片引用遵循模型的 `images/bbox_left_top_right_bottom.jpg` 格式，按校正方向后的输入图片和 `[0, 1000)` 坐标保存裁剪；每次运行使用独立目录。无效坐标或无法处理的图片引用保留原文并记录问题，不读取模型指定的其他路径，也不下载远程图片。

元数据记录输入文件 SHA-256、原始及校正后尺寸、模型仓库和固定 revision、提示词与模板哈希、依赖版本、设备、精度、token 数、视觉网格、耗时及 CUDA 峰值已分配显存。CPU 不填报 CUDA 显存。退出状态如下：

| 状态 | 退出码 | 含义 |
| --- | --- | --- |
| `complete` | 0 | 非空回答正常生成结束，且没有未解决的图片引用 |
| `partial` | 3 | 到达 token 上限、结束原因未知或存在无法保存的图片引用 |
| `failed` | 1 | 空回答、输入或资源错误、依赖缺失或运行异常 |
| `interrupted` | 130 | 用户中断 |

`complete` 仅描述执行状态，不证明识别内容准确或没有漏字。到达上限时仍保存已有文本；最后一个 token 同时是结束 token 时按正常结束处理。结果目录创建后的异常或中断会记录状态及错误类型；创建前的参数、文件和资源错误仅报告到标准错误。生成期间中断不能恢复尚未返回的回答 token；进程被强制终止时可能留下 `running` 状态。已有结果目录始终拒绝覆盖，重新运行须选择新目录。

### 15.3 验证范围

安装推理依赖后运行 `uv run --no-sync pytest -q`。针对性测试使用小型模型替身，检查回答边界、结束 token 与长度上限、EXIF 后的裁剪坐标、原始输出保留、异常/中断记录和结果覆盖保护；不下载权重，不断言自然语言识别结果。未安装可选依赖时，推理测试按依赖条件跳过。

真实模型 CPU 推理和打包验收见[各作者变更记录](CHANGELOG/)。这些实测验证单张图片执行链路，不代替手写笔记测试集的准确性、结构和完整性评测。

### 15.4 模型与任务选择

`infer` 是单次模型功能入口；原 `baseline` 命令已移除，任务选择统一到 `infer`。`-o` 始终是新结果目录，不是文本文件。

```bash
# 默认基座模型与 Markdown 任务
uv run --no-sync ocrmd infer page.png

# 微调后导出的完整模型
uv run --no-sync ocrmd infer page.png --model experiments/sft/checkpoint-1000

# 选择官方任务，仍保存完整运行记录
uv run --no-sync ocrmd infer formula.png --task 公式识别 -o .ocrmd/runs/formula-01
```

任务映射位于 `ocrmd_inference.tasks`，支持文字识别、文档转 Markdown、结构化文档 JSON、版面检测、公式识别、图表解析及信息提取。单页使用 `infer(InferenceOptions(...))`；批量调用可显式传入 `TransformersGenerator`，在同一次运行中复用模型和 processor，没有跨运行全局缓存。

### 15.5 批量评测与基线

`ocrmd benchmark` 必须且只能选择 `--baseline` 或 `--model DIR`。前者选择初始化清单中固定 revision 的 `ATH-MaaS/OvisOCR3`，不下载或猜测新版本；后者选择完整本地 checkpoint。它们使用同一推理链路和评分协议。

```bash
# 默认评测已初始化 OmniDocBench 中全部简体中文笔记
uv run --no-sync ocrmd benchmark --baseline

# 先验证两页；小样本或截断结果不能当作正式基线分数
uv run --no-sync ocrmd benchmark --baseline --limit 2 --device cpu --max-new-tokens 64

# 微调模型评测并比较已有报告；两次运行须采用相同数据、提示词和参数
uv run --no-sync ocrmd benchmark --model experiments/sft/checkpoint-1000 --compare-to .ocrmd/benchmarks/base/report.json

# 自备参考 Markdown 测试清单
uv run --no-sync ocrmd benchmark --baseline --dataset testset/samples.jsonl -o .ocrmd/benchmarks/base
```

| 参数 | 行为 |
| --- | --- |
| `--baseline` / `--model DIR` | 二选一；未选择或同时选择返回 2 |
| `--dataset PATH` | 默认使用已初始化数据集；可传 OmniDocBench 目录或 JSONL 清单 |
| `--prompt FILE` | 固定 Markdown 任务提示词；默认从初始化原始 OvisOCR3 读取，避免 checkpoint 自带提示词改变评测条件 |
| `--limit N` | 按图片相对路径排序，取前 N 个样本；不随机抽样 |
| `--compare-to FILE` | 读取已完成的报告；样本及其内容哈希、提示词、评分协议和生成参数须一致 |
| `-o/--output DIR` | 新结果目录；默认在 `<workspace>/benchmarks/` 下创建，拒绝覆盖 |
| `--workspace`、`--device`、`--max-new-tokens`、`--min-pixels`、`--max-pixels` | 含义及默认值与 `infer` 相同 |

JSONL 每行包含一张图片和一份人工核验的参考 Markdown，路径相对于清单目录，必须位于其内：

```json
{"image": "images/page-001.jpg", "reference": "references/page-001.md"}
```

OmniDocBench 默认筛选 `data_source=note` 且 `language=simplified_chinese`，当前固定数据版本选出 70 页。这是**简体中文笔记分类，不等同于 handwriting 标签子集**。按块的 `order` 排序、空 order 放最后，跳过 ignore 块，按 `text`、`latex`、`html` 优先级选择非空内容并拼接；没有文本的图片块不构造参考。序列协议版本为 `omnidocbench-note-zh-v1`，只适合初步回归检查。正式实验应固定人工核验的参考 Markdown 或接入官方评分器。

评分使用单位代价 Levenshtein 距离，仅移除 Unicode 空白，保留标点、大小写和 Markdown 标记：

- `sequence_cer`：全部样本编辑距离之和除以参考字符数之和，可大于 1；越低越好。
- `mean_normalized_edit_distance`：每页距离除以预测与参考的较长字符数，再取算术平均，范围 0–1；越低越好。
- `exact_match_rate`：归一化序列完全相同的样本比例。
- `completion_rate`：单页推理状态为 complete 的样本比例，不代表识别准确率。

**上述是项目字符序列指标，不是 OmniDocBench 官方总分，也不单独衡量结构正确性。** 尤其块标注不等同于规范 Markdown，标题语法、公式写法与图片引用等差异会影响序列距离；移除空白也无法评估缩进层级。不得用这些分数替代内容、结构、表格与公式的正式分项评测。

结果包括 `report.json`、固定 `prompt.txt`、逐页 `samples/<序号>/` 推理产物和 `references/<序号>.md`。报告保存模型身份、筛选方式、全部选中样本清单及内容哈希、评分协议指纹、逐页状态和汇总指标。失败页以空预测计分，截断页按实际输出计分，均保留在分母中；不会静默剔除难例。中断时保留已完成条目，不生成最终汇总；强制结束可能保留 running 状态。

报告 `complete` 表示评测遍历已结束，不表示每页推理成功。CLI 全部页完整返回 0，存在失败或部分页返回 3，运行级错误返回 1，中断返回 130。比较报告只接受完整遍历且同协议的结果，差值为本次减参考值；设备实际选择、精度和依赖版本仍应核对逐页元数据，`auto` 不保证跨机器硬件一致。

批量编排与评分位于并列包 `ocrmd_evaluation`，公开 `BenchmarkOptions`、`evaluate`、`load_samples` 等接口；依赖 `ocrmd_inference`，不依赖 CLI 或初始化清单。CLI 负责资源选择，所有包共用根目录依赖与构建配置。当前未实现断点续跑、并发推理、LoRA adapter 加载或官方评分器。

## 16. 来源索引

以下 olmOCR 链接固定到本次调研提交；OvisOCR3 链接在开始实验时还需记录具体 revision。

- [S1：olmOCR 工作队列](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/work_queue.py)
- [S2：olmOCR 推理流水线](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/pipeline.py)
- [S3：PDF 渲染](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/data/renderpdf.py)
- [S4：提示词与 PageResponse](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/prompts/prompts.py)
- [S5：SFT 训练与 batch 整理器](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/train/train.py)
- [S6：训练数据处理](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/train/dataloader.py)
- [S7：训练配置](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/train/config.py)
- [S8：checkpoint 导出](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/train/prepare_checkpoint.py)
- [S9：olmOCR 依赖配置](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/pyproject.toml)
- [S10：OvisOCR3 模型卡与推理说明](https://huggingface.co/ATH-MaaS/OvisOCR3)
- [S10 补充：OvisOCR3 Markdown 提示词](https://huggingface.co/ATH-MaaS/OvisOCR3/blob/main/prompts/document_markdown.txt)
- [S11：OvisOCR3 模型配置](https://huggingface.co/ATH-MaaS/OvisOCR3/blob/main/config.json)
- [S12：OvisOCR3 结构化输出提示词](https://huggingface.co/ATH-MaaS/OvisOCR3/blob/main/prompts/document_structured.txt)
- [S13：olmOCR 基准测试类型与默认规则](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/bench/tests.py)
- [S14：PDF 过滤器](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/filter/filter.py)
- [S15：GRPO 训练](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/train/grpo_train.py)
- [Hugging Face Hub 下载 API](https://huggingface.co/docs/huggingface_hub/package_reference/file_download)：资源同步工具使用 `snapshot_download` 与 `hf_hub_download`。

项目约束见 [AGENTS.md](../AGENTS.md)；实现变更与验收记录按 Git author 写入 [CHANGELOG/](CHANGELOG/) 下的 `<name>.log.md`。
