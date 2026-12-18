# 课设交付与复现

最终模型固定为 CASIA 第一阶段第 2 轮的 `checkpoint-1800`，任务为手写行纯文本识别。后续笔记第二阶段试训仅作为对照。默认交付 LoRA 适配器，由接收者下载固定版本基座并合并恢复完整模型。课程要求明确提供完整源码和相关数据以便复现，未明确要求上传完整模型权重；采用适配器交付是本项目的复现方案。

CASIA 验证集用于选模，不能将其成绩称为独立测试成绩。notes-v0.2 的五张测试页补齐为 82 个候选文字单元，作为跨数据集迁移评测；其中原 56 行保留为历史子集。参考仍是 AI 初稿，书写者独立性未知，不能称为已经验证的跨书写者泛化。

完整 800 行重载复测结果为严格 CER **1.1986%**、加权 CER **1.1482%**、整行匹配 **681/800**，失败和截断均为零。训练时第 2 轮适配器为 231 次编辑，合并模型为 238 次；14 行原始预测不同。使用[课程报告正文](../reports/coursework-report.md)时分别引用选模与交付成绩。

## 1. 交付目录

| 路径 | 内容 |
| --- | --- |
| `source/` | Python 源码、依赖锁文件、配置、测试、课程要求、报告及参考论文源码 |
| `adapter/` | 约 15.4 MiB 的 LoRA 参数与配置；基座标识及 revision 替换为可移植的固定版本，权重不变 |
| `model/` | 默认不附带；运行 `ocrmd merge` 后生成。仅离线完整包附带 |
| `data/casia/` | 默认不附带公开图片；按固定版本下载，或使用 `--include-casia` 附带 |
| `data/casia-prepared/` | 原始 7,200 / 800 分组清单及重合审计 |
| `data/notes/` | 原始裁行、人工确认的训练侧版本、第二阶段试训数据 |
| `data/notes/full-test/` | 五页完整盘点的 82 个裁行候选、AI 初稿、分类与裁框覆盖图 |
| `data/notes-original/` | 26 张来源照片及原始数据说明、校验和 |
| `evidence/` | 基座、各轮适配器、最终合并模型及笔记对照的报告、参考和预测；训练配置、曲线与逐步记录 |
| `export-verification.json` | 最终合并模型与第 2 轮适配器在相同 800 行上的逐行核对 |
| `review-notes.html` | 82 个候选的人工转录入口，默认独立转录，也可选择 AI 初稿辅助；不展示待评模型预测 |
| `examples.html` | 改善与退步的五组图文案例，参考稿状态明确标注 |
| `delivery.json`、`SHA256SUMS.json` | 代码与资源版本、复现边界、文件完整性指纹 |

原始报告中的绝对路径用于追溯旧环境，迁移后无需创建同名盘符。`rescore` 使用报告旁的 `references/` 和 `samples/`。图片统一放在 `data/`，不重复打包每次推理保存的输入副本。权重和实验数据仅作为本地交付附件，不加入 Git。

## 2. 安装与完整性检查

以下命令在解压后的交付目录执行，需要 Python ≥3.12 和 uv。安装依赖及下载基座、CASIA 需要网络；适配器恢复和已有报告重算可离线执行。CUDA 环境沿用项目锁定版本；其他平台安装说明见 `source/docs/cli.md`。

```powershell
python source/tools/coursework/prepare.py . --verify
cd source
uv sync --locked --extra training
uv run --no-sync python -m ocrmd sync --resources ovisocr3 casia --revision ovisocr3=5b252386ba615bd464a5a26597560eaba87dae5c --revision casia=2974a15ceab0657047a28d2a71b76bd7544d4663
uv run --no-sync python -m ocrmd merge --adapter ../adapter -o ../model
```

后续命令均在 `source/` 下执行。已经附带 `model/` 的完整包跳过合并步骤；只重算保存的报告时不需要下载基座和 CASIA。输出目录必须尚不存在，重复运行时更换输出目录。适配器不能独立推理，基座版本及合并精度均是复现条件。

## 3. 单行演示与完整验证

```powershell
uv run --no-sync python -m ocrmd infer ../data/notes/lines/test/images/p026-01.png --model ../model --device cuda --max-new-tokens 128 -o ../runs/demo-line
uv run --no-sync python -m ocrmd benchmark --model ../model --validation ../data/casia-prepared --prompt ../model/prompts/plain_ocr.txt --device cuda --max-new-tokens 512 --compare-to ../evidence/benchmarks/casia-base-validation-800/report.json -o ../runs/casia-validation-800
uv run --no-sync python -m ocrmd benchmark --model ../model --dataset ../data/notes/full-test/samples.jsonl --prompt ../model/prompts/plain_ocr.txt --device cuda --max-new-tokens 128 --compare-to ../evidence/benchmarks/notes-full-base/report.json -o ../runs/notes-test-82
```

对照协议含请求设备、图像与参考哈希、提示词、聊天模板和生成预算。换成 CPU 后可以推理，但不能直接与记录为 CUDA 的旧报告使用 `--compare-to`；应删除该参数并注明环境变化。

## 4. 无 GPU 复算与划分审计

`rescore` 不加载模型，核对原始协议、参考哈希、逐行严格编辑计数并重算辅助指标。重算不是重新推理，也不能代替人工核验标签。

```powershell
uv run --no-sync python -m ocrmd rescore ../evidence/final-merged-validation-800/report.json
uv run --no-sync python -m ocrmd rescore ../evidence/benchmarks/notes-full-base/report.json
uv run --no-sync python -m ocrmd rescore ../evidence/benchmarks/notes-full-merged/report.json
uv run --no-sync python reports/english-preprint/audit_split.py .ocrmd/hf/Teklia/CASIA-HWDB2-line/2974a15ceab0657047a28d2a71b76bd7544d4663 ../data/casia-prepared --output ../runs/split-audit.json
```

最后一条命令需先下载 CASIA，并创建 `../runs/` 或选择已有父目录下的新文件。离线包已有 `data/casia/` 时可将数据路径替换为 `../data/casia`。基座和前三轮 CASIA 报告分别在 `evidence/benchmarks/casia-base-validation-800/` 与 `evidence/training/casia-sft/checkpoint-*/validation/`。原 56 行与第二阶段报告也保留。

## 5. 从固定基座重新训练

完整合并权重用于部署；重训需下载原始基座，不能从最终权重重新启动第一阶段并称为相同实验。基座版本固定如下：

```powershell
uv sync --locked --extra training
uv run --no-sync python -m ocrmd sync --resources ovisocr3 --revision ovisocr3=5b252386ba615bd464a5a26597560eaba87dae5c
uv run --no-sync python -m ocrmd train --config configs/casia-lora.toml --prepared ../data/casia-prepared --device cuda -o ../runs/casia-repeat
```

该命令训练 3 轮并按验证 CER 选模；历史实验选择第 2 轮，重训仍按实际验证结果导出。随机种子不保证不同硬件、软件环境下逐字节相同。历史第二阶段与自建模型的训练记录、数据和诊断结果可审核；交付目录不包含这些实验的所有权重和优化器快照，也不承诺一条命令复现全部历史诊断。

## 6. 测试稿人工确认

开发仓库中直接用浏览器打开 `review/notes-v02/index.html`；交付包中打开根目录的 `review-notes.html`。先按原图填写，再点击“确认并继续”；也可先点“载入 AI 初稿辅助校对”，逐字修订后再确认。不会要求从零重抄每一行，但导出会区分独立转录和 AI 初稿辅助两种方式。公式、划改和窄裁框有单独提示，可查看原页与覆盖图，无法判读时搁置。

最后点击右上角“导出校对记录”，保存 `notes-test-human-review.jsonl`。它含样本编号、图像与原参考指纹、裁框、校对方式和确认状态；将该文件交回即可核对并重算两版模型。未确认的行不会被自动标为人工标签。浏览器缓存不能代替导出文件。

导入确认稿时应核对图像与原参考哈希；只有图像未变的样本可以复用旧预测。对两版模型使用同一版人工参考，保留 AI 初稿得分作为历史结果，单列未确认行和覆盖率。该组测试结果不再用于训练或选模，已看过的五页也不能作为新的跨作者独立验证。

## 7. 课程报告与提交范围

课程要求覆盖摘要、引言、应用场景、相关工作、模型结构、算法流程、数据处理、实验结果及明确结论。参考论文可用于组织理论和实验；每位成员的个人报告仍需在开头说明自己的工作，并填写个人信息，通过学习通分别提交。此交付目录不自动生成或认定个人贡献。

报告应区分自主实现与复用：预训练模型与处理器来自 OvisOCR3，低秩层依赖 PEFT，训练机制参考 olmOCR；本项目实现分组划分、架构对应的适配器配置、回答监督、训练与导出、推理评测和错误分析。自建双头模型保留为未取得有效验证泛化的实验，不能以训练集记忆成绩冒充测试效果。

最终交付前人工确认姓名学号、个人贡献和测试稿。原始笔记与数据附件供课程复核使用；本工具只整理本地材料，不自动上传或公开发布。公开数据集的来源和使用条件沿用原资源说明。

## 8. 在开发仓库重新整理附件

```powershell
uv run --no-sync python tools/coursework/prepare.py .ocrmd/submission/coursework-lora --validation-report .ocrmd/benchmarks/final-merged-validation-800-20261218/report.json --notes-test .ocrmd/prepared/notes-v02-full-test-v2
uv run --no-sync python tools/coursework/prepare.py .ocrmd/submission/coursework-lora --verify
uv run --no-sync python tools/coursework/prepare.py .ocrmd/submission/coursework-lora --zip
```

整理工具针对本项目已完成的实验目录，不是通用数据导出命令。源码按当前 Git 跟踪文件及未忽略的新文件复制，排除 `.DS_Store`；构建前应检查工作区，避免夹带无关文件。压缩前再次校验文件指纹，已有目录和压缩包均不覆盖。

默认省略完整合并权重和公开 CASIA 图片，保留适配器、全部自有笔记及已冻结划分。需要完全离线复核时，在构建命令中增加 `--include-merged --include-casia`。课程要求中的相关数据仍应可取得；如果提交方要求原始数据附件，可另附 CASIA 数据包，不能把“仅交 LoRA”理解为无需提交代码、标注与数据来源。
