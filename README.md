# OCR-Markdown · 中文手写行识别

本课设的目标是通过 LoRA 监督微调（SFT）降低 [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) 的中文手写识别错误率。输入一张手写文字行图，输出原文，保留数字、大小写和标点，不纠错、润色或补写。训练、单图推理和批量评测默认使用同一条文字识别指令。

训练循环和批处理参考 [olmOCR](https://github.com/allenai/olmocr/tree/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/train)。项目针对 OvisOCR3 的混合注意力层注入 LoRA，冻结基座和视觉编码器，只监督回答与结束符。每轮按验证集字符错误率（CER）选模，导出可直接推理的完整模型。

## 在 GPU 上试跑

需要 Python 3.12 或更高版本和 uv。以下命令适用于新的 CUDA 环境。已有专用 PyTorch 环境时，先用 `uv sync --locked --extra training --dry-run` 核对依赖变动，避免替换现有分发。

```bash
uv sync --locked --extra training
uv run --no-sync ocrmd sync --resources ovisocr3 casia
uv run --no-sync ocrmd prepare
uv run --no-sync ocrmd train --config configs/casia-lora.toml --device cuda --limit 32 --validation-limit 8 --max-steps 4 -o .ocrmd/training/smoke
```

已生成同一份划分时可跳过 `prepare`。试跑完成后，打开 `.ocrmd/training/smoke/curves.svg` 查看损失、验证 CER、学习率和梯度范数。将下方的 `line.png` 换成本地手写行图。

```bash
uv run --no-sync ocrmd infer line.png
uv run --no-sync ocrmd infer line.png --model .ocrmd/training/smoke/merged
```

[训练配置](configs/casia-lora.toml)默认跑 3 轮，命令行可覆盖其中的参数。正式训练请使用新目录。中断后可通过 `ocrmd train --resume 训练目录` 恢复最近一次快照。详见[训练、续训与基座对照](docs/cli.md#5-train手写行-lora-监督微调)。

## 如何判断识别效果

- **数据划分**　默认同步 CASIA-HWDB2-line 的前 8,000 条训练行和前 2,000 条测试行。`prepare` 按文本重合分组，从训练行中划出验证集。测试集只用于最终对照。
- **指标**　用相同输入和生成参数比较基座与微调模型。CER 为编辑距离之和除以参考字符总数，越低越好。评分时只移除 Unicode 空白，同时报告整行匹配率、替换、删除、插入和失败情况。
- **结论边界**　本地默认划分中，2,000 条测试行有 1,681 条与训练行共享连续 12 个字符。各次划分以 `audit.json` 为准。对于新文章、新书写者和真实笔记的表现，需另用独立材料验证。

已在 CPU 上验证小样本训练、中断恢复、合并导出和重载。正式训练的显存需求、识别提升和泛化表现仍待实测。

## 项目资料

- [命令行手册](docs/cli.md)涵盖环境安装、资源同步、数据划分、推理、评测和训练。
- [实施指导](docs/implementation-guide.md)说明训练适配、数据规范和评测协议。历史 Markdown 任务仅供兼容性参考。
- [项目约束](AGENTS.md)与[变更及验收记录](docs/CHANGELOG/)供开发协作查阅。

## 许可与来源

项目代码采用 [Apache-2.0 许可证](LICENSE)。模型和数据各自遵循其来源条款。行图来自 [Teklia/CASIA-HWDB2-line](https://huggingface.co/datasets/Teklia/CASIA-HWDB2-line) 镜像，原始数据为 CASIA-HWDB2，仅限非商业科研用途，使用前请核对原始条款。
