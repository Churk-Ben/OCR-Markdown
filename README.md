# OCR-Markdown

面向手写笔记识别与 Markdown 重建的课程设计项目。
计划复用 [olmOCR](https://github.com/allenai/olmocr) 的训练与推理基础设施，
微调 [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3)，提高文字识别和结构重建质量。

## 重建原则

- 忠实保留原笔记内容和组织关系，不默认润色、摘要、纠错或补写。
- 允许为符合 Markdown 语法规范化结构标记，例如补齐列表缩进、调整序号分隔符。
- 保留标题层级、列表父子关系、表格结构、公式及注释引用关系。
- 不因格式整理改变题号或引用含义，不自动删除页顶、页底及旁注中的有效内容。

## 技术路线

| 部分 | 计划 |
| --- | --- |
| 通用基础设施 | 复用 olmOCR 的页面渲染、任务队列、并发调度及训练循环等机制 |
| 模型适配 | 接入 OvisOCR3 的模型架构、processor、聊天模板、输出解析及模型导出 |
| 领域微调 | 建立人工核验的手写笔记数据，先完成 SFT，再评估其他训练方式 |
| 结构重建 | 通过模型识别结构，以确定性规则规范化 Markdown 语法 |
| 效果评测 | 对比微调前后内容准确性、结构质量、完整性及运行开销 |

首阶段建议采用本地批量推理和单页训练样本；GRPO、复杂跨页重建、量化和集群执行作为后续扩展。
输出格式建议支持 Markdown、LaTeX、必要的 HTML 表格和图片资源，具体渲染约定尚待确定。

## 当前状态

已实现资源初始化和 OvisOCR3 单张图片推理，支持保存 Markdown、图片裁剪及运行元数据。
已验证 CPU 推理闭环；GPU、正式效果评测和训练尚未验证。

## 命令行

需要 Python `>=3.12` 和 `uv`；默认 `init` 获取上游源码还需要 `git` 与 `gh`。

```bash
uv sync --locked --extra inference                       # 安装推理依赖
uv run --no-sync ocrmd init                              # 准备模型和上游源码
uv run --no-sync ocrmd infer notes.jpg --device cuda      # 单张图片推理
```

结果默认保存到 `.ocrmd/runs/`；参数见 `ocrmd --help` 和 `ocrmd infer --help`，CPU 安装方式见[实施指导](docs/implementation-guide.md#151-安装与调用)。

## 实施顺序

1. 确定标注规则、代表样例与数据划分。
2. 建立原始 OvisOCR3 推理和评测基线。
3. 完成训练数据、模型接口及导出适配，验证小样本训练闭环。
4. 开展正式 SFT，比较模型与规范化各自带来的变化。
5. 根据效果与课设资源决定后续扩展。

## 文档

- [实施指导](docs/implementation-guide.md)：复用清单、适配细节、重建契约、数据规范、评测与阶段验收。
- [项目约束](AGENTS.md)：编码、提交和文档维护约定。
- [变更与验收记录](docs/CHANGELOG.md)。

指导文档的 olmOCR 源码分析固定到提交 `f7cfe4c22098`；模型 revision 由 `init` 解析并记录，推理依赖已锁定。

## 许可与来源

项目采用 [Apache-2.0 许可证](LICENSE)。
olmOCR 与 OvisOCR3 分别提供框架参考和模型基础；后续复用应保留来源及相关许可信息。
