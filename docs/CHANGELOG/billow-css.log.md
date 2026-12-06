# billow-css 的变更与验收记录

## 2026-12-06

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
