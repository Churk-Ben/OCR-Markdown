"""官方任务提示词映射；单页与批量推理使用相同任务定义。"""

TASKS = {
    "文字识别": "plain_ocr",
    "文档转 Markdown": "document_markdown",
    "结构化文档 JSON": "document_structured",
    "版面检测": "document_layout",
    "公式识别": "formula_recognition",
    "图表解析": "chart_parsing",
    "信息提取": "kie_open",
}
DEFAULT_TASK = "文档转 Markdown"
