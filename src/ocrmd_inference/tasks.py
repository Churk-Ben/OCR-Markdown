"""项目与官方任务提示词映射；单页与批量推理共用任务定义。"""

from pathlib import Path

TASKS = {
    "笔记转 Markdown": "notes-to-markdown-v1",
    "文字识别": "plain_ocr",
    "文档转 Markdown": "document_markdown",
    "结构化文档 JSON": "document_structured",
    "版面检测": "document_layout",
    "公式识别": "formula_recognition",
    "图表解析": "chart_parsing",
    "信息提取": "kie_open",
}
DEFAULT_TASK = "文字识别"
MARKDOWN_TASKS = ("笔记转 Markdown", "文档转 Markdown")


def project_prompt_path(task: str) -> Path | None:
    """项目任务读取仓库原文，安装后使用随包分发的同版本快照。"""
    if TASKS[task] != "notes-to-markdown-v1":
        return None
    package = Path(__file__).resolve().parent
    source = package.parent.parent / "prompts" / "notes-to-markdown-v1.txt"
    if package.parent.name == "src" and source.is_file():
        return source
    return package / "prompts" / "notes-to-markdown-v1.txt"


def output_extension(task: str) -> str:
    """推理产物和评测参考文件使用相同的任务扩展名。"""
    return "md" if task in MARKDOWN_TASKS else "txt"
