"""手写笔记识别与 Markdown 重建工具。"""


def main() -> int:
    """执行命令行入口。"""
    from ocr_markdown.cli import main as cli_main

    return cli_main()
