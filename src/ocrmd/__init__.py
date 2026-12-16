"""基于 OvisOCR3 的中文手写行识别、微调与评测工具。"""


def main() -> int:
    """执行命令行入口。"""
    from ocrmd.cli import main as cli_main

    return cli_main()
