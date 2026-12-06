"""跨平台相对路径语法及目录包含关系检查，不绑定业务异常。"""

from pathlib import Path, PurePosixPath


def valid_relative_path(value: str) -> bool:
    """检查 POSIX 风格的相对路径，拒绝 Windows 特殊分隔符及父目录跳转。"""
    return (
        isinstance(value, str)
        and bool(value)
        and not PurePosixPath(value).is_absolute()
        and not any(part in {".", "..", ""} for part in value.split("/"))
        and not any(char in value for char in '\\:*?"<>|')
    )


def resolve_within(root: Path, value: str | Path) -> Path:
    """解析路径和链接，越出根目录时抛出 ValueError；不要求目标存在。"""
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"路径指向指定目录外部：{value}")
    return path
