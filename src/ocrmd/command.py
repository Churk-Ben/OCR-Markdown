"""声明命令参数并组合子命令树。"""

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

CommandHandler = Callable[[argparse.Namespace], int]


@dataclass(frozen=True)
class Argument:
    """命令参数及其 argparse 配置，支持运行时生成默认值。"""

    names: tuple[str, ...]
    options: Mapping[str, Any] = field(default_factory=dict)
    default_factory: Callable[[], Any] | None = None

    def register(self, parser: argparse.ArgumentParser) -> None:
        """将参数注册到解析器，不改变共享的参数声明。"""
        options = dict(self.options)
        if self.default_factory is not None:
            options["default"] = self.default_factory()
        parser.add_argument(*self.names, **options)


@dataclass(frozen=True)
class Command:
    """独立命令或命令组；处理函数与子命令组二选一。"""

    name: str
    help: str
    arguments: tuple[Argument, ...] = ()
    handler: CommandHandler | None = None
    subcommands: tuple["Command", ...] = ()

    def __post_init__(self) -> None:
        if self.handler is not None and self.subcommands:
            raise ValueError("命令不能同时声明处理函数和子命令组")
        if self.handler is None and not self.subcommands:
            raise ValueError("命令需要处理函数或子命令组")

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """注册本命令的参数，并绑定执行函数或递归组合子命令。"""
        for argument in self.arguments:
            argument.register(parser)
        if self.subcommands:
            register_commands(parser, self.subcommands)
        else:
            parser.set_defaults(_handler=self.handler)


def register_commands(
    parser: argparse.ArgumentParser,
    commands: Sequence[Command],
    *,
    dest: str = argparse.SUPPRESS,
) -> None:
    """在解析器下注册一组必须显式选择的子命令。"""
    subparsers = parser.add_subparsers(dest=dest, required=True)
    for command in commands:
        child = subparsers.add_parser(command.name, help=command.help, description=command.help)
        command.configure(child)


def positive_int(value: str) -> int:
    """解析大于零的整数。"""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是整数") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("必须大于零")
    return number
