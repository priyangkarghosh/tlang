# -------------------------------------------------------------
# @file          attribute.py
# @author        Priyangkar Ghosh
# @created       2025-06-14
# @description   An attribute as written: its name and arguments.
# @license       MIT
# -------------------------------------------------------------

from dataclasses import dataclass

from tlang.errors import SourceLocation


@dataclass(slots=True)
class Attribute:
    name: str
    raw_args: str
    args: list[str]
    kwargs: dict[str, str]
    location: SourceLocation | None = None
    args_line: int | None = None  # where `raw_args` starts
