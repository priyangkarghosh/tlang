# -------------------------------------------------------------
# @file          errors.py
# @author        Priyangkar Ghosh
# @created       2026-09-07
# @description   tlang's errors, each with the .tlang line that caused it.
# @license       MIT
# -------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class SourceLocation:
    """A line of a .tlang file, counted from 1."""
    module: str | None = None
    line: int | None = None

    def __str__(self) -> str:
        if self.module is None: return '<unknown>'
        if self.line is None: return self.module
        return f'{self.module}:{self.line}'


class TlangError(Exception):
    """Base class of every tlang error. Its message starts with its location, if it has one."""

    def __init__(self, message: str, location: SourceLocation | None = None) -> None:
        self.message = message
        self.location = location
        super().__init__(str(self))

    def __str__(self) -> str:
        if self.location is None: return self.message
        return f'{self.location}: {self.message}'


class TlangSyntaxError(TlangError):
    """A malformed attribute, unbalanced brackets, or a function with no end."""


class TlangAttributeError(TlangError):
    """An unknown or misplaced attribute, or one with bad arguments."""


class TlangDependencyError(TlangError):
    """A missing module, a circular [include], or a duplicate module name."""


class TlangBindingError(TlangError):
    """Bindings that conflict or run out, or a resource that can't be bound."""


class TlangCompileError(TlangError):
    """A stage that failed to compile. `source` is the GLSL the driver was given."""

    def __init__(
        self,
        message: str,
        location: SourceLocation | None = None,
        *,
        stage: str | None = None,
        entry_point: str | None = None,
        source: str | None = None,
    ) -> None:
        self.stage = stage
        self.entry_point = entry_point
        self.source = source
        super().__init__(message, location)


class TlangLinkError(TlangError):
    """A `[program(...)]` that failed to link."""


class TlangBuildError(TlangError):
    """Several modules that failed to build. `failures` is each one's errors, by module.

    A single failing module raises its own error instead.
    """

    def __init__(self, message: str, failures: dict[str, list[Exception]] | None = None) -> None:
        self.failures: dict[str, list[Exception]] = failures if failures is not None else {}
        super().__init__(message)


__all__ = [
    'SourceLocation',
    'TlangError',
    'TlangSyntaxError',
    'TlangAttributeError',
    'TlangDependencyError',
    'TlangBindingError',
    'TlangCompileError',
    'TlangLinkError',
    'TlangBuildError',
]
