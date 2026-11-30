"""Exception types raised by the pure-Python core."""

from __future__ import annotations

__all__ = ["HiderError", "ParseError", "LimitExceeded"]


class HiderError(Exception):
    """Base class of every error raised on purpose by the core."""


class ParseError(HiderError, ValueError):
    """Input could not be parsed or failed validation.

    Subclasses :class:`ValueError` so callers that only know about built-in
    exceptions still catch it.  The core never lets ``IndexError``,
    ``struct.error``, ``RecursionError`` or ``MemoryError`` escape from a
    parser; malformed input always ends up here.
    """


class LimitExceeded(ParseError):
    """A hard cap (length, count, nesting depth) was exceeded."""
