"""Bounded JSON decoding and deterministic encoding.

:func:`loads_bounded` refuses input over a size limit, checks the nesting
depth with a byte-level pre-scan *before* handing the text to :mod:`json`
(whose recursive decoder would otherwise raise ``RecursionError`` on deeply
nested input), rejects duplicate keys, ``NaN``/``Infinity`` and absurdly long
numbers, and reports every problem as :class:`~.errors.ParseError`.
"""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import Any, Dict, List, Tuple, Union

from .bytereader import ByteReader
from .errors import LimitExceeded, ParseError

__all__ = ["loads_bounded", "dumps", "json_depth", "DEFAULT_MAX_BYTES", "DEFAULT_MAX_DEPTH"]

DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_DEPTH = 32
MAX_NUMBER_CHARS = 40

_QUOTE = 0x22
_BACKSLASH = 0x5C
_OPEN = frozenset({0x5B, 0x7B})
_CLOSE = MappingProxyType({0x5D: 0x5B, 0x7D: 0x7B})


def json_depth(raw: bytes, max_depth: int = DEFAULT_MAX_DEPTH) -> int:
    """Maximum nesting depth of JSON text ``raw`` (strings are skipped).

    Raises :class:`LimitExceeded` past ``max_depth`` and :class:`ParseError`
    for unbalanced brackets or an unterminated string.
    """
    reader = ByteReader(raw)
    stack: List[int] = []
    deepest = 0
    while not reader.at_end:
        byte = reader.u8()
        if byte == _QUOTE:
            while True:
                if reader.at_end:
                    raise ParseError("unterminated JSON string")
                inner = reader.u8()
                if inner == _BACKSLASH:
                    if reader.at_end:
                        raise ParseError("unterminated JSON escape")
                    reader.u8()
                elif inner == _QUOTE:
                    break
        elif byte in _OPEN:
            stack.append(byte)
            if len(stack) > max_depth:
                raise LimitExceeded("JSON nesting deeper than %d" % max_depth)
            deepest = max(deepest, len(stack))
        elif byte in _CLOSE:
            if not stack or stack.pop() != _CLOSE[byte]:
                raise ParseError("unbalanced JSON brackets at offset %d" % (reader.pos - 1))
    if stack:
        raise ParseError("unclosed JSON brackets")
    return deepest


def _reject_constant(name: str) -> Any:
    raise ParseError("JSON constant %s is not allowed" % name)


def _parse_int(text: str) -> int:
    if len(text) > MAX_NUMBER_CHARS:
        raise ParseError("JSON integer is too long")
    return int(text)


def _parse_float(text: str) -> float:
    if len(text) > MAX_NUMBER_CHARS:
        raise ParseError("JSON number is too long")
    return float(text)


def _no_duplicates(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ParseError("duplicate JSON key %r" % key)
        result[key] = value
    return result


def loads_bounded(
    data: Union[bytes, bytearray, memoryview, str],
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> Any:
    """Decode JSON from UTF-8 bytes or a string within the given limits."""
    if isinstance(data, str):
        try:
            raw = data.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ParseError("JSON text is not valid Unicode: %s" % exc) from exc
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        raise ParseError("JSON input must be bytes or str, not %s" % type(data).__name__)
    if len(raw) > max_bytes:
        raise LimitExceeded("JSON input is %d bytes (limit %d)" % (len(raw), max_bytes))
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    json_depth(raw, max_depth)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ParseError("JSON input is not valid UTF-8: %s" % exc) from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
            parse_float=_parse_float,
        )
    except ParseError:
        raise
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ParseError("invalid JSON: %s" % exc) from exc


def dumps(value: Any) -> str:
    """Deterministic, ASCII-only, pretty-printed JSON (``NaN`` refused)."""
    try:
        return json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ParseError("value cannot be encoded as JSON: %s" % exc) from exc
