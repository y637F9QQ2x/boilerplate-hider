"""Bounds-checked sequential reader over bytes.

Every read checks the remaining length first and raises
:class:`~.errors.ParseError` instead of ``IndexError`` or ``struct.error``.
"""

from __future__ import annotations

from typing import Optional, Union

from .errors import ParseError

__all__ = ["ByteReader"]

BytesLike = Union[bytes, bytearray, memoryview]


class ByteReader:
    """Read bytes from ``data[start:end]`` without ever indexing out of range."""

    __slots__ = ("_data", "_pos", "_end")

    def __init__(self, data: BytesLike, start: int = 0, end: Optional[int] = None) -> None:
        if isinstance(data, memoryview):
            data = data.tobytes()
        elif isinstance(data, bytearray):
            data = bytes(data)
        if not isinstance(data, bytes):
            raise ParseError("ByteReader needs bytes, not %s" % type(data).__name__)
        length = len(data)
        if end is None:
            end = length
        for name, value in (("start", start), ("end", end)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ParseError("%s must be an integer" % name)
        if not 0 <= start <= end <= length:
            raise ParseError("invalid range %d..%d for %d bytes" % (start, end, length))
        self._data = data
        self._pos = start
        self._end = end

    @property
    def pos(self) -> int:
        return self._pos

    @property
    def remaining(self) -> int:
        return self._end - self._pos

    @property
    def at_end(self) -> bool:
        return self._pos >= self._end

    def peek(self, offset: int = 0) -> Optional[int]:
        """Byte ``offset`` positions ahead, or ``None`` outside the range."""
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ParseError("offset must be an integer")
        index = self._pos + offset
        if offset < 0 or index >= self._end:
            return None
        return self._data[index]

    def u8(self) -> int:
        if self._pos >= self._end:
            raise ParseError("unexpected end of data at offset %d" % self._pos)
        value = self._data[self._pos]
        self._pos += 1
        return value

    def _check_count(self, count: int) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ParseError("byte count must be a non-negative integer")
        if count > self.remaining:
            raise ParseError("need %d bytes at offset %d, only %d left" % (count, self._pos, self.remaining))

    def read(self, count: int) -> bytes:
        self._check_count(count)
        value = self._data[self._pos:self._pos + count]
        self._pos += count
        return value

    def skip(self, count: int) -> None:
        self._check_count(count)
        self._pos += count
