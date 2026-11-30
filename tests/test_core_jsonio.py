from __future__ import annotations

import pytest

from boilerplate_hider.core.bytereader import ByteReader
from boilerplate_hider.core.errors import LimitExceeded, ParseError
from boilerplate_hider.core.jsonio import dumps, json_depth, loads_bounded


# --------------------------------------------------------------------------
# ByteReader
# --------------------------------------------------------------------------
def test_reader_sequential_access():
    reader = ByteReader(b"\x01\x02\x03\x04")
    assert reader.pos == 0 and reader.remaining == 4 and not reader.at_end
    assert reader.peek() == 1 and reader.peek(3) == 4 and reader.peek(4) is None and reader.peek(-1) is None
    assert reader.u8() == 1
    assert reader.read(2) == b"\x02\x03"
    reader.skip(1)
    assert reader.at_end and reader.remaining == 0
    with pytest.raises(ParseError):
        reader.u8()
    with pytest.raises(ParseError):
        reader.read(1)
    with pytest.raises(ParseError):
        reader.skip(1)
    assert reader.read(0) == b""


def test_reader_ranges_and_types():
    reader = ByteReader(bytearray(b"abcdef"), 2, 4)
    assert reader.read(2) == b"cd" and reader.at_end
    assert ByteReader(memoryview(b"xyz")).read(3) == b"xyz"
    for args in ((b"abc", -1), (b"abc", 0, 4), (b"abc", 2, 1), (b"abc", True), (b"abc", 0, 1.5)):
        with pytest.raises(ParseError):
            ByteReader(*args)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ByteReader("text")  # type: ignore[arg-type]
    reader = ByteReader(b"abc")
    for bad in (-1, True, 1.0, "1"):
        with pytest.raises(ParseError):
            reader.read(bad)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        reader.peek("x")  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, depth",
    [
        (b"", 0),
        (b"1", 0),
        (b"[]", 1),
        (b'{"a": [1, {"b": 2}]}', 3),
        (b'["[[[", "\\"]]]"]', 1),
        (b'"\\\\"', 0),
    ],
)
def test_json_depth(raw, depth):
    assert json_depth(raw) == depth


@pytest.mark.parametrize("raw", [b"[", b"]", b"[}", b'"abc', b'"abc\\', b"{]", b"[[]"])
def test_json_depth_rejects_unbalanced(raw):
    with pytest.raises(ParseError):
        json_depth(raw)


def test_json_depth_limit():
    assert json_depth(b"[" * 32 + b"]" * 32) == 32
    with pytest.raises(LimitExceeded):
        json_depth(b"[" * 33 + b"]" * 33)


def test_loads_bounded_accepts_valid_json():
    assert loads_bounded('{"a": [1, 2.5, "x", true, null]}') == {"a": [1, 2.5, "x", True, None]}
    assert loads_bounded(b"\xef\xbb\xbf[1]") == [1]
    assert loads_bounded(bytearray(b"[2]")) == [2]
    assert loads_bounded(memoryview(b"[3]")) == [3]
    assert loads_bounded('"\\u00e9"') == "é"


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{",
        b"[1,]",
        b"NaN",
        b"[Infinity]",
        b"[-Infinity]",
        b'{"a": 1, "a": 2}',
        b"1" * 50,
        b"[1." + b"1" * 50 + b"]",
        b"\xff",
        b"\xc3\x28",
        "\ud800",
        b"[" * 40 + b"]" * 40,
        12,
        None,
    ],
)
def test_loads_bounded_rejects(raw):
    with pytest.raises(ParseError):
        loads_bounded(raw)  # type: ignore[arg-type]


def test_loads_bounded_size_limit():
    with pytest.raises(LimitExceeded):
        loads_bounded(b"[1, 2, 3]", max_bytes=5)
    assert loads_bounded(b"[1]", max_bytes=3) == [1]


def test_dumps_is_deterministic_ascii_and_strict():
    value = {"b": [1, "é"], "a": None}
    text = dumps(value)
    assert text == dumps(value) and text.isascii() and text.endswith("\n")
    assert loads_bounded(text) == value
    with pytest.raises(ParseError):
        dumps(float("nan"))
    with pytest.raises(ParseError):
        dumps({"x": object()})
