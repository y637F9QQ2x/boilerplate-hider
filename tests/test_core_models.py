from __future__ import annotations

import pytest

from boilerplate_hider.core.errors import HiderError, LimitExceeded, ParseError
from boilerplate_hider.core.models import (
    MAX_DEPTH,
    MAX_REFS,
    MAX_STATEMENT_TEXT,
    MatchResult,
    Statement,
    normalize_kind,
)


def test_error_hierarchy():
    assert issubclass(ParseError, HiderError)
    assert issubclass(ParseError, ValueError)
    assert issubclass(LimitExceeded, ParseError)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("HLIL_VAR_INIT", "var_init"),
        ("HLIL_VAR_INIT_SSA", "var_init"),
        ("HLIL_CALL_SSA", "call"),
        ("HLIL_ASSIGN_MEM_SSA", "assign"),
        ("HLIL_ASSIGN_UNPACK_MEM_SSA", "assign_unpack"),
        ("HLIL_RET", "ret"),
        ("return", "ret"),
        ("noreturn", "noret"),
        ("  Else ", "else"),
        ("do_while_end", "do_while_end"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_kind(raw, expected):
    assert normalize_kind(raw) == expected


@pytest.mark.parametrize("raw", [3, b"call", "has space", "x" * 81, "x" * 70, "semi;colon", "ünicode"])
def test_normalize_kind_rejects(raw):
    with pytest.raises(ParseError):
        normalize_kind(raw)


def test_statement_defaults_and_normalisation():
    statement = Statement(3, "__chkstk()", "HLIL_CALL", ("__chkstk",))
    assert statement.kind == "call"
    assert statement.refs == ["__chkstk"]
    assert statement.depth == 0 and statement.address is None
    assert Statement(0, "x").refs == [] and Statement(0, "x").kind == ""
    assert Statement(0, "x", refs=None).refs == []  # type: ignore[arg-type]
    refs = ["a"]
    owned = Statement(1, "a", "", refs)
    refs.append("b")
    assert owned.refs == ["a"], "refs are copied"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"index": -1, "text": "x"},
        {"index": True, "text": "x"},
        {"index": 1.0, "text": "x"},
        {"index": 1 << 63, "text": "x"},
        {"index": 0, "text": b"x"},
        {"index": 0, "text": "x" * (MAX_STATEMENT_TEXT + 1)},
        {"index": 0, "text": "x", "kind": "bad kind"},
        {"index": 0, "text": "x", "refs": "abc"},
        {"index": 0, "text": "x", "refs": [1]},
        {"index": 0, "text": "x", "refs": ["a"] * (MAX_REFS + 1)},
        {"index": 0, "text": "x", "refs": ["a" * 5000]},
        {"index": 0, "text": "x", "refs": {"a"}},
        {"index": 0, "text": "x", "depth": -1},
        {"index": 0, "text": "x", "depth": MAX_DEPTH + 1},
        {"index": 0, "text": "x", "address": -1},
        {"index": 0, "text": "x", "address": 1 << 64},
        {"index": 0, "text": "x", "address": "0x10"},
    ],
)
def test_statement_validation(kwargs):
    with pytest.raises(ParseError):
        Statement(**kwargs)


def test_statement_round_trip():
    original = Statement(7, "int64_t rax_1 = __security_cookie ^ &var_88", "HLIL_VAR_INIT", ["__security_cookie"], 2, 0x14000257F)
    data = original.to_dict()
    assert data == {
        "index": 7,
        "text": "int64_t rax_1 = __security_cookie ^ &var_88",
        "kind": "var_init",
        "refs": ["__security_cookie"],
        "depth": 2,
        "address": 0x14000257F,
    }
    assert Statement.from_dict(data) == original
    assert Statement.from_dict({"index": 1, "text": "x"}) == Statement(1, "x")


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        "x",
        {"index": 1},
        {"text": "x"},
        {"index": 1, "text": "x", "extra": 1},
        {"index": 1, "text": "x", "refs": "a"},
        {1: 2},
        {"index": "1", "text": "x"},
    ],
)
def test_statement_from_dict_rejects(data):
    with pytest.raises(ParseError):
        Statement.from_dict(data)


def test_match_result_normalises_and_validates():
    match = MatchResult([5, 1, 5, 3], "MSVC_GS", "cookie setup")
    assert match.stmt_indices == [1, 3, 5]
    assert match.hidden is True
    assert MatchResult({2, 1}, "CFG").stmt_indices == [1, 2]
    assert MatchResult(frozenset(), "CFG").stmt_indices == []
    for bad in (
        dict(stmt_indices="12", pattern_name="CFG"),
        dict(stmt_indices=[-1], pattern_name="CFG"),
        dict(stmt_indices=[True], pattern_name="CFG"),
        dict(stmt_indices=[1], pattern_name="cfg"),
        dict(stmt_indices=[1], pattern_name=""),
        dict(stmt_indices=[1], pattern_name="X" * 65),
        dict(stmt_indices=[1], pattern_name=5),
        dict(stmt_indices=[1], pattern_name="CFG", role=5),
        dict(stmt_indices=[1], pattern_name="CFG", role="r" * 129),
        dict(stmt_indices=[1], pattern_name="CFG", hidden=1),
        dict(stmt_indices=None, pattern_name="CFG"),
    ):
        with pytest.raises(ParseError):
            MatchResult(**bad)  # type: ignore[arg-type]


def test_match_result_round_trip():
    match = MatchResult([1, 2], "GCC_STACK_PROTECTOR", "failure call", False)
    data = match.to_dict()
    assert data == {"pattern": "GCC_STACK_PROTECTOR", "role": "failure call", "statements": [1, 2], "hidden": False}
    assert MatchResult.from_dict(data) == match
    assert MatchResult.from_dict({"pattern": "CFG", "statements": []}) == MatchResult([], "CFG")
    for bad in ({"pattern": "CFG"}, {"pattern": "CFG", "statements": 3}, {"pattern": "CFG", "statements": [], "x": 1}, []):
        with pytest.raises(ParseError):
            MatchResult.from_dict(bad)
