from __future__ import annotations

import pytest

from conftest import statements
from boilerplate_hider.core.context import FunctionContext
from boilerplate_hider.core.errors import LimitExceeded, ParseError
from boilerplate_hider.core.models import Statement


def ctx(rows):
    return FunctionContext(statements(rows))


SAMPLE = [
    (0, "HLIL_VAR_DECLARE", "void var_88"),                       # 0
    (0, "HLIL_VAR_INIT", "int64_t rax_1 = cookie ^ &var_88"),     # 1
    (0, "HLIL_IF", "if (a)"),                                    # 2
    (1, "HLIL_CALL", "f(rax_1)"),                                 # 3
    (1, "HLIL_IF", "if (b)"),                                    # 4
    (2, "HLIL_CALL", "g()"),                                      # 5
    (0, "else", "else"),                                          # 6
    (1, "HLIL_CALL", "h()"),                                      # 7
    (0, "HLIL_DO_WHILE", "do"),                                   # 8
    (1, "HLIL_ASSIGN", "i += 1"),                                 # 9
    (0, "do_while_end", "while (i != 4)"),                        # 10
    (0, "HLIL_CALL", "fail()"),                                   # 11
    (0, "HLIL_NORET", "noreturn"),                                # 12
    (0, "HLIL_RET", "return 0"),                                  # 13
]


def test_validation():
    with pytest.raises(ParseError):
        FunctionContext("not a list")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        FunctionContext([1, 2])  # type: ignore[list-item]
    with pytest.raises(ParseError):
        FunctionContext([Statement(1, "a"), Statement(1, "b")])
    with pytest.raises(LimitExceeded):
        FunctionContext([Statement(i, "x") for i in range(5)], max_statements=4)
    empty = FunctionContext([])
    assert empty.n == 0 and empty.enforce({0}) == frozenset()


def test_positions_and_indices():
    context = FunctionContext([Statement(10, "a"), Statement(3, "b"), Statement(7, "c")])
    assert context.position(3) == 1
    assert context.index(2) == 7
    assert context.indices([2, 0]) == [7, 10]


def test_structure():
    context = ctx(SAMPLE)
    assert [context.parent(p) for p in range(context.n)] == [-1, -1, -1, 2, 2, 4, -1, 6, -1, 8, -1, -1, -1, -1]
    assert context.end(2) == 6 and context.end(4) == 6 and context.end(6) == 8 and context.end(13) == 14
    assert list(context.nested(2)) == [3, 4, 5]
    assert context.previous_sibling(6) == 2
    assert context.previous_sibling(4) == 3
    assert context.previous_sibling(0) == -1
    assert context.next_sibling(2) == 6
    assert context.next_sibling(13) == -1
    assert context.next_sibling(5) == -1


def test_groups():
    context = ctx(SAMPLE)
    assert context.group(2) == (2, 6) and context.group(6) == (2, 6)
    assert context.group(8) == (8, 10)
    assert context.group(11) == (11, 12)
    assert context.group(13) == (13,)
    assert context.has_else(2) and not context.has_else(4)


def test_markers_without_owner_stay_alone():
    context = ctx([
        (0, "else", "else"),
        (0, "HLIL_CALL", "x()"),
        (0, "else", "else"),
        (0, "do_while_end", "while (x)"),
        (0, "HLIL_NORET", "noreturn"),
        (1, "HLIL_NORET", "noreturn"),
    ])
    assert context.group(0) == (0,) and context.group(2) == (2,), "else needs an if before it"
    assert context.group(3) == (3, 4), "the closing while has no do, but the noreturn attaches to it"
    assert context.group(4) == (3, 4)
    assert context.group(5) == (5,), "noreturn without a previous sibling"


def test_dataflow_index():
    context = ctx(SAMPLE)
    assert context.definitions("rax_1") == (1,)
    assert context.definitions("var_88") == (0,)
    assert context.declarations("var_88") == (0,)
    assert context.declarations("rax_1") == ()
    assert context.definitions("i") == (9,)
    assert context.related_declarations([1]) == {0}
    assert context.following_noret(11) == 12
    assert context.following_noret(13) == -1
    assert context.is_global(0, "data_401000")
    assert not context.is_global(0, "var_88")
    assert FunctionContext([Statement(0, "x = 1", refs=["x"])]).is_global(0, "x")


def test_mentions():
    context = FunctionContext([Statement(0, "abc", refs=["__chkstk"])])
    assert context.mentions(("bc",))
    assert context.mentions(("chkstk",))
    assert not context.mentions(("zzz",))


def test_unparseable_statement_is_opaque():
    huge = "x" * 70000
    context = FunctionContext([Statement(0, huge), Statement(1, "y")])
    assert context.shape(0).opaque and context.reads(0) is None
    assert context.shape(0) is context.shape(0)


def test_enclosing_ifs():
    context = ctx([
        (0, "HLIL_IF", "if (a)"),        # 0
        (1, "HLIL_IF", "if (b)"),        # 1
        (2, "HLIL_CALL", "fail()"),       # 2
        (2, "HLIL_NORET", "noreturn"),    # 3
        (0, "HLIL_IF", "if (f())"),      # 4  side effect in the condition
        (1, "HLIL_CALL", "fail()"),       # 5
        (0, "HLIL_IF", "if (c)"),        # 6  has else
        (1, "HLIL_CALL", "fail()"),       # 7
        (0, "else", "else"),              # 8
        (1, "HLIL_RET", "return 0"),      # 9
        (0, "HLIL_IF", "if (d)"),        # 10 empty body
        (0, "HLIL_CALL", "x()"),          # 11
    ])
    assert context.enclosing_ifs({2, 3, 5, 7}) == {0, 1}
    assert context.enclosing_ifs(set()) == set()


# --------------------------------------------------------------------------
# consistency rules
# --------------------------------------------------------------------------
def test_enforce_keeps_valid_selection():
    context = ctx(SAMPLE)
    assert context.enforce({5}) == frozenset(), "g() is the only statement of if (b)"
    assert context.enforce({7}) == frozenset(), "h() is the only statement of the else branch"
    assert context.enforce({3}) == {3}, "f(rax_1) shares its branch with visible statements"
    assert context.enforce({1}) == frozenset(), "f(rax_1) reads rax_1"


def test_enforce_rules_individually():
    rows = [
        (0, "HLIL_VAR_DECLARE", "void var_88"),          # 0
        (0, "HLIL_VAR_INIT", "int64_t x = cookie"),      # 1
        (0, "HLIL_CALL", "check(x ^ &var_88)"),          # 2
        (0, "HLIL_CALL", "use(y)"),                      # 3
        (0, "HLIL_IF", "if (z)"),                        # 4
        (1, "HLIL_CALL", "a()"),                         # 5
        (1, "HLIL_CALL", "b()"),                         # 6
        (0, "HLIL_RET", "return 0"),                     # 7
    ]
    context = ctx(rows)
    # nothing that matters reads x or var_88: all three may go
    assert context.enforce({0, 1, 2}) == {0, 1, 2}
    # a visible reader of x keeps its definition and the declaration it reads
    assert context.enforce({0, 1}) == frozenset(), "check() reads x and var_88"
    # hiding the if requires hiding its body
    assert context.enforce({4, 5}) == {5}
    # hiding the whole if is fine
    assert context.enforce({4, 5, 6}) == {4, 5, 6}
    # a visible if must keep one statement in its body
    assert context.enforce({5, 6}) == frozenset()
    # the function body is never emptied
    assert context.enforce(set(range(8))) == frozenset()
    # positions out of range or of the wrong type are ignored
    assert context.enforce({-1, 99, True, "x"}) == frozenset()  # type: ignore[arg-type]


def test_enforce_visible_write_keeps_declaration():
    context = ctx([
        (0, "HLIL_VAR_DECLARE", "int32_t var_e8"),
        (0, "HLIL_VAR_INIT", "int64_t c = cookie ^ &var_e8"),
        (0, "HLIL_ASSIGN", "var_e8 = 0"),
        (0, "HLIL_RET", "return 0"),
    ])
    assert context.enforce({0, 1}) == {1}


def test_enforce_groups():
    context = ctx(SAMPLE)
    # hiding the else marker alone is impossible: it shares the if's visibility
    assert context.enforce({6, 7}) == frozenset()
    # hiding the call keeps its noreturn hidden too, and vice versa
    assert context.enforce({11}) == frozenset()
    assert context.enforce({11, 12}) == {11, 12}
    assert context.enforce({12}) == frozenset()


def test_enforce_opaque_statement_reveals_definitions():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t x = cookie"),
        (0, "HLIL_CALL", "check(x)"),
        (0, "HLIL_CALL", "z" * 70000),
        (0, "HLIL_RET", "return 0"),
    ]
    context = ctx(rows)
    assert context.enforce({0, 1}) == {1}, "the opaque statement may read x"


def test_enforce_handles_malformed_depths():
    context = ctx([
        (0, "HLIL_CALL", "a()"),
        (3, "HLIL_CALL", "b()"),
        (1, "HLIL_CALL", "c()"),
        (0, "HLIL_CALL", "d()"),
    ])
    assert context.parent(1) == 0 and context.parent(2) == 0
    assert context.enforce({0}) == frozenset(), "a() has nested statements that stay visible"
    assert context.enforce({1}) == {1}
    assert context.enforce({0, 1, 2}) == {0, 1, 2}


_HASH_ORDER_SCRIPT = r"""
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from conftest_rows import ROWS
from boilerplate_hider.core.context import FunctionContext
from boilerplate_hider.core.models import Statement
stmts = [Statement(i, text, kind, [], depth) for i, (depth, kind, text) in enumerate(ROWS)]
print(sorted(FunctionContext(stmts).enforce_detailed(set(range(8)))[0]))
"""

_HASH_ORDER_ROWS = [
    (0, "HLIL_IF", "if (c)"),
    (1, "HLIL_ASSIGN", "x = 1"),
    (1, "HLIL_ASSIGN", "e = 2"),
    (0, "else", "else"),
    (1, "HLIL_ASSIGN", "f = 3"),
    (0, "HLIL_ASSIGN", "q3 = x"),
    (0, "HLIL_ASSIGN", "q2 = q3"),
    (0, "HLIL_ASSIGN", "q = q2"),
    (0, "HLIL_CALL", "use(f, q)"),
    (0, "HLIL_RET", "return 0"),
]


def test_enforce_does_not_depend_on_string_hash_order(tmp_path):
    """The kept set is the same in every process (Binary Ninja randomises string hashes)."""
    import os
    import pathlib
    import subprocess
    import sys

    (tmp_path / "conftest_rows.py").write_text("ROWS = %r\n" % (_HASH_ORDER_ROWS,), encoding="utf-8")
    root = str(pathlib.Path(__file__).resolve().parents[1])
    outputs = set()
    for seed in range(10):
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        result = subprocess.run(
            [sys.executable, "-c", _HASH_ORDER_SCRIPT, root, str(tmp_path)],
            env=env, capture_output=True, text=True, timeout=60, check=True,
        )
        outputs.add(result.stdout.strip())
    assert len(outputs) == 1, outputs
