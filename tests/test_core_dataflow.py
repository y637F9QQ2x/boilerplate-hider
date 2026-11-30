"""Reaching definitions, target gating of TLS canaries, and reusable function contexts."""

from __future__ import annotations

import pytest

import vectors
from conftest import statements
from boilerplate_hider.core.context import REASON_VALUE_READ, FunctionContext
from boilerplate_hider.core.engine import SKIP_RUNTIME, SKIP_TOO_LARGE, HiderEngine
from boilerplate_hider.core.errors import ParseError
from boilerplate_hider.core.names import MAX_TARGET_CHARS, tls_canaries_used
from boilerplate_hider.core.recognizers import GccStackProtectorRecognizer, all_recognizers

FAIL = ("__stack_chk_fail",)


def vector(name):
    return next(item for item in vectors.ALL_VECTORS if item.name == name)


def ctx_of(rows):
    return FunctionContext(statements(rows))


# --------------------------------------------------------------------------
# kills and dominating overwrites
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, kind, killed",
    [
        ("x = f()", "HLIL_ASSIGN", {"x"}),
        ("int64_t x = y", "HLIL_VAR_INIT", {"x"}),
        ("x, y = g()", "HLIL_ASSIGN_UNPACK", {"x", "y"}),
        ("x ^= y", "HLIL_ASSIGN", set()),
        ("x:4 = y", "HLIL_ASSIGN", set()),
        ("x.b = 1", "HLIL_ASSIGN", set()),
        ("*x = 1", "HLIL_ASSIGN", set()),
        ("x++", "HLIL_CALL", set()),
        ("int64_t x", "HLIL_VAR_DECLARE", set()),
        ("use(x)", "HLIL_CALL", set()),
    ],
)
def test_kills(text, kind, killed):
    assert FunctionContext(statements([(0, kind, text)])).kills(0) == killed


def test_opaque_statement_kills_nothing():
    deep = "x = " + "(" * 80 + "1" + ")" * 80  # beyond the parser's nesting limit
    ctx = ctx_of([(0, "HLIL_ASSIGN", deep)])
    assert ctx.reads(0) is None and ctx.kills(0) == frozenset()


def test_dominating_kill_walks_previous_siblings_and_ancestors():
    rows = [
        (0, "HLIL_ASSIGN", "x = a()"),  # 0
        (0, "HLIL_IF", "if (c)"),  # 1
        (1, "HLIL_ASSIGN", "x = b()"),  # 2: only on one path
        (1, "HLIL_CALL", "use(x)"),  # 3
        (0, "HLIL_WHILE", "while (d)"),  # 4
        (1, "HLIL_CALL", "use(x)"),  # 5
        (0, "HLIL_SWITCH", "switch (e)"),  # 6
        (1, "HLIL_CASE", "case 1:"),  # 7
        (2, "HLIL_ASSIGN", "x = c()"),  # 8
        (2, "HLIL_CALL", "use(x)"),  # 9
        (1, "HLIL_CASE", "case 2:"),  # 10
        (2, "HLIL_CALL", "use(x)"),  # 11
        (0, "HLIL_CALL", "use(y)"),  # 12
    ]
    ctx = ctx_of(rows)
    assert ctx.dominating_kill(3, "x") == 2, "inside the if, its own earlier overwrite"
    assert ctx.dominating_kill(5, "x") == 0, "the overwrite inside the if does not dominate"
    assert ctx.dominating_kill(9, "x") == 8
    assert ctx.dominating_kill(11, "x") == 0, "the cases of a switch do not run one after the other"
    assert ctx.dominating_kill(12, "y") == -1, "nothing overwrites y"
    assert ctx.dominating_kill(0, "x") == -1, "nothing before the first statement"


def test_reaching_follows_the_back_edge_of_loops():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t x = a()"),  # 0
        (0, "HLIL_ASSIGN", "x = b()"),  # 1
        (0, "HLIL_DO_WHILE", "do"),  # 2
        (1, "HLIL_CALL", "use(x)"),  # 3
        (1, "HLIL_ASSIGN", "x = c()"),  # 4
        (0, "do_while_end", "while (x != 0)"),  # 5
        (0, "HLIL_WHILE", "while (x != 1)"),  # 6
        (1, "HLIL_ASSIGN", "x = d()"),  # 7
        (0, "HLIL_RET", "return x"),  # 8
    ]
    ctx = ctx_of(rows)
    candidates = [0, 1, 4, 7]
    assert ctx.reaching(3, "x", candidates) == {1, 4}, "the do body sees the value of its last iteration"
    assert ctx.reaching(5, "x", candidates) == {1, 4}, "the closing while too"
    assert ctx.reaching(6, "x", candidates) == {1, 4, 7}, "a while condition sees its own body"
    assert ctx.reaching(8, "x", candidates) == {1, 4, 7}
    assert 0 not in ctx.reaching(8, "x", candidates), "x = b() overwrote the first value on every path"


def test_reaching_through_if_and_else():
    rows = [
        (0, "HLIL_ASSIGN", "x = a()"),  # 0
        (0, "HLIL_IF", "if (c)"),  # 1
        (1, "HLIL_ASSIGN", "x = b()"),  # 2
        (0, "else", "else"),  # 3
        (1, "HLIL_ASSIGN", "x = c()"),  # 4
        (0, "HLIL_CALL", "use(x)"),  # 5
    ]
    ctx = ctx_of(rows)
    # both branches overwrite x: together they overwrite it on every path
    assert ctx.dominating_kill(5, "x") == 1
    assert ctx.reaching(5, "x", [0, 2, 4]) == {2, 4}
    assert ctx.reaching(5, "x", [2]) == {2}
    # inside a branch only that branch's own overwrite counts
    assert ctx.dominating_kill(4, "x") == 0 and ctx.dominating_kill(3, "x") == 0
    assert ctx.reaching(2, "x", [0, 2, 4]) == {0}, "x = b() itself sees the first value"


@pytest.mark.parametrize(
    "rows, read",
    [
        # only one branch overwrites x
        ([(0, "HLIL_ASSIGN", "x = a()"), (0, "HLIL_IF", "if (c)"), (1, "HLIL_ASSIGN", "x = b()"),
          (0, "else", "else"), (1, "HLIL_CALL", "work()"), (0, "HLIL_CALL", "use(x)")], 5),
        # no else: the if may be skipped
        ([(0, "HLIL_ASSIGN", "x = a()"), (0, "HLIL_IF", "if (c)"), (1, "HLIL_ASSIGN", "x = b()"),
          (0, "HLIL_CALL", "use(x)")], 3),
        # the else overwrites x only inside a loop that may not run
        ([(0, "HLIL_ASSIGN", "x = a()"), (0, "HLIL_IF", "if (c)"), (1, "HLIL_ASSIGN", "x = b()"),
          (0, "else", "else"), (1, "HLIL_WHILE", "while (d)"), (2, "HLIL_ASSIGN", "x = c()"),
          (0, "HLIL_CALL", "use(x)")], 6),
        # a partial overwrite in one branch
        ([(0, "HLIL_ASSIGN", "x = a()"), (0, "HLIL_IF", "if (c)"), (1, "HLIL_ASSIGN", "x = b()"),
          (0, "else", "else"), (1, "HLIL_ASSIGN", "x:4 = c()"), (0, "HLIL_CALL", "use(x)")], 5),
    ],
    ids=["one branch", "no else", "loop in else", "partial"],
)
def test_if_else_is_no_overwrite_unless_both_branches_overwrite(rows, read):
    ctx = ctx_of(rows)
    assert 0 in (ctx.reaching(read, "x", [0]) or {0}), "the first value can reach the read"


def test_if_else_overwrite_nested_and_with_jumps():
    nested = [
        (0, "HLIL_ASSIGN", "x = a()"),  # 0
        (0, "HLIL_IF", "if (c)"),  # 1
        (1, "HLIL_IF", "if (d)"),  # 2
        (2, "HLIL_ASSIGN", "x = b()"),  # 3
        (1, "else", "else"),  # 4
        (2, "HLIL_ASSIGN", "x = c()"),  # 5
        (0, "else", "else"),  # 6
        (1, "HLIL_ASSIGN", "x = e()"),  # 7
        (0, "HLIL_CALL", "use(x)"),  # 8
    ]
    assert ctx_of(nested).reaching(8, "x", [0, 3, 5, 7]) == {3, 5, 7}, "a nested pair counts for its branch"
    # a goto leaves the branch before its overwrite and lands before the read
    jumping = [
        (0, "HLIL_ASSIGN", "x = a()"),  # 0
        (0, "HLIL_IF", "if (c)"),  # 1
        (1, "HLIL_IF", "if (d)"),  # 2
        (2, "HLIL_GOTO", "goto label_1"),  # 3
        (1, "HLIL_ASSIGN", "x = b()"),  # 4
        (0, "else", "else"),  # 5
        (1, "HLIL_ASSIGN", "x = c()"),  # 6
        (0, "HLIL_LABEL", "label_1:"),  # 7
        (0, "HLIL_CALL", "use(x)"),  # 8
    ]
    assert 0 in (ctx_of(jumping).reaching(8, "x", [0, 4, 6]) or {0})
    wild = jumping[:3] + [(2, "HLIL_JUMP", "jump(rax)")] + jumping[4:]
    assert 0 in (ctx_of(wild).reaching(8, "x", [0, 4, 6]) or {0})
    # a label inside a branch after its overwrite, jumped to from before the pair
    entered = [
        (0, "HLIL_ASSIGN", "x = a()"),  # 0
        (0, "HLIL_IF", "if (e)"),  # 1
        (1, "HLIL_GOTO", "goto label_1"),  # 2
        (0, "HLIL_IF", "if (c)"),  # 3
        (1, "HLIL_ASSIGN", "x = b()"),  # 4
        (1, "HLIL_LABEL", "label_1:"),  # 5
        (1, "HLIL_CALL", "work()"),  # 6
        (0, "else", "else"),  # 7
        (1, "HLIL_ASSIGN", "x = c()"),  # 8
        (0, "HLIL_CALL", "use(x)"),  # 9
    ]
    assert ctx_of(entered).reaching(9, "x", [0, 4, 8]) is None


def test_canary_register_overwritten_on_both_branches_is_hidden():
    rows = [
        (0, "HLIL_VAR_DECLARE", "void* fsbase"),  # 0
        (0, "HLIL_VAR_INIT", "int64_t rax = *(fsbase + 0x28)"),  # 1
        (0, "HLIL_VAR_INIT", "int64_t rbx = rax"),  # 2
        (0, "HLIL_IF", "if (arg1 != 0)"),  # 3
        (1, "HLIL_ASSIGN", "rax = foo()"),  # 4
        (0, "else", "else"),  # 5
        (1, "HLIL_ASSIGN", "rax = bar()"),  # 6
        (0, "HLIL_CALL", "use(rax)"),  # 7
        (0, "HLIL_IF", "if (rbx != *(fsbase + 0x28))"),  # 8
        (1, "HLIL_CALL", "__stack_chk_fail()", FAIL),  # 9
        (1, "HLIL_NORET", "noreturn"),  # 10
        (0, "HLIL_RET", "return 0"),  # 11
    ]
    analysis = HiderEngine().analyze_detailed(statements(rows))
    assert analysis.hidden == {0, 1, 2, 8, 9, 10}, "use(rax) reads foo() or bar(), never the canary"
    one_branch = rows[:6] + [(1, "HLIL_CALL", "work()")] + rows[7:]
    kept = HiderEngine().analyze_detailed(statements(one_branch))
    assert kept.hidden == {2, 8, 9, 10}, "the canary can reach use(rax): its load and declaration stay"


def test_reaching_and_labels():
    inner = [
        (0, "HLIL_ASSIGN", "x = a()"),  # 0
        (0, "HLIL_ASSIGN", "x = b()"),  # 1
        (0, "HLIL_IF", "if (c)"),  # 2
        (1, "HLIL_GOTO", "goto label_1"),  # 3: jumps forward inside the region
        (0, "HLIL_CALL", "work()"),  # 4
        (0, "HLIL_LABEL", "label_1:"),  # 5
        (0, "HLIL_CALL", "use(x)"),  # 6
    ]
    assert ctx_of(inner).reaching(6, "x", [0, 1]) == {1}, "every goto to the label passed x = b()"
    outer = [(0, "HLIL_IF", "if (d)"), (1, "HLIL_GOTO", "goto label_1")] + inner
    assert ctx_of(outer).reaching(8, "x", [2, 3]) is None, "a goto from before the overwrite reaches the label"
    later = inner + [(0, "HLIL_GOTO", "goto label_1")]
    assert ctx_of(later).reaching(6, "x", [0, 1]) is None, "a goto from after the read loops back"
    wild = inner[:3] + [(1, "HLIL_JUMP", "jump(rax)")] + inner[4:]
    assert ctx_of(wild).reaching(6, "x", [0, 1]) is None, "an indirect jump may reach any label"
    unknown = inner[:3] + [(1, "HLIL_GOTO", "goto")] + inner[4:]
    assert ctx_of(unknown).reaching(6, "x", [0, 1]) is None, "a goto without a label may reach any label"
    no_label = [row for row in inner if row[1] != "HLIL_LABEL"]
    assert ctx_of(no_label).reaching(5, "x", [0, 1]) == {1}


def test_reaching_without_a_dominating_overwrite_is_unknown():
    ctx = ctx_of([(0, "HLIL_VAR_INIT", "int64_t x = a()"), (0, "HLIL_CALL", "use(x)")])
    assert ctx.reaching(1, "x", [0]) == {0}, "the definition itself dominates the read"
    assert ctx_of([(0, "HLIL_ASSIGN", "x ^= a()"), (0, "HLIL_CALL", "use(x)")]).reaching(1, "x", [0]) is None


def test_enforce_reveals_only_reaching_definitions():
    rows = vector("canary register overwritten before a visible read").rows
    ctx = FunctionContext(statements(rows))
    check = {5, 6, 7}
    kept, why = ctx.enforce_detailed({1, 2} | check)
    assert kept == {1, 2} | check, "the dead canary load and its copy go with the check"
    kept, why = ctx.enforce_detailed({1, 2, 3} | check)
    assert kept == {1, 2} | check, "rax = foo() is what bar(rax) reads: it stays, the canary load is still dead"
    assert why == {3: REASON_VALUE_READ}
    kept, why = ctx.enforce_detailed({1, 2})
    assert kept == frozenset(), "the visible check reads rbx, its copy reads the canary load"
    assert why == {1: REASON_VALUE_READ, 2: REASON_VALUE_READ}


def test_issue_probe_reports_no_false_reason():
    rows = vector("canary register overwritten before a visible read").rows
    analysis = HiderEngine().analyze_detailed(statements(rows))
    assert 1 in analysis.hidden and 1 not in analysis.reasons
    assert not any(match.stmt_indices == [1] and not match.hidden for match in analysis.matches)


# --------------------------------------------------------------------------
# TLS canaries only on targets that use them
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "platform, view_type, expected",
    [
        ("linux-x86_64", "ELF", True),
        ("linux-aarch64", "ELF", True),
        ("mac-aarch64", "Mach-O", True),
        ("", "", True),
        ("windows-x86_64", "PE", False),
        ("windows-kernel-x86_64", "", False),
        ("windows-x86", "", False),
        ("efi-x86_64", "PE", False),
        ("linux-x86_64", "PE", False),
        ("", "COFF", False),
        ("", " te ", False),
        ("windowsy-x86_64", "ELF", True),
        ("x86_64", "Raw", True),
        (None, None, True),
        (5, b"PE", True),
        ("w" * (MAX_TARGET_CHARS + 1) + "-windows", "", True),
    ],
)
def test_tls_canaries_used(platform, view_type, expected):
    assert tls_canaries_used(platform, view_type) is expected


WINDOWS_GS = [
    (0, "HLIL_VAR_DECLARE", "void* gsbase"),
    (0, "HLIL_VAR_INIT", "int64_t rax = *(gsbase + 0x28)"),
    (0, "HLIL_CALL", "foo()"),
    (0, "HLIL_IF", "if (rax != *(gsbase + 0x28))"),
    (1, "HLIL_CALL", "sub_140001000()"),
    (1, "HLIL_NORET", "noreturn"),
    (0, "HLIL_RET", "return 0"),
]


def test_windows_targets_never_treat_tls_slots_as_canaries():
    engine = HiderEngine()
    assert engine.analyze_detailed(statements(WINDOWS_GS)).hidden == {0, 1, 3, 4, 5}, "x86-64 Linux kernel shape"
    for target in ({"platform": "windows-x86_64"}, {"view_type": "PE"}, {"platform": "windows-kernel-x86_64", "view_type": "PE"}):
        analysis = engine.analyze_detailed(statements(WINDOWS_GS), **target)
        assert analysis.hidden == frozenset() and analysis.notes == (), target
    named = [row if row[2] != "sub_140001000()" else (1, "HLIL_CALL", "__stack_chk_fail()", FAIL) for row in WINDOWS_GS]
    windows = engine.analyze_detailed(statements(named), platform="windows-x86_64")
    assert windows.hidden == frozenset(), "the TEB read and its comparison are real code, so is the if body"
    # no canary comparison leads to the call there, so it is not even recognised
    assert 4 not in windows.reasons and not windows.matches
    assert engine.analyze_detailed(statements(named), platform="linux-x86_64").hidden == {0, 1, 3, 4, 5}


def test_windows_targets_keep_global_guards_and_cookies():
    mingw = vector("mingw x86-64, folded")
    msvc = vector("msvc inline failure path")
    for item in (mingw, msvc):
        rows = [row[:3] + (row[3],) for row in item.rows]
        assert HiderEngine().analyze_detailed(statements(rows), platform="windows-x86_64", view_type="PE").hidden == item.hidden


def test_context_rejects_a_non_boolean_tls_flag():
    with pytest.raises(ParseError):
        FunctionContext(statements(WINDOWS_GS), tls_canaries="no")  # type: ignore[arg-type]


def test_recognizer_alone_uses_the_context_target():
    ctx = FunctionContext(statements(WINDOWS_GS), tls_canaries=False)
    assert GccStackProtectorRecognizer().recognize(ctx.statements, ctx) == []
    assert GccStackProtectorRecognizer().recognize(statements(WINDOWS_GS)) == [0, 1, 3, 4, 5]


# --------------------------------------------------------------------------
# prepare / analyze_context
# --------------------------------------------------------------------------
def test_prepared_context_is_shared_between_configurations():
    rows = vector("gcc x86-64 -O2 value_ret").rows
    stmts = statements(rows)
    every = HiderEngine(all_recognizers(), enabled=["MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK"])
    none = HiderEngine(enabled=[])
    ctx = every.prepare(stmts)
    assert every.analyze_context(ctx) == every.analyze_detailed(stmts)
    assert none.analyze_context(ctx).hidden == frozenset()
    assert every.analyze_context(ctx) == every.analyze_detailed(stmts), "the shared context is not changed by use"


def test_analyze_context_skips_like_analyze_detailed():
    stmts = statements([(0, "HLIL_CALL", "f%d()" % number) for number in range(12)])
    small = HiderEngine(max_statements=10)
    ctx = small.prepare(stmts)
    assert small.analyze_context(ctx).skipped == SKIP_TOO_LARGE
    assert small.analyze_detailed(stmts).skipped == SKIP_TOO_LARGE
    assert HiderEngine().analyze_context(ctx, "__security_check_cookie").skipped == SKIP_RUNTIME
    assert small.analyze_detailed(tuple(stmts)).skipped == SKIP_TOO_LARGE


@pytest.mark.parametrize(
    "call",
    [
        lambda engine, stmts: engine.prepare(stmts, platform=5),
        lambda engine, stmts: engine.prepare(stmts, view_type="x" * (MAX_TARGET_CHARS + 1)),
        lambda engine, stmts: engine.analyze_context(stmts),
        lambda engine, stmts: engine.analyze_context(engine.prepare(stmts), 7),
        lambda engine, stmts: engine.analyze_detailed(stmts, platform=None),
        lambda engine, stmts: engine.prepare("not statements"),
    ],
)
def test_prepare_and_analyze_context_validate_their_input(call):
    with pytest.raises(ParseError):
        call(HiderEngine(), statements(WINDOWS_GS))
