"""Guard folds, labels, reasons, BN-supplied variables and the newer names and shapes."""

from __future__ import annotations

import json

import pytest

import vectors
from conftest import statements
from boilerplate_hider.core import context as context_module
from boilerplate_hider.core.context import FunctionContext
from boilerplate_hider.core.engine import Analysis, HiderEngine
from boilerplate_hider.core.errors import ParseError
from boilerplate_hider.core.lexer import tokenize
from boilerplate_hider.core.models import MatchResult, Statement
from boilerplate_hider.core.names import (
    TLS_GUARD_OFFSETS,
    canonical,
    is_default_name,
    is_runtime_routine,
    is_tls_base_read,
    is_tls_guard,
    normalize_symbol,
    tls_base,
)
from boilerplate_hider.core.recognizers import (
    ALL_PATTERNS,
    OPTIONAL_PATTERNS,
    REASON_DISPATCH,
    CfgRecognizer,
    GccStackProtectorRecognizer,
    MsvcEhPrologRecognizer,
    MsvcGsRecognizer,
    MsvcRtcRecognizer,
    Recognizer,
    RecognizerResult,
    all_recognizers,
    builtin_recognizers,
)
from boilerplate_hider.core.syntax import TERMINATOR_FORMS, TRAP, parse_statement

FAIL = ("__stack_chk_fail",)


def vector(name):
    return next(item for item in vectors.ALL_VECTORS if item.name == name)


def ctx_of(rows):
    return FunctionContext(statements(rows))


# --------------------------------------------------------------------------
# names and lexer
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("_00000038.plt_call.__stack_chk_fail@@GLIBC_2.4", ("stack_chk_fail", True)),
        ("00000038.plt_call.__stack_chk_fail", ("stack_chk_fail", True)),
        ("_0000003g.plt_call.__stack_chk_fail", ("0000003g.plt_call.__stack_chk_fail", True)),
        ("__SEH_epilog4_GS", ("SEH_epilog4_GS", True)),
    ],
)
def test_normalize_new_decorations(raw, expected):
    assert normalize_symbol(raw) == expected


def test_canonical_ignores_case_and_knows_new_names():
    from boilerplate_hider.core.names import (
        CFG_CHECK_SYMBOLS,
        CFG_DISPATCH_SYMBOLS,
        GS_EPILOG_SYMBOLS,
        GS_PROLOG_SYMBOLS,
        PROBE_SYMBOLS,
        RTC_CHECK_SYMBOLS,
        STACK_GUARD_SYMBOLS,
    )

    assert canonical("__EH_epilog3_GS", GS_EPILOG_SYMBOLS) == "eh_epilog3_gs"
    assert canonical("__SEH_prolog4_GS", GS_PROLOG_SYMBOLS) == "seh_prolog4_gs"
    assert canonical("__ref_stack_chk_guard", STACK_GUARD_SYMBOLS) == "ref_stack_chk_guard"
    assert canonical("__os_arm64x_check_icall_cfg", CFG_CHECK_SYMBOLS) == "os_arm64x_check_icall_cfg"
    assert canonical("__os_arm64x_dispatch_icall", CFG_DISPATCH_SYMBOLS) == "os_arm64x_dispatch_icall"
    assert canonical("__chkstk_arm64ec", PROBE_SYMBOLS) == "chkstk_arm64ec"
    assert canonical("__morestack", PROBE_SYMBOLS) == "morestack"
    assert canonical("__RTC_CheckEsp", RTC_CHECK_SYMBOLS) == "rtc_checkesp"
    assert canonical("SEH_epilog4_GS", GS_EPILOG_SYMBOLS) is None, "still needs the reserved underscore"


@pytest.mark.parametrize(
    "name",
    [
        "ValidateLocalCookies", "_except_handler4", "__except_handler4_common", "__SEH_prolog4_GS", "__SEH_epilog4",
        "__EH_prolog3_catch_GS", "__EH_epilog3", "__raise_securityfailure", "__security_init_cookie_ex",
        "__GSHandlerCheck_SEH_noexcept", "__GSHandlerCheck_EH4_noexcept", "_RTC_CheckEsp", "__RTC_CheckStackVars2",
        "__guard_check_icall_fptr", "__os_arm64x_dispatch_icall", "__morestack", "__fastfail",
    ],
)
def test_new_runtime_routines(name):
    assert is_runtime_routine(name)


def test_exact_runtime_routines_are_case_sensitive():
    assert not is_runtime_routine("validatelocalcookies")
    assert not is_runtime_routine("ValidateLocalCookiesEx")


def test_thread_pointer_helpers():
    assert tls_base("fsbase") == "fs" and tls_base("gsbase_1") == "gs"
    for register in ("tpidr_el0", "r13", "r2", "g7"):
        assert tls_base(register) == register
    assert tls_base("r13_1") is None and tls_base("x19") is None
    assert is_tls_guard("r13", -0x7010) and is_tls_guard("r2", -0x7008) and is_tls_guard("g7", 0x14)
    assert not is_tls_guard("r13", 0x7010) and not is_tls_guard("tpidr_el0", 0x30)
    assert set(TLS_GUARD_OFFSETS) == {"fs", "gs", "tpidr_el0", "r13", "r2", "g7"}
    assert is_tls_base_read("_ReadMSR", "tpidr_el0") and is_tls_base_read("_ReadStatusReg", "tpidr_el0")
    assert not is_tls_base_read("_ReadMSR", "tpidr_el1") and not is_tls_base_read("read", "tpidr_el0")
    assert is_default_name("sub_401230") and is_default_name("j_sub_401230")
    assert not is_default_name("data_401230") and not is_default_name(None) and not is_default_name("sub_xyz")


def test_lexer_joins_stub_and_version_names():
    texts = [token.text for token in tokenize("_00000038.plt_call.__stack_chk_fail@@GLIBC_2.4()")]
    assert texts == ["_00000038.plt_call.__stack_chk_fail@@GLIBC_2.4", "(", ")"]
    assert [token.text for token in tokenize("puts@GLIBC_2.2.5(x)")][0] == "puts@GLIBC_2.2.5"
    assert [token.text for token in tokenize("a.b")] == ["a", ".", "b"]
    assert [token.text for token in tokenize("x.plt_call.y")] == ["x", ".", "plt_call", ".", "y"]
    nested = "_00000038.plt_call." * 3000 + "x"
    assert tokenize(nested), "a chain of stub prefixes neither recurses nor raises"


# --------------------------------------------------------------------------
# syntax
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, kind",
    [("breakpoint", ""), ("undefined", ""), ("unreachable", ""), ("trap(0x29)", "HLIL_TRAP"), ("breakpoint", "HLIL_BP"),
     ("undefined", "HLIL_UNDEF"), ("unreachable", "HLIL_UNREACHABLE")],
)
def test_trap_forms(text, kind):
    shape = parse_statement(text, kind)
    assert shape.form == TRAP and TRAP in TERMINATOR_FORMS
    assert "breakpoint" not in shape.reads and "undefined" not in shape.reads


def test_trap_words_need_to_stand_alone():
    assert parse_statement("trap(1)").form == "expr", "a call of a function called trap"
    assert parse_statement("breakpoint = 1").form == "assign"


# --------------------------------------------------------------------------
# context: folds, labels, reasons
# --------------------------------------------------------------------------
def test_guard_folds_three_shapes():
    accept = lambda position: True  # noqa: E731
    fall_through = ctx_of(vector("gcc x86-64 -O2 value_ret").rows)
    hidden, unwrapped = fall_through.guard_folds(accept, {8, 9})
    assert hidden == {6, 8, 9} and unwrapped == {6}
    then_kept = ctx_of(vector("fold: if/else with the real code in the then-branch").rows)
    assert then_kept.guard_folds(accept, {5, 6}) == ({2, 4, 5, 6}, {2})
    else_kept = ctx_of(vector("canary check inside an if/else").rows)
    assert else_kept.guard_folds(accept, {3, 4}) == ({2, 3, 4, 5}, {5})
    assert else_kept.guard_folds(lambda position: False, {3, 4}) == (set(), set())


def test_guard_folds_reject_unsafe_shapes():
    accept = lambda position: True  # noqa: E731
    falls = ctx_of(vector("no fold: the real branch falls through into the failure").rows)
    assert falls.guard_folds(accept, {4, 5}) == (set(), set())
    whole = ctx_of(vector("linux x86-64, void function").rows)
    assert whole.guard_folds(accept, {5, 6}) == (set(), set()), "an if around only the failure is not folded"
    unfinished = ctx_of([(0, "HLIL_IF", "if (x)"), (1, "HLIL_RET", "return 1"), (0, "HLIL_CALL", "__stack_chk_fail()")])
    assert unfinished.guard_folds(accept, {2}) == (set(), set()), "no noreturn after the failure"
    empty_else = ctx_of([(0, "HLIL_IF", "if (x)"), (1, "HLIL_RET", "return 1"), (0, "else", "else"), (0, "HLIL_RET", "return 0")])
    assert empty_else.guard_folds(accept, set()) == (set(), set())
    side_effect = ctx_of([(0, "HLIL_IF", "if (f())"), (1, "HLIL_RET", "return 1"), (0, "HLIL_CALL", "fail()"), (0, "HLIL_NORET", "noreturn")])
    assert side_effect.guard_folds(accept, {2, 3}) == (set(), set())
    both = ctx_of(
        [(0, "HLIL_IF", "if (x)"), (1, "HLIL_CALL", "fail()"), (1, "HLIL_NORET", "noreturn"), (0, "else", "else"),
         (1, "HLIL_CALL", "fail()"), (1, "HLIL_NORET", "noreturn")]
    )
    assert both.guard_folds(accept, {1, 2, 4, 5}) == (set(), set()), "two failure branches: nothing real to keep"


def test_children_runs_and_terminators():
    ctx = ctx_of(vector("goto to a failure label").rows)
    assert ctx.children(-1) == [0, 1, 2, 3, 5, 6, 7, 8]
    assert ctx.children(3) == [4]
    assert ctx.following_run(6) == [7, 8]
    assert ctx.following_run(2) == [3, 5], "stops at the first terminator"
    assert ctx.ends_in([7, 8], set()) and not ctx.ends_in([], set()) and not ctx.ends_in([7], set())
    assert ctx.falls_through(-1) is False, "the top level ends with the noreturn at position 8"
    assert ctx.label_positions("label_401200") == (6,) and ctx.gotos_to("label_401200") == (4,)
    assert ctx.label_positions("missing") == () and ctx.failure_labels({7, 8}) == {4, 6}
    assert ctx.else_of(0) == -1 and ctx.else_of(3) == -1


def test_tail_calls_end_a_failure_path_only_when_part_of_it():
    ctx = ctx_of([(0, "HLIL_CALL", "work()"), (0, "HLIL_TAILCALL", "return __stack_chk_fail() __tailcall")])
    assert ctx.ends_in([1], {1}) and not ctx.ends_in([1], set())
    assert not ctx.ends_in([1], {1}, allow_tail=False)


def test_enforce_detailed_reasons():
    ctx = ctx_of(
        [
            (0, "HLIL_VAR_DECLARE", "void var_88"),
            (0, "HLIL_VAR_INIT", "int64_t rax_1 = __security_cookie ^ &var_88"),
            (0, "HLIL_CALL", "use(rax_1)"),
            (0, "HLIL_IF", "if (x)"),
            (1, "HLIL_CALL", "__chkstk()"),
            (0, "HLIL_RET", "return 0"),
        ]
    )
    kept, reasons = ctx.enforce_detailed({0, 1, 4})
    assert kept == frozenset()
    assert reasons == {
        1: context_module.REASON_VALUE_READ,
        0: context_module.REASON_DECLARATION,
        4: context_module.REASON_EMPTY_BLOCK,
    }
    whole = ctx_of([(0, "HLIL_CALL", "__chkstk()")])
    assert whole.enforce_detailed({0}) == (frozenset(), {0: context_module.REASON_EMPTY_FUNCTION})
    assert ctx.enforce_detailed(set()) == (frozenset(), {})


def test_enforce_labels():
    ctx = ctx_of(vector("goto to a failure label from real code").rows)
    kept, reasons = ctx.enforce_detailed({5, 6, 8, 9, 10})
    assert kept == {5, 6}
    assert reasons[8] == context_module.REASON_GOTO and reasons[9] == context_module.REASON_LABEL
    harmless = ctx_of([(0, "HLIL_GOTO", "goto L"), (0, "HLIL_LABEL", "L:"), (0, "HLIL_CALL", "__chkstk()")])
    assert harmless.enforce({2}) == {2}, "a hidden run without a terminator after a label is fine"


def test_enforce_unwrap():
    ctx = ctx_of(vector("gcc x86-64 -O2 value_ret").rows)
    hidden = {0, 1, 5, 6, 8, 9}
    assert ctx.enforce(hidden) == {5, 8, 9}, "without unwrapping, the visible return keeps its if and the canary load"
    kept, reasons = ctx.enforce_detailed(hidden, {6})
    assert kept == hidden and reasons == {}
    assert ctx.unwrapped_after(kept, {6}) == {6}
    # the kept branch itself is hidden too: the guard must come back
    kept, reasons = ctx.enforce_detailed(hidden | {7}, {6})
    assert 6 not in kept and reasons[6] == context_module.REASON_UNWRAP
    assert ctx.unwrapped_after(kept, {6}) == frozenset()
    assert ctx.enforce(hidden, {-1, 99, "x", True}) == {5, 8, 9}  # type: ignore[arg-type]
    leaf = ctx_of([(0, "HLIL_CALL", "a()"), (0, "HLIL_CALL", "b()")])
    assert leaf.enforce({0}, {0}) == {0}, "an unwrap mark on a statement without a body is ignored"


def test_unwrapped_top_level_guard_does_not_count_as_an_empty_function():
    ctx = ctx_of([(0, "HLIL_IF", "if (ok)"), (1, "HLIL_RET", "return 1"), (0, "HLIL_CALL", "fail()"), (0, "HLIL_NORET", "noreturn")])
    assert ctx.enforce({0, 2, 3}, {0}) == {0, 2, 3}


def test_statement_reads_from_the_adapter():
    rows = [
        Statement(0, "int64_t x = __security_cookie ^ &var_8"),
        Statement(1, "w(" + "a, " * 30000 + "b)", "call", reads=["a", "b"], writes=[]),
        Statement(2, "y = z", "assign", reads=["x"]),
    ]
    ctx = FunctionContext(rows)
    assert ctx.reads(1) == {"a", "b"} and ctx.writes(1) == frozenset()
    assert ctx.reads(2) == {"z", "x"}, "known reads are added to the parsed ones"
    plain = FunctionContext([Statement(0, "y = z", "assign", reads=["z"])])
    assert plain.reads(0) == {"z"}


def test_statement_reads_validation_and_round_trip():
    statement = Statement(0, "x", reads=("b", "a", "a"), writes=set())
    assert statement.reads == ["a", "b"] and statement.writes == []
    data = statement.to_dict()
    assert data["reads"] == ["a", "b"] and data["writes"] == []
    assert Statement.from_dict(data) == statement
    for bad in ("ab", 5, [1], ["x" * 5000], ["n"] * 5000):
        with pytest.raises(ParseError):
            Statement(0, "x", reads=bad)
    with pytest.raises(ParseError):
        Statement(0, "x", writes="w")


# --------------------------------------------------------------------------
# recognizers
# --------------------------------------------------------------------------
def test_recognizer_analyze_reports_unwrapped_reasons_and_notes():
    stripped = vector("gcc x86-64 static stripped")
    result = GccStackProtectorRecognizer().analyze(statements(stripped.rows))
    assert isinstance(result, RecognizerResult) and result.unwrapped == {6}
    assert result.notes and "sub_41b740" in result.notes[0] and "__stack_chk_fail" in result.notes[0]
    dispatch = CfgRecognizer().analyze(statements(vector("cfg dispatch").rows))
    assert dispatch.reasons == {1: REASON_DISPATCH}
    kept = MsvcGsRecognizer().analyze(statements(vectors.GS_COOKIE_REUSED.rows))
    assert kept.reasons[1] == context_module.REASON_VALUE_READ


def test_unnamed_check_note():
    result = MsvcGsRecognizer().analyze(statements(vector("msvc check through an unnamed routine").rows))
    assert result.notes == (
        "sub_140001010 is called with only the cookie value XOR the frame address, like __security_check_cookie; "
        "renaming it makes the match explicit.",
    )


def test_recognizer_notes_past_the_cap_end_with_a_count():
    from boilerplate_hider.core import recognizers as recognizers_module

    limit = recognizers_module.MAX_NOTES
    rows = [
        (0, "HLIL_VAR_DECLARE", "void var_88", ()),
        (0, "HLIL_VAR_INIT", "int64_t rax_1 = __security_cookie ^ &var_88", ("__security_cookie",)),
    ]
    names = ["sub_1400%05x" % (0x1010 + i) for i in range(limit + 9)]
    rows += [(0, "HLIL_CALL", "%s(rax_1 ^ &var_88)" % name, (name,)) for name in names]
    rows += [(0, "HLIL_CALL", "%s(rax_1 ^ &var_88)" % names[0], (names[0],))]  # a repeat adds no hint
    rows.append((0, "HLIL_RET", "return 0", ()))
    result = MsvcGsRecognizer().analyze(statements(rows))
    assert len(result.notes) == limit
    assert all(name in note for name, note in zip(names, result.notes[:-1]))
    assert result.notes[-1] == "at least 10 more MSVC_GS hints not shown"
    exact = recognizers_module.capped_notes(["a", "b"], 2)
    assert exact == ("a", "b"), "at the cap nothing is replaced"


def test_engine_notes_past_the_cap_end_with_a_count():
    from boilerplate_hider.core import engine as engine_module
    from boilerplate_hider.core.recognizers import Recognizer

    class Chatty(Recognizer):
        name = "CHATTY"

        def __init__(self, prefix):
            self.name = prefix
            self.prefix = prefix

        def propose_detailed(self, ctx):
            return [], set(), tuple("%s hint %d" % (self.prefix, i) for i in range(40))

    engine = HiderEngine([Chatty("A"), Chatty("B")])
    analysis = engine.analyze_detailed(statements([(0, "HLIL_RET", "return 0", ())]))
    limit = engine_module.MAX_NOTES
    assert len(analysis.notes) == limit
    assert analysis.notes[:40] == tuple("A hint %d" % i for i in range(40))
    assert analysis.notes[-1] == "at least %d more hints not shown" % (80 - (limit - 1))
    assert Analysis.from_dict(analysis.to_dict()) == analysis, "the capped notes still round-trip"


def test_failure_roles():
    matches = GccStackProtectorRecognizer().match(statements(vector("gcc x86-64 -O2 value_ret").rows))
    assert MatchResult([1, 5], "GCC_STACK_PROTECTOR", "canary load", True) in matches
    assert MatchResult([6], "GCC_STACK_PROTECTOR", "canary check", True) in matches
    assert MatchResult([8, 9], "GCC_STACK_PROTECTOR", "failure call", True) in matches
    msvc = MsvcGsRecognizer().match(statements(vector("clang msvc x64 value_ret").rows))
    assert MatchResult([10, 11], "MSVC_GS", "cookie check", True) in msvc
    assert MatchResult([7], "MSVC_GS", "failure path", True) in msvc


def test_gcc_without_any_failure_does_not_trust_tls_slots():
    rows = [(0, "HLIL_VAR_INIT", "int64_t x8 = *(tpidr_el0 + 0x28)"), (0, "HLIL_RET", "return x8")]
    assert GccStackProtectorRecognizer().recognize(statements(rows)) == []
    rows = [
        (0, "HLIL_VAR_INIT", "uint64_t x19 = _ReadMSR(tpidr_el0)"),
        (0, "HLIL_CALL", "work()"),
        (0, "HLIL_CALL", "__stack_chk_fail()"),
        (0, "HLIL_NORET", "noreturn"),
    ]
    # a failure that no canary comparison leads to does not make TLS slots trusted
    assert GccStackProtectorRecognizer().recognize(statements(rows)) == []
    rows = [
        (0, "HLIL_VAR_INIT", "uint64_t x19 = _ReadMSR(tpidr_el0)"),
        (0, "HLIL_VAR_INIT", "int64_t x8 = *(x19 + 0x28)"),
        (0, "HLIL_CALL", "work()"),
        (0, "HLIL_IF", "if (*(x19 + 0x28) != x8)"),
        (1, "HLIL_CALL", "__stack_chk_fail()"),
        (1, "HLIL_NORET", "noreturn"),
        (0, "HLIL_RET", "return 0"),
    ]
    assert GccStackProtectorRecognizer().recognize(statements(rows)) == [0, 1, 3, 4, 5]


def test_gcc_redefined_thread_pointer_is_not_a_base():
    rows = [
        (0, "HLIL_VAR_INIT", "uint64_t x19 = _ReadMSR(tpidr_el0)"),
        (0, "HLIL_ASSIGN", "x19 = arg1"),
        (0, "HLIL_VAR_INIT", "int64_t x8 = *(x19 + 0x28)"),
        (0, "HLIL_CALL", "use(x8)"),
        (0, "HLIL_VAR_INIT", "int64_t g = __stack_chk_guard"),
        (0, "HLIL_IF", "if (g != __stack_chk_guard)"),
        (1, "HLIL_CALL", "__stack_chk_fail()"),
        (1, "HLIL_NORET", "noreturn"),
        (0, "HLIL_RET", "return 0"),
    ]
    # *(x19 + 0x28) after the redefinition is no canary load and stays; the
    # thread-pointer read itself is dead (x19 is overwritten before any use).
    assert GccStackProtectorRecognizer().recognize(statements(rows)) == [0, 4, 5, 6, 7]
    used = rows[:1] + [(0, "HLIL_CALL", "keep(x19)")] + rows[1:]
    assert GccStackProtectorRecognizer().recognize(statements(used)) == [5, 6, 7, 8], "a used thread-pointer read stays"


@pytest.mark.parametrize(
    "condition, folded",
    [
        ("if (rax == *(fsbase + 0x28))", True),
        ("if (!(rax != *(fsbase + 0x28)))", True),
        ("if ((uint64_t)rax == *(fsbase + 0x28))", True),
        ("if (*(fsbase + 0x28) == *(fsbase + 0x28))", False),
        ("if (rax s< *(fsbase + 0x28))", False),
        ("if (rax == arg1)", False),
        ("if (rax)", True),
    ],
)
def test_canary_comparison_shapes(condition, folded):
    rows = [
        (0, "HLIL_VAR_DECLARE", "void* fsbase"),
        (0, "HLIL_VAR_INIT", "int64_t rax = *(fsbase + 0x28)"),
        (0, "HLIL_IF", condition),
        (1, "HLIL_RET", "return 0"),
        (0, "HLIL_CALL", "__stack_chk_fail()"),
        (0, "HLIL_NORET", "noreturn"),
    ]
    result = GccStackProtectorRecognizer().analyze(statements(rows))
    assert (result.unwrapped == {2}) is folded


def test_opt_in_recognizers():
    assert OPTIONAL_PATTERNS == ("MSVC_EH_PROLOG", "MSVC_RTC")
    assert tuple(recognizer.name for recognizer in all_recognizers()) == ALL_PATTERNS
    rows = [
        (0, "HLIL_CALL", "__SEH_prolog4_GS(&data_41a2c8, 0x58)", ("__SEH_prolog4_GS",)),
        (0, "HLIL_CALL", "__EH_prolog3_GS(0x10)", ("__EH_prolog3_GS",)),
        (0, "HLIL_CALL", "_RTC_CheckEsp()", ("_RTC_CheckEsp",)),
        (0, "HLIL_CALL", "__RTC_CheckStackVars(ebp, &data_41b000)", ("__RTC_CheckStackVars",)),
        (0, "HLIL_CALL", "_RTC_CheckEsp(f())", ("_RTC_CheckEsp",)),
        (0, "HLIL_RET", "return 0"),
    ]
    stmts = statements(rows)
    assert MsvcEhPrologRecognizer().recognize(stmts) == [0, 1]
    assert MsvcRtcRecognizer().recognize(stmts) == [2, 3]
    assert not MsvcEhPrologRecognizer.default_enabled and not MsvcRtcRecognizer.default_enabled
    engine = HiderEngine(all_recognizers())
    assert engine.enabled_names() == ("MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK")
    assert engine.analyze(stmts) == set()
    engine.enable("MSVC_EH_PROLOG")
    engine.enable("MSVC_RTC")
    assert engine.analyze(stmts) == {0, 1, 2, 3}


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------
def test_analysis_carries_unwrapped_reasons_and_notes():
    stripped = vector("gcc x86-64 static stripped")
    analysis = HiderEngine().analyze_detailed(statements(stripped.rows))
    assert analysis.unwrapped == {6} and analysis.notes and analysis.reasons == {}
    kept = HiderEngine().analyze_detailed(statements(vectors.GS_COOKIE_REUSED.rows))
    assert kept.reasons == {0: context_module.REASON_DECLARATION, 1: context_module.REASON_VALUE_READ}
    combined = HiderEngine().analyze_detailed(statements(vector("msvc and cfg in one branch").rows))
    assert combined.reasons[3] == context_module.REASON_EMPTY_BLOCK, "revealed only when both patterns run"
    data = json.loads(json.dumps(analysis.to_dict()))
    assert Analysis.from_dict(data) == analysis
    assert data["unwrapped"] == [6] and data["notes"] == list(analysis.notes)


@pytest.mark.parametrize(
    "key, value",
    [("unwrapped", "x"), ("notes", "x"), ("notes", ["n"] * 65), ("reasons", []), ("reasons", {"x": "r"}),
     ("reasons", {"1": 5}), ("reasons", {"1" * 20: "r"}), ("unwrapped", [-1])],
)
def test_analysis_from_dict_rejects_bad_new_fields(key, value):
    data = HiderEngine().analyze_detailed(statements(vectors.GS_BASIC.rows)).to_dict()
    data[key] = value
    with pytest.raises(ParseError):
        Analysis.from_dict(data)


def test_old_analysis_documents_still_load():
    data = {"statements": 2, "hidden": [1], "matches": [], "patterns": ["CFG"], "skipped": ""}
    analysis = Analysis.from_dict(data)
    assert analysis.unwrapped == frozenset() and analysis.reasons == {} and analysis.notes == ()


def test_inline_thread_pointer_read_and_pure_intrinsics():
    from boilerplate_hider.core.syntax import side_effect_free

    assert side_effect_free(parse_statement("x = *(_ReadMSR(tpidr_el0) + 0x28)").expr)
    assert not side_effect_free(parse_statement("x = _ReadMSR(f())").expr)
    assert not side_effect_free(parse_statement("x = other(tpidr_el0)").expr)
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t x8 = *(_ReadMSR(tpidr_el0) + 0x28)"),
        (0, "HLIL_CALL", "work(arg1)", ("work",)),
        (0, "HLIL_IF", "if (*(_ReadMSR(tpidr_el0) + 0x28) == x8)"),
        (1, "HLIL_RET", "return 0"),
        (0, "HLIL_CALL", "__stack_chk_fail()", FAIL),
        (0, "HLIL_NORET", "noreturn"),
    ]
    analysis = HiderEngine().analyze_detailed(statements(rows))
    assert analysis.hidden == {0, 2, 4, 5} and analysis.unwrapped == {2}
    wrong = [(0, "HLIL_VAR_INIT", "int64_t x8 = *(_ReadMSR(tpidr_el1) + 0x28)"), (0, "HLIL_CALL", "use(x8)"),
             (0, "HLIL_VAR_INIT", "int64_t g = __stack_chk_guard"), (0, "HLIL_IF", "if (g != __stack_chk_guard)"),
             (1, "HLIL_CALL", "__stack_chk_fail()", FAIL), (1, "HLIL_NORET", "noreturn"), (0, "HLIL_RET", "return 0")]
    assert GccStackProtectorRecognizer().recognize(statements(wrong)) == [2, 3, 4, 5]


@pytest.mark.parametrize(
    "rows, hidden",
    [
        ([(0, "HLIL_ASSIGN_UNPACK", "rax_1, rcx, rdx = __chkstk()"), (0, "HLIL_CALL", "work()")], {0}),
        ([(0, "HLIL_ASSIGN_UNPACK", "rax_1, rcx, rdx = __chkstk()"), (0, "HLIL_CALL", "work(rax_1)")], set()),
        ([(0, "HLIL_ASSIGN_UNPACK", "rax_1, *rcx = __chkstk()"), (0, "HLIL_CALL", "work()")], set()),
    ],
)
def test_probe_with_unpacked_results(rows, hidden):
    """clang's MSVC objects show ``x0, x1, x15_1 = __chkstk()``; only unused results may go."""
    assert HiderEngine().analyze(statements(rows)) == hidden


@pytest.mark.parametrize(
    "rows, hidden",
    [
        # a stand-alone probe whose unused result lands in a separately declared variable
        ([(0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "work()")], {0, 1}),
        # unpacked results declared separately (clang MSVC objects)
        (
            [(0, "HLIL_VAR_DECLARE", "int64_t x0"), (0, "HLIL_VAR_DECLARE", "int64_t x15_1"),
             (0, "HLIL_ASSIGN_UNPACK", "x0, x15_1 = __chkstk()"), (0, "HLIL_CALL", "work()")],
            {0, 1, 2},
        ),
        # the result is used: the probe and its declaration stay
        ([(0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "work(rax)")], set()),
        # the variable is reused by real code later: the probe goes, the declaration stays
        (
            [(0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_ASSIGN", "rax = __chkstk()"),
             (0, "HLIL_ASSIGN", "rax = compute()"), (0, "HLIL_CALL", "work(rax)")],
            {1},
        ),
        # a declaration unrelated to the probe is never proposed
        ([(0, "HLIL_VAR_DECLARE", "int64_t other"), (0, "HLIL_CALL", "__chkstk()"), (0, "HLIL_CALL", "work()")], {1}),
        # (a) an if whose body is only the declaration and the probe folds as a probe check
        (
            [(0, "HLIL_CALL", "work()"), (0, "HLIL_IF", "if (n > 0x1000)"),
             (1, "HLIL_VAR_DECLARE", "int64_t rax"), (1, "HLIL_ASSIGN", "rax = __chkstk()"),
             (0, "HLIL_RET", "return 0")],
            {1, 2, 3},
        ),
        # a loop body with other code: the declaration goes with the probe
        (
            [(0, "HLIL_CALL", "work()"), (0, "HLIL_WHILE", "while (n > 0x1000)"),
             (1, "HLIL_VAR_DECLARE", "int64_t rax"), (1, "HLIL_ASSIGN", "rax = __chkstk()"),
             (1, "HLIL_ASSIGN", "n = n - 0x1000"), (0, "HLIL_RET", "return 0")],
            {2, 3},
        ),
        # (b) a block that cannot fold (a loop body) holding only the two: the probe is hidden,
        # the declaration stays so the block is not emptied
        (
            [(0, "HLIL_CALL", "work()"), (0, "HLIL_WHILE", "while (n > 0x1000)"),
             (1, "HLIL_VAR_DECLARE", "int64_t rax"), (1, "HLIL_ASSIGN", "rax = __chkstk()"),
             (0, "HLIL_RET", "return 0")],
            {3},
        ),
        # a folded check that would empty the loop around it: the declaration stays, the probe goes
        (
            [(0, "HLIL_CALL", "work()"), (0, "HLIL_WHILE", "while (n > 0x1000)"),
             (1, "HLIL_IF", "if (n > 0x2000)"), (2, "HLIL_VAR_DECLARE", "int64_t rax"),
             (2, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_RET", "return 0")],
            {4},
        ),
        # an if around only a probe result's declaration is not a probe check
        (
            [(0, "HLIL_IF", "if (n > 0x1000)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"),
             (0, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "work()")],
            {2},
        ),
        # (c) the declaration and the probe are the whole function body: the probe is hidden
        ([(0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_ASSIGN", "rax = __chkstk()")], {1}),
    ],
)
def test_probe_result_declarations(rows, hidden):
    """A probe without a guard also takes the declarations of its unused results with it."""
    assert HiderEngine(enabled=["CHKSTK"]).analyze(statements(rows)) == hidden
    if hidden:
        assert HiderEngine().analyze(statements(rows)) == hidden


@pytest.mark.parametrize(
    "rows, alone, combined",
    [
        # the function body holds only the declaration, the probe and a cookie check
        (
            [(0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_ASSIGN", "rax = __chkstk()"),
             (0, "HLIL_CALL", "__security_check_cookie(x)")],
            {0, 1},
            {1, 2},
        ),
        # a loop body holding only the declaration, the probe and a cookie check
        (
            [(0, "HLIL_CALL", "work()"), (0, "HLIL_WHILE", "while (n)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"),
             (1, "HLIL_ASSIGN", "rax = __chkstk()"), (1, "HLIL_CALL", "__security_check_cookie(x)"),
             (0, "HLIL_RET", "return 0")],
            {2, 3},
            {3, 4},
        ),
        # other code in the loop body: the declaration still goes with the probe
        (
            [(0, "HLIL_CALL", "work()"), (0, "HLIL_WHILE", "while (n)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"),
             (1, "HLIL_ASSIGN", "rax = __chkstk()"), (1, "HLIL_CALL", "__security_check_cookie(x)"),
             (1, "HLIL_ASSIGN", "n = n - 1"), (0, "HLIL_RET", "return 0")],
            {2, 3},
            {2, 3, 4},
        ),
        # the function body holds only a guarded probe and a cookie check: the guard
        # folded only because the declaration counted towards its body, so it stays
        # visible with the declaration (as in 1.0.4) and the cookie check stays hidden
        (
            [(0, "HLIL_IF", "if (c)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"),
             (1, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "__security_check_cookie(x)")],
            {0, 1, 2},
            {2, 3},
        ),
        # the same with the guard's variable declared: that declaration stays with the guard
        (
            [(0, "HLIL_VAR_DECLARE", "int32_t c"), (0, "HLIL_IF", "if (c)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"),
             (1, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "__security_check_cookie(x)")],
            {0, 1, 2, 3},
            {3, 4},
        ),
        # a guarded probe in an otherwise empty loop body next to a cookie check
        (
            [(0, "HLIL_CALL", "work()"), (0, "HLIL_WHILE", "while (n)"), (1, "HLIL_IF", "if (c)"),
             (2, "HLIL_VAR_DECLARE", "int64_t rax"), (2, "HLIL_ASSIGN", "rax = __chkstk()"),
             (1, "HLIL_CALL", "__security_check_cookie(x)"), (0, "HLIL_RET", "return 0")],
            {2, 3, 4},
            {4, 5},
        ),
        # only the probe result's declaration needs to stay; the guard variable's goes
        (
            [(0, "HLIL_VAR_DECLARE", "int32_t c"), (0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_IF", "if (c)"),
             (1, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "__security_check_cookie(x)")],
            {0, 1, 2, 3},
            {0, 2, 3, 4},
        ),
        # a guard folded around an if nobody hides (holding only a result declaration)
        # is not a probe check; the cookie check stays hidden
        (
            [(0, "HLIL_IF", "if (c)"), (1, "HLIL_ASSIGN", "rax = __chkstk()"), (1, "HLIL_IF", "if (d)"),
             (2, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_CALL", "__security_check_cookie(x)")],
            {1},
            {1, 4},
        ),
        # with other code after it the guard, the declaration and the probe all go
        (
            [(0, "HLIL_IF", "if (c)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"),
             (1, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "__security_check_cookie(x)"),
             (0, "HLIL_RET", "return 0")],
            {0, 1, 2},
            {0, 1, 2, 3},
        ),
    ],
)
def test_probe_result_declarations_with_other_patterns(rows, alone, combined):
    """The empty-block check for a probe result's declaration sees every pattern's hidden statements.

    When another pattern hides the rest of the block, the declaration stays
    visible so the probe and the other boilerplate stay hidden (as in 1.0.4)
    instead of the consistency rules revealing the whole block.
    """
    assert HiderEngine(enabled=["CHKSTK"]).analyze(statements(rows)) == alone
    analysis = HiderEngine().analyze_detailed(statements(rows))
    assert analysis.hidden == combined
    # a declaration left visible this way was never hidden, so it is not reported as revealed
    assert all(match.hidden for match in analysis.matches if match.pattern_name == "CHKSTK")
    assert analysis.reasons == {}
    assert sum(analysis.counts().values()) == len(analysis.hidden)


def test_keep_block_content_follows_the_unwrap_rules():
    """An unwrapped guard owns its branch; it also keeps the function body from counting as emptied."""
    from boilerplate_hider.core.recognizers import _keep_block_content

    guarded = FunctionContext(statements([
        (0, "HLIL_IF", "if (c)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"), (1, "HLIL_VAR_DECLARE", "int64_t rcx"),
        (1, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "work()"),
    ]))
    # the guard is hidden: without unwrap the function body (work() is visible) owns the declarations
    assert _keep_block_content(guarded, {1, 2}, {0, 1, 2, 3}) == {1, 2}
    # an unwrapped guard owns its branch, which would be emptied
    assert _keep_block_content(guarded, {1, 2}, {0, 1, 2, 3}, frozenset({0})) == set()
    assert _keep_block_content(guarded, {1}, {0, 1, 3}, frozenset({0})) == {1}
    top = FunctionContext(statements([
        (0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_IF", "if (c)"), (1, "HLIL_CALL", "work()"),
    ]))
    assert _keep_block_content(top, {0}, {0, 1}) == set()
    # the unwrapped guard's branch stays visible one level up, so the body is not emptied
    assert _keep_block_content(top, {0}, {0, 1}, frozenset({1})) == {0}
    assert _keep_block_content(top, set(), {0, 1}) == set()


def test_settle_optional_drops_the_guards_that_folded_with_a_dropped_declaration():
    """A guard around a dropped declaration is dependent; its variable's declaration goes with it."""
    from boilerplate_hider.core.recognizers import _settle_optional

    ctx = FunctionContext(statements([
        (0, "HLIL_VAR_DECLARE", "int32_t c"), (0, "HLIL_IF", "if (c)"), (1, "HLIL_IF", "if (c > 1)"),
        (2, "HLIL_VAR_DECLARE", "int64_t rax"), (2, "HLIL_ASSIGN", "rax = __chkstk()"),
        (0, "HLIL_CALL", "__security_check_cookie(x)"),
    ]))
    # everything hidden would empty the function: the result declaration is dropped,
    # both nested guards fall with it, and so does the declaration only they read
    assert _settle_optional(ctx, {0, 3}, {1, 2, 4, 5}, {1, 2}) == ({0, 3}, {1, 2})
    # an unwrapped guard keeps its branch visible: the walk stops below it
    assert _settle_optional(ctx, {3}, {1, 2, 4, 5}, {1, 2}, frozenset({1})) == ({3}, {2})
    # a guard that is not foldable (another pattern's claim) is left to the consistency rules
    assert _settle_optional(ctx, {0, 3}, {1, 2, 4, 5}, {2}) == ({0, 3}, {2})
    # nothing is emptied: nothing changes
    assert _settle_optional(ctx, {0, 3}, {1, 2, 4}, {1, 2}) == (set(), set())
    # the declaration claimed by nobody stays visible, so the guards around it cannot fold
    assert _settle_optional(ctx, set(), {1, 2, 4, 5}, {1, 2}) == (set(), {1, 2})
    # a statement claimed as required is never dropped
    assert _settle_optional(ctx, {3}, {1, 2, 3, 4, 5}, {1, 2}) == (set(), set())


def test_settle_optional_follows_a_dependent_guards_declarations_to_their_guards():
    """The declaration a dependent guard reads stays visible, and so do the hidden guards around it."""
    from boilerplate_hider.core.recognizers import _settle_optional

    ctx = FunctionContext(statements([
        (0, "HLIL_CALL", "work()"), (0, "HLIL_IF", "if (e)"), (1, "HLIL_VAR_DECLARE", "int32_t c"),
        (0, "HLIL_WHILE", "while (n)"), (1, "HLIL_IF", "if (c)"),
        (2, "HLIL_VAR_DECLARE", "int64_t rax"), (2, "HLIL_ASSIGN", "rax = __chkstk()"),
        (1, "HLIL_CALL", "__security_check_cookie(x)"), (0, "HLIL_RET", "return 0"),
    ]))
    # the loop body would be emptied: rax's declaration stays and its guard (4) falls;
    # the guard reads c, so c's declaration stays, and the hidden if (1) around it falls
    assert _settle_optional(ctx, {2, 5}, {1, 4, 6, 7}, {1, 4}) == ({2, 5}, {1, 4})
    # without the loop body being emptied nothing changes
    assert _settle_optional(ctx, {2, 5}, {1, 4, 6}, {1, 4}) == (set(), set())


def test_settle_optional_guard_holding_unclaimed_code_is_dependent():
    """A guard folded around an if nobody hides cannot be hidden, whatever is dropped."""
    from boilerplate_hider.core.recognizers import _settle_optional

    ctx = FunctionContext(statements([
        (0, "HLIL_IF", "if (c)"), (1, "HLIL_ASSIGN", "rax = __chkstk()"), (1, "HLIL_IF", "if (d)"),
        (2, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_CALL", "work()"),
    ]))
    # the if (d) around only the declaration is not claimed, so the guard holding it falls;
    # the declaration would empty that if's body, so it stays as well
    assert _settle_optional(ctx, {3}, {0, 1}, {0}) == ({3}, {0})


def test_settle_optional_drops_result_declarations_before_guard_declarations():
    """Leaving a probe result's declaration visible is enough to keep a block; the guard's stays hidden."""
    from boilerplate_hider.core.recognizers import _settle_optional

    ctx = FunctionContext(statements([
        (0, "HLIL_VAR_DECLARE", "int32_t c"), (0, "HLIL_VAR_DECLARE", "int64_t rax"), (0, "HLIL_IF", "if (c)"),
        (1, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "__security_check_cookie(x)"),
    ]))
    assert _settle_optional(ctx, {0, 1}, {2, 3, 4}, {2}) == ({1}, set())
    # with no result declaration to leave visible the guard's declaration is the one left
    # visible (the guard does not hold it, so the guard stays folded)
    assert _settle_optional(ctx, {0}, {1, 2, 3, 4}, {2}) == ({0}, set())


class _HeaderOnly(Recognizer):
    """A test pattern that claims every ``if (c)`` header (no optional roles)."""

    name = "HEADER"

    def propose(self, ctx):
        return [("header", {p for p in range(ctx.n) if ctx.statements[p].text == "if (c)"}, True)]


def test_dependent_guard_of_another_pattern_is_reported_as_revealed():
    """Only the pattern whose fold rested on the dropped declaration stays quiet about its guard."""
    rows = [(0, "HLIL_IF", "if (c)"), (1, "HLIL_VAR_DECLARE", "int64_t rax"),
            (1, "HLIL_ASSIGN", "rax = __chkstk()"), (0, "HLIL_CALL", "__security_check_cookie(x)")]
    recognizers = [_HeaderOnly()] + [r for r in builtin_recognizers() if r.name in ("CHKSTK", "MSVC_GS")]
    analysis = HiderEngine(recognizers).analyze_detailed(statements(rows))
    assert analysis.hidden == {2, 3}
    revealed = [(m.pattern_name, m.stmt_indices) for m in analysis.matches if not m.hidden]
    assert revealed == [("HEADER", [0])]
    assert analysis.reasons == {0: "contains visible code"}


def test_canary_comparison_uses_the_copies_live_at_the_if():
    """A variable that only later holds the canary does not make an earlier if a canary check."""
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t rax = foo()", ("foo",)),
        (0, "HLIL_IF", "if (rax == 0)"),
        (1, "HLIL_RET", "return 1"),
        (0, "HLIL_CALL", "__stack_chk_fail()", FAIL),
        (0, "HLIL_NORET", "noreturn"),
        (0, "HLIL_ASSIGN", "rax = __stack_chk_guard", ("__stack_chk_guard",)),
    ]
    assert GccStackProtectorRecognizer().analyze(statements(rows)).unwrapped == frozenset()
    msvc = [
        (0, "HLIL_VAR_INIT", "int64_t rcx = foo()", ("foo",)),
        (0, "HLIL_IF", "if (rcx == 0)"),
        (1, "HLIL_RET", "return 1"),
        (0, "HLIL_CALL", "__report_gsfailure(rcx)", ("__report_gsfailure",)),
        (0, "HLIL_NORET", "noreturn"),
        (0, "HLIL_ASSIGN", "rcx = __security_cookie ^ &var_8", ("__security_cookie",)),
    ]
    assert MsvcGsRecognizer().analyze(statements(msvc)).unwrapped == frozenset()
