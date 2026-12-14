from __future__ import annotations

import pytest

import vectors
from conftest import statements
from boilerplate_hider.core.context import FunctionContext
from boilerplate_hider.core.engine import HiderEngine
from boilerplate_hider.core.errors import ParseError
from boilerplate_hider.core.models import MatchResult, Statement
from boilerplate_hider.core.recognizers import (
    BUILTIN_PATTERNS,
    CfgRecognizer,
    ChkstkRecognizer,
    GccStackProtectorRecognizer,
    MsvcGsRecognizer,
    Recognizer,
    all_recognizers,
    builtin_recognizers,
    classify,
)
from boilerplate_hider.core.syntax import Name, parse_statement

RECOGNIZERS = {recognizer.name: recognizer for recognizer in builtin_recognizers()}


def vector_statements(vector):
    return statements(vector.rows)


@pytest.mark.parametrize("vector", vectors.ALL_VECTORS, ids=lambda v: v.name)
@pytest.mark.parametrize("pattern", BUILTIN_PATTERNS)
def test_known_answer_per_recognizer(vector, pattern):
    stmts = vector_statements(vector)
    expected = sorted(vector.by_pattern.get(pattern, frozenset()))
    assert RECOGNIZERS[pattern].recognize(stmts) == expected


def test_builtin_order_and_metadata():
    recognizers = builtin_recognizers()
    assert tuple(r.name for r in recognizers) == BUILTIN_PATTERNS == ("MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK")
    for recognizer in recognizers:
        assert recognizer.title and recognizer.description and recognizer.needles
        assert recognizer.name in repr(recognizer)
    assert builtin_recognizers()[0] is not recognizers[0], "fresh instances every call"


def test_match_roles_for_a_basic_gs_function():
    matches = MsvcGsRecognizer().match(vector_statements(vectors.GS_BASIC))
    assert matches == [
        MatchResult([1], "MSVC_GS", "cookie setup", True),
        MatchResult([18], "MSVC_GS", "cookie check", True),
        MatchResult([0], "MSVC_GS", "declaration", True),
    ]


def test_kept_matches_are_reported():
    matches = MsvcGsRecognizer().match(vector_statements(vectors.GS_COOKIE_REUSED))
    assert MatchResult([2], "MSVC_GS", "cookie setup", True) in matches
    assert MatchResult([1], "MSVC_GS", "cookie setup", False) in matches
    assert MatchResult([0], "MSVC_GS", "declaration", False) in matches
    assert MatchResult([20], "MSVC_GS", "cookie check", True) in matches
    epilogue = MsvcGsRecognizer().match(vector_statements(vectors.GS_SHARED_EPILOGUE))
    assert epilogue == [MatchResult([0], "MSVC_GS", "cookie check", False)]


def test_cfg_dispatch_is_reported_but_never_hidden():
    rows = [
        (0, "HLIL_VAR_INIT", "int32_t result = __guard_dispatch_icall_fptr(arg1, arg2)"),
        (0, "HLIL_CALL", "__guard_xfg_dispatch_icall_fptr(arg1)"),
        (0, "HLIL_RET", "return _guard_dispatch_icall(result)"),
        (0, "HLIL_CALL", "_guard_check_icall(arg3)"),
    ]
    matches = CfgRecognizer().match(statements(rows))
    assert MatchResult([0, 1, 2], "CFG", "dispatch call", False) in matches
    assert MatchResult([3], "CFG", "check call", True) in matches
    assert CfgRecognizer().recognize(statements(rows)) == [3]


def test_gcc_roles_for_void_function():
    vector = vectors.SYNTHETIC_VECTORS[0]
    matches = GccStackProtectorRecognizer().match(vector_statements(vector))
    assert matches == [
        MatchResult([1], "GCC_STACK_PROTECTOR", "canary load", True),
        MatchResult([4], "GCC_STACK_PROTECTOR", "canary check", True),
        MatchResult([5, 6], "GCC_STACK_PROTECTOR", "failure call", True),
        MatchResult([0], "GCC_STACK_PROTECTOR", "declaration", True),
    ]


# A failure call that a canary comparison leads to (through the guard
# symbol, so TLS slots are trusted without being part of the check).
CHECKED_FAILURE = [
    (0, "HLIL_VAR_INIT", "int64_t g = __stack_chk_guard"),
    (0, "HLIL_IF", "if (g != __stack_chk_guard)"),
    (1, "HLIL_CALL", "__stack_chk_fail()"),
    (1, "HLIL_NORET", "noreturn"),
    (0, "HLIL_RET", "return 0"),
]


@pytest.mark.parametrize(
    "text",
    [
        "int64_t rax = *(fsbase + 0x28)",
        "int64_t rax = *(0x28 + fsbase)",
        "int64_t rax = *(uint64_t*)((char*)fsbase + 0x28)",
        "int64_t rax = fs:0x28",
        "int64_t rax = fs:[0x28]",
        "int64_t rax = *(fsbase + 40)",
        "int64_t rax = *(gsbase_1 + 0x28)",
        "int32_t eax = *(gsbase + 0x14)",
        "int64_t rax = __stack_chk_guard",
        "int64_t rax = *__stack_chk_guard",
        "int64_t rax = **___stack_chk_guard",
        "int64_t rax = __stack_chk_guard[0]",
        "int64_t rax = zx.q(*__stack_chk_guard)",
        "rax = __stack_chk_guard",
    ],
)
def test_gcc_canary_loads(text):
    rows = [(0, "", text), (0, "HLIL_CALL", "work(arg1)")] + CHECKED_FAILURE
    matches = GccStackProtectorRecognizer().match(statements(rows))
    # statement 0 and the guard copy of the check (statement 2)
    assert MatchResult([0, 2], "GCC_STACK_PROTECTOR", "canary load", True) in matches, matches


@pytest.mark.parametrize(
    "text",
    [
        "int64_t rax = *(fsbase + 0x30)",
        "int64_t rax = *(fsbase + rcx)",
        "int64_t rax = *(esbase + 0x28)",
        "int64_t rax = *(fsbase - 0x28)",
        "int64_t rax = fs:0x30",
        "int64_t rax = __stack_chk_guard[1]",
        "int64_t rax = __stack_chk_guard + 1",
        "int64_t rax = f(__stack_chk_guard)",
        "*(arg1) = __stack_chk_guard",
        "__stack_chk_guard = rax",
        "data_404018 = __stack_chk_guard",
    ],
)
def test_gcc_non_loads(text):
    rows = [(0, "", text), (0, "HLIL_CALL", "work(arg1)")] + CHECKED_FAILURE
    matches = GccStackProtectorRecognizer().match(statements(rows))
    assert all(match.role != "canary load" or 0 not in match.stmt_indices for match in matches), matches
    # the check itself is still recognised, so TLS slots were trusted
    assert MatchResult([4, 5], "GCC_STACK_PROTECTOR", "failure call", True) in matches, matches


def test_gcc_tls_reads_need_a_failure_call():
    rows = [(0, "HLIL_VAR_INIT", "int64_t rax = *(fsbase + 0x28)"), (0, "HLIL_RET", "return rax")]
    assert GccStackProtectorRecognizer().match(statements(rows)) == []
    symbol_rows = [(0, "HLIL_VAR_INIT", "int64_t rax = *__stack_chk_guard"), (0, "HLIL_CALL", "work()")]
    assert GccStackProtectorRecognizer().recognize(statements(symbol_rows)) == [0], "symbol guards need no anchor"


def test_gcc_failure_with_side_effect_argument_is_kept():
    rows = [(0, "HLIL_CALL", "work()"), (0, "HLIL_CALL", "__stack_chk_fail(f())"), (0, "HLIL_NORET", "noreturn")]
    assert GccStackProtectorRecognizer().recognize(statements(rows)) == []


def test_gcc_failure_without_noreturn():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t g = __stack_chk_guard"),
        (0, "HLIL_CALL", "work()"),
        (0, "HLIL_IF", "if (g != __stack_chk_guard)"),
        (1, "HLIL_CALL", "__stack_chk_fail()"),
        (0, "HLIL_RET", "return 0"),
    ]
    assert GccStackProtectorRecognizer().recognize(statements(rows)) == [0, 2, 3]
    # without a canary comparison leading to it the call is the program's own
    plain = [(0, "HLIL_CALL", "work()"), (0, "HLIL_CALL", "__stack_chk_fail()"), (0, "HLIL_RET", "return 0")]
    assert GccStackProtectorRecognizer().recognize(statements(plain)) == []


@pytest.mark.parametrize(
    "rows",
    [
        # top level after real code: reached whatever the program did before
        [(0, "HLIL_CALL", "work()"), (0, "HLIL_CALL", "__stack_chk_fail()"), (0, "HLIL_NORET", "noreturn")],
        # the abort path of if (r != 0) return r
        [(0, "HLIL_VAR_INIT", "int64_t r = foo()"), (0, "HLIL_IF", "if (r != 0)"), (1, "HLIL_RET", "return r"),
         (0, "HLIL_CALL", "__stack_chk_fail()"), (0, "HLIL_NORET", "noreturn")],
        # the else branch of an ordinary condition
        [(0, "HLIL_VAR_INIT", "int64_t r = foo()"), (0, "HLIL_IF", "if (r != 0)"), (1, "HLIL_CALL", "use(r)"),
         (0, "else", "else"), (1, "HLIL_CALL", "__stack_chk_fail()"), (1, "HLIL_NORET", "noreturn"),
         (0, "HLIL_RET", "return r")],
        # a goto from an ordinary condition into a failure label
        [(0, "HLIL_IF", "if (arg1 == 0)"), (1, "HLIL_GOTO", "goto label_401200"), (0, "HLIL_RET", "return 0"),
         (0, "HLIL_LABEL", "label_401200:"), (0, "HLIL_CALL", "__stack_chk_fail()"), (0, "HLIL_NORET", "noreturn")],
        # a failure label nothing jumps to
        [(0, "HLIL_CALL", "work()"), (0, "HLIL_RET", "return 0"), (0, "HLIL_LABEL", "label_401200:"),
         (0, "HLIL_CALL", "__stack_chk_fail()"), (0, "HLIL_NORET", "noreturn")],
    ],
    ids=["top level", "inverted if", "else branch", "goto", "dead label"],
)
@pytest.mark.parametrize("failure, pattern", [("__stack_chk_fail()", "GCC"), ("__report_gsfailure(0)", "MSVC")])
def test_named_failure_needs_a_reaching_check(rows, failure, pattern):
    rows = [(depth, kind, failure if text == "__stack_chk_fail()" else text) for depth, kind, text in rows]
    recognizer = GccStackProtectorRecognizer() if pattern == "GCC" else MsvcGsRecognizer()
    assert recognizer.match(statements(rows)) == [], "no canary/cookie comparison leads to the failure"


@pytest.mark.parametrize(
    "text, hidden",
    [
        ("int64_t rax_1 = __security_cookie ^ &var_88", True),
        ("int64_t rax_1 = __security_cookie ^ rsp", True),
        ("int64_t rax_1 = (uint64_t)__security_cookie ^ (uint64_t)&var_88", True),
        ("int64_t rax_1 = zx.q(__security_cookie) ^ &__return_addr", True),
        ("int64_t rax_1 = __security_cookie", True),
        ("int64_t rax_1 = *__security_cookie ^ &var_10", True),
        ("int32_t var_8 = &data_412340 ^ ___security_cookie", True),
        ("int64_t rax_1 = __security_cookie ^ (&var_88 + 8)", True),
        ("int64_t rax_1 = __security_cookie ^ rax_2", False),
        ("int64_t rax_1 = __security_cookie * 2", False),
        ("int64_t rax_1 = f(__security_cookie)", False),
        ("int64_t rax_1 = &var_88", False),
        ("__security_cookie = rax_1", False),
        ("data_140030000 = __security_cookie ^ &var_88", False),
        ("*(arg1 + 8) = __security_cookie ^ &var_88", False),
        ("var_10.q = __security_cookie ^ &var_88", False),
    ],
)
def test_msvc_cookie_setups(text, hidden):
    rows = [(0, "", text), (0, "HLIL_CALL", "work(arg1)"), (0, "HLIL_RET", "return 0")]
    matches = MsvcGsRecognizer().match(statements(rows))
    assert (MatchResult([0], "MSVC_GS", "cookie setup", True) in matches) is hidden, matches


def test_msvc_setup_with_symbol_destination_from_refs():
    rows = [
        Statement(0, "g_saved = __security_cookie ^ &var_88", "HLIL_ASSIGN", ["g_saved", "__security_cookie"]),
        Statement(1, "work()", "HLIL_CALL"),
    ]
    assert MsvcGsRecognizer().recognize(rows) == []


@pytest.mark.parametrize(
    "text, hidden",
    [
        ("__security_check_cookie(rax_1 ^ &var_88)", True),
        ("__security_check_cookie()", True),
        ("(void)__security_check_cookie(x)", True),
        ("@__security_check_cookie@4(ecx)", True),
        ("rax_5 = __security_check_cookie(x)", True),
        ("__security_check_cookie(f())", False),
        ("__security_check_cookie(x++)", False),
        ("g(__security_check_cookie(x))", False),
        ("return __security_check_cookie(x)", False),
        ("if (__security_check_cookie(x))", False),
    ],
)
def test_msvc_check_calls(text, hidden):
    rows = [(0, "HLIL_CALL", "work(arg1)"), (0, "", text), (0, "HLIL_RET", "return 0")]
    assert (MsvcGsRecognizer().recognize(statements(rows)) == [1]) is hidden


def test_redefinition_ends_the_cookie_value():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t rax_1 = __security_cookie ^ &var_88"),
        (0, "HLIL_ASSIGN", "rax_1 = foo()"),
        (0, "HLIL_VAR_INIT", "int64_t x = rax_1 ^ &var_10"),
        (0, "HLIL_RET", "return 0"),
    ]
    # x is no cookie copy and stays; the overwritten setup is dead and goes
    assert MsvcGsRecognizer().recognize(statements(rows)) == [0]
    canary = [
        (0, "HLIL_VAR_INIT", "int64_t rax = *(fsbase + 0x28)"),
        (0, "HLIL_ASSIGN", "rax = foo()"),
        (0, "HLIL_VAR_INIT", "int64_t y = rax - 1"),
    ] + CHECKED_FAILURE
    assert GccStackProtectorRecognizer().recognize(statements(canary)) == [0, 3, 4, 5, 6]
    address = [
        (0, "HLIL_VAR_INIT", "int64_t* rax = .refptr.__stack_chk_guard"),
        (0, "HLIL_ASSIGN", "rax = &buffer"),
        (0, "HLIL_VAR_INIT", "int64_t z = *rax"),
        (0, "HLIL_CALL", "use(z)"),
    ]
    assert GccStackProtectorRecognizer().recognize(statements(address)) == [0]
    # read before the redefinition: the definitions stay
    for case, hidden in ((rows, []), (canary, [4, 5, 6, 7]), (address, [])):
        used = case[:1] + [(0, "HLIL_CALL", "keep(%s)" % ("rax_1" if case is rows else "rax"))] + case[1:]
        recognizer = MsvcGsRecognizer() if case is rows else GccStackProtectorRecognizer()
        assert recognizer.recognize(statements(used)) == hidden


def test_msvc_check_result_that_is_used_stays():
    rows = [(0, "HLIL_CALL", "work()"), (0, "HLIL_VAR_INIT", "int64_t rax_5 = __security_check_cookie(x)"), (0, "HLIL_RET", "return rax_5")]
    assert MsvcGsRecognizer().recognize(statements(rows)) == []


@pytest.mark.parametrize(
    "text, hidden",
    [
        ("_guard_check_icall(arg5)", True),
        ("_guard_check_icall_nop(arg5)", True),
        ("__guard_check_icall_fptr(rcx)", True),
        ("(*__guard_check_icall_fptr)(rcx)", True),
        ("___guard_check_icall_fptr(esi)", True),
        ("__guard_xfg_check_icall_fptr(rcx)", True),
        ("int64_t r = _guard_check_icall(arg5)", True),
        ("_guard_check_icall(get())", False),
        ("guard_check_icall(arg5)", False),
        ("__guard_dispatch_icall_fptr(rcx)", False),
    ],
)
def test_cfg_check_calls(text, hidden):
    rows = [(0, "HLIL_CALL", "work(arg1)"), (0, "", text), (0, "HLIL_RET", "return 0")]
    assert (CfgRecognizer().recognize(statements(rows)) == [1]) is hidden


@pytest.mark.parametrize(
    "text, hidden",
    [
        ("__chkstk()", True),
        ("__chkstk(0x2040)", True),
        ("_chkstk()", True),
        ("___chkstk_ms()", True),
        ("__chkstk_ms(rax)", True),
        ("___chkstk_darwin()", True),
        ("_alloca_probe()", True),
        ("__alloca_probe_8(eax)", True),
        ("__alloca_probe_16(eax)", True),
        ("__probestack()", True),
        ("__rust_probestack()", True),
        ("rax = __chkstk(rcx)", True),
        ("chkstk()", False),
        ("_alloca(0x20)", False),
        ("__chkstk(f())", False),
        ("x = y - __chkstk()", False),
    ],
)
def test_probe_calls(text, hidden):
    rows = [(0, "HLIL_CALL", "work(arg1)"), (0, "", text), (0, "HLIL_RET", "return 0")]
    assert (ChkstkRecognizer().recognize(statements(rows)) == [1]) is hidden


DISTRUST_NOTE = (
    "__chkstk is a routine of this binary that does not look like the runtime routine it is named after, "
    "so calls to it are not hidden"
)


def test_names_are_trusted_unless_the_host_distrusts_them():
    """The core takes a runtime name at face value (see the README's Limitations).  The adapter marks
    a large function of the binary that carries such a name as distrusted; its calls then stay."""
    rows = [
        (0, "HLIL_CALL", "work(arg1)", ("work",)),
        (0, "HLIL_CALL", "__chkstk(0x1000)", ("__chkstk",)),  # a local function called __chkstk
        (0, "HLIL_RET", "return 0", ()),
    ]
    stmts = statements(rows)
    assert ChkstkRecognizer().recognize(stmts) == [1]
    assert HiderEngine().analyze(stmts) == {1}
    analysis = HiderEngine().analyze_detailed(stmts, distrusted=["__chkstk"])
    assert analysis.hidden == frozenset() and analysis.matches == ()
    assert analysis.notes == (DISTRUST_NOTE,)
    assert ChkstkRecognizer().match(stmts, FunctionContext(stmts, distrusted={"__chkstk"})) == []


@pytest.mark.parametrize(
    "text, pattern",
    [
        ("__security_check_cookie(rax_1 ^ &var_88)", "MSVC_GS"),
        ("@__security_check_cookie@4(entry_esi ^ &__saved_ebp)", "MSVC_GS"),
        ("_guard_check_icall(arg1)", "CFG"),
        ("__chkstk()", "CHKSTK"),
        ("__SEH_prolog4_GS(&data_401000, 0x10)", "MSVC_EH_PROLOG"),
        ("_RTC_CheckEsp()", "MSVC_RTC"),
    ],
)
def test_every_name_only_family_respects_distrust(text, pattern):
    name = text.split("(", 1)[0]
    rows = [(0, "HLIL_CALL", "work(arg1)"), (0, "HLIL_CALL", text), (0, "HLIL_RET", "return 0")]
    engine = HiderEngine(all_recognizers(), enabled=[pattern])
    assert 1 in engine.analyze_detailed(statements(rows)).hidden
    assert 1 not in engine.analyze_detailed(statements(rows), distrusted=[name]).hidden
    assert 1 in engine.analyze_detailed(statements(rows), distrusted=["other_" + name]).hidden, "only the names given"


def test_distrust_leaves_checked_failures_alone():
    """Failure routines are hidden only under a canary comparison, so distrust does not apply to them."""
    vector = vectors.SYNTHETIC_VECTORS[0]
    analysis = HiderEngine().analyze_detailed(statements(vector.rows), distrusted=["__stack_chk_fail"])
    assert analysis.hidden == vector.hidden and analysis.notes == ()


@pytest.mark.parametrize("value", ["__chkstk", b"__chkstk", 5, [5], [""], ["x" * 4097], [None]])
def test_distrusted_names_are_validated(value):
    with pytest.raises(ParseError):
        FunctionContext([], distrusted=value)


def test_distrusted_names_are_bounded():
    from boilerplate_hider.core.context import MAX_DISTRUSTED

    assert len(FunctionContext([], distrusted=("n%d" % i for i in range(MAX_DISTRUSTED))).distrusted) == MAX_DISTRUSTED
    with pytest.raises(ParseError):
        FunctionContext([], distrusted=("n%d" % i for i in range(10**9)))  # stops reading after the limit


def test_prefilter_skips_functions_without_needles():
    class Exploding(Recognizer):
        name = "BOOM"
        needles = ("never-present",)

        def propose(self, ctx):
            raise AssertionError("propose must not run")

    assert Exploding().match(statements([(0, "HLIL_CALL", "f()")])) == []
    assert Exploding().match([]) == []


def test_a_ref_alone_does_not_hide_anything():
    # refs open the prefilter, but only the parsed statement decides
    rows = [Statement(0, "work()", "HLIL_CALL"), Statement(1, "x()", "HLIL_CALL", ["__chkstk"])]
    context = FunctionContext(rows)
    assert context.mentions(ChkstkRecognizer.needles)
    assert ChkstkRecognizer().recognize(rows, context) == []


def test_shared_context_must_match_statements():
    stmts = statements([(0, "HLIL_CALL", "__chkstk()"), (0, "HLIL_RET", "return 0")])
    context = FunctionContext(stmts)
    assert ChkstkRecognizer().recognize(stmts, context) == [0]
    assert ChkstkRecognizer().recognize(list(context.statements), context) == [0]
    other = statements([(0, "HLIL_CALL", "__chkstk()"), (0, "HLIL_RET", "return 0")])
    with pytest.raises(ParseError):
        ChkstkRecognizer().recognize(other, context)
    with pytest.raises(ParseError):
        ChkstkRecognizer().recognize(stmts, "context")  # type: ignore[arg-type]


def test_classify_helper():
    leaf = lambda node: "x" if isinstance(node, Name) else None  # noqa: E731
    shape = parse_statement("y = a ^ (b + c)")
    assert classify(shape.expr, leaf, frozenset({"^", "+"})) == frozenset({"x"})
    assert classify(shape.expr, leaf, frozenset({"^"})) is None
    assert classify(None, leaf, frozenset()) is None
    assert classify(parse_statement("y = !a").expr, leaf, frozenset(), frozenset({"!"})) == frozenset({"x"})
    assert classify(parse_statement("y = sx.q(a)").expr, leaf, frozenset()) == frozenset({"x"})
    assert classify(parse_statement("y = sx.q(a, b)").expr, leaf, frozenset()) is None


def test_opaque_statements_keep_their_inputs_visible():
    rows = [
        (0, "HLIL_VAR_DECLARE", "void var_88"),
        (0, "HLIL_VAR_INIT", "int64_t rax_1 = __security_cookie ^ &var_88"),
        (0, "HLIL_CALL", "w(" + "x, " * 30000 + "y)"),
        (0, "HLIL_CALL", "__security_check_cookie(rax_1 ^ &var_88)"),
        (0, "HLIL_RET", "return 0"),
    ]
    assert MsvcGsRecognizer().recognize(statements(rows)) == [3]


# --------------------------------------------------------------------------
# Regression: a copy tested against a constant is not a canary check
# --------------------------------------------------------------------------
def _hidden(rows, platform="linux-x86_64", view_type="", distrusted=()):
    analysis = HiderEngine().analyze_detailed(
        statements(rows), "f", platform=platform, view_type=view_type, distrusted=distrusted
    )
    return set(analysis.hidden), set(analysis.unwrapped)


def test_a_copy_compared_with_zero_never_hides_code_that_runs():
    # the canary is never 0: the if never returns and sub_401000() always runs
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t rax = *(fsbase + 0x28)"),
        (0, "HLIL_CALL", 'puts("hi")'),
        (0, "HLIL_IF", "if (rax == 0)"),
        (1, "HLIL_RET", "return 0"),
        (0, "HLIL_CALL", "sub_401000()"),
        (0, "HLIL_NORET", "noreturn"),
    ]
    hidden, unwrapped = _hidden(rows)
    assert 4 not in hidden and 2 not in hidden and unwrapped == set()
    # the same fold with a condition that always takes the return is fine
    rows[2] = (0, "HLIL_IF", "if (rax != 0)")
    assert _hidden(rows) == ({0, 2, 4, 5}, {2})


def test_an_abort_that_always_runs_is_not_hidden():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t rax = __stack_chk_guard", ["__stack_chk_guard"]),
        (0, "HLIL_CALL", 'puts("hi")'),
        (0, "HLIL_IF", "if (rax != 0)"),
        (1, "HLIL_CALL", "__stack_chk_fail()", ["__stack_chk_fail"]),
        (1, "HLIL_NORET", "noreturn"),
        (0, "HLIL_RET", "return 0"),
    ]
    hidden, _ = _hidden(rows)
    assert not hidden & {2, 3, 4}
    rows[2] = (0, "HLIL_IF", "if (!rax)")  # never true: the failure never runs
    assert {2, 3, 4} <= _hidden(rows)[0]


@pytest.mark.parametrize(
    "setup, condition",
    [
        ("int64_t rax = *(fsbase + 0x28) ^ 1", "if (rax == *(fsbase + 0x28))"),
        ("int64_t rax = *(fsbase + 0x28)", "if (rax == 5)"),
        ("int64_t rax = *(fsbase + 0x28)", "if (rax == rax)"),
        ("int64_t rax = *(fsbase + 0x28)", "if ((rax ^ rax) == 0)"),
        ("int64_t rax = *(fsbase + 0x28)", "if ((rax ^ 1) == 0)"),
    ],
)
def test_fixed_or_meaningless_comparisons_are_not_checks(setup, condition):
    rows = [
        (0, "HLIL_VAR_INIT", setup),
        (0, "HLIL_CALL", 'puts("hi")'),
        (0, "HLIL_IF", condition),
        (1, "HLIL_CALL", "__stack_chk_fail()", ["__stack_chk_fail"]),
        (1, "HLIL_NORET", "noreturn"),
        (0, "HLIL_RET", "return 0"),
    ]
    assert not _hidden(rows)[0] & {2, 3, 4}


@pytest.mark.parametrize(
    "rows",
    [
        [
            (0, "HLIL_VAR_INIT", "int64_t var_10 = *(fsbase + 0x28)"),
            (0, "HLIL_CALL", 'puts("hi")'),
            (0, "HLIL_VAR_INIT", "int64_t rdx_1 = var_10 - *(fsbase + 0x28)"),
            (0, "HLIL_IF", "if (rdx_1 == 0)"),
            (1, "HLIL_RET", "return 0"),
            (0, "HLIL_CALL", "__stack_chk_fail()", ["__stack_chk_fail"]),
            (0, "HLIL_NORET", "noreturn"),
        ],
        [
            (0, "HLIL_VAR_INIT", "int64_t var_10 = *(fsbase + 0x28)"),
            (0, "HLIL_CALL", 'puts("hi")'),
            (0, "HLIL_VAR_INIT", "int64_t rdx = *(fsbase + 0x28)"),
            (0, "HLIL_IF", "if (var_10 == rdx)"),
            (1, "HLIL_RET", "return 0"),
            (0, "HLIL_CALL", "__stack_chk_fail()", ["__stack_chk_fail"]),
            (0, "HLIL_NORET", "noreturn"),
        ],
    ],
)
def test_real_checks_still_fold(rows):
    hidden, unwrapped = _hidden(rows)
    assert hidden == {0, 2, 3, 5, 6} and unwrapped == {3}


def test_msvc_copy_compared_with_zero_is_not_a_cookie_check():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t var_10 = __security_cookie ^ &var_58", ["__security_cookie"]),
        (0, "HLIL_CALL", 'puts("hi")'),
        (0, "HLIL_IF", "if (var_10 == 0)"),
        (1, "HLIL_RET", "return 0"),
        (0, "HLIL_CALL", "__report_gsfailure()", ["__report_gsfailure"]),
        (0, "HLIL_NORET", "noreturn"),
    ]
    hidden, unwrapped = _hidden(rows, "windows-x86_64", "PE")
    assert not hidden & {2, 4} and unwrapped == set()
    rows[2] = (0, "HLIL_IF", "if ((var_10 ^ &var_58) == __security_cookie)")
    assert _hidden(rows, "windows-x86_64", "PE") == ({0, 2, 4, 5}, {2})


def test_value_kind_depth_is_capped():
    from boilerplate_hider.core.recognizers import MAX_VALUE_DEPTH, value_kind
    from boilerplate_hider.core.syntax import Cast

    node = Name("rax")
    for _ in range(MAX_VALUE_DEPTH + 2):
        node = Cast("int64_t", node)
    assert value_kind(node, lambda n: "taint" if type(n) is Name else None, {"rax": ("copy", 0)}, frozenset()) is None
    assert value_kind(None, lambda n: None, {}, frozenset()) is None


# --------------------------------------------------------------------------
# Regression: unnamed-callee matches honour the distrusted names
# --------------------------------------------------------------------------
def test_unnamed_check_call_honours_distrust():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t var_10 = __security_cookie ^ &var_58", ["__security_cookie"]),
        (0, "HLIL_CALL", 'puts("hi")'),
        (0, "HLIL_CALL", "sub_140001000(var_10 ^ &var_58)", ["sub_140001000"]),
        (0, "HLIL_RET", "return 0"),
    ]
    assert _hidden(rows, "windows-x86_64", "PE")[0] == {0, 2}
    assert 2 not in _hidden(rows, "windows-x86_64", "PE", distrusted=["sub_140001000"])[0]


def test_unnamed_failure_call_honours_distrust():
    rows = [
        (0, "HLIL_VAR_INIT", "int64_t rax = *(fsbase + 0x28)"),
        (0, "HLIL_CALL", 'puts("hi")'),
        (0, "HLIL_IF", "if (rax != *(fsbase + 0x28))"),
        (1, "HLIL_CALL", "sub_41b740()", ["sub_41b740"]),
        (1, "HLIL_NORET", "noreturn"),
        (0, "HLIL_RET", "return 0"),
    ]
    assert {2, 3, 4} <= _hidden(rows)[0]
    assert not _hidden(rows, distrusted=["sub_41b740"])[0] & {2, 3, 4}


def test_value_kind_and_comparison_edge_cases():
    from boilerplate_hider.core.recognizers import _comparison, value_kind

    def leaf(node):
        if type(node) is Name:
            return {"g": "guard", "c": "taint", "o": "other"}.get(node.text)
        return None

    kinds = {"c": ("copy", 0)}
    ops = frozenset({"^", "==", "!="})
    assert value_kind(parse_statement("if (o == c)").expr, leaf, kinds, ops) is None, "an unknown leaf category"
    assert value_kind(parse_statement("if (f(c) == g)").expr, leaf, kinds, ops) is None, "a call is no canary value"
    assert value_kind(parse_statement("if (c == g)").expr, leaf, kinds, ops) == ("diff",)
    assert _comparison(parse_statement("return 0"), leaf, ops, kinds) is None, "no condition"
