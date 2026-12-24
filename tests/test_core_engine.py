from __future__ import annotations

import pytest

import vectors
from conftest import statements
from boilerplate_hider.core.engine import SKIP_RUNTIME, SKIP_TOO_LARGE, Analysis, HiderEngine
from boilerplate_hider.core.errors import ParseError
from boilerplate_hider.core.models import MatchResult, Statement
from boilerplate_hider.core.recognizers import BUILTIN_PATTERNS, ChkstkRecognizer, MsvcGsRecognizer, Recognizer

MIXED = vectors.GS_NORETURN_WITH_PROBE  # MSVC_GS hides 2, CHKSTK hides 7


@pytest.mark.parametrize("vector", vectors.ALL_VECTORS, ids=lambda v: v.name)
def test_known_answer_engine(vector):
    engine = HiderEngine()
    assert engine.analyze(statements(vector.rows), vector.function_name) == set(vector.hidden)


def test_default_engine_enables_every_builtin():
    engine = HiderEngine()
    assert engine.names == BUILTIN_PATTERNS
    assert engine.enabled_names() == BUILTIN_PATTERNS
    assert all(engine.is_enabled(name) for name in BUILTIN_PATTERNS)
    assert [r.name for r in engine.recognizers] == list(BUILTIN_PATTERNS)
    assert engine.get("CFG").name == "CFG"
    with pytest.raises(KeyError):
        engine.get("NOPE")


def test_union_of_enabled_recognizers():
    stmts = statements(MIXED.rows)
    engine = HiderEngine()
    assert engine.analyze(stmts) == {2, 7}
    engine.disable("CHKSTK")
    assert engine.analyze(stmts) == {2}
    engine.disable("MSVC_GS")
    assert engine.analyze(stmts) == set()
    engine.enable("CHKSTK")
    assert engine.analyze(stmts) == {7}
    engine.set_enabled("MSVC_GS", True)
    assert engine.analyze(stmts) == {2, 7}


def test_enabled_argument():
    stmts = statements(MIXED.rows)
    assert HiderEngine(enabled=["CHKSTK"]).analyze(stmts) == {7}
    assert HiderEngine(enabled=[]).analyze(stmts) == set()
    assert HiderEngine(enabled=("MSVC_GS", "CHKSTK")).enabled_names() == ("MSVC_GS", "CHKSTK")
    with pytest.raises(KeyError):
        HiderEngine(enabled=["NOPE"])
    with pytest.raises(ParseError):
        HiderEngine(enabled="CFG")  # type: ignore[arg-type]


def test_enable_disable_validation():
    engine = HiderEngine()
    for call in (lambda: engine.enable("NOPE"), lambda: engine.disable(3), lambda: engine.is_enabled("NOPE"), lambda: engine.is_enabled(None)):
        with pytest.raises(KeyError):
            call()
    with pytest.raises(ParseError):
        engine.set_enabled("CFG", "yes")  # type: ignore[arg-type]


def test_custom_recognizer_lists():
    stmts = statements(MIXED.rows)
    assert HiderEngine([ChkstkRecognizer()]).analyze(stmts) == {7}
    assert HiderEngine([]).analyze(stmts) == set()
    with pytest.raises(ParseError):
        HiderEngine([ChkstkRecognizer(), ChkstkRecognizer()])
    with pytest.raises(ParseError):
        HiderEngine(["CHKSTK"])  # type: ignore[list-item]

    class Nameless(Recognizer):
        def propose(self, ctx):
            return []

    with pytest.raises(ParseError):
        HiderEngine([Nameless()])


def test_custom_recognizer_results_pass_through_consistency_rules():
    class HideEverything(Recognizer):
        name = "ALL"
        needles = ()

        def propose(self, ctx):
            return [("everything", set(range(ctx.n)), True)]

    stmts = statements([(0, "HLIL_CALL", "a()"), (0, "HLIL_CALL", "b()")])
    analysis = HiderEngine([HideEverything()]).analyze_detailed(stmts)
    assert analysis.hidden == frozenset()
    assert analysis.matches == (MatchResult([0, 1], "ALL", "everything", False),)


def test_cross_recognizer_consistency():
    vector = next(v for v in vectors.SYNTHETIC_VECTORS if v.name == "msvc and cfg in one branch")
    stmts = statements(vector.rows)
    analysis = HiderEngine().analyze_detailed(stmts)
    assert analysis.hidden == frozenset()
    assert all(not match.hidden for match in analysis.matches)
    assert {match.pattern_name for match in analysis.matches} == {"MSVC_GS", "CFG"}
    assert HiderEngine(enabled=["MSVC_GS"]).analyze(stmts) == {0, 1, 4}
    assert HiderEngine(enabled=["CFG"]).analyze(stmts) == {3}


def test_detailed_analysis():
    stmts = statements(MIXED.rows)
    analysis = HiderEngine().analyze_detailed(stmts, "raise_fatal")
    assert analysis.statement_count == len(stmts)
    assert analysis.hidden == {2, 7}
    assert analysis.patterns == BUILTIN_PATTERNS
    assert analysis.skipped == ""
    assert analysis.counts() == {"CHKSTK": 1, "MSVC_GS": 1}
    assert analysis.roles() == {2: ("MSVC_GS", "cookie setup"), 7: ("CHKSTK", "probe call")}
    assert MatchResult([1], "MSVC_GS", "declaration", False) in analysis.matches


def test_counts_attribute_a_shared_statement_once():
    """Two patterns claiming one statement: counts() follows roles() (first claim wins)."""
    analysis = Analysis(
        5,
        frozenset({0, 1, 2}),
        (
            MatchResult([0, 1], "MSVC_GS", "declaration", True),
            MatchResult([1, 2], "CHKSTK", "probe call", True),
            MatchResult([3], "CFG", "dispatch call", False),
        ),
        BUILTIN_PATTERNS,
    )
    assert analysis.roles() == {0: ("MSVC_GS", "declaration"), 1: ("MSVC_GS", "declaration"), 2: ("CHKSTK", "probe call")}
    assert analysis.counts() == {"CHKSTK": 1, "MSVC_GS": 2}
    assert sum(analysis.counts().values()) == len(analysis.roles()) == 3
    # a pattern whose every claim was taken by an earlier one is omitted
    shadowed = Analysis(2, frozenset({0}), (MatchResult([0], "A", "x", True), MatchResult([0], "B", "y", True)), ("A", "B"))
    assert shadowed.counts() == {"A": 1}
    assert Analysis(0, frozenset(), (), ()).counts() == {}


@pytest.mark.parametrize("vector", vectors.ALL_VECTORS, ids=lambda v: v.name)
def test_counts_add_up_to_the_hidden_statements(vector):
    """With every pattern enabled the per-pattern counts sum to the hidden statement count."""
    engine = HiderEngine()
    for name in engine.names:
        engine.enable(name)
    analysis = engine.analyze_detailed(statements(vector.rows), vector.function_name)
    assert sum(analysis.counts().values()) == len(analysis.roles()) == len(analysis.hidden)


def test_runtime_routines_are_skipped():
    vector = vectors.GS_RUNTIME_ROUTINE
    stmts = statements(vector.rows)
    analysis = HiderEngine().analyze_detailed(stmts, "__GSHandlerCheckCommon")
    assert analysis.skipped == SKIP_RUNTIME and analysis.hidden == frozenset() and analysis.matches == ()
    assert HiderEngine().analyze(stmts, "") == {6}
    assert HiderEngine().analyze(stmts, "GSHandlerCheckCommon") == {6}


def test_function_name_validation():
    with pytest.raises(ParseError):
        HiderEngine().analyze([], None)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        HiderEngine().analyze([], "x" * 5000)


def test_statement_limit_skips_instead_of_failing():
    engine = HiderEngine(max_statements=3)
    stmts = [Statement(i, "__chkstk()", "HLIL_CALL") for i in range(4)]
    analysis = engine.analyze_detailed(stmts)
    assert analysis.skipped == SKIP_TOO_LARGE and analysis.hidden == frozenset()
    assert analysis.statement_count == 4
    with pytest.raises(ParseError):
        HiderEngine(max_statements=0)
    with pytest.raises(ParseError):
        HiderEngine(max_statements=True)  # type: ignore[arg-type]


def test_invalid_statement_lists_raise_parse_error():
    with pytest.raises(ParseError):
        HiderEngine().analyze("text")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        HiderEngine().analyze([Statement(0, "a"), Statement(0, "b")])
    with pytest.raises(ParseError):
        HiderEngine().analyze([{"index": 0, "text": "x"}])  # type: ignore[list-item]


def test_indices_are_reported_not_positions():
    rows = [Statement(100, "work()", "HLIL_CALL"), Statement(7, "__chkstk()", "HLIL_CALL"), Statement(55, "return 0", "HLIL_RET")]
    assert HiderEngine().analyze(rows) == {7}


def test_results_are_deterministic():
    stmts = statements(vectors.GS_COOKIE_REUSED.rows)
    first = HiderEngine().analyze_detailed(stmts)
    for _ in range(5):
        assert HiderEngine().analyze_detailed(stmts) == first


def test_engine_has_no_shared_state():
    one = HiderEngine()
    two = HiderEngine()
    one.disable("CFG")
    assert two.is_enabled("CFG")
    assert one.recognizers[0] is not two.recognizers[0]


def test_config_round_trip():
    engine = HiderEngine()
    engine.disable("CFG")
    config = engine.config()
    assert config == {"enabled": ["MSVC_GS", "GCC_STACK_PROTECTOR", "CHKSTK"], "disabled": ["CFG"]}
    other = HiderEngine()
    other.apply_config(config)
    assert other.config() == config
    other.apply_config({"enabled": ["CFG"]})
    assert other.is_enabled("CFG")
    other.apply_config({})
    assert other.is_enabled("CFG")


@pytest.mark.parametrize(
    "config",
    [
        {"enabled": ["NOPE"]},
        {"disabled": [3]},
        {"enabled": "CFG"},
        {"enabled": ["CFG"], "disabled": ["CFG"]},
        {"other": []},
        [],
        None,
    ],
)
def test_config_rejects(config):
    engine = HiderEngine()
    before = engine.config()
    with pytest.raises(ParseError):
        engine.apply_config(config)  # type: ignore[arg-type]
    assert engine.config() == before, "a rejected config changes nothing"


def test_analysis_round_trip():
    analysis = HiderEngine().analyze_detailed(statements(MIXED.rows))
    data = analysis.to_dict()
    assert data["hidden"] == [2, 7] and data["statements"] == len(MIXED.rows)
    assert Analysis.from_dict(data) == analysis


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"statements": 1, "hidden": [], "matches": []},
        {"statements": -1, "hidden": [], "matches": [], "patterns": []},
        {"statements": 1, "hidden": "x", "matches": [], "patterns": []},
        {"statements": 1, "hidden": [-1], "matches": [], "patterns": []},
        {"statements": 1, "hidden": [], "matches": [{"pattern": "x"}], "patterns": []},
        {"statements": 1, "hidden": [], "matches": [], "patterns": [1]},
        {"statements": 1, "hidden": [], "matches": [], "patterns": [], "skipped": 1},
        {"statements": 1, "hidden": [], "matches": [], "patterns": [], "bogus": 1},
    ],
)
def test_analysis_from_dict_rejects(data):
    with pytest.raises(ParseError):
        Analysis.from_dict(data)


@pytest.mark.parametrize("key", ["²", "٣", "３", "", "1 ", " 1", "+1", "-1", "1.0", "9" * 20])
def test_analysis_reason_keys_must_be_ascii_digits(key):
    """``str.isdigit`` accepts a superscript two (``int`` then fails with a plain ValueError) and other
    scripts' digits; only 1-19 ASCII digits are statement indices."""
    data = {"statements": 0, "hidden": [], "matches": [], "patterns": [], "reasons": {key: "x"}}
    with pytest.raises(ParseError):
        Analysis.from_dict(data)


def test_analysis_reason_keys_accept_ascii_digits():
    data = {"statements": 0, "hidden": [], "matches": [], "patterns": [], "reasons": {"3": "x", "9" * 18: "y"}}
    assert dict(Analysis.from_dict(data).reasons) == {3: "x", int("9" * 18): "y"}


def test_spec_example_statement_lists():
    # Statement(index, text, kind, refs) in the core's positional constructor order
    stmts = [
        Statement(0, "int64_t rax_1 = __security_cookie ^ &var_58", "var_init", ["__security_cookie"]),
        Statement(1, "work(arg1)", "call", ["work"]),
        Statement(2, "__security_check_cookie(rax_1 ^ &var_58)", "call", ["__security_check_cookie"]),
        Statement(3, "return 0", "ret", []),
    ]
    assert HiderEngine().analyze(stmts) == {0, 2}
    engine = HiderEngine()
    engine.disable("MSVC_GS")
    assert engine.analyze(stmts) == set()
    assert MsvcGsRecognizer().recognize(stmts) == [0, 2]
