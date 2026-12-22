"""Render-layer line rewriting: folded guards, markers, graph blocks, BN-supplied variables."""

from __future__ import annotations

import os

import pytest

import binaryninja as bn
import vectors
from hlil_builder import Builder, from_rows, graph_block, linear_lines, rendered, text_of
from boilerplate_hider import bn_adapter
from boilerplate_hider.bn_adapter import (
    PLACEHOLDER_TEXT,
    AnalysisCache,
    RenderOptions,
    RenderPlan,
    analyze_hlil,
    build_listing,
    filter_block_lines,
    filter_body_lines,
    marker_text,
    render_plan,
    statements_from_hlil,
)
from boilerplate_hider.core.engine import HiderEngine
from boilerplate_hider.core.models import Statement

TT = bn.InstructionTextTokenType
OP = bn.HighLevelILOperation


def vector(name):
    return next(item for item in vectors.ALL_VECTORS if item.name == name)


def make(rows, name="f", start=0x401000):
    view = bn.BinaryView(b"\x00" * 16, filename="/tmp/sample.elf")
    function = bn.Function(view, start, name)
    from_rows(rows, start, function)
    view.add_function_object(function)
    return view, function


def provider(markers=False, enabled=None):
    return lambda view: (HiderEngine(enabled=enabled), 20000, RenderOptions(markers=markers))


LOOP = vector("gcc x86-64 -O2 loop_fn")
LOOP_CLEAN = [
    "int32_t rbp",
    "if (arg1 s<= 0)",
    "    rbp = 0",
    "else",
    "    int32_t rbx_1 = 0",
    "    rbp = 0",
    "    do",
    "        uint64_t r9_1 = zx.q(rbx_1)",
    "        rbx_1 += 1",
    "        char s",
    '        __snprintf_chk(&s, 0x20, 2, 0x20, "%d%s", r9_1, arg2)',
    "        char var_57",
    "        rbp += sx.d(var_57)",
    "    while (arg1 != rbx_1)",
    "",
    "return zx.q(rbp)",
    "",
]


@pytest.mark.parametrize("indentation", ["text", "tokens"])
@pytest.mark.parametrize("addresses", [False, True])
def test_folded_guard_moves_the_kept_branch_up(indentation, addresses):
    view, function = make(LOOP.rows)
    lines = linear_lines(function.hlil_if_available, function, indentation=indentation, addresses=addresses)
    result = filter_body_lines(function, lines, provider(), AnalysisCache())
    assert rendered(result) == LOOP_CLEAN
    returned = [line for line in result if "return" in str(line)][0]
    if addresses:
        assert returned.contents.tokens[0].type == TT.AddressDisplayToken, "the address column is kept"
    assert not any(token.type == TT.IndentationToken for token in returned.contents.tokens)
    assert isinstance(returned, bn.LinearDisassemblyLine) and returned.function is function
    assert returned.contents.il_instruction is not None


def test_folded_guard_in_pseudo_c_drops_its_braces():
    view, function = make(vector("gcc x86-64 -O2 value_ret").rows)
    lines = linear_lines(function.hlil_if_available, function, pseudo_c=True)
    shown = rendered(filter_body_lines(function, lines, provider(), AnalysisCache()))
    assert shown == [
        "char var_58;",
        "char var_55;",
        "uint64_t result = zx.q(__stpcpy_chk(&var_58, arg1, 0x40) - &var_58 + sx.d(var_55));",
        "return result;",
    ], "the braces, the blank line between hidden lines and the failure all go"


def test_else_branch_of_a_folded_guard_moves_up():
    view, function = make(vector("canary check inside an if/else").rows)
    lines = linear_lines(function.hlil_if_available, function)
    assert rendered(filter_body_lines(function, lines, provider(), AnalysisCache())) == ["return 0", ""]


def test_markers_replace_each_hidden_run_once():
    view, function = make(LOOP.rows)
    lines = linear_lines(function.hlil_if_available, function, pseudo_c=True, indentation="tokens")
    shown = rendered(filter_body_lines(function, lines, provider(markers=True), AnalysisCache()))
    markers = [line for line in shown if "boilerplate" in line]
    assert markers == [
        "/* 2 boilerplate statements hidden (GCC_STACK_PROTECTOR) */",
        "/* 2 boilerplate statements hidden (GCC_STACK_PROTECTOR) */",
        "/* 2 boilerplate statements hidden (GCC_STACK_PROTECTOR) */",
    ], "the closing brace of the folded if is not counted again"
    assert shown[shown.index("return zx.q(rbp);") - 1] == markers[1], "the marker sits where the guard was"


def test_marker_uses_the_indentation_of_the_hidden_line():
    rows = [
        (0, "HLIL_IF", "if (arg1 != 0)", ()),
        (1, "HLIL_CALL", "work(arg1)", ("work",)),
        (1, "HLIL_CALL", "__chkstk()", ("__chkstk",)),
        (0, "HLIL_RET", "return 0", ()),
    ]
    view, function = make(rows)
    lines = linear_lines(function.hlil_if_available, function, indentation="tokens")
    result = filter_body_lines(function, lines, provider(markers=True), AnalysisCache())
    assert rendered(result)[:3] == ["if (arg1 != 0)", "    work(arg1)", "    /* 1 boilerplate statement hidden (CHKSTK) */"]
    marker = result[2].contents
    assert marker.tokens[0].type == TT.IndentationToken and marker.tokens[-1].type == TT.CommentToken
    assert marker.il_instruction is lines[2].contents.il_instruction


def test_marker_text():
    assert marker_text(1, ["MSVC_GS"]) == "/* 1 boilerplate statement hidden (MSVC_GS) */"
    assert marker_text(3, ["MSVC_GS", "CFG"]) == "/* 3 boilerplate statements hidden (MSVC_GS, CFG) */"
    assert marker_text(2, []) == "/* 2 boilerplate statements hidden */"


def test_blank_lines_between_hidden_lines_vanish_with_them():
    view, function = make(vector("linux x86-64, void function").rows)
    lines = linear_lines(function.hlil_if_available, function)
    shown = rendered(filter_body_lines(function, lines, provider(markers=True), AnalysisCache()))
    assert shown == [
        "/* 2 boilerplate statements hidden (GCC_STACK_PROTECTOR) */",
        "fgets(&buf, 0x40, stdin)",
        "puts(&buf)",
        "/* 3 boilerplate statements hidden (GCC_STACK_PROTECTOR) */",
        "",
    ]


def test_no_dedent_when_the_indentation_unit_cannot_be_measured():
    view, function = make(LOOP.rows)
    lines = linear_lines(function.hlil_if_available, function)
    hlil = function.hlil_if_available
    flat = []
    for line in lines:
        contents = line.contents
        tokens = list(contents.tokens)
        while tokens and not tokens[0].text.strip():
            tokens.pop(0)  # no indentation at all: nothing to measure
        flat.append(bn.LinearDisassemblyLine(line.type, function, None, bn.DisassemblyTextLine(tokens, contents.address, contents.il_instruction)))
    shown = rendered(filter_body_lines(function, flat, provider(), AnalysisCache()))
    assert "return zx.q(rbp)" in shown and hlil is function.hlil_if_available


def test_dedent_helpers():
    tokens = [
        bn.InstructionTextToken(TT.AddressDisplayToken, "00401000"),
        bn.InstructionTextToken(TT.AddressSeparatorToken, "  "),
        bn.InstructionTextToken(TT.TextToken, "      "),
        bn.InstructionTextToken(TT.TextToken, "x"),
    ]
    out = bn_adapter._dedent(tokens, 4)
    assert [token.text for token in out] == ["00401000", "  ", "  ", "x"] and out[2].width == 2
    assert [token.text for token in bn_adapter._dedent(tokens, 10)] == ["00401000", "  ", "x"]
    assert bn_adapter._indent_width(tokens) == 6
    assert bn_adapter._text_token(object(), "  ").text == "  "
    collapse = [bn.InstructionTextToken(TT.CollapseStateIndicatorToken, "-"), bn.InstructionTextToken(TT.TextToken, "if (x)")]
    line = bn_adapter._comment_line(bn.DisassemblyTextLine(collapse, 0x10, None), "/* c */")
    assert [token.text for token in line.tokens] == [" ", "/* c */"], "no collapse arrow on a marker"


def test_unwrapped_levels_nest():
    statements = [
        Statement(0, "if (a)", "if", depth=0),
        Statement(1, "if (b)", "if", depth=1),
        Statement(2, "x()", "call", depth=2),
        Statement(3, "y()", "call", depth=1),
        Statement(4, "z()", "call", depth=0),
    ]
    assert bn_adapter._unwrapped_levels(statements, frozenset({0, 1})) == [0, 1, 2, 1, 0]
    assert bn_adapter._unwrapped_levels(statements, frozenset({1})) == [0, 0, 1, 0, 0]


def test_render_plan_contents():
    view, function = make(vector("gcc x86-64 -O2 value_ret").rows)
    result = analyze_hlil(function.hlil_if_available, HiderEngine())
    plan = result.plan
    instruction = {statement.text: result.instructions[statement.index] for statement in result.statements}
    guard = instruction["if (rsi == *(fsbase + 0x28))"]
    assert plan.guards == {guard: 0}
    assert plan.dedent == {instruction["return result"]: 1}
    assert plan.patterns[guard] == "GCC_STACK_PROTECTOR" and plan.statements == 10
    assert result.analysis.unwrapped == {6}


def test_listing_moves_the_kept_branch_up():
    view, function = make(vector("gcc x86-64 -O2 value_ret").rows, "value_ret")
    listing = build_listing(function, HiderEngine())
    assert listing.splitlines()[-1] == "return result"
    assert "fsbase" not in listing and "__stack_chk_fail" not in listing


# --------------------------------------------------------------------------
# graph view
# --------------------------------------------------------------------------
def test_graph_blocks_of_another_il_function_are_left_alone():
    view, function = make(vectors.GS_BASIC.rows)
    hlil = function.hlil_if_available
    check = statements_from_hlil(hlil).instructions[18]
    block, lines = graph_block(hlil, function, [check])
    stale = from_rows(vectors.GS_BASIC.rows)
    block.il_function = stale  # a block of an older HLIL generation
    assert filter_block_lines(block, lines, provider(), AnalysisCache()) is lines
    block.il_function = None  # no IL function on the block: the lines decide
    assert text_of(filter_block_lines(block, lines, provider(), AnalysisCache())) == [PLACEHOLDER_TEXT]
    foreign = [bn.DisassemblyTextLine(list(lines[0].tokens), lines[0].address, stale[check])]
    assert filter_block_lines(block, foreign, provider(), AnalysisCache()) is foreign
    bare = [bn.DisassemblyTextLine(list(lines[0].tokens), lines[0].address, None)]
    assert filter_block_lines(block, bare, provider(), AnalysisCache()) is bare

    class Exploding:
        def __eq__(self, other):
            raise RuntimeError("stale handle")

        __hash__ = object.__hash__

    block.il_function = Exploding()
    assert filter_block_lines(block, lines, provider(), AnalysisCache()) is lines


def test_graph_blocks_with_markers():
    view, function = make(vectors.GS_BASIC.rows)
    hlil = function.hlil_if_available
    collected = statements_from_hlil(hlil)
    block, lines = graph_block(hlil, function, [collected.instructions[i] for i in (0, 1, 2, 3)])
    shown = text_of(filter_block_lines(block, lines, provider(markers=True), AnalysisCache()))
    assert shown == ["/* 2 boilerplate statements hidden (MSVC_GS) */", "int32_t count = arg2", "char buffer[0x40]"]
    check, check_lines = graph_block(hlil, function, [collected.instructions[18]])
    assert text_of(filter_block_lines(check, check_lines, provider(markers=True), AnalysisCache())) == [
        "/* 1 boilerplate statement hidden (MSVC_GS) */"
    ]


# --------------------------------------------------------------------------
# variables from Binary Ninja for statements the parser cannot analyse
# --------------------------------------------------------------------------
def _long_call_function():
    builder = Builder()
    declare = builder.stmt(OP.HLIL_VAR_DECLARE, "void var_88")
    setup = builder.stmt(OP.HLIL_VAR_INIT, "int64_t rax_1 = __security_cookie ^ &var_88", ["__security_cookie"])
    long_call = builder.stmt(OP.HLIL_CALL, "w(" + "x, " * 30000 + "y)", ["w"])
    check = builder.stmt(OP.HLIL_CALL, "__security_check_cookie(rax_1 ^ &var_88)", ["__security_check_cookie"])
    ret = builder.stmt(OP.HLIL_RET, "return 0")
    hlil = builder.finish([declare, setup, long_call, check, ret])
    return hlil, long_call


def test_long_statements_use_the_variables_bn_reports():
    hlil, long_call = _long_call_function()
    assert analyze_hlil(hlil, HiderEngine()).analysis.hidden == {3}, "without BN's data the opaque call reads everything"
    long_call.variables_read = [bn.Variable("x"), bn.Variable("y"), bn.Variable("x")]
    long_call.variables_written = []
    statement = statements_from_hlil(hlil).statements[2]
    assert statement.reads == ["x", "y"] and statement.writes == []
    assert analyze_hlil(hlil, HiderEngine()).analysis.hidden == {0, 1, 3}
    long_call.variables_read = [bn.Variable("rax_1")]
    assert analyze_hlil(hlil, HiderEngine()).analysis.hidden == {3}, "BN says the call reads the cookie value"


def test_known_variables_are_only_requested_for_long_statements():
    builder = Builder()
    short = builder.stmt(OP.HLIL_CALL, "f(x)")
    short.variables_read = [bn.Variable("x")]
    hlil = builder.finish([short])
    assert statements_from_hlil(hlil).statements[0].reads is None
    assert bn_adapter._known_vars(None, "x" * 5000) == (None, None)

    class Broken:
        @property
        def vars_read(self):
            raise RuntimeError("core error")

    assert bn_adapter._known_vars(Broken(), "y" * 5000) == (None, None)

    class Odd:
        vars_read = [object(), bn.Variable(""), bn.Variable("ok")]
        vars_written = 5

    assert bn_adapter._known_vars(Odd(), "z" * 5000) == (None, None), "an unusable vars_written list"
    assert bn_adapter._variable_names([bn.Variable("a"), bn.Variable("a"), bn.Variable("b")]) == ["a", "b"]


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------
def test_cache_is_bounded_by_statements():
    cache = AnalysisCache(capacity=10, max_weight=100)
    marker = object()
    cache.store(("a", 1), marker, "A", weight=60)
    cache.store(("b", 1), marker, "B", weight=30)
    assert cache.weight == 90 and len(cache) == 2
    cache.store(("c", 2), marker, "C", weight=50)  # evicts "a"
    assert cache.lookup(("a", 1), marker) is None and cache.weight == 80
    cache.store(("c", 2), marker, "C2", weight=10)  # replacing an entry updates the weight
    assert cache.weight == 40 and cache.lookup(("c", 2), marker) == "C2"
    cache.store(("huge", 3), marker, "H", weight=1000)  # a single entry may exceed the bound
    assert len(cache) == 1 and cache.lookup(("huge", 3), marker) == "H"
    cache.store(("d", 3), marker, "D")  # the oversized entry is evicted now
    assert len(cache) == 1 and cache.lookup(("huge", 3), marker) is None
    cache.store(("e", 3), marker, "E")
    cache.store(("f", 4), marker, "F")
    assert cache.forget_view(3) == 2 and len(cache) == 1 and cache.weight == 1
    assert cache.forget_view(3) == 0
    single = AnalysisCache(capacity=1)
    single.store(("x",), marker, 1)
    single.store(("y",), marker, 2)
    assert len(single) == 1 and single.lookup(("y",), marker) == 2


def test_render_plan_without_hlil_and_with_legacy_providers():
    view, function = make(vectors.GS_BASIC.rows)
    hlil, plan, options = render_plan(function, lambda v: (HiderEngine(), 20000), AnalysisCache())
    assert hlil is function.hlil_if_available and options == RenderOptions() and len(plan.hidden) == 3
    function.set_hlil(hlil, available=False)
    assert render_plan(function, provider(), AnalysisCache()) == (None, RenderPlan(), RenderOptions())


def test_skipped_functions_get_a_note_with_markers():
    rows = [(0, "HLIL_CALL", "f%d()" % number, ()) for number in range(12)]
    view, function = make(rows, "big")
    lines = linear_lines(function.hlil_if_available, function)
    small = lambda v: (HiderEngine(), 10, RenderOptions(markers=True))  # noqa: E731
    shown = rendered(filter_body_lines(function, lines, small, AnalysisCache()))
    assert shown[0] == "/* Boilerplate Hider: not applied (more than 10 statements; see the setting boilerplate_hider.maxStatements) */"
    assert shown[1:] == rendered(lines)
    quiet = lambda v: (HiderEngine(), 10, RenderOptions(markers=False))  # noqa: E731
    assert filter_body_lines(function, lines, quiet, AnalysisCache()) is lines
    view, runtime = make(vectors.GS_RUNTIME_ROUTINE.rows, "__GSHandlerCheckCommon")
    lines = linear_lines(runtime.hlil_if_available, runtime)
    shown = rendered(filter_body_lines(runtime, lines, provider(markers=True), AnalysisCache()))
    assert shown[0] == "/* Boilerplate Hider: not applied (this is a compiler runtime routine) */"
    assert bn_adapter.skip_marker_text("too many statements").startswith("/* Boilerplate Hider: not applied (too many statements;")
    assert bn_adapter.skip_marker_text("odd") == "/* Boilerplate Hider: not applied (odd) */"


def test_indentation_tokens_count_even_with_visible_guides():
    guide = [bn.InstructionTextToken(TT.IndentationToken, "|   "), bn.InstructionTextToken(TT.TextToken, "x")]
    assert bn_adapter._indent_width(guide) == 4
    assert [token.text for token in bn_adapter._dedent(guide, 4)] == ["x"]


def test_marker_skips_runs_of_already_counted_lines():
    view, function = make(vector("canary check inside an if/else").rows)
    lines = linear_lines(function.hlil_if_available, function, pseudo_c=True)
    shown = rendered(filter_body_lines(function, lines, provider(markers=True), AnalysisCache()))
    assert shown == ["/* 5 boilerplate statements hidden (GCC_STACK_PROTECTOR) */", "return 0;", ""], (
        "the closing brace after the else branch belongs to the if that was already counted"
    )


def test_marker_on_the_first_instruction():
    rows = [(0, "HLIL_CALL", "__chkstk()", ("__chkstk",)), (0, "HLIL_RET", "return 0", ())]
    view, function = make(rows)
    lines = linear_lines(function.hlil_if_available, function)
    assert lines[0].contents.il_instruction.instr_index == 0
    shown = rendered(filter_body_lines(function, lines, provider(markers=True), AnalysisCache()))
    assert shown == ["/* 1 boilerplate statement hidden (CHKSTK) */", "return 0"]


def test_prototype_helpers_are_defensive():
    class Odd:
        name = "__stack_chk_fail"
        start = 0x10

        @property
        def return_type(self):
            raise RuntimeError("no type")

        @property
        def can_return(self):
            raise RuntimeError("no flag")

    assert bn_adapter._returns_void(Odd()) is True and bn_adapter._can_return(Odd()) is False
    view = bn.BinaryView(b"")
    assert bn_adapter.runtime_prototype_changes(view) == []
    assert bn_adapter.apply_runtime_prototypes(view, []) == 0 and view.transactions == 0

    class Holder:
        functions = [Odd()]

    assert bn_adapter.runtime_prototype_changes(Holder()) == [], "unknown type and flag: nothing to change"
    change = bn_adapter.PrototypeChange(None, "f", None, True, False)
    assert change.describe() == "f: return type void"


def test_too_complex_functions_get_a_skip_note():
    from boilerplate_hider.core.engine import SKIP_TOO_COMPLEX

    assert bn_adapter.skip_marker_text(SKIP_TOO_COMPLEX) == "/* Boilerplate Hider: not applied (this function is too complex to analyse) */"


# --------------------------------------------------------------------------
# graph pruning: predecessor map
# --------------------------------------------------------------------------
def _reference_prune_graph(emptied, edges):
    """The original quadratic implementation (it rescanned every edge list per node), kept as the reference."""
    unconditional = bn_adapter._unconditional_branch()
    removed = set()
    changed = True
    while changed:
        changed = False
        for node in range(1, len(emptied)):
            if node in removed or not emptied[node]:
                continue
            sources = [source for source in edges if source not in removed and any(edge[0] == node for edge in edges[source])]
            if not sources or node in sources:
                continue
            outgoing = edges.get(node, [])
            if not outgoing:
                if any(all(edge[0] == node for edge in edges[source]) for source in sources):
                    continue
                for source in sources:
                    edges[source] = [edge for edge in edges[source] if edge[0] != node]
            elif len(outgoing) == 1:
                target = outgoing[0][0]
                for source in sources:
                    redirected = []
                    for edge in edges[source]:
                        edge = (target, edge[1], edge[2]) if edge[0] == node else edge
                        if all(other[0] != edge[0] for other in redirected):
                            redirected.append(edge)
                    edges[source] = redirected
            else:
                continue
            removed.add(node)
            edges.pop(node, None)
            for source in sources:
                if len(edges[source]) == 1 and edges[source][0][1] != unconditional:
                    target, _kind, style = edges[source][0]
                    edges[source] = [(target, unconditional, style)]
            changed = True
    return removed


def _random_graph(rng, size):
    kinds = (bn.BranchType.TrueBranch, bn.BranchType.FalseBranch, bn.BranchType.UnconditionalBranch)
    emptied = [rng.random() < 0.5 for _ in range(size)]
    edges = {}
    for node in range(size):
        targets = []
        for _ in range(rng.choice((0, 0, 1, 1, 1, 2, 2, 3))):
            target = rng.randrange(size)
            if all(edge[0] != target for edge in targets) or rng.random() < 0.2:
                targets.append((target, rng.choice(kinds), None))
        edges[node] = targets
    return emptied, edges


def test_prune_graph_matches_the_reference_implementation():
    import copy
    import random

    rng = random.Random(4242)
    pruned = 0
    for _ in range(1000):
        emptied, edges = _random_graph(rng, rng.randrange(1, 12))
        expected_edges = copy.deepcopy(edges)
        expected = _reference_prune_graph(emptied, expected_edges)
        assert bn_adapter._prune_graph(emptied, edges) == expected
        assert edges == expected_edges
        pruned += bool(expected)
    assert pruned > 100, "the generator produces graphs with removable nodes"


def test_prune_graph_scales_with_the_graph():
    """Many emptied failure blocks: the predecessors come from a map, not a scan of every edge list."""
    import time

    kinds = bn.BranchType
    emptied = [False]
    edges = {0: []}
    previous = 0
    for _ in range(1333):  # real block -> emptied pass-through -> real block, plus an emptied leaf
        real, passing, leaf = len(emptied), len(emptied) + 1, len(emptied) + 2
        emptied += [False, True, True]
        edges[previous].append((real, kinds.UnconditionalBranch, None))
        edges[real] = [(passing, kinds.TrueBranch, None), (leaf, kinds.FalseBranch, None)]
        edges[passing] = []
        edges[leaf] = []
        previous = passing
    edges[previous].append((len(emptied), kinds.UnconditionalBranch, None))
    emptied.append(False)
    edges[len(emptied) - 1] = []
    assert len(emptied) > 4000
    started = time.monotonic()
    removed = bn_adapter._prune_graph(emptied, edges)
    if os.environ.get("BOILERPLATE_HIDER_PERF") == "1":
        assert time.monotonic() - started < 30
    assert len(removed) == 2 * 1333, "every pass-through and every leaf goes"
    assert all(len(targets) == 1 and targets[0][1] == kinds.UnconditionalBranch for node, targets in edges.items() if node not in removed and targets)


def test_an_address_taken_by_a_long_statement_keeps_its_definition():
    """BN's vars_read leaves out ``&var`` operands; they still depend on the variable."""
    hlil, long_call = _long_call_function()
    long_call.variables_read = [bn.Variable("x")]
    long_call.variables_written = []
    assert analyze_hlil(hlil, HiderEngine()).analysis.hidden == {0, 1, 3}
    long_call.variables_address_taken = [bn.Variable("rax_1"), bn.Variable("x")]
    statement = statements_from_hlil(hlil).statements[2]
    assert sorted(statement.reads) == ["rax_1", "x"]
    assert analyze_hlil(hlil, HiderEngine()).analysis.hidden == {3}, "the cookie copy whose address is taken stays"
    long_call.variables_address_taken = [bn.Variable("v%d" % number) for number in range(bn_adapter.MAX_REFS)]
    assert statements_from_hlil(hlil).statements[2].reads is None, "too many names: unknown, so everything stays"
