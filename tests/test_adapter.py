from __future__ import annotations

import threading

import pytest

import binaryninja as bn
import vectors
from hlil_builder import Builder, body_lines, flow_graph, from_rows, graph_block, linear_lines, text_of, tokens_for
from boilerplate_hider import bn_adapter
from boilerplate_hider.bn_adapter import (
    PLACEHOLDER_TEXT,
    AnalysisCache,
    analyze_function,
    analyze_hlil,
    build_function_report,
    build_listing,
    filter_block_lines,
    filter_body_lines,
    hidden_instructions,
    make_render_layer_class,
    scan_view,
    statements_from_hlil,
    view_name,
)
from boilerplate_hider.core.engine import HiderEngine
from boilerplate_hider.core.errors import HiderError
from boilerplate_hider.core.report import ScanReport

OP = bn.HighLevelILOperation


def make_function(rows, name="sub_140001000", start=0x140001000, view=None):
    view = view if view is not None else bn.BinaryView(b"\x00" * 16, filename="C:/samples/sample.sys")
    function = bn.Function(view, start, name)
    from_rows(rows, start, function)
    view.add_function_object(function)
    return view, function


def provider(enabled=None, limit=20000):
    calls = []

    def get(view):
        calls.append(view)
        return HiderEngine(enabled=enabled), limit

    get.calls = calls  # type: ignore[attr-defined]
    return get


# --------------------------------------------------------------------------
# HLIL -> statements
# --------------------------------------------------------------------------
@pytest.mark.parametrize("vector", vectors.ALL_VECTORS, ids=lambda v: v.name)
def test_statements_reproduce_the_vector_rows(vector):
    hlil = from_rows(vector.rows)
    collected = statements_from_hlil(hlil)
    assert not collected.truncated
    assert [(s.depth, s.text) for s in collected.statements] == [(row[0], row[2]) for row in vector.rows]
    from boilerplate_hider.core.models import normalize_kind

    assert [s.kind for s in collected.statements] == [normalize_kind(row[1]) for row in vector.rows]
    for statement, row in zip(collected.statements, vector.rows):
        assert set(statement.refs) == set(row[3]), row
    assert [s.index for s in collected.statements] == list(range(len(vector.rows)))
    assert all(index is not None for index in collected.instructions)


def test_compound_statement_text_never_includes_the_body():
    builder = Builder()
    inner = builder.stmt(OP.HLIL_CALL, "__security_check_cookie(rax_1 ^ &var_88)", ["__security_check_cookie"])
    node = builder.if_("x != 0", [inner])
    assert "__security_check_cookie" in str(node), "the fake mirrors BN: AST tokens include the body"
    hlil = builder.finish([node])
    texts = [s.text for s in statements_from_hlil(hlil).statements]
    assert texts == ["if (x != 0)", "__security_check_cookie(rax_1 ^ &var_88)"]


def test_switch_case_default_for_and_ssa_loops():
    builder = Builder()
    case_one = builder.case(["1", "2"], [builder.stmt(OP.HLIL_CALL, "one()")])
    case_two = builder.case(["3"], [builder.stmt(OP.HLIL_BREAK, "break")])
    switch = builder.switch("rcx", [case_one, case_two], [builder.stmt(OP.HLIL_CALL, "other()")])
    loop = builder.for_("i = 0", "i u< 4", "i += 1", [builder.stmt(OP.HLIL_CALL, "body(i)")])
    empty_for = builder.for_("", "true", "", [builder.stmt(OP.HLIL_CALL, "spin()")])
    ssa = builder.while_("x", [builder.stmt(OP.HLIL_CALL, "w()")], ssa=True)
    hlil = builder.finish([switch, loop, empty_for, ssa])
    rows = [(s.depth, s.kind, s.text) for s in statements_from_hlil(hlil).statements]
    assert rows == [
        (0, "switch", "switch (rcx)"),
        (1, "case", "case 1, 2:"),
        (2, "call", "one()"),
        (1, "case", "case 3:"),
        (2, "break", "break"),
        (1, "default", "default:"),
        (2, "call", "other()"),
        (0, "for", "for (i = 0; i u< 4; i += 1)"),
        (1, "call", "body(i)"),
        (0, "for", "for (; true; )"),
        (1, "call", "spin()"),
        (0, "while", "while (x)"),
        (1, "call", "w()"),
    ]


def test_markers_share_the_owner_instruction():
    hlil = from_rows(vectors.GS_LOOPS_AND_LABELS.rows)
    collected = statements_from_hlil(hlil)
    kinds = [s.kind for s in collected.statements]
    else_position = kinds.index("else")
    owner = [i for i, s in enumerate(collected.statements) if s.depth == 0 and s.kind == "if"][0]
    assert collected.instructions[else_position] == collected.instructions[owner]
    do_position = kinds.index("do_while")
    end_position = kinds.index("do_while_end")
    assert collected.instructions[do_position] == collected.instructions[end_position]


def test_nop_roots_and_missing_roots():
    builder = Builder()
    hlil = builder.finish([builder.nop(), builder.stmt(OP.HLIL_CALL, "f()")])
    assert [s.text for s in statements_from_hlil(hlil).statements] == ["f()"]
    empty = bn.HighLevelILFunction()
    assert statements_from_hlil(empty).statements == []
    assert statements_from_hlil(object()).statements == []


def test_truncation():
    rows = [(0, "HLIL_CALL", "f%d()" % i, ()) for i in range(30)]
    hlil = from_rows(rows)
    collected = statements_from_hlil(hlil, max_statements=10)
    assert collected.truncated and len(collected.statements) == 10
    analysis = analyze_hlil(hlil, HiderEngine(), "", max_statements=10)
    assert analysis.truncated and analysis.hidden_instructions == frozenset()
    assert analysis.analysis.skipped == "more than 10 statements"


def test_visit_budget_stops_pathological_trees():
    builder = Builder()
    blocks = builder.block([])
    for _ in range(200):
        blocks = builder.block([blocks])
    hlil = builder.finish([blocks])
    collected = statements_from_hlil(hlil, max_statements=2)
    assert collected.truncated


def test_header_text_over_the_statement_limit_is_cut_not_fatal():
    """``if (`` / ``for (`` / ``case`` around expressions of the maximal size must not fail the function."""
    from boilerplate_hider.core.models import MAX_STATEMENT_TEXT

    builder = Builder()
    condition = "c" * MAX_STATEMENT_TEXT  # one token of exactly the limit
    big_if = builder.if_(condition, [builder.stmt(OP.HLIL_CALL, "inside()")])
    part = "p" * 600_000
    big_for = builder.for_(part, part, part, [builder.stmt(OP.HLIL_CALL, "body()")])
    big_case = builder.case(["v" * 400_000] * 3, [builder.stmt(OP.HLIL_BREAK, "break")])
    switch = builder.switch("x", [big_case])
    hlil = builder.finish([builder.stmt(OP.HLIL_CALL, "__chkstk()", ["__chkstk"]), big_if, big_for, switch])
    collected = statements_from_hlil(hlil)
    assert not collected.truncated
    texts = [statement.text for statement in collected.statements]
    assert all(len(text) <= MAX_STATEMENT_TEXT for text in texts)
    assert texts[1].startswith("if (ccc") and len(texts[1]) == MAX_STATEMENT_TEXT
    assert texts[3].startswith("for (ppp") and len(texts[3]) == MAX_STATEMENT_TEXT
    assert texts[6].startswith("case vvv") and len(texts[6]) == MAX_STATEMENT_TEXT
    result = analyze_hlil(hlil, HiderEngine())
    assert result.plan.statements == len(texts) and not result.analysis.skipped
    assert result.analysis.hidden == {0}, "the probe call is still hidden"


def test_nesting_deeper_than_the_core_limit_hides_nothing():
    """Clamping the depth flattened the structure (an if at the limit seemed to have an empty body)."""
    from boilerplate_hider.core.errors import LimitExceeded
    from boilerplate_hider.core.models import MAX_DEPTH

    builder = Builder()
    node = builder.stmt(OP.HLIL_CALL, "__chkstk()", ["__chkstk"])
    for _ in range(MAX_DEPTH + 2):  # 10002 nested ifs; the walker is iterative
        node = builder.if_("x", [node])
    view = bn.BinaryView(b"\x00" * 16, filename="C:/samples/deep.sys")
    function = bn.Function(view, 0x140001000, "deep")
    hlil = builder.finish([node], function)
    view.add_function_object(function)
    with pytest.raises(LimitExceeded, match="nesting deeper than 10000 levels"):
        analyze_hlil(hlil, HiderEngine())
    report = build_function_report(function, HiderEngine())
    assert report.error == "LimitExceeded: HLIL nesting deeper than 10000 levels" and not report.items
    line = bn.LinearDisassemblyLine(
        bn.LinearDisassemblyLineType.CodeDisassemblyLineType, function, None,
        bn.DisassemblyTextLine(tokens_for("if (x)"), node.address, hlil[node.instr_index]),
    )
    lines = [line]
    quiet = lambda view: (HiderEngine(), 20000, bn_adapter.RenderOptions(markers="off"))  # noqa: E731
    cache = AnalysisCache()
    assert filter_body_lines(function, lines, quiet, cache) is lines
    assert len(cache) == 1, "the skip is cached: the next repaint does not walk the HLIL again"
    assert any("nesting deeper than 10000 levels" in text for level, text in bn.LOG if level == "error")


def test_functions_over_the_work_budget_are_skipped_not_failed():
    from boilerplate_hider.core.engine import SKIP_TOO_COMPLEX

    hlil = from_rows([(0, "HLIL_CALL", "__chkstk()", ("__chkstk",))] + [(0, "HLIL_LABEL", "label_%d:" % i, ()) for i in range(30)])
    prepared = bn_adapter.prepare_hlil(hlil, HiderEngine())
    prepared.context.max_work = 100  # a tiny budget instead of a huge function
    result = bn_adapter.analyze_prepared(prepared, HiderEngine(), "f")
    assert result.analysis.skipped == SKIP_TOO_COMPLEX and result.analysis.hidden == frozenset()
    assert result.hidden_instructions == frozenset() and not result.truncated
    assert result.plan.skipped == SKIP_TOO_COMPLEX and result.plan.hidden == frozenset() and result.plan.weight() == 1
    prepared.context.max_work = 10**9
    assert bn_adapter.analyze_prepared(prepared, HiderEngine(), "f").analysis.hidden == {0}, "a fresh budget per analysis"


def test_empty_else_and_default_blocks_are_not_branches():
    builder = Builder()
    load = builder.stmt(OP.HLIL_VAR_INIT, "int64_t rax = *(fsbase + 0x28)")
    node = builder.if_("rax != *(fsbase + 0x28)", [builder.stmt(OP.HLIL_CALL, "__stack_chk_fail()", ["__stack_chk_fail"])])
    node.false = builder.block([])  # some IL producers use an empty block instead of HLIL_NOP
    switch = builder.switch("y", [builder.case(["1"], [builder.stmt(OP.HLIL_CALL, "one()")])])
    switch.default = builder.block([])
    hlil = builder.finish([builder.stmt(OP.HLIL_CALL, "work()"), load, node, switch])
    kinds = [s.kind for s in statements_from_hlil(hlil).statements]
    assert "else" not in kinds and "default" not in kinds
    assert analyze_hlil(hlil, HiderEngine()).analysis.hidden == {1, 2, 3}, "the canary check guarding the failure call goes with it"


def test_unknown_operation_names_keep_the_statement():
    builder = Builder()
    node = builder.stmt(OP.HLIL_CALL, "__chkstk()", ["__chkstk"])

    class StrangeOperation:
        name = "Not A Kind!"

    node.operation = StrangeOperation()
    hlil = builder.finish([builder.stmt(OP.HLIL_CALL, "work()"), node])
    statements = statements_from_hlil(hlil).statements
    assert statements[1].kind == "" and statements[1].text == "__chkstk()"
    assert analyze_hlil(hlil, HiderEngine()).analysis.hidden == {1}


def test_placeholder_needs_no_address():
    line = bn_adapter._placeholder(bn.DisassemblyTextLine([], None, None))
    assert line.address == 0 and line.il_instruction is None
    assert bn_adapter._placeholder(object()).address == 0


def test_statement_metadata():
    builder = Builder(start=0x401000)
    node = builder.stmt(OP.HLIL_CALL, "__chkstk()", ["__chkstk"])
    node.address = -5
    hlil = builder.finish([builder.stmt(OP.HLIL_VAR_INIT, "int64_t x = data_404000", ["data_404000"]), node])
    first, second = statements_from_hlil(hlil).statements
    assert first.address == 0x401004 and first.refs == ["data_404000"] and first.kind == "var_init"
    assert second.address is None, "invalid addresses are dropped"


# --------------------------------------------------------------------------
# analysis and instruction mapping
# --------------------------------------------------------------------------
def test_analyze_hlil_maps_statements_to_instructions():
    hlil = from_rows(vectors.GS_BASIC.rows)
    result = analyze_hlil(hlil, HiderEngine(), "send_packet")
    assert result.analysis.hidden == {0, 1, 18}
    assert result.hidden_instructions == {result.instructions[0], result.instructions[1], result.instructions[18]}
    assert not result.truncated


def test_instruction_hidden_only_when_every_statement_is():
    from boilerplate_hider.bn_adapter import _hidden_instructions
    from boilerplate_hider.core.models import Statement

    stmts = [Statement(0, "a"), Statement(1, "b"), Statement(2, "c")]
    assert _hidden_instructions(stmts, [7, 7, 8], frozenset({0})) == frozenset()
    assert _hidden_instructions(stmts, [7, 7, 8], frozenset({0, 1})) == {7}
    assert _hidden_instructions(stmts, [None, 7, 8], frozenset({0, 2})) == {8}


def test_analyze_function_requires_hlil():
    view, function = make_function(vectors.GS_BASIC.rows)
    assert analyze_function(function, HiderEngine()).analysis.hidden == {0, 1, 18}
    function.set_hlil(None)
    with pytest.raises(HiderError):
        analyze_function(function, HiderEngine())
    hlil = from_rows(vectors.GS_BASIC.rows)
    function.set_hlil(hlil, available=False)
    with pytest.raises(HiderError):
        analyze_function(function, HiderEngine(), generate=False)
    assert analyze_function(function, HiderEngine(), generate=True).analysis.hidden == {0, 1, 18}


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------
def test_cache_basics():
    cache = AnalysisCache(capacity=2)
    first, second, third = object(), object(), object()
    cache.store(("a",), first, frozenset({1}))
    cache.store(("b",), second, frozenset({2}))
    assert cache.lookup(("a",), first) == {1}
    cache.store(("c",), third, frozenset({3}))  # evicts "b", the least recently used
    assert cache.lookup(("b",), second) is None
    assert cache.lookup(("a",), first) == {1}
    assert cache.lookup(("a",), second) is None, "a different HLIL object invalidates the entry"
    assert cache.lookup(("a",), first) is None, "and removes it"
    assert len(cache) == 1
    cache.clear()
    assert len(cache) == 0
    assert AnalysisCache(capacity=0).capacity == 1


def test_cache_survives_failing_equality():
    class Weird:
        def __eq__(self, other):
            raise RuntimeError("boom")

        __hash__ = object.__hash__

    cache = AnalysisCache()
    cache.store(("k",), Weird(), frozenset({1}))
    assert cache.lookup(("k",), object()) is None


def test_cache_is_thread_safe():
    cache = AnalysisCache(capacity=8)
    marker = object()
    errors = []

    def worker(number):
        try:
            for i in range(500):
                key = ("k", (number * 7 + i) % 16)
                cache.store(key, marker, frozenset({i}))
                cache.lookup(key, marker)
        except Exception as exc:  # pragma: no cover - would fail the test
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(cache) <= 8


def test_hidden_instructions_uses_existing_hlil_and_caches():
    view, function = make_function(vectors.GS_BASIC.rows)
    get = provider()
    cache = AnalysisCache()
    hlil, hidden = hidden_instructions(function, get, cache)
    assert hlil is function.hlil_if_available and len(hidden) == 3
    assert get.calls == [view]
    assert hidden_instructions(function, get, cache)[1] is hidden, "second call is served from the cache"
    assert len(cache) == 1
    # new HLIL (re-analysis) invalidates the entry
    function.set_hlil(from_rows(vectors.GS_BASIC.rows))
    hlil_two, hidden_two = hidden_instructions(function, get, cache)
    assert hlil_two is not hlil and hidden_two == hidden
    # different settings use a different entry
    _hlil, nothing = hidden_instructions(function, provider(enabled=[]), cache)
    assert nothing == frozenset() and len(cache) == 2
    # no HLIL yet: nothing hidden and no generation is triggered
    function.set_hlil(from_rows(vectors.GS_BASIC.rows), available=False)
    requests = function.hlil_requests
    assert hidden_instructions(function, get, cache) == (None, frozenset())
    assert function.hlil_requests == requests


# --------------------------------------------------------------------------
# linear view
# --------------------------------------------------------------------------
def test_body_lines_drop_hidden_instructions():
    view, function = make_function(vectors.GS_BASIC.rows)
    lines = linear_lines(function.hlil_if_available, function)
    result = filter_body_lines(function, lines, provider(), AnalysisCache())
    shown = text_of(result)
    assert "void var_88" not in shown
    assert not any("__security" in text for text in shown)
    assert "if (result s>= 0)" in shown and "return result" in shown
    assert len(result) == len(lines) - 3
    assert all(isinstance(line, bn.LinearDisassemblyLine) for line in result)


def test_body_lines_with_braces_and_else_lines():
    rows = vectors.SYNTHETIC_VECTORS[0].rows  # linux void function: the whole if goes
    view, function = make_function(rows)
    lines = linear_lines(function.hlil_if_available, function, pseudo_c=True)
    shown = text_of(filter_body_lines(function, lines, provider(), AnalysisCache()))
    assert shown == ["fgets(&buf, 0x40, stdin);", "puts(&buf);", ""], "braces and noreturn go with the if; the blank line has no instruction"
    kept_rows = vectors.GS_IF_ELSE.rows
    view, function = make_function(kept_rows)
    lines = linear_lines(function.hlil_if_available, function, pseudo_c=True)
    shown = text_of(filter_body_lines(function, lines, provider(), AnalysisCache()))
    assert "else" in shown and shown.count("{") == shown.count("}")


def test_body_lines_untouched_when_nothing_is_hidden():
    view, function = make_function(vectors.PLAIN_FORWARDER.rows)
    lines = linear_lines(function.hlil_if_available, function)
    assert filter_body_lines(function, lines, provider(), AnalysisCache()) is lines
    assert filter_body_lines(None, lines, provider()) is lines
    assert filter_body_lines(function, [], provider()) == []
    no_il = [bn.LinearDisassemblyLine(bn.LinearDisassemblyLineType.CodeDisassemblyLineType, function, None, bn.DisassemblyTextLine([], 0, None))]
    assert filter_body_lines(function, no_il, provider()) is no_il


def test_ssa_body_lines_are_left_alone():
    view, function = make_function(vectors.GS_BASIC.rows)
    ssa = from_rows(vectors.GS_BASIC.rows)  # stands in for hlil.ssa_form: a different IL function
    lines = linear_lines(ssa, function)
    assert filter_body_lines(function, lines, provider(), AnalysisCache()) is lines


# --------------------------------------------------------------------------
# graph view
# --------------------------------------------------------------------------
def test_block_lines_drop_hidden_instructions_and_keep_a_placeholder():
    view, function = make_function(vectors.SYNTHETIC_VECTORS[1].rows)  # value-returning linux function
    hlil = function.hlil_if_available
    collected = statements_from_hlil(hlil)
    index = {s.text: collected.instructions[s.index] for s in collected.statements}
    entry, entry_lines = graph_block(
        hlil, function, [index["void* fsbase"], index["int64_t rax = *(fsbase + 0x28)"], index["int32_t result = strcmp(arg1, &data_402010)"]]
    )
    assert text_of(filter_block_lines(entry, entry_lines, provider(), AnalysisCache())) == ["int32_t result = strcmp(arg1, &data_402010)"]
    guard, guard_lines = graph_block(hlil, function, [index["if (rax == *(fsbase + 0x28))"]])
    assert text_of(filter_block_lines(guard, guard_lines, provider(), AnalysisCache())) == [PLACEHOLDER_TEXT], "the folded guard"
    ret, ret_lines = graph_block(hlil, function, [index["return result"]])
    assert filter_block_lines(ret, ret_lines, provider(), AnalysisCache()) == ret_lines
    fail, fail_lines = graph_block(hlil, function, [index["__stack_chk_fail()"], index["noreturn"]])
    result = filter_block_lines(fail, fail_lines, provider(), AnalysisCache())
    assert len(result) == 1 and text_of(result) == [PLACEHOLDER_TEXT]
    placeholder = result[0]
    assert placeholder.tokens[0].type == bn.InstructionTextTokenType.CommentToken
    assert placeholder.address == fail_lines[0].address and placeholder.il_instruction is fail_lines[0].il_instruction


def test_block_lines_for_other_graph_types_are_untouched():
    view, function = make_function(vectors.GS_BASIC.rows)
    hlil = function.hlil_if_available
    collected = statements_from_hlil(hlil)
    check = collected.instructions[18]
    for graph_type in (bn.FunctionGraphType.HighLevelILSSAFormFunctionGraph, bn.FunctionGraphType.MediumLevelILFunctionGraph, bn.FunctionGraphType.NormalFunctionGraph):
        block, lines = graph_block(hlil, function, [check], graph_type)
        assert filter_block_lines(block, lines, provider(), AnalysisCache()) is lines
    block, lines = graph_block(hlil, function, [check], bn.FunctionGraphType.HighLevelLanguageRepresentationFunctionGraph)
    assert text_of(filter_block_lines(block, lines, provider(), AnalysisCache())) == [PLACEHOLDER_TEXT]
    assert filter_block_lines(None, lines, provider()) is lines
    assert filter_block_lines(block, [], provider()) == []
    orphan = bn.HighLevelILBasicBlock(None, bn.FunctionGraphType.HighLevelILFunctionGraph)
    assert filter_block_lines(orphan, lines, provider()) is lines


# --------------------------------------------------------------------------
# render layer
# --------------------------------------------------------------------------
def test_render_layer_class():
    layer_class = make_render_layer_class(provider(), AnalysisCache())
    assert issubclass(layer_class, bn.RenderLayer)
    assert layer_class.name == "Boilerplate Hider"
    assert layer_class.default_enable_state == bn.RenderLayerDefaultEnableState.EnabledByDefaultRenderLayerDefaultEnableState
    layer_class.register()
    layer = bn.RenderLayer.registered[-1]
    view, function = make_function(vectors.GS_BASIC.rows)
    hlil = function.hlil_if_available
    lines = linear_lines(hlil, function)
    for body in ("HLIL Function Body", "Language Representation Function Body"):
        result = layer.apply_to_linear_view_object(bn.LinearViewObject(body), None, None, lines)
        assert len(result) == len(lines) - 3
    other = layer.apply_to_linear_view_object(bn.LinearViewObject("Disassembly Function Body"), None, None, lines)
    assert other is lines
    collected = statements_from_hlil(hlil)
    block, block_lines = graph_block(hlil, function, [collected.instructions[17], collected.instructions[18], collected.instructions[19]])
    graph = flow_graph([(block_lines, block)])
    layer.apply_to_flow_graph(graph)
    assert text_of(graph.nodes[0].lines) == ["result = queue_packet(arg1, &buffer, retries, flags)", "return result"]


def test_render_layer_errors_leave_lines_untouched_and_log_once():
    def broken(view):
        raise RuntimeError("settings exploded")

    layer_class = make_render_layer_class(broken, AnalysisCache())
    layer = layer_class()
    view, function = make_function(vectors.GS_BASIC.rows)
    hlil = function.hlil_if_available
    lines = linear_lines(hlil, function)
    for _ in range(3):
        assert layer.apply_to_high_level_il_body(function, lines) is lines
    block, block_lines = graph_block(hlil, function, [statements_from_hlil(hlil).instructions[18]])
    assert layer.apply_to_high_level_il_block(block, block_lines) is block_lines
    errors = [text for level, text in bn.LOG if level == "error"]
    assert len(errors) == 2 and "function body" in errors[0] and "graph block" in errors[1]
    assert "settings exploded" in errors[0]


def test_render_layer_class_without_api(monkeypatch):
    monkeypatch.delattr(bn, "RenderLayer")
    assert make_render_layer_class(provider()) is None


def test_render_layer_class_without_enable_state_enum(monkeypatch):
    monkeypatch.delattr(bn, "RenderLayerDefaultEnableState")
    layer_class = make_render_layer_class(provider())
    assert layer_class.default_enable_state == bn.RenderLayer.default_enable_state


def test_log_once_is_bounded():
    for number in range(bn_adapter.MAX_LOGGED_ERRORS + 10):
        bn_adapter.log_once("message %d" % number)
        bn_adapter.log_once("message %d" % number)
    assert len([1 for level, _text in bn.LOG if level == "error"]) == bn_adapter.MAX_LOGGED_ERRORS


def test_log_falls_back_without_logger_argument(monkeypatch):
    seen = []
    monkeypatch.setattr(bn, "log_info", lambda text: seen.append(text))
    bn_adapter.log("info", "hello")
    monkeypatch.delattr(bn, "log_debug")
    bn_adapter.log("debug", "ignored")
    assert seen == ["hello"]


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------
def test_build_function_report_and_listing():
    view, function = make_function(vectors.GS_BASIC.rows, "send_packet", 0x140002400)
    report = build_function_report(function, HiderEngine())
    assert report.name == "send_packet" and report.address == 0x140002400
    assert report.hidden_count == 3 and not report.error
    listing = build_listing(function, HiderEngine())
    assert listing.startswith("// Boilerplate Hider: 3 of 20 statements hidden (MSVC_GS: 3)\n")
    assert "__security" not in listing
    view, runtime = make_function(vectors.GS_RUNTIME_ROUTINE.rows, "__GSHandlerCheckCommon")
    assert build_listing(runtime, HiderEngine()).startswith(
        "// Boilerplate Hider: nothing hidden: this function is itself a compiler runtime routine (such as "
        "__security_check_cookie or __chkstk), so its body is never filtered.\n"
    )
    big = make_function([(0, "HLIL_CALL", "f%d()" % number, ()) for number in range(12)], "big")[1]
    assert build_listing(big, HiderEngine(), max_statements=10).startswith(
        "// Boilerplate Hider: nothing hidden: it has more than 10 HLIL statements; raise the limit with the "
        "setting boilerplate_hider.maxStatements (Settings > Boilerplate Hider).\n"
    ),"the listing says how to analyse a large function"
    assert "f11()" in build_listing(big, HiderEngine(), max_statements=10), "the statements are still listed"
    view, plain = make_function(vectors.PLAIN_FORWARDER.rows, "forward_message")
    assert build_listing(plain, HiderEngine()).startswith("// Boilerplate Hider: 0 of 2 statements hidden\n")


def test_build_function_report_captures_failures():
    view, function = make_function(vectors.GS_BASIC.rows)
    function.raise_on_hlil = RuntimeError("core failure")
    report = build_function_report(function, HiderEngine())
    assert report.error == "RuntimeError: core failure" and report.items == ()
    function.raise_on_hlil = None
    function.set_hlil(None)
    assert build_function_report(function, HiderEngine()).error == (
        "HiderError: no HLIL is available for sub_140001000 (Binary Ninja may have skipped its analysis; "
        "see the function's analysis warnings)"
    )
    odd = bn.Function(view, -1, 1234)  # type: ignore[arg-type]
    odd.set_hlil(from_rows(vectors.PLAIN_FORWARDER.rows))
    report = build_function_report(odd, HiderEngine())
    assert report.name == "1234" and report.address is None


def test_scan_view_progress_and_cancel():
    view = bn.BinaryView(b"", filename="/tmp/sample.elf")
    for number in range(30):
        rows = vectors.ALL_VECTORS[number % len(vectors.ALL_VECTORS)].rows
        make_function(rows, "f%d" % number, 0x401000 + number * 0x100, view)
    progress = []
    scan = scan_view(view, HiderEngine(), progress=progress.append)
    assert isinstance(scan, ScanReport) and len(scan.functions) == 30 and not scan.truncated
    assert scan.binary == "sample.elf" and progress == ["0/30 functions", "25/30 functions"]
    assert scan.patterns == HiderEngine().enabled_names()
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 5

    partial = scan_view(view, HiderEngine(), cancelled=cancelled)
    assert partial.truncated and len(partial.functions) == 5
    assert partial.notes == ("Scan cancelled after 5 of 30 functions.",)


def test_view_name():
    assert view_name(bn.BinaryView(b"", filename="C:\\x\\y.dll".replace("\\", "/"))) == "y.dll"
    assert view_name(object()) == "binary view"
    assert view_name(bn.BinaryView(b"", filename="")) == "binary view"


def test_tokens_for_helper_matches_text():
    text = 'int64_t rax_1 = __security_cookie ^ &var_88 /* x */ "s\\"q"'
    assert "".join(token.text for token in tokens_for(text)) == text
    lines = body_lines(from_rows(vectors.PLAIN_FORWARDER.rows))
    assert len(lines) == 2
