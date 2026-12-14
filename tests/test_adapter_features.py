"""Graph restructuring, marker modes, background analysis, caches, targets and import prototypes."""

from __future__ import annotations

import threading
import time

import pytest

import binaryninja as bn
import vectors
from hlil_builder import flow_graph, from_rows, graph_block, graph_shape, linear_lines, rendered, text_of
from boilerplate_hider import bn_adapter
from boilerplate_hider.bn_adapter import (
    PENDING_PLAN,
    PENDING_TEXT,
    PLACEHOLDER_TEXT,
    AnalysisCache,
    BackgroundAnalyzer,
    RenderOptions,
    RenderPlan,
    filter_body_lines,
    filter_flow_graph,
    forget_view,
    function_target,
    make_render_layer_class,
    render_plan,
    statements_from_hlil,
    summary_text,
)
from boilerplate_hider.core.engine import SKIP_TOO_COMPLEX, HiderEngine
from boilerplate_hider.core.errors import ParseError
from boilerplate_hider.core.models import Statement

TT = bn.InstructionTextTokenType
BT = bn.BranchType


def vector(name):
    return next(item for item in vectors.ALL_VECTORS if item.name == name)


def make(rows, name="f", start=0x401000, view=None):
    view = view if view is not None else bn.BinaryView(b"\x00" * 16, filename="/tmp/sample.elf")
    function = bn.Function(view, start, name)
    from_rows(rows, start, function)
    view.add_function_object(function)
    return view, function


def provider(markers=False, enabled=None):
    return lambda view: (HiderEngine(enabled=enabled), 20000, RenderOptions(markers=markers))


VALUE_RET = vector("linux x86-64, value-returning function")


def value_ret_blocks():
    """The function's graph: entry (load, call, check) -> return / failure."""
    view, function = make(VALUE_RET.rows)
    hlil = function.hlil_if_available
    collected = statements_from_hlil(hlil)
    at = {statement.text: collected.instructions[statement.index] for statement in collected.statements}
    entry = graph_block(hlil, function, [at["void* fsbase"], at["int64_t rax = *(fsbase + 0x28)"], at["int32_t result = strcmp(arg1, &data_402010)"], at["if (rax == *(fsbase + 0x28))"]])
    returned = graph_block(hlil, function, [at["return result"]])
    failure = graph_block(hlil, function, [at["__stack_chk_fail()"], at["noreturn"]])
    return function, at, entry, returned, failure


# --------------------------------------------------------------------------
# marker modes
# --------------------------------------------------------------------------
def test_render_options_modes():
    assert RenderOptions().markers == "off" and not RenderOptions().any
    assert RenderOptions(True).markers == "per run" and RenderOptions(True).per_run
    assert RenderOptions(False).markers == "off"
    assert RenderOptions(None).markers == "off"
    assert RenderOptions("per function").per_function and RenderOptions("per function").any
    for bad in ("sometimes", 1, "Per Run"):
        with pytest.raises(ParseError):
            RenderOptions(bad)


def test_one_summary_per_function():
    view, function = make(vector("gcc x86-64 -O2 loop_fn").rows)
    lines = linear_lines(function.hlil_if_available, function, pseudo_c=True, indentation="tokens")
    per_run = rendered(filter_body_lines(function, lines, provider(markers="per run"), AnalysisCache()))
    per_function = rendered(filter_body_lines(function, lines, provider(markers="per function"), AnalysisCache()))
    off = rendered(filter_body_lines(function, lines, provider(markers="off"), AnalysisCache()))
    assert sum("boilerplate" in line for line in per_run) == 3
    assert per_function[0] == "/* Boilerplate Hider: 6 statements hidden (GCC_STACK_PROTECTOR) */"
    assert per_function[1:] == off, "apart from the summary the listing is the one without markers"
    assert len(per_function) == len(off) + 1 < len(per_run)


def test_summary_text_counts_and_names_patterns_in_order():
    plan = RenderPlan(hidden=frozenset({3, 1, 7}), patterns={7: "CFG", 1: "MSVC_GS", 3: "MSVC_GS"})
    assert summary_text(plan) == "/* Boilerplate Hider: 3 statements hidden (MSVC_GS, CFG) */"
    assert summary_text(RenderPlan(hidden=frozenset({1}))) == "/* Boilerplate Hider: 1 statement hidden */"
    assert plan.pattern_names() == ["MSVC_GS", "CFG"]


def test_summary_sits_above_the_first_kept_line():
    rows = [(0, "HLIL_CALL", "__chkstk()", ("__chkstk",)), (0, "HLIL_RET", "return 0", ())]
    view, function = make(rows)
    lines = linear_lines(function.hlil_if_available, function, indentation="tokens")
    result = filter_body_lines(function, lines, provider(markers="per function"), AnalysisCache())
    assert rendered(result) == ["/* Boilerplate Hider: 1 statement hidden (CHKSTK) */", "return 0"]
    assert result[0].contents.tokens[-1].type == TT.CommentToken
    assert isinstance(result[0], bn.LinearDisassemblyLine) and result[0].function is function


def test_skip_notes_appear_with_every_marker_mode():
    view, runtime = make(vectors.GS_RUNTIME_ROUTINE.rows, "__GSHandlerCheckCommon")
    lines = linear_lines(runtime.hlil_if_available, runtime)
    for mode in ("per run", "per function"):
        shown = rendered(filter_body_lines(runtime, lines, provider(markers=mode), AnalysisCache()))
        assert shown[0] == "/* Boilerplate Hider: not applied (this is a compiler runtime routine) */"
    assert filter_body_lines(runtime, lines, provider(markers="off"), AnalysisCache()) is lines


# --------------------------------------------------------------------------
# graph view
# --------------------------------------------------------------------------
def test_failure_leaf_is_removed_and_the_check_becomes_unconditional():
    function, at, entry, returned, failure = value_ret_blocks()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    original = graph.nodes
    assert filter_flow_graph(graph, provider(), AnalysisCache()) is True
    assert graph_shape(graph) == [
        (["int32_t result = strcmp(arg1, &data_402010)"], [(1, "UnconditionalBranch")]),
        (["return result"], []),
    ]
    kept = graph.nodes
    assert kept[0] is not original[0], "the nodes are rebuilt: FlowGraph cannot delete one"
    assert kept[0].basic_block is entry[0] and kept[1].basic_block is returned[0]
    assert graph.cleared == 1


def test_per_function_summary_starts_the_graph():
    function, at, entry, returned, failure = value_ret_blocks()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    filter_flow_graph(graph, provider(markers="per function"), AnalysisCache())
    assert text_of(graph.nodes[0].lines) == [
        "/* Boilerplate Hider: 5 statements hidden (GCC_STACK_PROTECTOR) */",
        "int32_t result = strcmp(arg1, &data_402010)",
    ]
    assert len(graph.nodes) == 2


def test_hidden_pass_through_block_is_bypassed():
    function, at, entry, returned, failure = value_ret_blocks()
    hlil = function.hlil_if_available
    first = graph_block(hlil, function, [at["int32_t result = strcmp(arg1, &data_402010)"]])
    check = graph_block(hlil, function, [at["if (rax == *(fsbase + 0x28))"]])
    graph = flow_graph(
        [first[::-1], check[::-1], returned[::-1], failure[::-1]],
        [(0, 1, BT.UnconditionalBranch), (1, 2, BT.TrueBranch), (1, 3, BT.FalseBranch)],
    )
    filter_flow_graph(graph, provider(), AnalysisCache())
    assert graph_shape(graph) == [
        (["int32_t result = strcmp(arg1, &data_402010)"], [(1, "UnconditionalBranch")]),
        (["return result"], []),
    ]


def test_hidden_entry_block_keeps_a_placeholder_or_the_summary():
    function, at, entry, returned, failure = value_ret_blocks()
    hlil = function.hlil_if_available
    setup = graph_block(hlil, function, [at["void* fsbase"], at["int64_t rax = *(fsbase + 0x28)"]])
    rest = graph_block(hlil, function, [at["int32_t result = strcmp(arg1, &data_402010)"]])
    for mode, expected in (("off", PLACEHOLDER_TEXT), ("per run", "/* 2 boilerplate statements hidden (GCC_STACK_PROTECTOR) */"),
                           ("per function", "/* Boilerplate Hider: 5 statements hidden (GCC_STACK_PROTECTOR) */")):
        graph = flow_graph([setup[::-1], rest[::-1]], [(0, 1, BT.UnconditionalBranch)])
        filter_flow_graph(graph, provider(markers=mode), AnalysisCache())
        assert len(graph.nodes) == 2 and text_of(graph.nodes[0].lines) == [expected], mode
        assert graph.cleared == 0, "nothing removed: the lines are replaced in place"


def test_hidden_block_stays_when_removing_it_would_cut_an_edge():
    function, at, entry, returned, failure = value_ret_blocks()
    hlil = function.hlil_if_available
    first = graph_block(hlil, function, [at["int32_t result = strcmp(arg1, &data_402010)"]])
    graph = flow_graph([first[::-1], failure[::-1]], [(0, 1, BT.UnconditionalBranch)])
    filter_flow_graph(graph, provider(), AnalysisCache())
    assert graph_shape(graph) == [
        (["int32_t result = strcmp(arg1, &data_402010)"], [(1, "UnconditionalBranch")]),
        ([PLACEHOLDER_TEXT], []),
    ], "the only successor of real code stays, as a placeholder"


def test_unreachable_and_self_looping_hidden_blocks_stay():
    function, at, entry, returned, failure = value_ret_blocks()
    hlil = function.hlil_if_available
    first = graph_block(hlil, function, [at["int32_t result = strcmp(arg1, &data_402010)"]])
    check = graph_block(hlil, function, [at["if (rax == *(fsbase + 0x28))"]])
    graph = flow_graph([first[::-1], failure[::-1], check[::-1]], [(2, 2, BT.TrueBranch), (0, 2, BT.UnconditionalBranch)])
    filter_flow_graph(graph, provider(), AnalysisCache())
    assert [text_of(node.lines) for node in graph.nodes] == [
        ["int32_t result = strcmp(arg1, &data_402010)"], [PLACEHOLDER_TEXT], [PLACEHOLDER_TEXT],
    ]


def test_graph_with_an_edge_to_a_foreign_node_is_not_restructured():
    function, at, entry, returned, failure = value_ret_blocks()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    elsewhere = flow_graph([returned[::-1]])
    node = graph.nodes[0]
    node._edges.append(bn.FlowGraphEdge(BT.FalseBranch, node, elsewhere.nodes[0], [], False, bn.EdgeStyle()))
    filter_flow_graph(graph, provider(), AnalysisCache())
    assert len(graph.nodes) == 3 and graph.cleared == 0
    assert text_of(graph.nodes[2].lines) == [PLACEHOLDER_TEXT]


def test_graphs_without_hidden_lines_are_untouched():
    function, at, entry, returned, failure = value_ret_blocks()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    before = graph_shape(graph)
    assert filter_flow_graph(graph, provider(enabled=[]), AnalysisCache()) is False
    assert graph_shape(graph) == before
    disassembly = flow_graph([(entry[1], bn.BasicBlock(function))])
    assert filter_flow_graph(disassembly, provider(), AnalysisCache()) is False
    assert filter_flow_graph(bn.FlowGraph(), provider(), AnalysisCache()) is False
    stale = from_rows(VALUE_RET.rows)
    old = graph_block(stale, function, [0, 1])
    assert filter_flow_graph(flow_graph([old[::-1]]), provider(), AnalysisCache()) is False


def test_failed_rebuild_restores_the_original_nodes(monkeypatch):
    function, at, entry, returned, failure = value_ret_blocks()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    original = graph.nodes

    def broken(self, edge_type, target, style=None):
        raise RuntimeError("core refused the edge")

    monkeypatch.setattr(bn.FlowGraphNode, "add_outgoing_edge", broken)
    assert filter_flow_graph(graph, provider(), AnalysisCache()) is True
    assert graph.nodes == original and len(original[0].outgoing_edges) == 2, "the original nodes and edges are back"
    assert text_of(graph.nodes[2].lines) == [PLACEHOLDER_TEXT]
    assert any("could not remove hidden graph blocks" in text for level, text in bn.LOG if level == "error")


def test_render_layer_restructures_graphs_and_survives_errors():
    layer = make_render_layer_class(provider(), AnalysisCache())()
    function, at, entry, returned, failure = value_ret_blocks()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    layer.apply_to_flow_graph(graph)
    assert len(graph.nodes) == 2

    def broken(view):
        raise RuntimeError("settings exploded")

    failing = make_render_layer_class(broken, AnalysisCache())()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    before = graph_shape(graph)
    failing.apply_to_flow_graph(graph)
    assert graph_shape(graph) == before
    assert any("failed on a graph" in text for level, text in bn.LOG if level == "error")


# --------------------------------------------------------------------------
# background analysis
# --------------------------------------------------------------------------
def test_background_defers_only_large_functions_with_a_way_to_repaint():
    view, function = make(VALUE_RET.rows)
    hlil = function.hlil_if_available
    assert not BackgroundAnalyzer().defers(hlil), "without notify the result could never be shown"
    assert BackgroundAnalyzer(lambda: None, sync_limit=0).defers(hlil)
    assert not BackgroundAnalyzer(lambda: None, sync_limit=len(hlil)).defers(hlil)
    assert not BackgroundAnalyzer(lambda: None, sync_limit=0).defers(object()), "no length: analyse in place"


def test_large_function_is_analysed_in_the_background_then_shown():
    notified = []
    background = BackgroundAnalyzer(lambda: notified.append(1), sync_limit=0)
    view, function = make(VALUE_RET.rows)
    cache = AnalysisCache()
    hlil, plan, options = render_plan(function, provider(), cache, background)
    assert plan is PENDING_PLAN
    assert background.wait(10)
    assert notified == [1] and background.pending() == 0
    hlil, plan, options = render_plan(function, provider(), cache, background)
    assert not plan.pending and len(plan.hidden) == 5
    lines = linear_lines(hlil, function)
    assert len(filter_body_lines(function, lines, provider(), cache, background)) < len(lines)


def test_pending_function_shows_a_note_only_with_markers():
    release = threading.Event()
    background = BackgroundAnalyzer(lambda: None, sync_limit=0)
    background.request(("blocker",), lambda: release.wait(10))
    try:
        view, function = make(VALUE_RET.rows)
        lines = linear_lines(function.hlil_if_available, function)
        shown = rendered(filter_body_lines(function, lines, provider(markers="per function"), AnalysisCache(), background))
        assert shown[0] == PENDING_TEXT and shown[1:] == rendered(lines)
        assert filter_body_lines(function, lines, provider(markers="off"), AnalysisCache(), background) is lines
    finally:
        release.set()
        assert background.wait(10)


def test_background_queue_runs_newest_first_and_never_twice():
    release = threading.Event()
    order = []
    background = BackgroundAnalyzer(lambda: None, max_pending=2)
    assert background.request(("a", 1), lambda: release.wait(10))
    started = threading.Event()
    deadline = time.monotonic() + 10
    while background.pending() != 1 or not background._running:  # wait until "a" runs
        assert time.monotonic() < deadline, "worker did not start"
        started.wait(0.001)
    assert background.request(("a", 1), lambda: order.append("again")) is False, "already running"
    assert background.request(("b", 1), lambda: order.append("b"))
    assert background.request(("b", 1), lambda: order.append("b twice")) is False, "already queued"
    assert background.request(("c", 2), lambda: order.append("c"))
    assert background.request(("d", 2), lambda: order.append("d"))  # drops "b", the oldest
    assert background.forget_view(2) == 2 and background.request(("d", 2), lambda: order.append("d"))
    assert background.request(("e", 3), lambda: order.append("e"))
    release.set()
    assert background.wait(10)
    assert order == ["e", "d"]


def test_background_failures_are_cached_and_logged(monkeypatch):
    notify_calls = []

    def notify():
        notify_calls.append(1)
        raise RuntimeError("no UI")

    background = BackgroundAnalyzer(notify, sync_limit=0)
    view, function = make(VALUE_RET.rows)
    cache = AnalysisCache()

    def explode(*args, **kwargs):
        raise RuntimeError("parser crashed")

    monkeypatch.setattr(bn_adapter, "prepare_hlil", explode)
    assert render_plan(function, provider(), cache, background)[1] is PENDING_PLAN
    assert background.wait(10)
    hlil, plan, options = render_plan(function, provider(), cache, background)
    assert plan == RenderPlan(statements=1), "the failure is cached: no endless re-queueing"
    assert background.pending() == 0 and notify_calls == [1]
    errors = [text for level, text in bn.LOG if level == "error"]
    assert any("analysis failed for f" in text and "parser crashed" in text for text in errors)
    assert any("could not refresh the view" in text for text in errors)
    background.request(("x",), explode)  # a job that raises by itself
    assert background.wait(10)
    assert any("background analysis failed" in text for level, text in bn.LOG)


# --------------------------------------------------------------------------
# caches and targets
# --------------------------------------------------------------------------
def test_parsed_function_is_reused_when_settings_change(monkeypatch):
    calls = []
    original = bn_adapter.statements_from_hlil

    def counting(hlil, max_statements=bn_adapter.DEFAULT_MAX_STATEMENTS):
        calls.append(hlil)
        return original(hlil, max_statements)

    monkeypatch.setattr(bn_adapter, "statements_from_hlil", counting)
    view, function = make(VALUE_RET.rows)
    plans = AnalysisCache()
    parsed = AnalysisCache()
    every = render_plan(function, provider(), plans, None, parsed)[1]
    none = render_plan(function, provider(enabled=[]), plans, None, parsed)[1]
    assert len(calls) == 1, "the second configuration reuses the parsed statements"
    assert len(every.hidden) == 5 and none.hidden == frozenset()
    function.set_hlil(from_rows(VALUE_RET.rows))
    render_plan(function, provider(), plans, None, parsed)
    assert len(calls) == 2, "new HLIL is parsed again"


def test_forget_view_drops_the_closed_views_entries():
    view, function = make(VALUE_RET.rows)
    other, other_function = make(VALUE_RET.rows, view=bn.BinaryView(b"", filename="/tmp/other.elf"))
    render_plan(function, provider())
    render_plan(other_function, provider())
    assert len(bn_adapter.DEFAULT_CACHE) == 2 and len(bn_adapter.DEFAULT_PREPARED) == 2
    background = BackgroundAnalyzer(lambda: None)
    assert forget_view(view, background=background) == 2
    assert len(bn_adapter.DEFAULT_CACHE) == 1 and len(bn_adapter.DEFAULT_PREPARED) == 1
    assert forget_view(view) == 0
    cache = AnalysisCache()
    render_plan(function, provider(), cache)
    assert forget_view(view, cache) == 1 and len(cache) == 0


def test_a_job_running_when_its_view_closes_stores_nothing(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    original = bn_adapter.prepare_hlil

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(bn_adapter, "prepare_hlil", slow)
    view, function = make(VALUE_RET.rows)
    plans, parsed = AnalysisCache(), AnalysisCache()
    background = BackgroundAnalyzer(lambda: None, sync_limit=0)
    assert render_plan(function, provider(), plans, background, parsed)[1] is PENDING_PLAN
    assert started.wait(10), "the job is running"
    assert forget_view(view, plans, parsed, background=background) == 0, "nothing cached or queued yet"
    release.set()
    assert background.wait(10)
    assert len(plans) == 0 and len(parsed) == 0, "the closed view's result is not put back"
    # the same view (or a new one with the same token) is analysed afresh
    monkeypatch.setattr(bn_adapter, "prepare_hlil", original)
    assert render_plan(function, provider(), plans, background, parsed)[1] is PENDING_PLAN
    assert background.wait(10)
    plan = render_plan(function, provider(), plans, background, parsed)[1]
    assert not plan.pending and len(plan.hidden) == 5 and len(plans) == 1 and len(parsed) == 1


def test_a_failing_job_of_a_closed_view_caches_nothing(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def explode(*args, **kwargs):
        started.set()
        assert release.wait(10)
        raise RuntimeError("parser crashed")

    monkeypatch.setattr(bn_adapter, "prepare_hlil", explode)
    view, function = make(VALUE_RET.rows)
    plans = AnalysisCache()
    background = BackgroundAnalyzer(lambda: None, sync_limit=0)
    assert render_plan(function, provider(), plans, background, AnalysisCache())[1] is PENDING_PLAN
    assert started.wait(10)
    forget_view(view, plans, background=background)
    release.set()
    assert background.wait(10)
    assert len(plans) == 0, "the failure marker of a closed view is not cached either"


def test_plan_weight_counts_the_data_it_holds():
    assert RenderPlan(statements=150_000, skipped="more than 150000 statements").weight() == 1
    plan = RenderPlan(hidden=frozenset({1, 2}), dedent={3: 1}, guards={1: 0}, patterns={1: "MSVC_GS", 2: "MSVC_GS"}, statements=99)
    assert plan.weight() == 1 + 2 + 1 + 1 + 2


def test_skipped_plans_of_large_functions_do_not_evict_each_other(monkeypatch):
    """With a high statement limit, skipped plans once weighed the limit each: three visible
    functions evicted each other and were analysed again on every repaint."""
    many = [Statement(0, "work()")] * 150_000

    def truncated(hlil, engine, max_statements=bn_adapter.DEFAULT_MAX_STATEMENTS, platform="", view_type=""):
        return bn_adapter.PreparedFunction(many, [None] * len(many), True, max_statements)

    monkeypatch.setattr(bn_adapter, "prepare_hlil", truncated)
    view = bn.BinaryView(b"\x00" * 16, filename="/tmp/large.elf")
    functions = [make(VALUE_RET.rows, "f%d" % number, 0x401000 + 0x100 * number, view)[1] for number in range(3)]

    def large(view):
        return HiderEngine(), 150_000, RenderOptions()

    cache = AnalysisCache()
    for function in functions:
        plan = render_plan(function, large, cache, None, AnalysisCache())[1]
        assert plan.skipped == "more than 150000 statements" and plan.hidden == frozenset()
    assert len(cache) == 3 and cache.weight == 3, "each skipped plan weighs 1"
    background = BackgroundAnalyzer(lambda: None, sync_limit=0)
    for function in functions:
        plan = render_plan(function, large, cache, background, AnalysisCache())[1]
        assert plan.skipped and not plan.pending, "a cache hit"
    assert background.pending() == 0, "nothing was queued again"


def test_cache_epochs():
    cache = AnalysisCache()
    marker = object()
    before = cache.epoch(7)
    assert cache.store(("a", 7), marker, "A", epoch=before) and cache.lookup(("a", 7), marker) == "A"
    assert cache.forget_view(7) == 1 and cache.epoch(7) != before
    assert cache.store(("a", 7), marker, "stale", epoch=before) is False and len(cache) == 0
    assert cache.store(("a", 7), marker, "fresh", epoch=cache.epoch(7)) and cache.lookup(("a", 7), marker) == "fresh"
    assert cache.store(("b", 8), marker, "B", epoch=cache.epoch(8)), "another view is unaffected"
    assert cache.store(("c", 7), marker, "C"), "without an epoch the value is always stored"
    assert cache.store(("solo",), marker, "S", epoch=12345), "a key without a view token has no epoch"
    unhashable = []
    assert cache.epoch(unhashable) == cache.epoch(unhashable)
    assert cache.forget_view(unhashable) == 0 and cache.epoch(unhashable) == cache.epoch(9)


def test_cache_epochs_stay_bounded(monkeypatch):
    monkeypatch.setattr(bn_adapter, "MAX_FORGOTTEN_VIEWS", 4)
    cache = AnalysisCache()
    marker = object()
    old = {token: cache.epoch(token) for token in range(10)}
    for token in range(6):
        cache.forget_view(token)
    assert len(cache._epochs) <= 4
    # every epoch taken before is stale now, also for views that were never closed
    for token in range(10):
        assert cache.store(("k", token), marker, token, epoch=old[token]) is False
    assert all(cache.store(("k", token), marker, token, epoch=cache.epoch(token)) for token in range(10))


def test_function_target():
    view, function = make(VALUE_RET.rows)
    assert function_target(function) == ("linux-x86_64", "ELF")
    view.view_type = "PE"
    function.platform = bn.Platform("windows-x86_64")
    assert function_target(function) == ("windows-x86_64", "PE")

    class Broken:
        @property
        def platform(self):
            raise RuntimeError("no platform")

        @property
        def view(self):
            raise RuntimeError("no view")

    assert function_target(Broken()) == ("", "")
    assert function_target(object()) == ("", "")
    function.platform = bn.Platform("x" * 1000)
    assert len(function_target(function)[0]) == bn_adapter.MAX_TARGET_CHARS


def test_windows_views_keep_tls_reads_in_the_render_layer():
    rows = [
        (0, "HLIL_VAR_DECLARE", "void* gsbase", ()),
        (0, "HLIL_VAR_INIT", "int64_t rax = *(gsbase + 0x28)", ()),
        (0, "HLIL_CALL", "foo()", ("foo",)),
        (0, "HLIL_IF", "if (rax != *(gsbase + 0x28))", ()),
        (1, "HLIL_CALL", "sub_140001000()", ("sub_140001000",)),
        (1, "HLIL_NORET", "noreturn", ()),
        (0, "HLIL_RET", "return 0", ()),
    ]
    view, function = make(rows)
    assert len(render_plan(function, provider(), AnalysisCache())[1].hidden) == 5
    view.view_type = "PE"
    assert render_plan(function, provider(), AnalysisCache())[1].hidden == frozenset()


# --------------------------------------------------------------------------
# Apply Runtime Prototypes: imports
# --------------------------------------------------------------------------
def _import_view():
    view = bn.BinaryView(b"", filename="C:/samples/mingw.exe")
    view.add_symbol(bn.SymbolType.ImportAddressSymbol, "__imp___stack_chk_fail", 0x5000)
    view.define_data_var(0x5000, bn.PointerType(bn.FunctionType(bn.Type.int(4), []), const=True))
    view.add_symbol(bn.SymbolType.ExternalSymbol, "__stack_chk_fail_local", 0x6000)
    view.define_data_var(0x6000, bn.FunctionType(bn.Type.void(), [], can_return=False))  # already right
    view.add_symbol(bn.SymbolType.ImportedFunctionSymbol, "__report_gsfailure", 0x7000)  # no type at all
    view.add_symbol(bn.SymbolType.ImportAddressSymbol, "__imp___security_check_cookie", 0x8000)
    view.define_data_var(0x8000, bn.PointerType(bn.FunctionType(bn.Type.int(8), ["uint64_t"])))
    view.add_symbol(bn.SymbolType.ImportAddressSymbol, "__imp_memcpy", 0x9000)
    view.define_data_var(0x9000, bn.PointerType(bn.FunctionType(bn.Type.int(8), ["void*"])))
    view.add_symbol(bn.SymbolType.ExternalSymbol, "__imp__guard_check_icall", 0xA000)
    view.define_data_var(0xA000, bn.Type.int(8))  # not a function type
    stub = bn.Function(view, 0xB000, "__stack_chk_fail")
    view.add_function_object(stub)
    view.add_symbol(bn.SymbolType.ImportedFunctionSymbol, "__stack_chk_fail", 0xB000)
    view.define_data_var(0xB000, bn.FunctionType(bn.Type.int(4), []))  # the function at the address decides
    return view, stub


def test_imports_are_offered_with_their_function_type():
    view, stub = _import_view()
    changes = bn_adapter.runtime_prototype_changes(view)
    described = [change.describe() for change in changes]
    assert described == [
        "__stack_chk_fail at 0xb000: return type void, does not return",
        "__imp___stack_chk_fail (import) at 0x5000: return type void, does not return",
        "__imp___security_check_cookie (import) at 0x8000: return type void",
    ]
    assert changes[1].is_import and not changes[0].is_import


def test_import_types_are_corrected_in_one_undo_step():
    view, stub = _import_view()
    failures = []
    assert bn_adapter.apply_runtime_prototypes(view, bn_adapter.runtime_prototype_changes(view), failures) == 3
    assert failures == [] and view.transactions == 1 and view.analysis_updates == 1
    defined = dict(view.user_data_vars)
    pointer = defined[0x5000]
    assert isinstance(pointer, bn.PointerType) and bool(pointer.const), "still a const pointer"
    assert str(pointer.target.return_value) == "void" and not pointer.target.can_return
    check = defined[0x8000].target
    assert str(check.return_value) == "void" and check.can_return and check.parameters == ["uint64_t"]
    assert stub.type_changes == [("return_type", bn.Type.void()), ("can_return", False)]
    assert bn_adapter.runtime_prototype_changes(view) == [], "nothing left to do"


def test_import_changes_that_fail_are_reported():
    view, stub = _import_view()
    view.arch = None  # a pointer type needs the architecture
    changes = bn_adapter.runtime_prototype_changes(view)
    failures = []
    assert bn_adapter.apply_runtime_prototypes(view, changes, failures) == 1
    assert len(failures) == 2 and failures[0].startswith("__imp___stack_chk_fail (import) at 0x5000")
    assert "HiderError" in failures[0]
    plain = bn.BinaryView(b"")
    plain.add_symbol(bn.SymbolType.ImportAddressSymbol, "__imp___stack_chk_fail", 0x5000)
    plain.define_data_var(0x5000, bn.PointerType(bn.FunctionType(bn.Type.int(4), [])))
    plain.arch = None
    assert bn_adapter.apply_runtime_prototypes(plain, bn_adapter.runtime_prototype_changes(plain)) == 0
    assert plain.analysis_updates == 0, "nothing applied: no re-analysis"


def test_import_helpers_are_defensive():
    class NoSymbols:
        functions = []

    assert bn_adapter.runtime_prototype_changes(NoSymbols()) == []

    class Exploding:
        functions = []

        def get_symbols_of_type(self, kind):
            raise RuntimeError("core error")

    assert bn_adapter.runtime_prototype_changes(Exploding()) == []

    class Odd:
        full_name = None
        name = 5
        address = 0x10

    view = bn.BinaryView(b"")
    assert bn_adapter._import_change(view, Odd()) is None

    class Lookup:
        def get_function_at(self, address):
            raise RuntimeError("core error")

    symbol = bn.CoreSymbol(bn.SymbolType.ImportAddressSymbol, 0x10, "__imp___stack_chk_fail")
    assert bn_adapter._import_change(Lookup(), symbol) is None
    assert bn_adapter._function_type_of(None) == (None, False)
    assert bn_adapter._function_type_of(bn.PointerType(bn.Type.int(8))) == (None, False)

    class BadPointer(bn.PointerType):
        @property
        def target(self):
            raise RuntimeError("no target")

        @target.setter
        def target(self, value):
            pass

    assert bn_adapter._function_type_of(BadPointer(bn.Type.void())) == (None, False)
    with pytest.raises(bn_adapter.HiderError):
        bn_adapter._corrected_import_type(view, bn_adapter.PrototypeChange(None, "x", 0x10, True, False, bn.Type.int(8)))


def test_runtime_prototype_names_cover_every_family():
    from boilerplate_hider.core.names import canonical

    names = bn_adapter.RUNTIME_PROTOTYPE_NAMES
    assert len(names) == 7 and len(set(names)) == 7
    assert {canonical(name, bn_adapter._VOID_FAMILIES) for name in names} == set(bn_adapter._VOID_FAMILIES)
    assert "_guard_check_icall_nop" in names and "__stack_smash_handler" in names


def test_per_run_markers_keep_every_block():
    function, at, entry, returned, failure = value_ret_blocks()
    graph = flow_graph([entry[::-1], returned[::-1], failure[::-1]], [(0, 1, BT.TrueBranch), (0, 2, BT.FalseBranch)])
    filter_flow_graph(graph, provider(markers="per run"), AnalysisCache())
    assert graph_shape(graph) == [
        (["/* 2 boilerplate statements hidden (GCC_STACK_PROTECTOR) */", "int32_t result = strcmp(arg1, &data_402010)",
          "/* 1 boilerplate statement hidden (GCC_STACK_PROTECTOR) */"], [(1, "TrueBranch"), (2, "FalseBranch")]),
        (["return result"], []),
        (["/* 2 boilerplate statements hidden (GCC_STACK_PROTECTOR) */"], []),
    ]


# --------------------------------------------------------------------------
# a large function of the binary named like a runtime routine
# --------------------------------------------------------------------------
def _caller_of(name, size, target=0x140009000, symbol_kind=None):
    """A function calling ``name(0x1000)``; the code symbol token points at a local function of ``size`` bytes."""
    from hlil_builder import Builder

    view = bn.BinaryView(b"\x00" * 16, filename="C:/samples/sample.exe")
    if size is not None:
        routine = bn.Function(view, target, name)
        routine.total_bytes = size
        view.add_function_object(routine)
    builder = Builder()
    call = builder.stmt(bn.HighLevelILOperation.HLIL_CALL, "%s(0x1000)" % name, [name])
    for token in call.tokens:
        if token.text == name:
            token.value = target
            if symbol_kind is not None:
                token.type = symbol_kind
    function = bn.Function(view, 0x140001000, "caller")
    builder.finish(
        [builder.stmt(bn.HighLevelILOperation.HLIL_CALL, "work(arg1)", ["work"]), call, builder.stmt(bn.HighLevelILOperation.HLIL_RET, "return 0")],
        function,
    )
    view.add_function_object(function)
    return view, function


def test_a_large_local_function_named_like_a_probe_is_not_trusted():
    limit = bn_adapter.MAX_RUNTIME_ROUTINE_BYTES
    view, function = _caller_of("__chkstk", limit + 1)
    result = bn_adapter.analyze_function(function, HiderEngine())
    assert result.analysis.hidden == frozenset(), "the call stays visible"
    assert any("__chkstk is a routine of this binary" in note for note in result.analysis.notes)
    report = bn_adapter.build_function_report(function, HiderEngine())
    assert report.hidden_count == 0 and any("__chkstk" in note for note in report.notes)
    view, function = _caller_of("__chkstk", limit)
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == {1}, "a routine-sized body is trusted"


def test_imports_and_unknown_targets_are_trusted_by_name():
    view, function = _caller_of("__chkstk", None)  # no function at the target: an import or extern
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == {1}
    view, function = _caller_of("__chkstk", 0x5000, symbol_kind=TT.ImportToken)  # only code symbols are looked up
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == {1}
    view, function = _caller_of("__chkstk", 0x5000)
    view.get_function_at = None  # a view without the lookup
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == {1}


def test_distrust_covers_every_name_only_family_and_tolerates_odd_sizes(monkeypatch):
    for name in ("__security_check_cookie", "_guard_check_icall", "_alloca_probe_16"):
        view, function = _caller_of(name, 0x10000)
        assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == frozenset(), name
    view, function = _caller_of("__stack_chk_fail", 0x10000)  # failure routines are not looked up
    assert bn_adapter.statements_from_hlil(function.hlil).code_targets == {}
    view, function = _caller_of("__chkstk", 0x5000)
    routine = view.get_function_at(0x140009000)
    for size in (None, True, -1, "big"):
        routine.total_bytes = size
        assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == {1}, size

    def broken(address):
        raise RuntimeError("database closed")

    view.get_function_at = broken
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == {1}


def test_code_targets_are_bounded():
    from hlil_builder import Builder

    builder = Builder()
    calls = []
    for number in range(bn_adapter.MAX_CODE_TARGETS + 5):
        name = "__chkstk@%d" % number  # decorated spellings of one routine name
        calls.append(builder.stmt(bn.HighLevelILOperation.HLIL_CALL, "%s()" % name, [name]))
    collected = bn_adapter.statements_from_hlil(builder.finish(calls))
    assert len(collected.code_targets) == bn_adapter.MAX_CODE_TARGETS
    assert bn_adapter.distrusted_routines(object(), {}) == frozenset()
    assert bn_adapter.distrusted_routines(object(), {"__chkstk": 1}) == frozenset()


def _caller_of_targets(calls, sizes):
    """A function making ``calls`` (``(name, target)`` pairs, each ``name(0x1000)``)
    with a local function of ``sizes[target]`` bytes at each target."""
    from hlil_builder import Builder

    view = bn.BinaryView(b"\x00" * 16, filename="C:/samples/sample.exe")
    for target, size in sizes.items():
        routine = bn.Function(view, target, "routine_%x" % target)
        routine.total_bytes = size
        view.add_function_object(routine)
    builder = Builder()
    nodes = [builder.stmt(bn.HighLevelILOperation.HLIL_CALL, "work(arg1)", ["work"])]
    for name, target in calls:
        call = builder.stmt(bn.HighLevelILOperation.HLIL_CALL, "%s(0x1000)" % name, [name])
        for token in call.tokens:
            if token.text == name:
                token.value = target
        nodes.append(call)
    nodes.append(builder.stmt(bn.HighLevelILOperation.HLIL_RET, "return 0"))
    function = bn.Function(view, 0x140001000, "caller")
    builder.finish(nodes, function)
    view.add_function_object(function)
    return view, function


def test_every_target_of_a_shared_name_is_measured():
    limit = bn_adapter.MAX_RUNTIME_ROUTINE_BYTES
    calls = [("__chkstk", 0x140009000), ("__chkstk", 0x14000A000)]
    view, function = _caller_of_targets(calls, {0x140009000: 0x20, 0x14000A000: limit + 1})
    assert bn_adapter.statements_from_hlil(function.hlil).code_targets == {"__chkstk": {0x140009000, 0x14000A000}}
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == frozenset()
    view, function = _caller_of_targets(calls, {0x140009000: 0x20, 0x14000A000: 0x30})
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == {1, 2}


def test_names_past_the_measuring_bound_are_not_trusted():
    count = bn_adapter.MAX_CODE_TARGETS
    calls = [("__chkstk@%d" % number, 0x140100000 + 0x100 * number) for number in range(count)]
    calls.append(("__chkstk@99", 0x140900000))  # one more name: never measured
    view, function = _caller_of_targets(calls, {target: 0x20 for _name, target in calls})
    collected = bn_adapter.statements_from_hlil(function.hlil)
    assert len(collected.code_targets) == count and collected.unmeasured_targets == {"__chkstk@99"}
    hidden = bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden
    assert len(calls) not in hidden and set(range(1, count + 1)) <= hidden


def test_address_budget_and_lookup_bound_fail_closed():
    # one name with more targets than the address budget: dropped and distrusted
    calls = [("__chkstk", 0x140100000 + 0x100 * number) for number in range(bn_adapter.MAX_CODE_ADDRESSES + 1)]
    view, function = _caller_of_targets(calls, {})
    collected = bn_adapter.statements_from_hlil(function.hlil)
    assert collected.code_targets == {} and collected.unmeasured_targets == {"__chkstk"}
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == frozenset()
    # distrusted_routines stops looking up after MAX_CODE_ADDRESSES and distrusts the rest
    routine = bn.Function(view, 0x140100000, "small")
    routine.total_bytes = 0x20
    view.add_function_object(routine)
    many = {"__chkstk@%d" % number: {0x140100000} for number in range(bn_adapter.MAX_CODE_ADDRESSES + 1)}
    assert bn_adapter.distrusted_routines(function.hlil, many, ["x"]) == {"x", "__chkstk@%d" % bn_adapter.MAX_CODE_ADDRESSES}


def test_too_many_unmeasured_names_hide_nothing(monkeypatch):
    monkeypatch.setattr(bn_adapter, "MAX_CODE_TARGETS", 1)
    monkeypatch.setattr(bn_adapter, "MAX_UNMEASURED_TARGETS", 1)
    calls = [("__chkstk@%d" % number, 0x140100000 + 0x100 * number) for number in range(3)]
    view, function = _caller_of_targets(calls, {})
    collected = bn_adapter.statements_from_hlil(function.hlil)
    assert collected.too_many_targets and not collected.truncated, "every statement was collected"
    result = bn_adapter.analyze_function(function, HiderEngine())
    assert result.analysis.hidden == frozenset() and not result.truncated
    # the skip names the real reason, not "more than N statements"
    assert result.analysis.skipped == SKIP_TOO_COMPLEX and result.plan.skipped == SKIP_TOO_COMPLEX


def test_large_unnamed_callees_are_not_matched_by_position():
    """``sub_...(cookie ^ frame)`` is taken as __security_check_cookie only when it is small."""
    from hlil_builder import Builder

    for size, expected in ((0x10000, frozenset()), (0x20, {0, 1})):
        view = bn.BinaryView(b"\x00" * 16, filename="C:/samples/sample.exe")
        view.view_type = "PE"
        routine = bn.Function(view, 0x140009000, "sub_140009000")
        routine.total_bytes = size
        view.add_function_object(routine)
        builder = Builder()
        setup = builder.stmt(
            bn.HighLevelILOperation.HLIL_VAR_INIT, "int64_t var_10 = __security_cookie ^ &var_58", ["__security_cookie"]
        )
        check = builder.stmt(bn.HighLevelILOperation.HLIL_CALL, "sub_140009000(var_10 ^ &var_58)", ["sub_140009000"])
        for token in check.tokens:
            if token.text == "sub_140009000":
                token.value = 0x140009000
        function = bn.Function(view, 0x140001000, "caller")
        function.platform = bn.Platform("windows-x86_64")
        builder.finish([setup, check, builder.stmt(bn.HighLevelILOperation.HLIL_RET, "return 0")], function)
        view.add_function_object(function)
        collected = bn_adapter.statements_from_hlil(function.hlil)
        assert collected.unnamed_targets == {"sub_140009000": {0x140009000}}
        hidden = bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden
        assert hidden == expected, size


def _cookie_check_after_unnamed_calls(count, check_size):
    """A stripped PE function: the cookie setup, ``count`` calls to distinct small
    ``sub_...`` functions, then the unnamed cookie check ``sub_140009000(var_10 ^ &var_58)``
    into a function of ``check_size`` bytes."""
    from hlil_builder import Builder

    view = bn.BinaryView(b"\x00" * 16, filename="C:/samples/sample.exe")
    view.view_type = "PE"
    builder = Builder()

    def call(text, name, address, size):
        routine = bn.Function(view, address, name)
        routine.total_bytes = size
        view.add_function_object(routine)
        node = builder.stmt(bn.HighLevelILOperation.HLIL_CALL, text, [name])
        for token in node.tokens:
            if token.text == name:
                token.value = address
        return node

    nodes = [
        builder.stmt(bn.HighLevelILOperation.HLIL_VAR_INIT, "int64_t var_10 = __security_cookie ^ &var_58", ["__security_cookie"])
    ]
    for number in range(count):
        address = 0x140100000 + 0x100 * number
        nodes.append(call("sub_%x()" % address, "sub_%x" % address, address, 0x20))
    nodes.append(call("sub_140009000(var_10 ^ &var_58)", "sub_140009000", 0x140009000, check_size))
    nodes.append(builder.stmt(bn.HighLevelILOperation.HLIL_RET, "return 0"))
    function = bn.Function(view, 0x140001000, "caller")
    function.platform = bn.Platform("windows-x86_64")
    builder.finish(nodes, function)
    view.add_function_object(function)
    return function


def test_unnamed_check_after_many_unnamed_calls_is_still_hidden():
    """More distinct ``sub_`` callees than are measured never stop the cookie check being hidden."""
    count = bn_adapter.MAX_CODE_TARGETS + 6
    function = _cookie_check_after_unnamed_calls(count, 0x20)
    collected = bn_adapter.statements_from_hlil(function.hlil)
    assert len(collected.unnamed_targets) == bn_adapter.MAX_CODE_TARGETS
    assert collected.unmeasured_targets == frozenset() and not collected.too_many_targets
    result = bn_adapter.analyze_function(function, HiderEngine())
    assert result.analysis.hidden == {0, count + 1} and not result.analysis.skipped
    # within the bound a large unnamed check target is still measured and kept visible
    function = _cookie_check_after_unnamed_calls(3, 0x10000)
    assert bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden == frozenset()


def test_unnamed_callees_do_not_use_up_the_runtime_name_bounds():
    limit = bn_adapter.MAX_RUNTIME_ROUTINE_BYTES
    targets = [0x140100000 + 0x100 * number for number in range(2 * bn_adapter.MAX_CODE_ADDRESSES)]
    calls = [("sub_%x" % target, target) for target in targets]
    for chkstk_size, hidden in ((limit + 1, False), (0x20, True)):
        sizes = {target: 0x20 for target in targets}
        sizes[0x140900000] = chkstk_size
        view, function = _caller_of_targets(calls + [("__chkstk", 0x140900000)], sizes)
        collected = bn_adapter.statements_from_hlil(function.hlil)
        assert collected.code_targets == {"__chkstk": {0x140900000}} and collected.unmeasured_targets == frozenset()
        assert (len(calls) + 1 in bn_adapter.analyze_function(function, HiderEngine()).analysis.hidden) is hidden


def test_unnamed_targets_past_the_lookup_bound_stay_trusted(monkeypatch):
    view, function = _caller_of_targets([("sub_140100000", 0x140100000)], {0x140100000: 0x10000})
    many = {"sub_%x" % number: {0x140100000} for number in range(bn_adapter.MAX_CODE_ADDRESSES + 1)}
    distrusted = bn_adapter.distrusted_routines(function.hlil, {}, (), many)
    assert len(distrusted) == bn_adapter.MAX_CODE_ADDRESSES, "every measured one is large; the rest are not looked up"
    assert "sub_%x" % bn_adapter.MAX_CODE_ADDRESSES not in distrusted
    # one default name with more targets than its address budget keeps the targets it has
    monkeypatch.setattr(bn_adapter, "MAX_CODE_ADDRESSES", 2)
    targets = bn_adapter.CodeTargets()
    for address in (1, 2, 3):
        targets.add("sub_401000", address)
    assert targets.unnamed == {"sub_401000": {1, 2}} and targets.unmeasured == set()
