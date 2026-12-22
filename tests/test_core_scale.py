"""Large and adversarial functions: memory and work stay proportional to the function.

The work bounds (``ctx.work``) catch algorithmic regressions by default; the
loose timing bounds (30 s) and the wall-clock benchmarks at the end run
only with ``BOILERPLATE_HIDER_PERF=1``.  The
property tests compare the faster passes with the straightforward
implementations they replaced, so the results are known to be unchanged.
"""

from __future__ import annotations

import os
import random
import time
import tracemalloc
from bisect import bisect_left

import pytest

import vectors
from conftest import statements
from boilerplate_hider.core.context import WORK_BASE, WORK_PER_STATEMENT, FunctionContext
from boilerplate_hider.core.engine import HiderEngine
from boilerplate_hider.core.errors import LimitExceeded
from boilerplate_hider.core.models import Statement
from boilerplate_hider.core.recognizers import (
    ALL_PATTERNS,
    GccStackProtectorRecognizer,
    MsvcGsRecognizer,
    _accepted_ifs,
    all_recognizers,
)
from boilerplate_hider.core.syntax import side_effect_free

PERF = os.environ.get("BOILERPLATE_HIDER_PERF") == "1"
LIMIT = 30  # seconds; only an algorithmic regression gets near it
MB = 1 << 20
GUARD = ("__stack_chk_guard",)
FAIL = ("__stack_chk_fail",)
COOKIE = ("__security_cookie",)


def peak_memory(function):
    """``(result, peak bytes allocated while it ran)``."""
    tracemalloc.start()
    try:
        result = function()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def roles(proposals):
    return {role: positions for role, positions, _hidden in proposals}


# --------------------------------------------------------------------------
# shapes
# --------------------------------------------------------------------------
def gcc_many_checks(count):
    """``count`` canary copies, then ``count`` checks of them (each with its own failure call)."""
    rows = [(0, "HLIL_VAR_INIT", "int64_t g%d = __stack_chk_guard" % i, GUARD) for i in range(count)]
    for i in range(count):
        rows += [
            (0, "HLIL_IF", "if (g%d != __stack_chk_guard)" % i, GUARD),
            (1, "HLIL_CALL", "__stack_chk_fail()", FAIL),
            (1, "HLIL_NORET", "noreturn", ()),
        ]
    rows.append((0, "HLIL_RET", "return 0", ()))
    return statements(rows)


def msvc_many_checks(count):
    rows = [(0, "HLIL_VAR_INIT", "uint64_t c%d = __security_cookie ^ &var_88" % i, COOKIE) for i in range(count)]
    for i in range(count):
        rows += [
            (0, "HLIL_IF", "if (c%d != __security_cookie)" % i, COOKIE),
            (1, "HLIL_CALL", "__report_gsfailure(0)", ("__report_gsfailure",)),
            (1, "HLIL_NORET", "noreturn", ()),
        ]
    rows.append((0, "HLIL_RET", "return 0", ()))
    return statements(rows)


def overwritten_loads(count):
    """``count`` hidden canary loads into ``x``, one overwrite, then ``count`` visible reads of ``x``."""
    rows = [(0, "HLIL_ASSIGN", "x = __stack_chk_guard", GUARD)] * count
    rows += [(0, "HLIL_ASSIGN", "x = 0", ())] + [(0, "HLIL_CALL", "use(x)", ())] * count + [(0, "HLIL_RET", "return 0", ())]
    return statements(rows)


def nested_checks(depth, copies=1):
    """``copies`` chains of ``depth`` nested canary checks around one failure call."""
    rows = [(0, "HLIL_VAR_INIT", "int64_t c = __stack_chk_guard", GUARD)]
    for _ in range(copies):
        rows += [(level, "HLIL_IF", "if (c != __stack_chk_guard)", GUARD) for level in range(depth)]
        rows += [(depth, "HLIL_CALL", "__stack_chk_fail()", FAIL), (depth, "HLIL_NORET", "noreturn", ())]
    rows.append((0, "HLIL_RET", "return 0", ()))
    return statements(rows)


def labels_in_a_row(count):
    """A probe call, then ``count`` labels in a row: every label's run reaches the end."""
    rows = [(0, "HLIL_CALL", "__chkstk()", ("__chkstk",))]
    rows += [(0, "HLIL_LABEL", "label_%d:" % i, ()) for i in range(count)]
    rows.append((0, "HLIL_RET", "return 0", ()))
    return statements(rows)


# --------------------------------------------------------------------------
# memory of the per-if canary snapshots
# --------------------------------------------------------------------------
def test_gcc_check_snapshots_stay_small():
    stmts = gcc_many_checks(2000)
    assert len(stmts) == 8001
    (proposals, _unwrap, _notes), peak = peak_memory(lambda: GccStackProtectorRecognizer().propose_detailed(FunctionContext(stmts)))
    assert peak < 32 * MB, "%.1f MB" % (peak / MB)
    found = roles(proposals)
    assert len(found["canary load"]) == 2000 and len(found["canary check"]) == 2000
    assert len(found["failure call"]) == 4000


def test_msvc_check_snapshots_stay_small():
    stmts = msvc_many_checks(2000)
    assert len(stmts) == 8001
    (proposals, _unwrap, _notes), peak = peak_memory(lambda: MsvcGsRecognizer().propose_detailed(FunctionContext(stmts)))
    assert peak < 32 * MB, "%.1f MB" % (peak / MB)
    found = roles(proposals)
    assert len(found["cookie setup"]) == 2000 and len(found["failure path"]) == 6000


# --------------------------------------------------------------------------
# time of the reaching check and of deep nesting
# --------------------------------------------------------------------------
def test_many_hidden_definitions_and_visible_reads():
    stmts = overwritten_loads(10000)
    started = time.monotonic()
    ctx = HiderEngine().prepare(stmts)
    analysis = HiderEngine().analyze_context(ctx)
    if PERF:
        assert time.monotonic() - started < LIMIT
    assert analysis.hidden == frozenset(range(10000)), "every load is overwritten before the reads"
    assert 0 < ctx.work < ctx.max_work // 10


def test_deeply_nested_canary_checks():
    stmts = nested_checks(6000)
    started = time.monotonic()
    ctx = HiderEngine().prepare(stmts)
    analysis = HiderEngine().analyze_context(ctx)
    if PERF:
        assert time.monotonic() - started < LIMIT
    assert analysis.hidden == frozenset(range(len(stmts) - 1)), "everything but the return"
    assert 0 < ctx.work < ctx.max_work // 10


# --------------------------------------------------------------------------
# work budget
# --------------------------------------------------------------------------
def test_work_budget_stops_adversarial_functions():
    stmts = labels_in_a_row(4000)
    ctx = HiderEngine().prepare(stmts)
    assert ctx.max_work == WORK_BASE + WORK_PER_STATEMENT * len(stmts)
    started = time.monotonic()
    with pytest.raises(LimitExceeded, match="too complex to analyse"):
        HiderEngine().analyze_context(ctx)
    if PERF:
        assert time.monotonic() - started < LIMIT
    assert ctx.work > ctx.max_work
    assert HiderEngine().analyze(labels_in_a_row(100)) == {0}, "the same shape at a normal size is analysed"


def nested_reveal_chain(chain, leaves):
    """``a = y_1`` with ``y_i = y_(i+1)`` nested ``chain`` levels deep, ``leaves`` hidden leaves, one visible leaf.

    Each revealed ``y_i`` lies inside the previous one, so every reveal looks
    at almost the same hidden body again.
    """
    rows = [(0, "HLIL_ASSIGN", "a = y_1")]
    rows += [(i, "HLIL_ASSIGN", "y_%d = y_%d" % (i, i + 1)) for i in range(1, chain + 1)]
    rows += [(chain + 1, "HLIL_CALL", "f()")] * leaves
    rows.append((chain + 1, "HLIL_CALL", "g()"))
    return statements(rows)


def test_empty_block_scans_are_charged_to_the_work_budget():
    chain, leaves = 300, 3000
    ctx = FunctionContext(nested_reveal_chain(chain, leaves))
    hidden = set(range(1, ctx.n - 1))
    kept, reasons = ctx.enforce_detailed(hidden)
    assert set(range(1, chain + 1)) <= set(reasons), "the whole chain is revealed"
    assert kept == frozenset(range(chain + 1, ctx.n - 1)), "the leaves stay hidden"
    assert ctx.work >= chain * leaves, "each body scan is charged"
    ctx.reset_work()
    ctx.max_work = chain * leaves // 2
    with pytest.raises(LimitExceeded, match="too complex to analyse"):
        ctx.enforce_detailed(hidden)


def test_unwrap_rescans_are_charged_to_the_work_budget():
    stmts = statements([
        (0, "HLIL_IF", "if (c == __stack_chk_guard)", GUARD),
        (1, "HLIL_CALL", "f()"),
        (1, "HLIL_RET", "return 0"),
        (0, "HLIL_RET", "return 1"),
    ])
    ctx = FunctionContext(stmts)
    kept, reasons = ctx.enforce_detailed({0, 1, 2}, unwrap={0})
    assert reasons.get(0) == "the branch it guards would be hidden too" and 0 not in kept
    used = ctx.work
    ctx.reset_work()
    ctx.max_work = used - 1
    with pytest.raises(LimitExceeded):
        ctx.enforce_detailed({0, 1, 2}, unwrap={0})


def test_every_analysis_gets_a_fresh_budget():
    ctx = HiderEngine().prepare(labels_in_a_row(200))
    first = HiderEngine().analyze_context(ctx)
    used = ctx.work
    assert used > 0
    ctx.max_work = used + used // 2  # enough for one analysis, not for two
    assert HiderEngine().analyze_context(ctx) == first
    assert ctx.work == used, "the work of one analysis is deterministic"
    ctx.max_work = used - 1
    with pytest.raises(LimitExceeded):
        HiderEngine().analyze_context(ctx)


@pytest.mark.parametrize("vector", vectors.ALL_VECTORS, ids=lambda v: v.name)
def test_known_vectors_use_little_of_the_budget(vector):
    ctx = HiderEngine().prepare(statements(vector.rows))
    HiderEngine(all_recognizers(), enabled=ALL_PATTERNS).analyze_context(ctx, vector.function_name)
    assert 0 <= ctx.work < ctx.max_work // 10


# --------------------------------------------------------------------------
# the faster passes against the implementations they replaced
# --------------------------------------------------------------------------
_BRANCHES = frozenset({"if", "else", "case", "default", "switch"})


def reference_children(ctx, position):
    if position < 0:
        return [item for item in range(ctx.n) if ctx.parent(item) == -1]
    return [item for item in ctx.nested(position) if ctx.parent(item) == position]


def reference_reaching(ctx, position, name, candidates):
    kill = ctx.dominating_kill(position, name)
    if kill < 0:
        return None
    regions = [(kill + 1, position)]
    node = position
    while node > kill:
        if ctx.end(node) > node + 1 and ctx.shape(node).form not in _BRANCHES:
            regions.append((node, ctx._loop_end(node)))
        node = ctx.parent(node)

    def inside(item):
        return any(low <= item < high for low, high in regions)

    labels, wild = ctx._jump_data()
    for low, high in regions:
        at = bisect_left(labels, low)
        while at < len(labels) and labels[at] < high:
            label = ctx.shape(labels[at]).label
            if wild or not all(inside(goto) for goto in ctx.gotos_to(label)):
                return None
            at += 1
    return {item for item in candidates if item == kill or inside(item)}


def reference_enclosing_ifs(ctx, candidates):
    accepted = set(candidates)
    found = set()
    for position in range(ctx.n - 1, -1, -1):
        shape = ctx.shape(position)
        if shape.form != "if" or position in accepted:
            continue
        body = ctx.nested(position)
        if len(body) == 0 or ctx.has_else(position) or not side_effect_free(shape.expr):
            continue
        if all(member in accepted for member in body):
            found.add(position)
            accepted.add(position)
    return found


def reference_accepted_ifs(ctx, members, accepts):
    found = set()
    for position in sorted(reference_enclosing_ifs(ctx, members)):
        if accepts(position):
            found.add(position)
            found.update(ctx.nested(position))
    return found


def reference_guard_folds(ctx, accepts, failure):
    hidden = set()
    unwrapped = set()
    for position in range(ctx.n):
        shape = ctx.shape(position)
        if shape.form != "if" or not side_effect_free(shape.expr) or not accepts(position):
            continue
        body = list(ctx.nested(position))
        if not body:
            continue
        body_failure = all(member in failure for member in body)
        other = ctx.else_of(position)
        if other < 0:
            if body_failure or ctx.falls_through(position):
                continue
            run = ctx.following_run(position)
            if run and all(member in failure for member in run) and ctx.ends_in(run, failure):
                hidden.add(position)
                hidden.update(run)
                unwrapped.add(position)
            continue
        other_body = list(ctx.nested(other))
        if not other_body:
            continue
        other_failure = all(member in failure for member in other_body)
        if other_failure and not body_failure and ctx.ends_in(reference_children(ctx, other), failure):
            hidden.update((position, other))
            hidden.update(other_body)
            unwrapped.add(position)
        elif body_failure and not other_failure and ctx.ends_in(reference_children(ctx, position), failure):
            hidden.update((position, other))
            hidden.update(body)
            unwrapped.add(other)
    return hidden, unwrapped


_SIMPLE = [
    ("HLIL_VAR_INIT", "int64_t c = __stack_chk_guard"),
    ("HLIL_VAR_INIT", "int64_t rax = *(fsbase + 0x28)"),
    ("HLIL_ASSIGN", "{v} = rax"),
    ("HLIL_ASSIGN", "{v} = f()"),
    ("HLIL_ASSIGN", "{v} ^= {w}"),
    ("HLIL_ASSIGN_UNPACK", "{v}, {w} = g()"),
    ("HLIL_VAR_DECLARE", "int64_t {v}"),
    ("HLIL_CALL", "use({v})"),
    ("HLIL_CALL", "__stack_chk_fail()"),
    ("HLIL_CALL", "__chkstk()"),
    ("HLIL_NORET", "noreturn"),
    ("HLIL_RET", "return {v}"),
    ("HLIL_TAILCALL", "return __stack_chk_fail() __tailcall"),
    ("HLIL_BREAK", "break"),
    ("HLIL_GOTO", "goto label_{n}"),
    ("HLIL_LABEL", "label_{n}:"),
    ("HLIL_JUMP", "jump({v})"),
]
_CONDITIONS = ["c != __stack_chk_guard", "c == __stack_chk_guard", "rax != *(fsbase + 0x28)", "{v} == 0", "f({v})"]


def random_program(rng, budget):
    """A structured statement list with canary checks, failure calls, loops, labels and jumps."""
    rows = []

    def block(depth, size):
        for _ in range(size):
            if len(rows) >= budget:
                return
            roll = rng.random()
            v, w = rng.choice("abc"), rng.choice("abc")
            if roll < 0.2 and depth < 5:
                rows.append((depth, "HLIL_IF", "if (%s)" % rng.choice(_CONDITIONS).format(v=v)))
                block(depth + 1, rng.randrange(1, 4))
                if rng.random() < 0.4:
                    rows.append((depth, "else", "else"))
                    block(depth + 1, rng.randrange(1, 4))
            elif roll < 0.25 and depth < 5:
                rows.append((depth, "HLIL_WHILE", "while (%s != 0)" % v))
                block(depth + 1, rng.randrange(1, 3))
            elif roll < 0.28 and depth < 5:
                rows.append((depth, "HLIL_DO_WHILE", "do"))
                block(depth + 1, rng.randrange(1, 3))
                rows.append((depth, "do_while_end", "while (%s != 0)" % v))
            elif roll < 0.31 and depth < 5:
                rows.append((depth, "HLIL_SWITCH", "switch (%s)" % v))
                for case in range(rng.randrange(1, 3)):
                    rows.append((depth + 1, "HLIL_CASE", "case %d:" % case))
                    block(depth + 2, rng.randrange(1, 3))
            else:
                kind, text = rng.choice(_SIMPLE)
                rows.append((depth, kind, text.format(v=v, w=w, n=rng.randrange(3))))

    block(0, budget)
    return [Statement(i, text, kind, [], depth) for i, (depth, kind, text) in enumerate(rows)]


def test_faster_passes_agree_with_the_reference_implementations():
    rng = random.Random(20261211)
    checked_reaching = 0
    for _ in range(2000):
        ctx = FunctionContext(random_program(rng, rng.randrange(1, 40)))
        for position in range(-1, ctx.n):
            assert ctx.children(position) == reference_children(ctx, position), position
        for position in range(ctx.n):
            for name in sorted(ctx.reads(position) or ()):
                candidates = [q for q in ctx.definitions(name) if rng.random() < 0.8]
                expected = reference_reaching(ctx, position, name, candidates)
                assert ctx.reaching(position, name, candidates) == expected, (position, name)
                checked_reaching += expected is not None
        members = {p for p in range(ctx.n) if rng.random() < 0.6}
        assert ctx.enclosing_ifs(members) == reference_enclosing_ifs(ctx, members)
        accepted = {p for p in range(ctx.n) if rng.random() < 0.7}
        assert _accepted_ifs(ctx, members, accepted.__contains__) == reference_accepted_ifs(ctx, members, accepted.__contains__)
        failure = {p for p in range(ctx.n) if rng.random() < 0.6}
        assert ctx.guard_folds(accepted.__contains__, failure) == reference_guard_folds(ctx, accepted.__contains__, failure)
    assert checked_reaching > 1000, "the generator produces reads with a dominating overwrite"


# --------------------------------------------------------------------------
# wall-clock benchmarks (opt-in)
# --------------------------------------------------------------------------
@pytest.mark.skipif(not PERF, reason="wall-clock benchmark; set BOILERPLATE_HIDER_PERF=1")
@pytest.mark.parametrize(
    "shape",
    [
        lambda: overwritten_loads(9999),
        lambda: nested_checks(9998, copies=2),
        lambda: gcc_many_checks(5000),
        lambda: msvc_many_checks(5000),
    ],
    ids=["overwritten loads", "nested checks", "gcc checks", "msvc checks"],
)
def test_benchmark_20000_statements(shape):
    stmts = shape()
    assert len(stmts) >= 20000
    started = time.perf_counter()
    HiderEngine().analyze_detailed(stmts)
    elapsed = time.perf_counter() - started
    assert elapsed < 5, "%.2f s for %d statements" % (elapsed, len(stmts))
