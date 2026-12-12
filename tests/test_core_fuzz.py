"""Seeded fuzzing of every parser and of the analysis pipeline.

Each test runs at least 2000 iterations from ``random.Random(42)`` (or a
fixed derivative), so failures are reproducible.  Besides "no exception
other than ParseError", the analysis tests check the consistency rules
with an independent implementation.
"""

from __future__ import annotations

import json
import random
import string

import pytest

import vectors
from boilerplate_hider.core.bytereader import ByteReader
from boilerplate_hider.core.context import FunctionContext
from boilerplate_hider.core.engine import Analysis, HiderEngine
from boilerplate_hider.core.errors import ParseError
from boilerplate_hider.core.jsonio import loads_bounded
from boilerplate_hider.core.lexer import Token, tokenize
from boilerplate_hider.core.models import MatchResult, Statement, normalize_kind
from boilerplate_hider.core.names import canonical, normalize_symbol, PROBE_SYMBOLS
from boilerplate_hider.core.recognizers import builtin_recognizers
from boilerplate_hider.core.report import (
    FunctionReport,
    ReportItem,
    ScanReport,
    function_report,
    render_function_markdown,
    render_listing,
    render_scan_markdown,
    scan_from_json,
    scan_to_json,
)
from boilerplate_hider.core.syntax import FORMS, TERMINATOR_FORMS, parse_statement

ITERATIONS = 2000
SEED = 42

ALPHABET = (
    string.ascii_letters + string.digits + "_$@?:.;,()[]{}<>=!&|^~+-*/%'\"\\ \t\n"
    + "\x00\x7fé€퟿"
)
FRAGMENTS = [
    "__security_cookie", "__security_check_cookie", "@__security_check_cookie@4", "^", "&var_88", "rax_1",
    "__stack_chk_fail", "__stack_chk_guard", "*(fsbase + 0x28)", "*(gsbase + 0x14)", "fs:0x28", "fs:[0x28]",
    "_guard_check_icall", "__guard_dispatch_icall_fptr", "__chkstk", "_alloca_probe_16", "noreturn", "if (",
    ")", "else", "return", "__tailcall", "zx.q(", "modu.dp.d(", "u>=", "s<", "var_48:4", "cond:0_1", "= ",
    " = ", "(", "{", "}", "[", "]", ",", "/*", "*/", "//", '"', "'", "ref ", "sizeof", "struct X {", "->",
    ".b", "::", "?", ":", "0x", "1e", "while (", "do", "goto label_1", "label_1:", ".refptr.", "int64_t ",
    "void ", "*", "&", "++", "--",
]
KINDS = [
    "", "HLIL_VAR_INIT", "HLIL_VAR_DECLARE", "HLIL_ASSIGN", "HLIL_CALL", "HLIL_IF", "else", "HLIL_RET",
    "HLIL_NORET", "HLIL_WHILE", "HLIL_DO_WHILE", "do_while_end", "HLIL_GOTO", "HLIL_LABEL", "HLIL_TAILCALL",
    "default", "HLIL_SWITCH", "HLIL_CASE", "HLIL_BREAK",
]
POOL = sorted({row[2] for vector in vectors.ALL_VECTORS for row in vector.rows})


def random_text(rng: random.Random, limit: int = 80) -> str:
    if rng.random() < 0.5:
        return "".join(rng.choice(ALPHABET) for _ in range(rng.randrange(limit)))
    return "".join(rng.choice(FRAGMENTS) + rng.choice(["", " ", "  "]) for _ in range(rng.randrange(12)))


def mutate(rng: random.Random, text: str) -> str:
    chars = list(text)
    for _ in range(rng.randrange(1, 4)):
        roll = rng.random()
        if roll < 0.3 and chars:
            del chars[rng.randrange(len(chars))]
        elif roll < 0.6:
            chars.insert(rng.randrange(len(chars) + 1), rng.choice(ALPHABET))
        elif roll < 0.8 and chars:
            chars[rng.randrange(len(chars))] = rng.choice(ALPHABET)
        else:
            position = rng.randrange(len(chars) + 1)
            chars[position:position] = list(rng.choice(FRAGMENTS))
    return "".join(chars)


def random_statements(rng: random.Random, size: int):
    statements = []
    depth = 0
    indices = rng.sample(range(size * 3 + 1), size) if rng.random() < 0.3 else list(range(size))
    for position in range(size):
        roll = rng.random()
        if roll < 0.55:
            text = rng.choice(POOL)
        elif roll < 0.8:
            text = mutate(rng, rng.choice(POOL))
        else:
            text = random_text(rng)
        if rng.random() < 0.4:
            depth = max(0, depth + rng.choice((-2, -1, 1, 1, 2)))
        if rng.random() < 0.05:
            depth = rng.randrange(0, 6)
        refs = [rng.choice(FRAGMENTS)] if rng.random() < 0.2 else []
        statements.append(Statement(indices[position], text, rng.choice(KINDS), refs, depth))
    return statements


_BRANCHES = frozenset({"if", "else", "case", "default", "switch"})


def oracle_successors(ctx: FunctionContext, position: int):
    """Over-approximated control-flow successors of a statement (-1 is the function exit).

    Built from the nesting alone: a compound statement may enter its body or
    skip it, every statement may fall through to its next sibling, the end of
    a body continues after its owner, and a body that is not an if/else/case/
    switch body may also jump back to its header (a loop).  Gotos jump to
    their labels; a goto without a label or a ``jump(...)`` may reach any label.

    An ``if`` with its ``else`` runs exactly one of the two branches: the
    ``if`` enters its body (or, with an empty body, continues after the
    ``else``) or goes to the ``else``; the ``else`` enters its body (an empty
    one continues after it); and the end of the ``if`` body continues after
    the ``else``.
    """
    found = set()
    shape = ctx.shape(position)
    pair_else = ctx.else_of(position)
    before = ctx.previous_sibling(position) if shape.form == "else" else -1
    paired = before >= 0 and ctx.else_of(before) == position
    has_body = ctx.end(position) > position + 1
    if has_body:
        found.add(position + 1)
    if shape.form == "goto":
        if shape.label:
            found.update(ctx.label_positions(shape.label))
        else:
            found.update(q for q in range(ctx.n) if ctx.shape(q).form == "label")
    if normalize_kind(ctx.statements[position].kind) == "jump" or (
        shape.form == "expr" and type(shape.expr).__name__ == "Call" and getattr(shape.expr.func, "text", "") == "jump"
    ):
        found.update(q for q in range(ctx.n) if ctx.shape(q).form == "label")

    def after(node: int) -> set:
        """Where control goes when it leaves ``node`` at its end."""
        out = set()
        while True:
            sibling = ctx.next_sibling(node)
            if sibling >= 0:
                if ctx.else_of(node) == sibling:
                    node = sibling  # the end of an if branch skips its else
                    continue
                out.add(sibling)
                break
            owner = ctx.parent(node)
            if owner < 0:
                out.add(-1)
                break
            if ctx.shape(owner).form not in _BRANCHES:
                out.add(owner)  # back edge of a loop
            node = owner
        return out

    if pair_else >= 0:
        found.add(pair_else)  # the condition is false
        if not has_body:
            found |= after(position)  # true with an empty body: on after the else
    elif not (paired and has_body):
        found |= after(position)
    if shape.form == "do_while_end":
        previous = ctx.previous_sibling(position)
        if previous >= 0:
            found.add(previous)
    return found


def oracle_kills(ctx: FunctionContext, position: int, name: str) -> bool:
    shape = ctx.shape(position)
    if shape.op != "=" or name not in shape.writes:
        return False
    return shape.form == "unpack" or (shape.form in ("assign", "var_init") and shape.dest == name)


def oracle_reaches(ctx: FunctionContext, definition: int, use: int, name: str) -> bool:
    """Is there a path from ``definition`` to ``use`` on which ``name`` is not overwritten?"""
    seen = set()
    work = list(oracle_successors(ctx, definition))
    while work:
        node = work.pop()
        if node < 0 or node in seen:
            continue
        seen.add(node)
        if node == use:
            return True
        if oracle_kills(ctx, node, name):
            continue
        work.extend(oracle_successors(ctx, node))
    return False


def assert_consistent(ctx: FunctionContext, hidden_positions, unwrapped_positions=()) -> None:
    """Independent check of the consistency rules documented in core.context."""
    hidden = set(hidden_positions)
    unwrapped = set(unwrapped_positions)
    assert hidden <= set(range(ctx.n))
    assert unwrapped <= hidden, "an unwrapped guard is a hidden statement"
    if hidden:
        top = [p for p in range(ctx.n) if ctx.parent(p) == -1]
        assert not all(p in hidden for p in top) or any(p in unwrapped for p in top), "function body emptied"
    for p in range(ctx.n):
        for member in ctx.group(p):
            assert (member in hidden) == (p in hidden), ("group", p, member)
        nested = ctx.nested(p)
        if p in unwrapped:
            assert any(q not in hidden for q in nested), ("unwrapped guard without a visible branch", p)
            assert ctx.shape(p).form in ("if", "else"), ("only an if or its else is unwrapped", p)
        elif p in hidden:
            # a visible statement in here is only allowed inside an unwrapped guard's branch
            for q in nested:
                if q not in hidden:
                    owner = ctx.parent(q)
                    while owner > p and owner not in unwrapped:
                        owner = ctx.parent(owner)
                    assert owner > p and owner in unwrapped, ("hidden container with visible body", p, q)
        elif len(nested):
            assert any(q not in hidden for q in nested), ("visible container with empty body", p)
        if p in hidden:
            continue
        reads = ctx.reads(p)
        if reads is None:
            assert not any(ctx.writes(q) for q in hidden), ("opaque reader", p)
        else:
            for name in reads:
                for q in ctx.definitions(name):
                    if q not in hidden:
                        continue
                    assert ctx.shape(q).form != "declare", ("hidden declaration of a read variable", name, p, q)
                    assert not oracle_reaches(ctx, q, p, name), ("hidden definition reaches a visible read", name, p, q)
        for name in ctx.writes(p):
            for q in ctx.declarations(name):
                assert q not in hidden, ("hidden declaration of visible write", name, p, q)
        shape = ctx.shape(p)
        if shape.form == "goto" and shape.label:
            for q in ctx.label_positions(shape.label):
                assert q not in hidden, ("visible goto to a hidden label", p, q)
        if shape.form == "label":
            run = ctx.following_run(p)
            if run and ctx.shape(run[-1]).form in TERMINATOR_FORMS:
                assert not all(q in hidden for q in run), ("visible label before a hidden failure", p)


# --------------------------------------------------------------------------
# lexer and parser
# --------------------------------------------------------------------------
def test_fuzz_tokenize():
    rng = random.Random(SEED)
    for _ in range(ITERATIONS):
        text = random_text(rng, 120) if rng.random() < 0.7 else mutate(rng, rng.choice(POOL))
        tokens = tokenize(text)
        assert isinstance(tokens, tuple)
        last = -1
        for token in tokens:
            assert isinstance(token, Token) and token.text and token.pos > last
            assert text[token.pos:token.pos + len(token.text)] == token.text
            last = token.pos


def test_fuzz_parse_statement():
    rng = random.Random(SEED + 1)
    for _ in range(ITERATIONS * 2):
        text = random_text(rng, 120) if rng.random() < 0.5 else mutate(rng, rng.choice(POOL))
        kind = rng.choice(KINDS)
        try:
            shape = parse_statement(text, kind)
        except ParseError:
            continue  # nesting limits
        assert shape.form in FORMS
        assert shape.reads is None or isinstance(shape.reads, frozenset)
        assert isinstance(shape.writes, frozenset)
        assert all(isinstance(name, str) and name for name in shape.writes)


def test_fuzz_parse_deep_nesting_never_escapes():
    rng = random.Random(SEED + 2)
    for _ in range(ITERATIONS):
        depth = rng.randrange(1, 400)
        opener, closer = rng.choice([("(", ")"), ("f(", ")"), ("[", "]"), ("*(", ")"), ("!", ""), ("- ", ""), ("{", "}")])
        text = opener * depth + "x" + closer * rng.randrange(depth + 1)
        try:
            parse_statement(text)
        except ParseError:
            pass


def test_fuzz_names():
    rng = random.Random(SEED + 3)
    for _ in range(ITERATIONS):
        name = random_text(rng, 40) if rng.random() < 0.6 else mutate(rng, rng.choice(FRAGMENTS))
        core, reserved = normalize_symbol(name)
        assert isinstance(core, str) and isinstance(reserved, bool)
        result = canonical(name, PROBE_SYMBOLS)
        assert result is None or result in PROBE_SYMBOLS


def test_fuzz_normalize_kind():
    rng = random.Random(SEED + 4)
    for _ in range(ITERATIONS):
        kind = random_text(rng, 30) if rng.random() < 0.5 else mutate(rng, rng.choice(KINDS))
        try:
            normalized = normalize_kind(kind)
        except ParseError:
            continue
        assert normalized == normalize_kind(normalized)


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def test_fuzz_enforce_satisfies_the_rules():
    rng = random.Random(SEED + 5)
    for _ in range(ITERATIONS):
        statements = random_statements(rng, rng.randrange(0, 18))
        ctx = FunctionContext(statements)
        wanted = {p for p in range(ctx.n) if rng.random() < 0.5}
        kept = ctx.enforce(wanted)
        assert kept <= wanted
        assert_consistent(ctx, kept)
        assert ctx.enforce(kept) == kept, "enforce is idempotent"


_FLOW_SIMPLE = [
    ("HLIL_ASSIGN", "{v} = f()"),
    ("HLIL_VAR_INIT", "int64_t {v} = {w}"),
    ("HLIL_ASSIGN", "{v} = {w} + 1"),
    ("HLIL_ASSIGN", "{v} ^= {w}"),
    ("HLIL_ASSIGN", "{v}:4 = {w}"),
    ("HLIL_ASSIGN_UNPACK", "{v}, {w} = g()"),
    ("HLIL_CALL", "use({v})"),
    ("HLIL_CALL", "{v}++"),
    ("HLIL_RET", "return {v}"),
    ("HLIL_BREAK", "break"),
    ("HLIL_GOTO", "goto label_{n}"),
    ("HLIL_LABEL", "label_{n}:"),
    ("HLIL_JUMP", "jump({v})"),
    ("HLIL_VAR_DECLARE", "int64_t {v}"),
]


def random_flow(rng: random.Random, budget: int):
    """A structured statement list over the variables a, b and c (rows of (depth, kind, text))."""
    rows = []

    def block(depth: int, size: int) -> None:
        for _ in range(size):
            if len(rows) >= budget:
                return
            roll = rng.random()
            v, w = rng.choice("abc"), rng.choice("abc")
            if roll < 0.12 and depth < 4:
                rows.append((depth, "HLIL_IF", "if (%s == 0)" % v))
                block(depth + 1, rng.randrange(1, 4))
                if rng.random() < 0.5:
                    rows.append((depth, "else", "else"))
                    block(depth + 1, rng.randrange(1, 4))
            elif roll < 0.2 and depth < 4:
                rows.append((depth, "HLIL_WHILE", "while (%s != 0)" % v))
                block(depth + 1, rng.randrange(1, 4))
            elif roll < 0.26 and depth < 4:
                rows.append((depth, "HLIL_DO_WHILE", "do"))
                block(depth + 1, rng.randrange(1, 4))
                rows.append((depth, "do_while_end", "while (%s != 0)" % v))
            elif roll < 0.3 and depth < 4:
                rows.append((depth, "HLIL_SWITCH", "switch (%s)" % v))
                for case in range(rng.randrange(1, 3)):
                    rows.append((depth + 1, "HLIL_CASE", "case %d:" % case))
                    block(depth + 2, rng.randrange(1, 3))
            else:
                kind, text = rng.choice(_FLOW_SIMPLE)
                rows.append((depth, kind, text.format(v=v, w=w, n=rng.randrange(2))))

    block(0, budget)
    return [Statement(i, text, kind, [], depth) for i, (depth, kind, text) in enumerate(rows)]


def test_fuzz_enforce_keeps_every_reaching_definition():
    """Structured programs: no hidden definition may reach a visible read (checked on a CFG)."""
    rng = random.Random(SEED + 17)
    precise = 0
    for _ in range(ITERATIONS):
        ctx = FunctionContext(random_flow(rng, rng.randrange(1, 24)))
        wanted = {p for p in range(ctx.n) if rng.random() < 0.5}
        kept = ctx.enforce(wanted)
        assert kept <= wanted
        assert_consistent(ctx, kept)
        assert ctx.enforce(kept) == kept, "enforce is idempotent"
        for p in range(ctx.n):
            reads = ctx.reads(p)
            if p in kept or not reads:
                continue
            precise += sum(
                1 for name in reads for q in ctx.definitions(name) if q in kept and ctx.shape(q).form != "declare"
            )
    assert precise > 200, "the generator produces dead definitions that may be hidden"


def test_fuzz_reaching_never_misses_a_path():
    """``FunctionContext.reaching`` against the CFG oracle, for every statement and variable."""
    rng = random.Random(SEED + 19)
    for _ in range(ITERATIONS // 2):
        ctx = FunctionContext(random_flow(rng, rng.randrange(1, 20)))
        for p in range(ctx.n):
            for name in ctx.reads(p) or ():
                candidates = [q for q in ctx.definitions(name) if ctx.shape(q).form != "declare"]
                reached = ctx.reaching(p, name, candidates)
                if reached is None:
                    continue
                assert reached <= set(candidates)
                for q in candidates:
                    if oracle_reaches(ctx, q, p, name):
                        assert q in reached, (p, name, q, [s.text for s in ctx.statements])


def test_fuzz_enforce_with_unwrapped_guards():
    rng = random.Random(SEED + 11)
    for _ in range(ITERATIONS):
        statements = random_statements(rng, rng.randrange(0, 18))
        ctx = FunctionContext(statements)
        wanted = {p for p in range(ctx.n) if rng.random() < 0.6}
        unwrap = {p for p in wanted if ctx.shape(p).form in ("if", "else") and rng.random() < 0.7}
        kept, reasons = ctx.enforce_detailed(wanted, unwrap)
        assert kept <= wanted and set(reasons) == wanted - kept
        unwrapped = ctx.unwrapped_after(kept, unwrap)
        assert_consistent(ctx, kept, unwrapped)
        assert ctx.enforce(kept, unwrapped) == kept, "enforce is idempotent with the surviving guards"


def test_fuzz_recognizers_and_engine():
    rng = random.Random(SEED + 6)
    recognizers = builtin_recognizers()
    for _ in range(ITERATIONS):
        statements = random_statements(rng, rng.randrange(0, 25))
        ctx = FunctionContext(statements)
        indices = {statement.index for statement in statements}
        for recognizer in recognizers:
            result = recognizer.analyze(statements, ctx)
            found = recognizer.recognize(statements, ctx)
            assert set(found) <= indices
            assert_consistent(ctx, {ctx.position(index) for index in found}, {ctx.position(index) for index in result.unwrapped})
        engine = HiderEngine()
        for name in engine.names:
            engine.set_enabled(name, rng.random() < 0.8)
        analysis = engine.analyze_detailed(statements)
        assert analysis.hidden <= indices
        assert_consistent(ctx, {ctx.position(index) for index in analysis.hidden}, {ctx.position(index) for index in analysis.unwrapped})
        claimed = {index for match in analysis.matches if match.hidden for index in match.stmt_indices}
        assert claimed == set(analysis.hidden)
        assert Analysis.from_dict(json.loads(json.dumps(analysis.to_dict()))) == analysis


def test_fuzz_mutated_real_vectors():
    rng = random.Random(SEED + 7)
    for _ in range(ITERATIONS):
        vector = rng.choice(vectors.ALL_VECTORS)
        rows = list(vector.rows)
        for _step in range(rng.randrange(1, 5)):
            roll = rng.random()
            if roll < 0.25 and rows:
                del rows[rng.randrange(len(rows))]
            elif roll < 0.5 and rows:
                rows.insert(rng.randrange(len(rows) + 1), rng.choice(rows))
            elif roll < 0.75 and rows:
                position = rng.randrange(len(rows))
                depth, kind, text, refs = rows[position]
                rows[position] = (depth, kind, mutate(rng, text), refs)
            elif rows:
                position = rng.randrange(len(rows))
                depth, kind, text, refs = rows[position]
                rows[position] = (max(0, depth + rng.choice((-1, 1))), kind, text, refs)
        statements = [Statement(i, text, kind, list(refs), depth) for i, (depth, kind, text, refs) in enumerate(rows)]
        ctx = FunctionContext(statements)
        analysis = HiderEngine().analyze_detailed(statements, vector.function_name)
        assert_consistent(ctx, {ctx.position(index) for index in analysis.hidden}, {ctx.position(index) for index in analysis.unwrapped})


def test_known_vectors_satisfy_the_rules():
    for vector in vectors.ALL_VECTORS:
        statements = [Statement(i, text, kind, list(refs), depth) for i, (depth, kind, text, refs) in enumerate(vector.rows)]
        ctx = FunctionContext(statements)
        analysis = HiderEngine().analyze_detailed(statements, vector.function_name)
        assert_consistent(ctx, {ctx.position(index) for index in analysis.hidden}, {ctx.position(index) for index in analysis.unwrapped})
        assert analysis.unwrapped == vector.unwrapped, vector.name


# --------------------------------------------------------------------------
# serialised formats
# --------------------------------------------------------------------------
def _sample_scan(rng: random.Random) -> ScanReport:
    functions = []
    for number in range(rng.randrange(0, 4)):
        vector = rng.choice(vectors.ALL_VECTORS)
        statements = [Statement(i, text, kind, list(refs), depth, 0x1000 + i) for i, (depth, kind, text, refs) in enumerate(vector.rows)]
        analysis = HiderEngine().analyze_detailed(statements, vector.function_name)
        functions.append(function_report(vector.name, 0x1000 * (number + 1), statements, analysis))
    if rng.random() < 0.3:
        functions.append(FunctionReport("failed", None, 0, (), error="boom"))
    return ScanReport("bin", HiderEngine().enabled_names(), tuple(functions), rng.random() < 0.2, ("n",) if rng.random() < 0.5 else ())


def test_fuzz_scan_json_round_trip_and_mutation():
    rng = random.Random(SEED + 8)
    for _ in range(ITERATIONS):
        scan = _sample_scan(rng)
        text = scan_to_json(scan)
        assert scan_from_json(text) == scan
        data = bytearray(text.encode("ascii"))
        for _step in range(rng.randrange(1, 6)):
            roll = rng.random()
            if roll < 0.4 and data:
                data[rng.randrange(len(data))] = rng.randrange(256)
            elif roll < 0.7 and data:
                del data[rng.randrange(len(data))]
            else:
                data.insert(rng.randrange(len(data) + 1), rng.choice(b'[]{}",:0123456789aeflnrstu\\ \n\xff'))
        try:
            parsed = scan_from_json(bytes(data))
        except ParseError:
            continue
        assert scan_from_json(scan_to_json(parsed)) == parsed


def test_fuzz_loads_bounded_random_bytes():
    rng = random.Random(SEED + 9)
    for _ in range(ITERATIONS):
        raw = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 64)))
        if rng.random() < 0.5:
            raw = bytes(rng.choice(b'[]{}",:-+.0123456789eEtrufalsn \\') for _ in range(rng.randrange(0, 64)))
        try:
            loads_bounded(raw, max_depth=8)
        except ParseError:
            pass


def _random_value(rng: random.Random, depth: int = 0):
    roll = rng.random()
    if depth > 3 or roll < 0.3:
        return rng.choice([None, True, False, -1, 0, 7, 1 << 70, 1.5, "", "x", "MSVC_GS", [], {}])
    if roll < 0.6:
        return [_random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    keys = ["index", "text", "kind", "refs", "depth", "address", "pattern", "role", "statements", "hidden",
            "matches", "patterns", "skipped", "name", "items", "error", "binary", "format", "version", "x"]
    return {rng.choice(keys): _random_value(rng, depth + 1) for _ in range(rng.randrange(6))}


def _valid_documents():
    """``(parser, document, expected object)`` for known-valid documents of every format."""
    vector = vectors.GS_BASIC
    statements = [Statement(i, text, kind, list(refs), depth, 0x1000 + i) for i, (depth, kind, text, refs) in enumerate(vector.rows)]
    analysis = HiderEngine().analyze_detailed(statements, vector.function_name)
    report = function_report(vector.name, 0x1000, statements, analysis)
    scan = ScanReport("bin", HiderEngine().enabled_names(), (report,), False, ("n",), 1)
    match = MatchResult([1, 2], "MSVC_GS", "cookie check", True)
    item = report.items[0]
    return [
        (Statement.from_dict, statements[0].to_dict(), statements[0]),
        (MatchResult.from_dict, match.to_dict(), match),
        (Analysis.from_dict, analysis.to_dict(), analysis),
        (ReportItem.from_dict, item.to_dict(), item),
        (FunctionReport.from_dict, report.to_dict(), report),
        (ScanReport.from_dict, scan.to_dict(), scan),
    ]


def test_fuzz_from_dict_validators():
    rng = random.Random(SEED + 10)
    parsers = (Statement.from_dict, MatchResult.from_dict, Analysis.from_dict, ReportItem.from_dict,
               FunctionReport.from_dict, ScanReport.from_dict)
    valid_samples = _valid_documents()
    accepted = 0
    for parser, document, expected in valid_samples:
        assert parser(json.loads(json.dumps(document))) == expected, parser
        accepted += 1
    # reason keys that str.isdigit() accepts but that are no plain statement index
    for key in ("²", "٣", "３", "", "+1", "9" * 20):
        with pytest.raises(ParseError):
            Analysis.from_dict({"statements": 0, "hidden": [], "matches": [], "patterns": [], "reasons": {key: "x"}})
    for _ in range(ITERATIONS):
        value = _random_value(rng)
        for parser in parsers:
            try:
                parser(value)
                accepted += 1
            except ParseError:
                pass
    assert accepted >= len(valid_samples)


def test_fuzz_byte_reader():
    rng = random.Random(SEED + 11)
    for _ in range(ITERATIONS):
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 16)))
        reader = ByteReader(data)
        for _step in range(8):
            operation = rng.randrange(4)
            amount = rng.randrange(-2, 10)
            try:
                if operation == 0:
                    reader.u8()
                elif operation == 1:
                    reader.read(amount)
                elif operation == 2:
                    reader.skip(amount)
                else:
                    value = reader.peek(amount)
                    assert value is None or 0 <= value < 256
            except ParseError:
                pass
            assert 0 <= reader.pos <= len(data)


def test_fuzz_rendering():
    rng = random.Random(SEED + 12)
    for _ in range(ITERATIONS):
        statements = random_statements(rng, rng.randrange(0, 12))
        analysis = HiderEngine().analyze_detailed(statements)
        report = function_report(random_text(rng, 20), rng.choice([None, 0, 0x401000]), statements, analysis)
        assert render_function_markdown(report).startswith("# ")
        listing = render_listing(statements, analysis.hidden, random_text(rng, 20))
        assert listing.endswith("\n")
        scan = ScanReport(random_text(rng, 10), analysis.patterns, (report,), rng.random() < 0.5, (random_text(rng, 10),))
        assert render_scan_markdown(scan, max_rows=rng.randrange(0, 3)).startswith("# ")


@pytest.mark.parametrize("size", [0, 1, 500])
def test_large_and_tiny_functions(size):
    statements = [Statement(i, "__chkstk()" if i % 7 == 0 else "work(%d)" % i, "HLIL_CALL", [], 0) for i in range(size)]
    hidden = HiderEngine().analyze(statements)
    if size <= 1:
        assert hidden == set()
    else:
        assert hidden == {i for i in range(size) if i % 7 == 0}
