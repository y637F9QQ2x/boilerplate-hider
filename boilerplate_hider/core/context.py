"""Per-function analysis shared by the recognizers, and the consistency rules.

A :class:`FunctionContext` wraps the statement list of one function.  It
parses statements lazily (once), derives the nesting structure from
``Statement.depth`` and indexes which statements read, write and declare each
variable.  :meth:`FunctionContext.enforce` turns a set of statements someone
would like to hide into the largest subset that still leaves a coherent
listing.  It only ever *reveals* statements again:

1. statements that render together stay together: an ``if`` and its
   ``else``, a ``do`` and its closing ``while``, a call and the ``noreturn``
   (or ``breakpoint`` / ``trap`` / ``undefined``) that follows it;
2. a hidden statement never has a visible statement nested inside it, except
   an *unwrapped* guard: a hidden canary-check ``if`` whose real branch stays
   visible one level up (the branch must keep at least one visible statement);
3. a visible statement that has nested statements keeps at least one of them
   visible (no empty ``if`` bodies), and the function body is never emptied;
4. a visible statement that reads a variable keeps every definition of the
   variable that may reach it visible (:meth:`FunctionContext.reaching`), and
   a visible statement that reads or writes a variable keeps its declaration
   visible.  A statement that could not be parsed is assumed to read every
   variable, unless the adapter supplied the variables it reads
   (``Statement.reads``);
5. a visible ``goto`` keeps its label visible, and a visible label is never
   followed only by hidden statements that end in a ``noreturn`` / trap
   (the listing would suggest the label leads somewhere harmless).

:meth:`FunctionContext.enforce_detailed` also says why each statement was
revealed (the ``REASON_*`` constants).

The passes that could grow faster than the function (the reaching check, the
runs after labels, the guard folds, the empty-block scans) charge a deterministic work budget of
``WORK_BASE + WORK_PER_STATEMENT * n`` steps; when it is used up they raise
:class:`~.errors.LimitExceeded` ("function is too complex to analyse").
:meth:`FunctionContext.reset_work` starts a fresh budget for each analysis.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from itertools import islice
from typing import Callable, Deque, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .errors import LimitExceeded, ParseError
from .models import Statement, normalize_kind
from .names import is_global_name
from .syntax import (
    ASSIGN,
    CASE,
    DECLARE,
    DEFAULT,
    DO,
    DO_WHILE_END,
    ELSE,
    EXPR,
    FOR,
    GOTO,
    IF,
    LABEL,
    NORET,
    OPAQUE,
    OPAQUE_SHAPE,
    RETURN,
    SWITCH,
    TERMINATOR_FORMS,
    TRAP,
    UNPACK,
    VAR_INIT,
    WHILE,
    Shape,
    call_of,
    callee_name,
    parse_statement,
    side_effect_free,
)

__all__ = [
    "FunctionContext",
    "MAX_STATEMENTS",
    "WORK_BASE",
    "WORK_PER_STATEMENT",
    "MAX_DISTRUSTED",
    "TOO_COMPLEX",
    "REASON_GROUP",
    "REASON_NESTED",
    "REASON_EMPTY_BLOCK",
    "REASON_EMPTY_FUNCTION",
    "REASON_VALUE_READ",
    "REASON_DECLARATION",
    "REASON_OPAQUE",
    "REASON_GOTO",
    "REASON_LABEL",
    "REASON_UNWRAP",
]

REASON_GROUP = "renders together with a visible line"
REASON_NESTED = "contains visible code"
REASON_EMPTY_BLOCK = "hiding it would leave an empty block"
REASON_EMPTY_FUNCTION = "hiding it would leave an empty function"
REASON_VALUE_READ = "its value is read by visible code"
REASON_DECLARATION = "declares a variable that visible code uses"
REASON_OPAQUE = "a statement that could not be analysed may read it"
REASON_GOTO = "a visible goto jumps to it"
REASON_LABEL = "a visible label leads to it"
REASON_UNWRAP = "the branch it guards would be hidden too"

# Statements that end a failure path; ``return f() __tailcall`` counts only
# when the statement itself is part of the path.
_STOP_FORMS = frozenset({NORET, TRAP})
# Compound statements whose nested statements run one after the other.
_SEQUENTIAL_FORMS = frozenset({IF, ELSE, CASE, DEFAULT, WHILE, DO, FOR})
# Compound statements that are certainly not loops; anything else with nested
# statements (loops, and statements the parser could not analyse) may repeat.
_BRANCH_FORMS = frozenset({IF, ELSE, CASE, DEFAULT, SWITCH})


def _with_known_reads(shape: Shape, statement: Statement) -> Shape:
    """Merge the variables the adapter says a statement reads into its shape.

    For an opaque statement they replace "reads everything"; otherwise they
    are added to what the text parser found (never removed).
    """
    known = frozenset(statement.reads or ())
    if shape.reads is None:
        writes = frozenset(statement.writes or ())
        return Shape(OPAQUE, reads=known, writes=writes)
    if known <= shape.reads:
        return shape
    return Shape(
        shape.form,
        expr=shape.expr,
        target=shape.target,
        op=shape.op,
        dest=shape.dest,
        values=shape.values,
        reads=shape.reads | known,
        writes=shape.writes,
        tail=shape.tail,
        label=shape.label,
    )

MAX_STATEMENTS = 200_000
# Work budget of one analysis: WORK_BASE + WORK_PER_STATEMENT * statements.
WORK_BASE = 4_000_000
WORK_PER_STATEMENT = 400
MAX_DISTRUSTED = 4096  # names a host may mark as not being the runtime routine they are named after
TOO_COMPLEX = "function is too complex to analyse"


def _distrusted_names(names: Iterable[str]) -> FrozenSet[str]:
    if isinstance(names, (str, bytes)):
        raise ParseError("distrusted must be a collection of names, not a string")
    try:
        items = list(islice(iter(names), MAX_DISTRUSTED + 1))
    except TypeError:
        raise ParseError("distrusted must be a collection of names") from None
    if len(items) > MAX_DISTRUSTED:
        raise ParseError("at most %d distrusted names" % MAX_DISTRUSTED)
    for name in items:
        if not isinstance(name, str) or not name or len(name) > 4096:
            raise ParseError("distrusted names must be non-empty strings of at most 4096 characters")
    return frozenset(items)


class FunctionContext:
    """Lazily computed facts about one function's statement list.

    ``tls_canaries`` says whether the target can keep a stack-protector
    canary in a thread-local slot (``fs:0x28`` ...); it is false for Windows
    and UEFI targets (see :func:`~.names.tls_canaries_used`).

    ``work`` counts the steps charged since the last :meth:`reset_work` and
    ``max_work`` is the budget; going over it raises
    :class:`~.errors.LimitExceeded`.

    ``distrusted`` holds callee names (exactly as the statements spell them)
    that the host found not to be the runtime routine they are named after,
    for example a large function of the binary itself called ``__chkstk``.
    Calls to them are never hidden as runtime calls.
    """

    def __init__(
        self,
        statements: Sequence[Statement],
        max_statements: int = MAX_STATEMENTS,
        tls_canaries: bool = True,
        distrusted: Iterable[str] = (),
    ) -> None:
        if not isinstance(tls_canaries, bool):
            raise ParseError("tls_canaries must be a boolean")
        self.distrusted = _distrusted_names(distrusted)
        if isinstance(statements, (str, bytes)) or not isinstance(statements, (list, tuple)):
            raise ParseError("statements must be a list of Statement objects")
        if len(statements) > max_statements:
            raise LimitExceeded("function has %d statements (limit %d)" % (len(statements), max_statements))
        positions: Dict[int, int] = {}
        for position, statement in enumerate(statements):
            if not isinstance(statement, Statement):
                raise ParseError("statement %d is a %s, not a Statement" % (position, type(statement).__name__))
            if statement.index in positions:
                raise ParseError("duplicate statement index %d" % statement.index)
            positions[statement.index] = position
        self.statements: Tuple[Statement, ...] = tuple(statements)
        self.n = len(self.statements)
        self._positions = positions
        self._shapes: List[Optional[Shape]] = [None] * self.n
        self._structure: Optional[Tuple[List[int], List[int], List[int], List[int]]] = None
        self._children: Dict[int, List[int]] = {}
        self._groups: Optional[Dict[int, Tuple[int, ...]]] = None
        self._flow: Optional[Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]] = None
        self._labels: Optional[Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]] = None
        self._kills: Dict[str, Dict[int, List[int]]] = {}
        self._jumps: Optional[Tuple[List[int], bool]] = None
        self._branches: Optional[Tuple[Tuple[int, int], ...]] = None
        self.tls_canaries = tls_canaries
        self.max_work = WORK_BASE + WORK_PER_STATEMENT * self.n
        self.work = 0

    # ------------------------------------------------------------------
    # work budget
    # ------------------------------------------------------------------
    def reset_work(self) -> None:
        """Start a fresh work budget (one per analysis of the function)."""
        self.work = 0

    def _charge(self, steps: int) -> None:
        self.work += steps
        if self.work > self.max_work:
            raise LimitExceeded(TOO_COMPLEX)

    # ------------------------------------------------------------------
    # basic access
    # ------------------------------------------------------------------
    def position(self, index: int) -> int:
        """List position of the statement whose ``index`` is ``index``."""
        return self._positions[index]

    def index(self, position: int) -> int:
        return self.statements[position].index

    def indices(self, positions: Iterable[int]) -> List[int]:
        return sorted(self.statements[p].index for p in positions)

    def shape(self, position: int) -> Shape:
        """Parsed form of a statement; unparseable statements are opaque."""
        shape = self._shapes[position]
        if shape is None:
            statement = self.statements[position]
            try:
                shape = parse_statement(statement.text, statement.kind)
            except ParseError:
                shape = OPAQUE_SHAPE
            if statement.reads is not None:
                shape = _with_known_reads(shape, statement)
            self._shapes[position] = shape
        return shape

    def mentions(self, needles: Sequence[str]) -> bool:
        """True if any statement text or ref contains one of ``needles``."""
        for statement in self.statements:
            for needle in needles:
                if needle in statement.text:
                    return True
                for ref in statement.refs:
                    if needle in ref:
                        return True
        return False

    def is_global(self, position: int, name: str) -> bool:
        """Is ``name`` a global symbol (per the statement's refs or BN's default naming)?"""
        return name in self.statements[position].refs or is_global_name(name)

    # ------------------------------------------------------------------
    # structure
    # ------------------------------------------------------------------
    def _structure_data(self) -> Tuple[List[int], List[int], List[int], List[int]]:
        if self._structure is None:
            n = self.n
            depth = [statement.depth for statement in self.statements]
            parent = [-1] * n
            end = [n] * n
            previous = [-1] * n
            stack: List[int] = []
            last_child: Dict[int, int] = {}
            children: Dict[int, List[int]] = {}
            for position in range(n):
                level = depth[position]
                while stack and depth[stack[-1]] >= level:
                    end[stack.pop()] = position
                owner = stack[-1] if stack else -1
                parent[position] = owner
                previous[position] = last_child.get(owner, -1)
                last_child[owner] = position
                children.setdefault(owner, []).append(position)
                stack.append(position)
            self._children = children
            self._structure = (depth, parent, end, previous)
        return self._structure

    def parent(self, position: int) -> int:
        """Position of the enclosing statement, or -1 at the top level."""
        return self._structure_data()[1][position]

    def end(self, position: int) -> int:
        """One past the last statement nested inside ``position``."""
        return self._structure_data()[2][position]

    def previous_sibling(self, position: int) -> int:
        depth, parent, _end, previous = self._structure_data()
        sibling = previous[position]
        if sibling >= 0 and depth[sibling] == depth[position] and parent[sibling] == parent[position]:
            return sibling
        return -1

    def next_sibling(self, position: int) -> int:
        depth, parent, end, _previous = self._structure_data()
        candidate = end[position]
        if candidate < self.n and depth[candidate] == depth[position] and parent[candidate] == parent[position]:
            return candidate
        return -1

    def nested(self, position: int) -> range:
        """Positions of every statement nested inside ``position``."""
        return range(position + 1, self.end(position))

    def _group_data(self) -> Dict[int, Tuple[int, ...]]:
        if self._groups is None:
            root = list(range(self.n))

            def find(item: int) -> int:
                while root[item] != item:
                    root[item] = root[root[item]]
                    item = root[item]
                return item

            for position in range(self.n):
                form = self.shape(position).form
                owner = -1
                if form == ELSE:
                    owner = self.previous_sibling(position)
                    if owner >= 0 and self.shape(owner).form != IF:
                        owner = -1
                elif form == DO_WHILE_END:
                    owner = self.previous_sibling(position)
                    if owner >= 0 and self.shape(owner).form != DO:
                        owner = -1
                elif form in _STOP_FORMS:
                    owner = self.previous_sibling(position)
                if owner >= 0:
                    root[find(position)] = find(owner)
            members: Dict[int, List[int]] = {}
            for position in range(self.n):
                members.setdefault(find(position), []).append(position)
            groups: Dict[int, Tuple[int, ...]] = {}
            for group in members.values():
                if len(group) > 1:
                    frozen = tuple(group)
                    for position in group:
                        groups[position] = frozen
            self._groups = groups
        return self._groups

    def group(self, position: int) -> Tuple[int, ...]:
        """Statements that must share ``position``'s visibility (including itself)."""
        return self._group_data().get(position, (position,))

    def has_else(self, position: int) -> bool:
        return self.else_of(position) >= 0

    def else_of(self, position: int) -> int:
        """Position of the ``else`` that belongs to the ``if`` at ``position``, or -1."""
        if self.shape(position).form != IF:
            return -1
        sibling = self.next_sibling(position)
        if sibling >= 0 and self.shape(sibling).form == ELSE and sibling in self.group(position):
            return sibling
        return -1

    def children(self, position: int) -> List[int]:
        """Positions directly nested in ``position`` (the top level for -1)."""
        return list(self._kids(position))

    def _kids(self, position: int) -> Sequence[int]:
        """Like :meth:`children`, without a copy (callers must not change it)."""
        self._structure_data()
        return self._children.get(-1 if position < 0 else position, ())

    def following_run(self, position: int) -> List[int]:
        """Next siblings of ``position`` up to and including the first terminator."""
        run: List[int] = []
        sibling = self.next_sibling(position)
        while sibling >= 0:
            run.append(sibling)
            if self.shape(sibling).form in TERMINATOR_FORMS:
                break
            sibling = self.next_sibling(sibling)
        self._charge(len(run) + 1)
        return run

    def ends_in(self, members: Sequence[int], failure: Set[int], allow_tail: bool = True) -> bool:
        """Do ``members`` (in order) end with a terminator of a failure path?

        That is a ``noreturn`` / trap, or a ``return f() __tailcall`` that is
        itself in ``failure``.
        """
        if not members:
            return False
        last = members[-1]
        shape = self.shape(last)
        return shape.form in _STOP_FORMS or (allow_tail and shape.form == RETURN and shape.tail and last in failure)

    def falls_through(self, position: int) -> bool:
        """Can control leave the body of ``position`` at its end?  (True when unsure.)"""
        kids = self._kids(position)
        return not kids or self.shape(kids[-1]).form not in TERMINATOR_FORMS

    def _nested_in(self, members: Set[int]) -> bytearray:
        """``found[p]`` is 1 when ``p`` and every statement nested in it are in ``members``.

        Computed bottom-up in one pass: every statement nested in ``p`` is in
        ``members`` exactly when ``found[c]`` holds for each child ``c``.
        """
        found = bytearray(self.n)
        for position in range(self.n - 1, -1, -1):
            if position in members and all(found[child] for child in self._kids(position)):
                found[position] = 1
        self._charge(self.n)
        return found

    # ------------------------------------------------------------------
    # data flow
    # ------------------------------------------------------------------
    def reads(self, position: int) -> Optional[FrozenSet[str]]:
        return self.shape(position).reads

    def writes(self, position: int) -> FrozenSet[str]:
        return self.shape(position).writes

    def _flow_data(self) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]:
        if self._flow is None:
            defs: Dict[str, List[int]] = {}
            decls: Dict[str, List[int]] = {}
            for position in range(self.n):
                shape = self.shape(position)
                for name in shape.writes:
                    defs.setdefault(name, []).append(position)
                    if shape.form == DECLARE:
                        decls.setdefault(name, []).append(position)
            self._flow = (
                {name: tuple(items) for name, items in defs.items()},
                {name: tuple(items) for name, items in decls.items()},
            )
        return self._flow

    def definitions(self, name: str) -> Tuple[int, ...]:
        """Statements that define or declare ``name``."""
        return self._flow_data()[0].get(name, ())

    def declarations(self, name: str) -> Tuple[int, ...]:
        """Statements that only declare ``name`` (``int64_t x``)."""
        return self._flow_data()[1].get(name, ())

    def related_declarations(self, positions: Iterable[int]) -> Set[int]:
        """Declarations of every variable the given statements read or write."""
        names: Set[str] = set()
        for position in positions:
            reads = self.reads(position)
            if reads:
                names.update(reads)
            names.update(self.writes(position))
        found: Set[int] = set()
        for name in names:
            found.update(self.declarations(name))
        return found

    def kills(self, position: int) -> FrozenSet[str]:
        """Variables the statement overwrites completely (``x = ...``, ``T x = ...``, ``a, b = f()``).

        Compound assignments (``x ^= y``), increments, views (``x:4 = y``) and
        statements the parser could not analyse kill nothing.
        """
        shape = self.shape(position)
        if shape.op != "=":
            return frozenset()
        if shape.form in (ASSIGN, VAR_INIT) and shape.dest is not None and shape.dest in shape.writes:
            return frozenset({shape.dest})
        if shape.form == UNPACK:
            return shape.writes
        return frozenset()

    def _branch_data(self) -> Tuple[Tuple[int, int], ...]:
        """``(if, else)`` pairs, innermost first, whose branches contain no jump.

        A ``goto`` (or an indirect jump) inside a branch could leave it before
        the branch's overwrite and land at a label further on, so such an
        ``if``/``else`` never counts as one overwrite.
        """
        if self._branches is None:
            # jumps[i]: number of gotos and indirect jumps among the first i statements
            jumps = [0] * (self.n + 1)
            for position in range(self.n):
                shape = self.shape(position)
                jump = shape.form == GOTO or self._indirect_jump(position, shape)
                jumps[position + 1] = jumps[position] + (1 if jump else 0)
            pairs: List[Tuple[int, int]] = []
            for position in range(self.n - 1, -1, -1):
                other = self.else_of(position)
                if other < 0:
                    continue
                if jumps[self.end(other)] == jumps[position + 1]:  # no jump in either branch
                    pairs.append((position, other))
            self._branches = tuple(pairs)
        return self._branches

    def _kill_data(self, name: str) -> Dict[int, List[int]]:
        """``parent -> sorted positions`` of the statements in that block that kill ``name``.

        Besides plain overwrites this includes every ``if`` whose branch and
        ``else`` branch both overwrite ``name`` in their own sequence of
        statements (directly or through such an ``if``/``else`` nested in
        them): every path through the pair passes an overwrite.
        """
        found = self._kills.get(name)
        if found is None:
            parent = self._structure_data()[1]
            found = {}
            for position in self.definitions(name):
                if name in self.kills(position):
                    found.setdefault(parent[position], []).append(position)
            if found:
                # innermost pairs first, so a nested pair counts for its enclosing branch
                for position, other in self._branch_data():
                    if position in found and other in found:
                        found.setdefault(parent[position], []).append(position)
                for items in found.values():
                    items.sort()
            self._kills[name] = found
        return found

    def _jump_data(self) -> Tuple[List[int], bool]:
        """``(label positions, wild)``; ``wild`` when some jump has no known label (``jump(rax)``)."""
        if self._jumps is None:
            labels: List[int] = []
            wild = False
            for position in range(self.n):
                shape = self.shape(position)
                if shape.form == LABEL:
                    labels.append(position)
                elif shape.form == GOTO and not shape.label:
                    wild = True
                elif not wild and self._indirect_jump(position, shape):
                    wild = True
            self._jumps = (labels, wild)
        return self._jumps

    def _indirect_jump(self, position: int, shape: Shape) -> bool:
        try:
            kind = normalize_kind(self.statements[position].kind)
        except ParseError:  # pragma: no cover - Statement validates its kind
            kind = ""
        if kind == "jump":
            return True
        call = call_of(shape.expr) if shape.form == EXPR else None
        return call is not None and callee_name(call) == "jump"

    def _loop_end(self, position: int) -> int:
        """One past the last statement of the loop at ``position`` (a ``do`` includes its ``while``)."""
        end = self.end(position)
        if self.shape(position).form == DO:
            closing = self.next_sibling(position)
            if closing >= 0 and self.shape(closing).form == DO_WHILE_END:
                end = closing + 1
        return end

    def dominating_kill(self, position: int, name: str) -> int:
        """The nearest statement that overwrites ``name`` on every path to ``position``, or -1.

        It is a previous sibling of ``position`` or of one of its ancestors in
        a block whose statements run in order.  Whether a label lets control
        bypass it is checked by :meth:`reaching`.
        """
        kills = self._kill_data(name)
        if not kills:
            return -1
        parent = self._structure_data()[1]
        node = position
        steps = 1
        found = -1
        while node >= 0:
            steps += 1
            owner = parent[node]
            if owner < 0 or self.shape(owner).form in _SEQUENTIAL_FORMS:
                candidates = kills.get(owner)
                if candidates:
                    at = bisect_left(candidates, node) - 1
                    # an if/else pair counts only once control has left its else
                    while at >= 0 and self.else_of(candidates[at]) >= node:
                        at -= 1
                        steps += 1
                    if at >= 0:
                        found = candidates[at]
                        break
            node = owner
        self._charge(steps)
        return found

    def reaching(self, position: int, name: str, candidates: Iterable[int]) -> Optional[Set[int]]:
        """Which of ``candidates`` (statements writing ``name``) may define the value ``position`` reads.

        ``None`` means "unknown, assume all of them".  A candidate is ruled
        out only when a complete overwrite ``K`` of ``name`` lies on every
        path from it to ``position``: ``K`` dominates ``position``
        (:meth:`dominating_kill`), the candidate is not between ``K`` and
        ``position``, not in a loop around ``position`` that starts after
        ``K`` (the back edge), and no label in that region is reachable by a
        jump from outside it.  ``K`` itself always reaches.
        """
        return self._reaching_sorted(position, name, sorted(set(candidates)))

    def _reaching_sorted(self, position: int, name: str, ordered: Sequence[int]) -> Optional[Set[int]]:
        """:meth:`reaching` for candidates given as a sorted list without duplicates.

        The cost does not depend on the number of candidates that are ruled
        out: the regions are merged and the candidates inside them are found
        by bisection.
        """
        kill = self.dominating_kill(position, name)
        if kill < 0:
            return None
        parent = self._structure_data()[1]
        regions: List[Tuple[int, int]] = [(kill + 1, position)]
        node = position
        steps = 1
        while node > kill:
            steps += 1
            if self.end(node) > node + 1 and self.shape(node).form not in _BRANCH_FORMS:
                regions.append((node, self._loop_end(node)))  # a loop: its later statements reach via the back edge
            node = parent[node]
        self._charge(steps + len(regions))
        # merge the regions into sorted, disjoint [low, high) ranges
        regions.sort()
        lows: List[int] = []
        highs: List[int] = []
        for low, high in regions:
            if low >= high:
                continue
            if highs and low <= highs[-1]:
                if high > highs[-1]:
                    highs[-1] = high
            else:
                lows.append(low)
                highs.append(high)

        def inside(item: int) -> bool:
            at = bisect_right(lows, item) - 1
            return at >= 0 and item < highs[at]

        labels, wild = self._jump_data()
        for low, high in zip(lows, highs):
            at = bisect_left(labels, low)
            while at < len(labels) and labels[at] < high:
                if wild:
                    return None
                gotos = self.gotos_to(self.shape(labels[at]).label)
                self._charge(1 + len(gotos))
                if not all(inside(goto) for goto in gotos):
                    return None
                at += 1
        result: Set[int] = set()
        at = bisect_left(ordered, kill)
        if at < len(ordered) and ordered[at] == kill:
            result.add(kill)
        for low, high in zip(lows, highs):
            result.update(ordered[bisect_left(ordered, low):bisect_left(ordered, high)])
        return result

    def following_noret(self, position: int) -> int:
        """Position of the ``noreturn`` (or trap) right after ``position``, or -1."""
        sibling = self.next_sibling(position)
        if sibling >= 0 and self.shape(sibling).form in _STOP_FORMS:
            return sibling
        return -1

    # ------------------------------------------------------------------
    # labels and guard folds
    # ------------------------------------------------------------------
    def _label_data(self) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]:
        if self._labels is None:
            labels: Dict[str, List[int]] = {}
            gotos: Dict[str, List[int]] = {}
            for position in range(self.n):
                shape = self.shape(position)
                if shape.form == LABEL and shape.label:
                    labels.setdefault(shape.label, []).append(position)
                elif shape.form == GOTO and shape.label:
                    gotos.setdefault(shape.label, []).append(position)
            self._labels = (
                {name: tuple(items) for name, items in labels.items()},
                {name: tuple(items) for name, items in gotos.items()},
            )
        return self._labels

    def label_positions(self, name: str) -> Tuple[int, ...]:
        return self._label_data()[0].get(name, ())

    def gotos_to(self, name: str) -> Tuple[int, ...]:
        return self._label_data()[1].get(name, ())

    def failure_labels(self, failure: Set[int]) -> Set[int]:
        """Labels that only lead into a failure path, plus every ``goto`` to them.

        ``label: __stack_chk_fail(); noreturn`` is one failure block, and the
        gotos that jump there belong to the failure path as well.
        """
        found: Set[int] = set()
        for name, positions in self._label_data()[0].items():
            for position in positions:
                run = self.following_run(position)
                if run and all(member in failure for member in run) and self.ends_in(run, failure, False):
                    found.add(position)
                    found.update(self.gotos_to(name))
        return found

    def guard_folds(
        self, accepts: Callable[[int], bool], failure: Set[int], accepts_bad: Optional[Callable[[int], bool]] = None
    ) -> Tuple[Set[int], Set[int]]:
        """Canary-check ``if`` statements that can be folded away.

        ``accepts(position)`` says whether an ``if``'s condition only compares the
        canary or cookie.  With ``F`` a failure path (every member in
        ``failure``, ending in a ``noreturn`` / trap or a failure tail call)
        the recognised shapes are:

        * ``if (ok) { <real code ending in return/goto/...> }  F``
        * ``if (ok) { <real code> } else { F }``
        * ``if (bad) { F } else { <real code> }``

        ``accepts_bad`` (default: ``accepts``) decides the last shape, whose
        condition is true on the failure side; ``accepts`` decides the others.

        Returns ``(hidden, unwrapped)``: the header, ``else`` and ``F``
        statements to hide, and the statements whose nested branch stays
        visible one level up (the ``if`` itself, or its ``else``).
        """
        hidden: Set[int] = set()
        unwrapped: Set[int] = set()
        in_failure = self._nested_in(failure)
        self._charge(self.n)
        for position in range(self.n):
            shape = self.shape(position)
            if shape.form != IF or not side_effect_free(shape.expr):
                continue
            ok_side = accepts(position)
            bad_side = ok_side if accepts_bad is None else accepts_bad(position)
            if not (ok_side or bad_side):
                continue
            body = self.nested(position)
            if not body:
                continue
            # every nested statement is in failure exactly when every child's subtree is
            body_failure = all(in_failure[child] for child in self._kids(position))
            other = self.else_of(position)
            if other < 0:
                if not ok_side or body_failure or self.falls_through(position):
                    continue
                run = self.following_run(position)
                if run and all(member in failure for member in run) and self.ends_in(run, failure):
                    hidden.add(position)
                    hidden.update(run)
                    unwrapped.add(position)
                continue
            other_body = self.nested(other)
            if not other_body:
                continue
            other_failure = all(in_failure[child] for child in self._kids(other))
            if ok_side and other_failure and not body_failure and self.ends_in(self.children(other), failure):
                hidden.update((position, other))
                hidden.update(other_body)
                unwrapped.add(position)
            elif bad_side and body_failure and not other_failure and self.ends_in(self.children(position), failure):
                hidden.update((position, other))
                hidden.update(body)
                unwrapped.add(other)
        return hidden, unwrapped

    def enclosing_ifs(self, candidates: Iterable[int]) -> Set[int]:
        """``if`` statements (without ``else``) whose whole body is in ``candidates``.

        The condition must be free of side effects.  Nested ``if`` statements
        are accepted from the inside out, so ``if (a) { if (b) { x } }`` with
        ``x`` a candidate yields both headers.
        """
        accepted = set(candidates)
        found: Set[int] = set()
        # full[p]: p and every statement nested in it are accepted (computed
        # bottom-up, so a body is checked through its children only)
        full = bytearray(self.n)
        self._charge(self.n)
        for position in range(self.n - 1, -1, -1):
            kids = self._kids(position)
            body_accepted = all(full[child] for child in kids)
            shape = self.shape(position)
            if (
                shape.form == IF and position not in accepted and kids and body_accepted
                and not self.has_else(position) and side_effect_free(shape.expr)
            ):
                found.add(position)
                accepted.add(position)
            if body_accepted and position in accepted:
                full[position] = 1
        return found

    # ------------------------------------------------------------------
    # consistency
    # ------------------------------------------------------------------
    def enforce(self, hidden: Iterable[int], unwrap: Iterable[int] = ()) -> FrozenSet[int]:
        """The subset of ``hidden`` (positions) left after applying the module rules.

        A statement is revealed only when a rule requires it; the result is
        deterministic and ``enforce(enforce(x)) == enforce(x)``.  Values that
        are not valid positions are ignored.  ``unwrap`` lists hidden
        statements whose nested branch may stay visible (rule 2).
        """
        return self.enforce_detailed(hidden, unwrap)[0]

    def enforce_detailed(self, hidden: Iterable[int], unwrap: Iterable[int] = ()) -> Tuple[FrozenSet[int], Dict[int, str]]:
        """Like :meth:`enforce`, plus ``{position: reason}`` for every revealed position."""
        n = self.n
        remaining: Set[int] = set()
        for position in hidden:
            if _valid_position(position, n):
                remaining.add(position)
        reasons: Dict[int, str] = {}
        if not remaining:
            return frozenset(), reasons
        _depth, parent, end, _previous = self._structure_data()
        decls = self._flow_data()[1]
        unwrapped = {
            position for position in unwrap
            if _valid_position(position, n) and position in remaining and end[position] > position + 1
        }
        pending: Deque[int] = deque()
        processed = bytearray(n)
        done_reads: Set[str] = set()
        done_writes: Set[str] = set()
        done_labels: Set[str] = set()
        opaque_done = False
        # hidden statements that assign a value to each variable (declarations
        # excluded), as sorted lists so the reaching check can bisect them
        hidden_defs: Dict[str, List[int]] = {}
        for position in sorted(remaining):
            shape = self.shape(position)
            if shape.form != DECLARE:
                for name in shape.writes:
                    hidden_defs.setdefault(name, []).append(position)

        def reveal(position: int, reason: str) -> None:
            if position in remaining:
                remaining.discard(position)
                reasons[position] = reason
                pending.append(position)
                for name in self.writes(position):
                    found = hidden_defs.get(name)
                    if found:
                        at = bisect_left(found, position)
                        if at < len(found) and found[at] == position:
                            del found[at]

        def all_hidden(members: range) -> bool:
            """Is every statement of ``members`` still hidden?  Charges the members it looks at."""
            visited = 0
            for member in members:
                visited += 1
                if member not in remaining:
                    self._charge(visited)
                    return False
            self._charge(visited)
            return True

        top_level = self._kids(-1)
        if all(position in remaining for position in top_level) and not any(p in unwrapped for p in top_level):
            for position in top_level:
                reveal(position, REASON_EMPTY_FUNCTION)

        def process(position: int) -> None:
            nonlocal opaque_done
            if processed[position]:
                return
            processed[position] = 1
            group = self.group(position)
            self._charge(len(group))
            for member in group:
                reveal(member, REASON_GROUP)
            owner = parent[position]
            if owner >= 0 and owner not in unwrapped:
                reveal(owner, REASON_NESTED)
            if end[position] > position + 1:
                body = range(position + 1, end[position])
                if all_hidden(body):
                    for member in body:
                        reveal(member, REASON_EMPTY_BLOCK)
            shape = self.shape(position)
            reads = shape.reads
            if reads is None:
                if not opaque_done:
                    opaque_done = True
                    for member in sorted(remaining):
                        if self.writes(member):
                            reveal(member, REASON_OPAQUE)
            else:
                for name in sorted(reads):  # a fixed order: the result must not depend on string hashing
                    if name not in done_reads:
                        done_reads.add(name)
                        for member in decls.get(name, ()):
                            reveal(member, REASON_DECLARATION)
                    candidates = hidden_defs.get(name)
                    if candidates:
                        reached = self._reaching_sorted(position, name, candidates)
                        # a copy: revealing a member removes it from candidates
                        for member in list(candidates) if reached is None else sorted(reached):
                            reveal(member, REASON_VALUE_READ)
            for name in sorted(shape.writes):
                if name not in done_writes:
                    done_writes.add(name)
                    for member in decls.get(name, ()):
                        reveal(member, REASON_DECLARATION)
            if shape.form == GOTO and shape.label and shape.label not in done_labels:
                done_labels.add(shape.label)
                for member in self.label_positions(shape.label):
                    reveal(member, REASON_GOTO)
            elif shape.form == LABEL:
                run = self.following_run(position)
                if run and all(member in remaining for member in run) and self.shape(run[-1]).form in TERMINATOR_FORMS:
                    for member in run:
                        reveal(member, REASON_LABEL)

        def drain() -> None:
            while pending:
                process(pending.popleft())

        for position in range(n):
            if position not in remaining:
                process(position)
            drain()
        changed = True
        while changed:
            changed = False
            self._charge(1 + len(unwrapped))
            for position in sorted(unwrapped):
                if position in remaining and all_hidden(range(position + 1, end[position])):
                    unwrapped.discard(position)
                    reveal(position, REASON_UNWRAP)
                    changed = True
            if changed:
                drain()  # a revealed guard is processed like any visible statement
        return frozenset(remaining), reasons

    def unwrapped_after(self, kept: FrozenSet[int], unwrap: Iterable[int]) -> FrozenSet[int]:
        """Members of ``unwrap`` that ``kept`` hides while their branch stays visible."""
        end = self._structure_data()[2]
        return frozenset(
            position for position in unwrap
            if _valid_position(position, self.n) and position in kept
            and any(member not in kept for member in range(position + 1, end[position]))
        )


def _valid_position(position: object, n: int) -> bool:
    return isinstance(position, int) and not isinstance(position, bool) and 0 <= position < n
