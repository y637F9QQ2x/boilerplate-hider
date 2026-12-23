"""Recognizers for compiler-inserted boilerplate in HLIL statement lists.

Each recognizer looks at a whole function (a :class:`~.context.FunctionContext`)
and proposes statements to hide, grouped by role.  The proposal is passed
through :meth:`~.context.FunctionContext.enforce`, so what a recognizer
reports as hidden never breaks the listing: a cookie variable that real code
also reads stays visible together with its definition, an ``if`` is only
hidden with its whole body (or *folded*, see below), and a body is never
emptied.

``MSVC_GS``
    ``x = __security_cookie ^ <frame address>`` (and copies of ``x``), the
    ``__security_check_cookie(...)`` call (also ``__SEH_epilog4_GS`` /
    ``__EH_epilog3_GS``, and an unnamed ``sub_...`` called with nothing but
    the cookie value XOR the frame), a ``__report_gsfailure`` or
    ``__fastfail(2)`` path, the comparison guarding it, and declarations used
    only by those statements.
``GCC_STACK_PROTECTOR``
    canary loads from ``__stack_chk_guard`` (also ``___stack_chk_guard``,
    ``.refptr.__stack_chk_guard``, OpenBSD ``__guard_local``, the kernel's
    ``__ref_stack_chk_guard``) or a TLS slot (``fs:0x28``, ``gs:0x28``,
    ``gs:0x14``, ``tpidr_el0+0x28``, ``r13-0x7010``, ``r2-0x7008``,
    ``g7+0x28``; only on targets that use TLS canaries and in functions with
    a failure path), the ``__stack_chk_fail()`` call (or an unnamed
    ``sub_...()`` without arguments in that place) with its ``noreturn``,
    the canary comparison (an ``if`` around the failure is hidden only when
    its condition compares canary values), and declarations used only by
    those statements.
``CFG``
    calls of the Control Flow Guard *check* routines.  Calls through the
    *dispatch* routines perform the program's real indirect call; they are
    reported but never hidden.
``CHKSTK``
    stand-alone stack-probe calls (``__chkstk``, ``_alloca_probe``,
    ``__morestack`` ...) and an ``if`` that only guards one.
``MSVC_EH_PROLOG`` (opt-in)
    the 32-bit ``__SEH_prolog4_GS`` / ``__EH_prolog3_GS`` helper calls, which
    set up the cookie *and* the exception-handling frame.
``MSVC_RTC`` (opt-in)
    the ``/RTC`` stack-frame checks ``_RTC_CheckEsp`` and
    ``_RTC_CheckStackVars``.

**Reaching check.**  A failure call (``__stack_chk_fail``, ``__report_gsfailure``,
``__fastfail(2)`` or an unnamed one) is hidden only where a canary/cookie
comparison leads to it: inside an ``if`` with such a condition, as the failure
side of a guard fold, or after a label that such an ``if`` jumps to.  Reached
any other way (``if (r != 0) return r; __stack_chk_fail(); noreturn``) it is
the program's own abort path and stays.

**Guard folding.**  In the common shape ``if (canary == saved) return r;
__stack_chk_fail(); noreturn`` the ``if`` contains real code, so it cannot
be hidden whole.  When the condition only compares canary values and the
other path is only the failure, the ``if`` (and its ``else``) is hidden and
the real branch is *unwrapped*: it stays visible one level up.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .context import FunctionContext
from .errors import ParseError
from .models import MatchResult, Statement
from .names import (
    CFG_CHECK_SYMBOLS,
    CFG_DISPATCH_SYMBOLS,
    COOKIE_SYMBOLS,
    FAST_FAIL_STACK_COOKIE_CHECK_FAILURE,
    FASTFAIL_SYMBOLS,
    GS_CHECK_SYMBOLS,
    GS_EPILOG_SYMBOLS,
    GS_FAILURE_SYMBOLS,
    GS_PROLOG_SYMBOLS,
    PROBE_SYMBOLS,
    RTC_CHECK_SYMBOLS,
    STACK_FAIL_SYMBOLS,
    STACK_GUARD_SYMBOLS,
    canonical,
    frame_register,
    is_default_name,
    is_tls_base_read,
    is_tls_guard,
    tls_base,
    tls_colon_reference,
)
from .syntax import (
    ASSIGN,
    EXPR,
    GOTO,
    IF,
    LABEL,
    RETURN,
    TRAP,
    UNPACK,
    VAR_INIT,
    Binary,
    BnOp,
    Call,
    Cast,
    Index,
    Name,
    Node,
    Num,
    Shape,
    Unary,
    call_of,
    callee_name,
    iter_calls,
    node_reads,
    side_effect_free,
    strip_value_casts,
)

__all__ = [
    "Recognizer",
    "RecognizerResult",
    "MsvcGsRecognizer",
    "GccStackProtectorRecognizer",
    "CfgRecognizer",
    "ChkstkRecognizer",
    "MsvcEhPrologRecognizer",
    "MsvcRtcRecognizer",
    "builtin_recognizers",
    "all_recognizers",
    "BUILTIN_PATTERNS",
    "OPTIONAL_PATTERNS",
    "ALL_PATTERNS",
    "REASON_DISPATCH",
    "capped_notes",
]

Proposal = Tuple[str, Set[int], bool]
Leaf = Callable[[Node], Optional[str]]

REASON_DISPATCH = "it performs the program's real indirect call"
REASON_RECOGNISED = "recognised only"
MAX_NOTES = 32


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def classify(node: Optional[Node], leaf: Leaf, binary_ops: FrozenSet[str], unary_ops: FrozenSet[str] = frozenset()) -> Optional[FrozenSet[str]]:
    """Categories of the leaves of ``node``, or ``None`` if a part is not allowed.

    ``leaf`` names the category of a node it accepts as a whole (or returns
    ``None``).  Other nodes must be casts, zero/sign extensions, binary
    operators in ``binary_ops`` or unary operators in ``unary_ops``.
    """
    if node is None:
        return None
    categories: Set[str] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        category = leaf(current)
        if category is not None:
            categories.add(category)
            continue
        kind = type(current)
        if kind is Cast:
            stack.append(current.operand)  # type: ignore[attr-defined]
        elif kind is BnOp and len(current.args) == 1 and current.name.split(".")[0] in ("zx", "sx", "low"):  # type: ignore[attr-defined]
            stack.append(current.args[0])  # type: ignore[attr-defined]
        elif kind is Binary and current.op in binary_ops:  # type: ignore[attr-defined]
            stack.append(current.left)  # type: ignore[attr-defined]
            stack.append(current.right)  # type: ignore[attr-defined]
        elif kind is Unary and current.op in unary_ops:  # type: ignore[attr-defined]
            stack.append(current.operand)  # type: ignore[attr-defined]
        else:
            return None
    return frozenset(categories)


def _constant(node: Node) -> bool:
    if type(node) is Num:
        return node.value is not None  # type: ignore[attr-defined]
    return type(node) is Unary and node.op in ("-", "~") and type(node.operand) is Num  # type: ignore[attr-defined]


def _statement_call(shape: Shape, allow_result: bool, allow_tail: bool) -> Optional[Call]:
    """The call a statement consists of: ``f(...)``, ``x = f(...)`` (with
    ``allow_result``) or ``return f(...) __tailcall`` (with ``allow_tail``)."""
    if shape.form == EXPR:
        return call_of(shape.expr)
    if allow_result and shape.form in (VAR_INIT, ASSIGN) and shape.dest is not None and shape.op == "=":
        return call_of(shape.expr)
    if allow_result and shape.form == UNPACK and shape.op == "=" and len(shape.writes) == len(shape.values):
        return call_of(shape.expr)  # rax_1, rcx, rdx = __chkstk() (every target a plain variable)
    if allow_tail and shape.form == RETURN and shape.tail and shape.expr is not None and len(shape.values) == 1:
        return call_of(shape.expr)
    return None


def _pure_call(
    shape: Shape, family: FrozenSet[str], allow_result: bool, allow_tail: bool = False, distrusted: FrozenSet[str] = frozenset()
) -> bool:
    """Is the statement a call of a ``family`` routine with side-effect-free arguments?

    With ``allow_result`` the call may also be the value of ``x = call(...)``
    (the consistency rules then keep it visible if ``x`` is used); with
    ``allow_tail`` it may be a tail call that never returns
    (``noreturn __report_gsfailure(x) __tailcall``).  A callee named in
    ``distrusted`` (see :class:`~.context.FunctionContext`) never counts.
    """
    call = _statement_call(shape, allow_result, allow_tail)
    if call is None:
        return False
    callee = callee_name(call)
    if canonical(callee, family) is None or callee in distrusted:
        return False
    return all(side_effect_free(argument) for argument in call.args)


def _unnamed_call(shape: Shape, max_args: Optional[int] = None, distrusted: FrozenSet[str] = frozenset()) -> Optional[str]:
    """Name of the callee if the statement is ``sub_XXXX(<side-effect-free args>)``
    (with at most ``max_args`` arguments when given).  A callee named in
    ``distrusted`` (see :class:`~.context.FunctionContext`) never counts."""
    call = _statement_call(shape, False, False)
    if call is None or (max_args is not None and len(call.args) > max_args):
        return None
    name = callee_name(call)
    if not is_default_name(name) or name in distrusted or not all(side_effect_free(argument) for argument in call.args):
        return None
    return name


def _plain_definition(ctx: FunctionContext, position: int, shape: Shape, protected: FrozenSet[str]) -> Optional[str]:
    """Destination of ``x = ...`` / ``T x = ...`` if it is a local variable."""
    if shape.form not in (VAR_INIT, ASSIGN) or shape.dest is None:
        return None
    dest = shape.dest
    if ctx.is_global(position, dest) or canonical(dest, protected) is not None:
        return None
    return dest


def _with_terminators(ctx: FunctionContext, calls: Set[int]) -> Set[int]:
    """``calls`` plus the ``noreturn`` / trap that follows each of them."""
    path = set(calls)
    for position in calls:
        stop = ctx.following_noret(position)
        if stop >= 0:
            path.add(stop)
    return path


#: Structural kinds of a canary/cookie value (see :func:`value_kind`): the live
#: value (``("live",)``), a copy of the value loaded at one position
#: (``("copy", position)``), the difference of a copy and another canary value
#: (``("diff",)``), a constant (``("const", value)``), a frame address, and a
#: copy tested against zero (``("truth", result)``; a canary or cookie value
#: is never zero, so the test always has that result).
ValueKind = Tuple[object, ...]
Kinds = Dict[str, ValueKind]
LIVE: ValueKind = ("live",)
DIFF: ValueKind = ("diff",)
FRAME: ValueKind = ("frame",)
MAX_VALUE_DEPTH = 128  # deeper value expressions are never taken as a canary/cookie check


def _distinct_values(left: ValueKind, right: ValueKind) -> bool:
    """Two canary/cookie values that can differ: a copy and the live value, or
    copies of two different loads (never a value with itself)."""
    values = ("live", "copy")
    return left[0] in values and right[0] in values and left != right and "copy" in (left[0], right[0])


def _combine(op: str, left: ValueKind, right: ValueKind) -> Optional[ValueKind]:
    if op in ("==", "!="):
        # a check: two values that can differ, or a difference against zero
        if _distinct_values(left, right):
            return DIFF
        if (left == DIFF and right == ("const", 0)) or (right == DIFF and left == ("const", 0)):
            return DIFF
        if (left[0] == "copy" and right == ("const", 0)) or (right[0] == "copy" and left == ("const", 0)):
            return ("truth", op == "!=")
        return None
    if _distinct_values(left, right):
        return DIFF  # copy ^ live, copy - live, copy ^ copy of another load
    if left == FRAME and right[0] in ("live", "copy"):
        return right  # cookie ^ frame address (MSVC) still holds the cookie value
    if right == FRAME and left[0] in ("live", "copy"):
        return left
    return None  # guard ^ constant, copy - copy of the same load, ...


def value_kind(node: Optional[Node], leaf: Leaf, kinds: Kinds, ops: FrozenSet[str]) -> Optional[ValueKind]:
    """What canary/cookie value ``node`` holds (a :data:`ValueKind`), or ``None``.

    ``leaf`` classifies the leaves as :func:`classify` does (``taint`` names are
    looked up in ``kinds``); ``ops`` are the binary operators allowed.  Casts
    and zero/sign extensions keep the value.  Unlike :func:`classify` the result
    follows the structure, so ``copy == 0`` or ``guard ^ 1`` is not a check.
    """
    # iterative post-order walk: (node, depth, expanded)
    stack: List[Tuple[Node, int, bool]] = []
    results: List[Optional[ValueKind]] = []
    if node is None:
        return None
    stack.append((node, 0, False))
    while stack:
        current, depth, expanded = stack.pop()
        if expanded:
            right = results.pop()
            left = results.pop()
            combined = None if left is None or right is None else _combine(current.op, left, right)  # type: ignore[attr-defined]
            results.append(combined)
            continue
        if depth > MAX_VALUE_DEPTH:
            return None
        category = leaf(current)
        if category is not None:
            if category in ("guard", "cookie"):
                results.append(LIVE)
            elif category == "taint":
                results.append(kinds.get(current.text) if type(current) is Name else None)  # type: ignore[attr-defined]
            elif category == "const":
                results.append(("const", current.value if type(current) is Num else None))  # type: ignore[attr-defined]
            elif category == "frame":
                results.append(FRAME)
            else:
                results.append(None)
            continue
        kind = type(current)
        if kind is Cast:
            stack.append((current.operand, depth + 1, False))  # type: ignore[attr-defined]
        elif kind is BnOp and len(current.args) == 1 and current.name.split(".")[0] in ("zx", "sx", "low"):  # type: ignore[attr-defined]
            stack.append((current.args[0], depth + 1, False))  # type: ignore[attr-defined]
        elif kind is Binary and current.op in ops:  # type: ignore[attr-defined]
            stack.append((current, depth, True))
            stack.append((current.right, depth + 1, False))  # type: ignore[attr-defined]
            stack.append((current.left, depth + 1, False))  # type: ignore[attr-defined]
        else:
            results.append(None)
    return results[-1] if len(results) == 1 else None


def defined_kind(value: Optional[ValueKind], position: int) -> Optional[ValueKind]:
    """Kind of a variable assigned a value of kind ``value`` at ``position``:
    the live value becomes a copy of the load at ``position``."""
    if value == LIVE:
        return ("copy", position)
    if value is not None and value[0] in ("copy", "diff"):
        return value
    return None


CHECK = "check"  # a condition that compares canary/cookie values that can differ


def _comparison(shape: Shape, leaf: Leaf, ops: FrozenSet[str], kinds: Kinds) -> Optional[object]:
    """What the ``if`` condition is, for canary/cookie checks.

    :data:`CHECK` when it relates a saved copy with a value that can differ
    from it (the live value or a later load), or tests the difference of such
    values (``rdx_1 = var_10 - *(fsbase + 0x28); if (rdx_1 != 0)``).  ``True``
    or ``False`` when it only tests a copy against zero (``if (rax)``,
    ``if (rax == 0)``): a canary is never zero, so the result is fixed, and the
    condition may only be hidden where that result is the one the listing
    shows (see :func:`_check_predicates`).  ``None`` otherwise.  ``kinds``
    gives the :data:`ValueKind` of the copies (see :func:`value_kind`).
    """
    cond = shape.expr
    if cond is None:
        return None
    top = strip_value_casts(cond)
    negated = False
    while type(top) is Unary and top.op == "!":  # type: ignore[attr-defined]
        top = strip_value_casts(top.operand)  # type: ignore[attr-defined]
        negated = not negated
    if not (type(top) is Name or (type(top) is Binary and top.op in ("==", "!="))):  # type: ignore[attr-defined]
        return None
    if classify(cond, leaf, ops | {"==", "!="}, frozenset({"!"})) is None:
        return None
    kind = value_kind(top, leaf, kinds, ops | {"==", "!="})
    if kind == DIFF:
        return CHECK
    if kind is not None and kind[0] == "copy" and type(top) is Name:
        kind = ("truth", True)  # if (rax): a copy is never zero
    if kind is not None and kind[0] == "truth":
        return bool(kind[1]) != negated
    return None


def _check_predicates(verdict: Callable[[int], Optional[object]]) -> Tuple[Callable[[int], bool], Callable[[int], bool]]:
    """``(ok, bad)`` predicates from a :func:`_comparison` verdict per ``if``.

    ``ok`` accepts a condition whose true side is the normal path
    (``if (ok) return r;  F``), ``bad`` one whose true side is the failure
    (``if (bad) { F }``).  A real check counts on both sides; a fixed test
    only on the side it always takes, so hiding it never hides code that runs.
    """

    def ok(position: int) -> bool:
        result = verdict(position)
        return result == CHECK or result is True

    def bad(position: int) -> bool:
        result = verdict(position)
        return result == CHECK or result is False

    return ok, bad


def _accepted_ifs(ctx: FunctionContext, members: Set[int], accepts: Callable[[int], bool]) -> Set[int]:
    """``if`` statements (no ``else``) with an accepted condition whose body is in ``members``.

    Returns the headers together with their nested statements.
    """
    found: Set[int] = set()
    reach_end = -1  # one past the nested range of the last accepted if
    for position in sorted(ctx.enclosing_ifs(members)):
        if position < reach_end:
            continue  # nested in an accepted if: already included with its whole range
        if accepts(position):
            end = ctx.end(position)
            found.add(position)
            found.update(range(position + 1, end))
            reach_end = end
    return found


def _reached_by_check(
    ctx: FunctionContext, calls: Set[int], failure: Set[int], accepts: Callable[[int], bool], accepts_bad: Callable[[int], bool]
) -> Set[int]:
    """The members of ``calls`` that a canary/cookie comparison leads to.

    ``failure`` is the whole candidate failure path (the calls, their
    ``noreturn``, failure labels and the gotos to them).  A failure call
    counts only when it is

    * inside an ``if`` whose condition compares canary/cookie values
      (``if (bad) { F }``),
    * the failure side of a guard fold (``if (ok) return r;  F``,
      ``if (ok) {...} else { F }``), or
    * in the block of a failure label that at least one such ``if`` jumps
      to (``if (bad) goto L; ... L: F``; the consistency rules keep the block
      visible when another goto to it stays).

    A named failure routine reached by any other condition
    (``if (r != 0) return r;  __stack_chk_fail(); noreturn``) is the
    program's own abort path, exactly like an unnamed ``sub_...()`` there.
    """
    if not calls:
        return set()
    guarded = _accepted_ifs(ctx, failure, accepts_bad)
    folded = ctx.guard_folds(accepts, failure, accepts_bad)[0]
    reached = guarded | folded
    for position in failure:
        shape = ctx.shape(position)
        if shape.form == LABEL and shape.label and any(goto in guarded for goto in ctx.gotos_to(shape.label)):
            reached.update(ctx.following_run(position))
    return {position for position in calls if position in reached}


def _unguarded_gotos(ctx: FunctionContext, path: Set[int]) -> Set[int]:
    """Gotos to a failure label that are not the whole body of a hidden ``if``.

    Such a goto is reached from real code; it stays visible, and with it the
    label and the failure block it jumps to (consistency rule 5).
    """
    found: Set[int] = set()
    for position in path:
        if ctx.shape(position).form != GOTO:
            continue
        owner = ctx.parent(position)
        if owner < 0 or owner not in path or ctx.shape(owner).form != IF:
            found.add(position)
    return found


def is_thread_pointer_read(call: Call) -> bool:
    """Is ``call`` ``_ReadMSR(tpidr_el0)`` (or ``_ReadStatusReg(tpidr_el0)``)?"""
    if len(call.args) != 1:
        return False
    argument = strip_value_casts(call.args[0])
    return type(argument) is Name and is_tls_base_read(callee_name(call), argument.text)  # type: ignore[attr-defined]


def _note(notes: Dict[str, None], text: str) -> None:
    """Add a distinct hint (``notes`` is an insertion-ordered set); :func:`capped_notes` caps them."""
    notes.setdefault(text, None)


def capped_notes(notes: Sequence[str], limit: int, source: str = "") -> Tuple[str, ...]:
    """At most ``limit`` of ``notes``; past the cap the last one says how many were left out.

    ``source`` (a pattern name) keeps the markers of different recognizers
    apart when an engine merges their notes.
    """
    if len(notes) <= limit:
        return tuple(notes)
    shown = max(limit - 1, 0)
    what = "%s hints" % source if source else "hints"
    return tuple(notes[:shown]) + ("at least %d more %s not shown" % (len(notes) - shown, what),)


@dataclass
class RecognizerResult:
    """Everything one recognizer found in one function.

    ``matches`` as returned by :meth:`Recognizer.match`; ``reasons`` maps the
    index of every recognised statement that stays visible to the reason;
    ``unwrapped`` holds the indices of hidden guards whose branch stays
    visible; ``notes`` are hints for the user (inferred routine names).
    """

    matches: List[MatchResult] = field(default_factory=list)
    reasons: Dict[int, str] = field(default_factory=dict)
    unwrapped: FrozenSet[int] = frozenset()
    notes: Tuple[str, ...] = ()


# --------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------
class Recognizer:
    """Base class.  Subclasses set the class attributes and implement :meth:`propose`
    (or :meth:`propose_detailed` for guard folds and notes)."""

    name = ""
    title = ""
    description = ""
    needles: Tuple[str, ...] = ()
    default_enabled = True
    kept_reason = REASON_RECOGNISED
    # roles whose statements the engine leaves visible (and unreported) when
    # hiding them, together with every other pattern's hidden statements,
    # would empty a visible block or the function body
    optional_roles: FrozenSet[str] = frozenset()

    def propose(self, ctx: FunctionContext) -> List[Proposal]:  # pragma: no cover - abstract
        raise NotImplementedError

    def propose_detailed(self, ctx: FunctionContext) -> Tuple[List[Proposal], Set[int], Tuple[str, ...]]:
        """``(proposals, unwrap positions, notes)``; the default has no folds or notes."""
        return self.propose(ctx), set(), ()

    def _context(self, statements: Sequence[Statement], context: Optional[FunctionContext]) -> FunctionContext:
        if context is None:
            return FunctionContext(statements)
        if not isinstance(context, FunctionContext):
            raise ParseError("context must be a FunctionContext")
        same = len(context.statements) == len(statements) and all(
            mine is theirs for mine, theirs in zip(context.statements, statements)
        )
        if not same:
            raise ParseError("context was built for a different statement list")
        return context

    def analyze(self, statements: Sequence[Statement], context: Optional[FunctionContext] = None) -> RecognizerResult:
        """Matches, reasons, unwrapped guards and notes for ``statements``."""
        ctx = self._context(statements, context)
        if ctx.n == 0 or (self.needles and not ctx.mentions(self.needles)):
            return RecognizerResult()
        proposals, unwrap, notes = self.propose_detailed(ctx)
        wanted: Set[int] = set()
        for _role, positions, hidden in proposals:
            if hidden:
                wanted |= positions
        kept, why = ctx.enforce_detailed(wanted, unwrap)
        results: List[MatchResult] = []
        reasons: Dict[int, str] = {}
        for role, positions, hidden in proposals:
            if not positions:
                continue
            if hidden:
                shown = positions & kept
                revealed = positions - kept
                if shown:
                    results.append(MatchResult(ctx.indices(shown), self.name, role, True))
                if revealed:
                    results.append(MatchResult(ctx.indices(revealed), self.name, role, False))
                    for position in revealed:
                        reasons.setdefault(ctx.index(position), why.get(position, REASON_RECOGNISED))
            else:
                results.append(MatchResult(ctx.indices(positions), self.name, role, False))
                for position in positions:
                    reasons.setdefault(ctx.index(position), self.kept_reason)
        unwrapped = frozenset(ctx.indices(ctx.unwrapped_after(kept, unwrap)))
        return RecognizerResult(results, reasons, unwrapped, tuple(notes))

    def match(self, statements: Sequence[Statement], context: Optional[FunctionContext] = None) -> List[MatchResult]:
        """Matches in ``statements``, hidden ones first within each role.

        Statements the consistency rules keep visible are reported with
        ``hidden=False`` under the same role.
        """
        return self.analyze(statements, context).matches

    def recognize(self, statements: Sequence[Statement], context: Optional[FunctionContext] = None) -> List[int]:
        """Sorted indices of the statements this recognizer hides on its own."""
        hidden: Set[int] = set()
        for result in self.match(statements, context):
            if result.hidden:
                hidden.update(result.stmt_indices)
        return sorted(hidden)

    def __repr__(self) -> str:
        return "<%s %s>" % (type(self).__name__, self.name)


# --------------------------------------------------------------------------
# MSVC /GS
# --------------------------------------------------------------------------
class MsvcGsRecognizer(Recognizer):
    name = "MSVC_GS"
    title = "MSVC /GS stack cookie"
    description = (
        "Hides the __security_cookie setup (cookie XOR frame address), copies of it, the "
        "__security_check_cookie call (or __SEH_epilog4_GS / __EH_epilog3_GS), __report_gsfailure and "
        "__fastfail(2) paths with the comparison guarding them, and declarations only they use."
    )
    needles = ("security_c", "report_gsfailure", "epilog4_GS", "epilog3_GS", "epilog4_gs", "epilog3_gs")
    _XOR_OPS = frozenset({"^", "+", "-"})

    def propose_detailed(self, ctx: FunctionContext) -> Tuple[List[Proposal], Set[int], Tuple[str, ...]]:
        tainted: Set[str] = set()
        kinds: Kinds = {}  # the cookie value each copy holds (see value_kind)

        def leaf(node: Node) -> Optional[str]:
            kind = type(node)
            if kind is Name:
                text = node.text  # type: ignore[attr-defined]
                if canonical(text, COOKIE_SYMBOLS):
                    return "cookie"
                if text in tainted:
                    return "taint"
                if frame_register(text):
                    return "frame"
                return None
            if kind is Unary:
                operand = strip_value_casts(node.operand)  # type: ignore[attr-defined]
                if node.op == "&" and type(operand) is Name:  # type: ignore[attr-defined]
                    return "frame"
                if node.op == "*" and type(operand) is Name and canonical(operand.text, COOKIE_SYMBOLS):  # type: ignore[attr-defined]
                    return "cookie"
            if _constant(node):
                return "const"
            return None

        setups: Set[int] = set()
        checks: Set[int] = set()
        failures: Set[int] = set()
        guarded: Set[int] = set()
        notes: Dict[str, None] = {}
        # cookie copies at each if, limited to the names its condition reads
        # (the only ones accepts() can look up)
        snapshots: Dict[int, Tuple[Tuple[str, ValueKind], ...]] = {}
        for position in range(ctx.n):
            shape = ctx.shape(position)
            if shape.form == IF:
                names = node_reads(shape.expr)
                snapshots[position] = tuple((name, kinds[name]) for name in sorted(names) if name in tainted and name in kinds)
            dest = _plain_definition(ctx, position, shape, COOKIE_SYMBOLS)
            if dest is not None and shape.op in ("=", "^="):
                categories = classify(shape.expr, leaf, self._XOR_OPS)
                if categories is not None and shape.op == "^=" and dest in tainted:
                    categories = categories | {"taint"}  # x ^= frame keeps a cookie value a cookie value
                if categories is not None and categories & {"cookie", "taint"}:
                    value = value_kind(shape.expr, leaf, kinds, self._XOR_OPS)
                    if shape.op == "^=":
                        previous = kinds.get(dest) if dest in tainted else None
                        value = None if previous is None or value is None else _combine("^", previous, value)
                    setups.add(position)
                    tainted.add(dest)
                    result = defined_kind(value, position)
                    if result is None:
                        kinds.pop(dest, None)
                    else:
                        kinds[dest] = result
                    continue
            tainted.difference_update(shape.writes)  # redefined by other code: no longer a cookie value
            for name in shape.writes:
                kinds.pop(name, None)
            if _pure_call(shape, GS_CHECK_SYMBOLS | GS_EPILOG_SYMBOLS, allow_result=True, distrusted=ctx.distrusted):
                checks.add(position)
            elif _pure_call(shape, GS_FAILURE_SYMBOLS, allow_result=False):
                failures.add(position)
            elif _pure_call(shape, GS_FAILURE_SYMBOLS, allow_result=False, allow_tail=True):
                guarded.add(position)  # a tail call is control flow: hidden only with its guard
            elif self._fastfail(shape):
                guarded.add(position)
            else:
                unnamed = _unnamed_call(shape, distrusted=ctx.distrusted)
                if unnamed is not None and self._cookie_argument(shape, leaf):
                    checks.add(position)
                    _note(
                        notes,
                        "%s is called with only the cookie value XOR the frame address, like "
                        "__security_check_cookie; renaming it makes the match explicit." % unnamed,
                    )

        def verdict(position: int) -> Optional[object]:
            # the cookie copies as they were when the program reaches this if
            nonlocal tainted, kinds
            kinds = dict(snapshots.get(position, ()))
            tainted = set(kinds)
            return _comparison(ctx.shape(position), leaf, self._XOR_OPS, kinds)

        accepts, accepts_bad = _check_predicates(verdict)

        # A check call followed by a trap is the failure side of an inline check.
        check_stops = {ctx.following_noret(position) for position in checks} - {-1}
        others = _with_terminators(ctx, guarded) | checks | check_stops
        # __report_gsfailure counts only where a cookie comparison leads to it
        candidate = _with_terminators(ctx, failures)
        candidate |= ctx.failure_labels(candidate)
        failures = _reached_by_check(ctx, failures, candidate | others, accepts, accepts_bad)
        path = _with_terminators(ctx, failures)
        failing = path | others
        path |= ctx.failure_labels(path)
        # an if around the failure is hidden only when it compares the cookie
        path |= _accepted_ifs(ctx, path, accepts_bad)
        path -= _unguarded_gotos(ctx, path)
        path |= _accepted_ifs(ctx, failing, accepts_bad) - checks
        folded, unwrap = ctx.guard_folds(accepts, failing | path, accepts_bad)
        checks |= check_stops
        path |= folded - checks
        core = setups | checks | path
        declarations = ctx.related_declarations(core) - core
        proposals = [
            ("cookie setup", setups, True),
            ("cookie check", checks, True),
            ("failure path", path, True),
            ("declaration", declarations, True),
        ]
        return proposals, unwrap, capped_notes(list(notes), MAX_NOTES, self.name)

    @staticmethod
    def _fastfail(shape: Shape) -> bool:
        """``__fastfail(2)`` (FAST_FAIL_STACK_COOKIE_CHECK_FAILURE) or ``trap(0x29)``."""
        if shape.form == TRAP:
            call = call_of(shape.expr)
            return call is not None and len(call.args) == 1 and type(call.args[0]) is Num and call.args[0].value == 0x29  # type: ignore[attr-defined]
        call = _statement_call(shape, False, False)
        if call is None or canonical(callee_name(call), FASTFAIL_SYMBOLS) is None or len(call.args) != 1:
            return False
        code = strip_value_casts(call.args[0])
        return type(code) is Num and code.value == FAST_FAIL_STACK_COOKIE_CHECK_FAILURE  # type: ignore[attr-defined]

    @staticmethod
    def _cookie_argument(shape: Shape, leaf: Leaf) -> bool:
        call = _statement_call(shape, False, False)
        if call is None or len(call.args) != 1:
            return False
        categories = classify(call.args[0], leaf, MsvcGsRecognizer._XOR_OPS)
        return categories is not None and "frame" in categories and bool(categories & {"cookie", "taint"})

    def propose(self, ctx: FunctionContext) -> List[Proposal]:
        return self.propose_detailed(ctx)[0]


# --------------------------------------------------------------------------
# GCC / Clang -fstack-protector
# --------------------------------------------------------------------------
class GccStackProtectorRecognizer(Recognizer):
    name = "GCC_STACK_PROTECTOR"
    title = "GCC/Clang stack protector"
    description = (
        "Hides canary loads from __stack_chk_guard or a TLS slot (fs:0x28, gs:0x28, gs:0x14, "
        "tpidr_el0+0x28, r13-0x7010, r2-0x7008, g7+0x28), the __stack_chk_fail() call and its "
        "noreturn, the canary comparison, and declarations only they use."
    )
    needles = (
        "stack_chk", "guard_local", "stack_smash", "fsbase", "gsbase", "fs:", "gs:", "tpidr_el0", "0x7010", "0x7008", "g7",
    )
    _CANARY_OPS = frozenset({"^", "-", "==", "!="})

    def propose_detailed(self, ctx: FunctionContext) -> Tuple[List[Proposal], Set[int], Tuple[str, ...]]:
        failures = {
            position
            for position in range(ctx.n)
            if _pure_call(ctx.shape(position), STACK_FAIL_SYMBOLS, allow_result=False, allow_tail=True)
        }
        # TLS canary slots only count on targets that use them (not Windows/UEFI)
        tls = ctx.tls_canaries
        if failures:
            result = self._propose(ctx, failures, tls, {})
            if result is not None:
                return result
        # No named failure routine that a canary check leads to: look for an
        # unnamed noreturn call without arguments (like __stack_chk_fail) that
        # sits exactly where __stack_chk_fail would (a stripped static binary).
        unnamed: Dict[int, str] = {}
        for position in range(ctx.n):
            name = _unnamed_call(ctx.shape(position), max_args=0, distrusted=ctx.distrusted)
            if name is not None and ctx.following_noret(position) >= 0:
                unnamed[position] = name
        if unnamed:
            result = self._propose(ctx, set(unnamed), tls, unnamed)
            if result is not None:
                return result
        # no failure path: only loads from the named guard symbol remain
        fallback = self._propose(ctx, set(), False, {})
        assert fallback is not None
        return fallback

    def _propose(
        self, ctx: FunctionContext, failures: Set[int], allow_tls: bool, unnamed: Dict[int, str]
    ) -> Optional[Tuple[List[Proposal], Set[int], Tuple[str, ...]]]:
        """Proposals for the failure calls ``failures``, or ``None`` when no
        canary comparison leads to any of them (with ``failures`` empty only
        the canary loads are proposed)."""
        tainted: Set[str] = set()
        kinds: Kinds = {}  # the canary value each copy holds (see value_kind)
        # Variables assigned the bare guard symbol: depending on the platform
        # that is the canary or the address of the canary (MinGW .refptr,
        # Mach-O and ELF GOT slots), so a load through them is a canary read.
        maybe_address: Set[str] = set()
        # Variables holding the AArch64 thread pointer (_ReadMSR(tpidr_el0)).
        bases: Dict[str, str] = {}

        def guard_name(node: Node) -> bool:
            return type(node) is Name and canonical(node.text, STACK_GUARD_SYMBOLS) is not None  # type: ignore[attr-defined]

        def base_key(node: Node) -> Optional[str]:
            if type(node) is Call and is_thread_pointer_read(node):
                return "tpidr_el0"  # *(_ReadMSR(tpidr_el0) + 0x28)
            if type(node) is not Name:
                return None
            text = node.text  # type: ignore[attr-defined]
            return bases.get(text) or tls_base(text)

        def tls_slot(node: Node) -> bool:
            node = strip_value_casts(node)
            if type(node) is not Binary or node.op not in ("+", "-"):  # type: ignore[attr-defined]
                return False
            left = strip_value_casts(node.left)  # type: ignore[attr-defined]
            right = strip_value_casts(node.right)  # type: ignore[attr-defined]
            pairs = ((left, right), (right, left)) if node.op == "+" else ((left, right),)  # type: ignore[attr-defined]
            for base, offset in pairs:
                key = base_key(base)
                if key is None:
                    continue
                if type(offset) is Num and offset.value is not None:  # type: ignore[attr-defined]
                    value = offset.value if node.op == "+" else -offset.value  # type: ignore[attr-defined]
                    if is_tls_guard(key, value):
                        return True
                elif node.op == "+" and key in ("fs", "gs"):  # type: ignore[attr-defined]
                    # per-CPU guard: *(gsbase + &__stack_chk_guard)
                    target = strip_value_casts(offset.operand) if type(offset) is Unary and offset.op == "&" else offset  # type: ignore[attr-defined]
                    if guard_name(target):
                        return True
            return False

        def leaf(node: Node) -> Optional[str]:
            kind = type(node)
            if kind is Name:
                text = node.text  # type: ignore[attr-defined]
                if text in tainted:
                    return "taint"
                if guard_name(node):
                    return "guard"
                if allow_tls:
                    slot = tls_colon_reference(text)
                    if slot is not None and is_tls_guard(*slot):
                        return "guard"
                return None
            if kind is Unary and node.op == "*":  # type: ignore[attr-defined]
                inner = strip_value_casts(node.operand)  # type: ignore[attr-defined]
                if guard_name(inner):
                    return "guard"
                if type(inner) is Name and inner.text in maybe_address:  # type: ignore[attr-defined]
                    return "guard"
                if type(inner) is Unary and inner.op == "*" and guard_name(strip_value_casts(inner.operand)):  # type: ignore[attr-defined]
                    return "guard"
                if allow_tls and tls_slot(inner):
                    return "guard"
                return None
            if kind is Index:
                base = strip_value_casts(node.base)  # type: ignore[attr-defined]
                index = node.index  # type: ignore[attr-defined]
                if guard_name(base) and type(index) is Num and index.value == 0:  # type: ignore[attr-defined]
                    return "guard"
                return None
            if _constant(node):
                return "const"
            return None

        loads: Set[int] = set()
        # canary state at each if, limited to the names its condition reads
        # (the only ones leaf() and base_key() can look up)
        snapshots: Dict[
            int, Tuple[FrozenSet[str], FrozenSet[str], Tuple[Tuple[str, str], ...], Tuple[Tuple[str, ValueKind], ...]]
        ] = {}
        for position in range(ctx.n):
            shape = ctx.shape(position)
            if shape.form == IF:
                names = node_reads(shape.expr)
                snapshots[position] = (
                    frozenset(name for name in names if name in tainted),
                    frozenset(name for name in names if name in maybe_address),
                    tuple((name, bases[name]) for name in sorted(names) if name in bases),
                    tuple((name, kinds[name]) for name in sorted(names) if name in tainted and name in kinds),
                )
            dest = _plain_definition(ctx, position, shape, STACK_GUARD_SYMBOLS)
            if dest is not None and shape.op == "=":
                if allow_tls and self._thread_pointer(shape):
                    loads.add(position)
                    bases[dest] = "tpidr_el0"
                    tainted.discard(dest)
                    kinds.pop(dest, None)
                    continue
                categories = classify(shape.expr, leaf, self._CANARY_OPS, frozenset({"!"}))
                if categories is not None and categories & {"guard", "taint"}:
                    result = defined_kind(value_kind(shape.expr, leaf, kinds, self._CANARY_OPS), position)
                    if result is None:
                        kinds.pop(dest, None)
                    else:
                        kinds[dest] = result
                    loads.add(position)
                    tainted.add(dest)
                    maybe_address.discard(dest)
                    bases.pop(dest, None)
                    value = strip_value_casts(shape.expr) if shape.expr is not None else None
                    if value is not None and guard_name(value):
                        maybe_address.add(dest)
                    continue
            elif shape.form == EXPR and shape.expr is not None and type(strip_value_casts(shape.expr)) is not Call:
                # a stand-alone canary read: ``*(fsbase + 0x28)`` (from ``sub rax, fs:[0x28]``)
                categories = classify(shape.expr, leaf, self._CANARY_OPS, frozenset({"!"}))
                if categories is not None and categories & {"guard", "taint"} and side_effect_free(shape.expr):
                    loads.add(position)
                    continue
            # redefined by other code: no longer a canary value
            tainted.difference_update(shape.writes)
            maybe_address.difference_update(shape.writes)
            for name in shape.writes:
                bases.pop(name, None)
                kinds.pop(name, None)

        def verdict(position: int) -> Optional[object]:
            # the canary copies as they were when the program reaches this if
            nonlocal tainted, maybe_address, bases, kinds
            taint, addresses, base_items, kind_items = snapshots.get(position, (frozenset(), frozenset(), (), ()))
            tainted, maybe_address, bases, kinds = set(taint), set(addresses), dict(base_items), dict(kind_items)
            return _comparison(ctx.shape(position), leaf, self._CANARY_OPS, kinds)

        accepts, accepts_bad = _check_predicates(verdict)

        failure = _with_terminators(ctx, failures)
        failure |= ctx.failure_labels(failure)
        notes: Dict[str, None] = {}
        # a failure call (named or not) counts only where a canary comparison
        # leads to it; any other condition before it is the program's own
        confirmed = _reached_by_check(ctx, failures, failure, accepts, accepts_bad)
        if failures and not confirmed:
            return None
        for position in sorted(confirmed):
            if position in unnamed:
                _note(
                    notes,
                    "%s is called where __stack_chk_fail is expected (after a canary check); renaming it "
                    "to __stack_chk_fail makes the match explicit." % unnamed[position],
                )
        failure = _with_terminators(ctx, confirmed)
        failure |= ctx.failure_labels(failure)
        # an if around the failure is hidden only when it compares the canary
        path = failure | _accepted_ifs(ctx, failure, accepts_bad)
        path -= _unguarded_gotos(ctx, path)
        folded, unwrap = ctx.guard_folds(accepts, path, accepts_bad)
        path |= folded
        # a failure tail call (``return __stack_chk_fail() __tailcall``) is
        # control flow: it is hidden only together with the check guarding it
        covered = set(folded)
        reach_end = -1  # one past the nested range of the last if added
        for position in sorted(path):
            if position < reach_end or ctx.shape(position).form != IF:
                continue  # an if nested in one already added adds nothing
            end = ctx.end(position)
            covered.update(range(position + 1, end))
            reach_end = end
        path -= {
            position for position in path
            if ctx.shape(position).form == RETURN and position not in covered
        }
        checks = {position for position in path if ctx.shape(position).form == IF or position in folded and position not in failure}
        calls = path - checks
        core = loads | path
        declarations = ctx.related_declarations(core) - core
        proposals = [
            ("canary load", loads, True),
            ("canary check", checks, True),
            ("failure call", calls, True),
            ("declaration", declarations, True),
        ]
        return proposals, unwrap, capped_notes(list(notes), MAX_NOTES, self.name)

    @staticmethod
    def _thread_pointer(shape: Shape) -> bool:
        """``x = _ReadMSR(tpidr_el0)`` / ``_ReadStatusReg(tpidr_el0)``."""
        call = call_of(shape.expr)
        return call is not None and is_thread_pointer_read(call)

    def propose(self, ctx: FunctionContext) -> List[Proposal]:
        return self.propose_detailed(ctx)[0]


# --------------------------------------------------------------------------
# Control Flow Guard
# --------------------------------------------------------------------------
class CfgRecognizer(Recognizer):
    name = "CFG"
    title = "MSVC Control Flow Guard"
    description = (
        "Hides calls of the CFG check routines (_guard_check_icall, __guard_check_icall_fptr, "
        "__os_arm64x_check_icall ...). Calls through the dispatch routines perform the real indirect "
        "call and are only reported."
    )
    needles = ("guard_", "arm64x_")
    kept_reason = REASON_DISPATCH

    def propose(self, ctx: FunctionContext) -> List[Proposal]:
        checks: Set[int] = set()
        dispatch: Set[int] = set()
        for position in range(ctx.n):
            shape = ctx.shape(position)
            if _pure_call(shape, CFG_CHECK_SYMBOLS, allow_result=True, distrusted=ctx.distrusted):
                checks.add(position)
                continue
            for node in (shape.expr, shape.target) + shape.values:
                if any(canonical(callee_name(call), CFG_DISPATCH_SYMBOLS) for call in iter_calls(node)):
                    dispatch.add(position)
                    break
        return [("check call", checks, True), ("dispatch call", dispatch, False)]


# --------------------------------------------------------------------------
# stack probes
# --------------------------------------------------------------------------
class ChkstkRecognizer(Recognizer):
    name = "CHKSTK"
    title = "Stack probe"
    description = (
        "Hides stand-alone stack-probe calls (__chkstk, _alloca_probe, ___chkstk_ms, __probestack, "
        "__morestack ...) and an if that only guards one."
    )
    needles = ("chkstk", "alloca_probe", "probestack", "morestack")
    optional_roles = frozenset({"declaration"})

    def propose(self, ctx: FunctionContext) -> List[Proposal]:
        probes = {
            position
            for position in range(ctx.n)
            if _pure_call(ctx.shape(position), PROBE_SYMBOLS, allow_result=True, distrusted=ctx.distrusted)
        }
        # declarations of a probe's separately declared results (``int64_t
        # rax`` ... ``rax = __chkstk()``); they count towards an if's body, so
        # an if around only them and the probe still folds as a probe check
        results = ctx.related_declarations(probes) - probes
        ordered = sorted(probes)
        guards = {
            guard
            for guard in ctx.enclosing_ifs(probes | results)
            if bisect_left(ordered, ctx.end(guard)) > bisect_left(ordered, guard)  # holds a probe
        }
        # plus the declarations of the guard's variables; the consistency
        # rules keep any declaration a visible statement still uses
        declarations = (results | ctx.related_declarations(guards)) - guards - probes
        dropped, dependent = _settle_optional(ctx, declarations, probes | guards, guards)
        return [
            ("probe call", probes, True),
            ("probe check", guards - dependent, True),
            ("declaration", declarations - dropped, True),
        ]


def _settle_optional(
    ctx: FunctionContext,
    optional: Set[int],
    required: Set[int],
    foldable: Set[int] | FrozenSet[int],
    unwrap: Set[int] | FrozenSet[int] = frozenset(),
) -> Tuple[Set[int], Set[int]]:
    """``(dropped, dependent)``: the optional statements to leave visible and the claims that fall with them.

    ``optional`` and ``required`` are the statements proposed for hiding;
    ``foldable`` are the required ones (guards) that were folded because
    their whole body was proposed.  A foldable guard holding a statement that
    stays visible (one nobody hides, or a dropped one) cannot be hidden: it
    is ``dependent`` and no longer claimed, so the consistency rules never
    treat it as hidden (their empty-function check would otherwise reveal
    every other pattern's statements).  A hidden guard in ``unwrap`` keeps
    its branch visible and stops that walk.  Optional declarations of the
    variables a dependent guard reads stay visible with it.

    An optional statement (a probe result's declaration) is dropped when
    hiding it would empty a visible block or the function body (see
    :func:`_keep_block_content`).  Declarations of a value a required
    statement produces (``rax = __chkstk()``) are dropped first; any other
    optional declaration only when its block is still emptied without them.
    The empty-block check runs once: a dependent guard holds a visible
    statement, so no block is newly emptied by the walk, and leaving more
    statements visible never empties one either.
    """
    hidden = set(optional) | set(required)
    live = set(optional) - set(required)
    dropped: Set[int] = set()
    dependent: Set[int] = set()
    seen: Set[int] = set()

    def fall(sources: Iterable[int]) -> None:
        pending = sorted(sources)
        while pending:
            fresh: Set[int] = set()
            for position in pending:
                owner = ctx.parent(position)
                while owner >= 0 and owner in hidden and owner not in unwrap and owner not in seen:
                    seen.add(owner)
                    if owner in foldable:
                        fresh.add(owner)
                    owner = ctx.parent(owner)
            dependent.update(fresh)
            hidden.difference_update(fresh)
            # a declaration the visible guard reads stays too (and so do the guards around it)
            orphans = (live & ctx.related_declarations(fresh)) - dropped if fresh else set()
            dropped.update(orphans)
            hidden.difference_update(orphans)
            pending = sorted(orphans)

    fall(position for position in range(ctx.n) if position not in hidden)
    names: Set[str] = set()
    for position in required:
        names.update(ctx.writes(position))
    produced = {position for name in names for position in ctx.declarations(name)} & live
    for first in (True, False):
        tier = (produced if first else live - produced) - dropped
        gone = tier - _keep_block_content(ctx, tier, hidden, unwrap)
        dropped.update(gone)
        hidden.difference_update(gone)
        fall(gone)
    return dropped, dependent


def _keep_block_content(
    ctx: FunctionContext, declarations: Set[int], hidden: Set[int], unwrap: Set[int] | FrozenSet[int] = frozenset()
) -> Set[int]:
    """``declarations`` without those whose hiding would empty a visible block or the function body.

    The consistency rules reveal a block (or the whole function) that would
    be left empty, which would bring back the statements hidden without them.
    ``hidden`` is every statement that would be hidden (``declarations``
    included); a hidden guard in ``unwrap`` keeps its branch visible, so it
    owns a block of its own.  :func:`_settle_optional` calls this (in the
    recognizer and again in the engine, with the hidden statements of every
    pattern combined).
    """
    if not declarations:
        return set()
    ordered = sorted(hidden)
    top_level = ctx.children(-1)
    function_emptied = all(position in hidden for position in top_level) and not any(p in unwrap for p in top_level)
    owners: Dict[int, int] = {}  # parent -> nearest owner of a block (memoised: nesting may be deep)
    kept: Set[int] = set()
    for position in declarations:
        start = ctx.parent(position)
        owner = owners.get(start)
        if owner is None:
            owner = start
            while owner >= 0 and owner in hidden and owner not in unwrap:
                owner = ctx.parent(owner)
            owners[start] = owner
        if owner < 0:
            emptied = function_emptied
        else:
            # every statement nested in the owner is hidden
            emptied = bisect_left(ordered, ctx.end(owner)) - bisect_left(ordered, owner + 1) == ctx.end(owner) - owner - 1
        if not emptied:
            kept.add(position)
    return kept


# --------------------------------------------------------------------------
# opt-in patterns
# --------------------------------------------------------------------------
class MsvcEhPrologRecognizer(Recognizer):
    name = "MSVC_EH_PROLOG"
    title = "MSVC EH/SEH prolog helpers with /GS"
    description = (
        "Hides the 32-bit __SEH_prolog4_GS / __EH_prolog3_GS / __EH_prolog3_catch_GS calls. They set up "
        "the stack cookie and the exception-handling frame, so this pattern is off by default."
    )
    needles = ("prolog4_GS", "prolog3_GS", "prolog3_catch_GS", "prolog4_gs", "prolog3_gs", "prolog3_catch_gs")
    default_enabled = False

    def propose(self, ctx: FunctionContext) -> List[Proposal]:
        helpers = {
            position
            for position in range(ctx.n)
            if _pure_call(ctx.shape(position), GS_PROLOG_SYMBOLS, allow_result=True, distrusted=ctx.distrusted)
        }
        return [("prolog helper", helpers, True)]


class MsvcRtcRecognizer(Recognizer):
    name = "MSVC_RTC"
    title = "MSVC /RTC stack-frame checks"
    description = (
        "Hides the run-time stack checks of MSVC debug builds (_RTC_CheckEsp, _RTC_CheckStackVars, "
        "_RTC_CheckStackVars2). Off by default."
    )
    needles = ("RTC_Check", "rtc_check", "RTC_CHECK")
    default_enabled = False

    def propose(self, ctx: FunctionContext) -> List[Proposal]:
        checks = {
            position
            for position in range(ctx.n)
            if _pure_call(ctx.shape(position), RTC_CHECK_SYMBOLS, allow_result=True, distrusted=ctx.distrusted)
        }
        return [("stack check", checks, True)]


BUILTIN_PATTERNS = ("MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK")
OPTIONAL_PATTERNS = ("MSVC_EH_PROLOG", "MSVC_RTC")
ALL_PATTERNS = BUILTIN_PATTERNS + OPTIONAL_PATTERNS


def builtin_recognizers() -> List[Recognizer]:
    """Fresh instances of the four default recognizers, in :data:`BUILTIN_PATTERNS` order."""
    return [MsvcGsRecognizer(), GccStackProtectorRecognizer(), CfgRecognizer(), ChkstkRecognizer()]


def all_recognizers() -> List[Recognizer]:
    """Fresh instances of every recognizer (:data:`ALL_PATTERNS` order), opt-in ones included."""
    return builtin_recognizers() + [MsvcEhPrologRecognizer(), MsvcRtcRecognizer()]
