"""Binary Ninja side of Boilerplate Hider.

* :func:`statements_from_hlil` walks a function's HLIL abstract syntax tree
  (the form linear view shows) and produces one core ``Statement`` per HLIL
  statement, plus synthetic ``else`` / ``default`` / closing ``while``
  statements, with the nesting depth of each.
* :func:`analyze_hlil` runs the core engine and maps hidden statements back
  to HLIL instruction indices.  An instruction is hidden only when *every*
  statement that maps to it is hidden.  The result also says which visible
  instructions move one or more indentation levels up because the guard
  around them was folded away (:class:`RenderPlan`).
* :class:`AnalysisCache` keeps recent results per function; an entry is
  reused only while the function's HLIL object is unchanged.  Its size is
  bounded by entries *and* by the size of the cached results (a render plan
  weighs what it holds, a parsed function its statements).  Parsed
  functions are cached separately, so a changed setting only re-runs the
  recognizers.  :func:`forget_view` drops everything of a closed view.
* :class:`BackgroundAnalyzer` analyses large functions on a worker thread;
  the render layer shows their lines unchanged until the result is ready and
  then asks the UI to repaint.
* :func:`make_render_layer_class` builds the ``RenderLayer`` that drops the
  hidden lines from HLIL and pseudo-language views (linear and graph) and,
  if asked to, marks where lines were hidden (one comment per run, or one
  summary per function).  In graph view, blocks that held nothing but hidden
  lines are removed from the graph where that keeps it connected.  SSA forms
  and lower ILs are never changed.  Any error in a render callback leaves the
  lines untouched.
"""

from __future__ import annotations

import dataclasses
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core.context import MAX_DISTRUSTED, FunctionContext
from .core.engine import SKIP_RUNTIME, SKIP_TOO_COMPLEX, SKIP_TOO_LARGE, Analysis, HiderEngine
from .core.errors import HiderError, LimitExceeded, ParseError
from .core.models import MAX_DEPTH, MAX_REFS, MAX_STATEMENT_TEXT, Statement
from .core.names import (
    CFG_CHECK_SYMBOLS,
    GS_CHECK_SYMBOLS,
    GS_FAILURE_SYMBOLS,
    MAX_TARGET_CHARS,
    STACK_FAIL_SYMBOLS,
    canonical,
    is_default_name,
    is_unconditional_routine,
)
from .core.report import MAX_SETTING_KEY, FunctionReport, ScanReport, explain_skip, function_report, render_listing

__all__ = [
    "LOGGER_NAME",
    "LAYER_NAME",
    "PLACEHOLDER_TEXT",
    "PENDING_TEXT",
    "DEFAULT_MAX_STATEMENTS",
    "MARKERS_OFF",
    "MARKERS_PER_RUN",
    "MARKERS_PER_FUNCTION",
    "MARKER_MODES",
    "HlilStatements",
    "FunctionAnalysis",
    "PreparedFunction",
    "RenderOptions",
    "RenderPlan",
    "AnalysisCache",
    "BackgroundAnalyzer",
    "statements_from_hlil",
    "prepare_hlil",
    "distrusted_routines",
    "MAX_RUNTIME_ROUTINE_BYTES",
    "analyze_hlil",
    "analyze_prepared",
    "analyze_function",
    "function_target",
    "render_plan",
    "hidden_instructions",
    "forget_view",
    "filter_body_lines",
    "filter_block_lines",
    "filter_flow_graph",
    "make_render_layer_class",
    "build_function_report",
    "build_listing",
    "scan_view",
    "view_name",
    "marker_text",
    "summary_text",
    "skip_marker_text",
    "PrototypeChange",
    "RUNTIME_PROTOTYPE_NAMES",
    "runtime_prototype_changes",
    "apply_runtime_prototypes",
]

LOGGER_NAME = "BoilerplateHider"
LAYER_NAME = "Boilerplate Hider"
PLACEHOLDER_TEXT = "/* boilerplate hidden */"
PENDING_TEXT = "/* Boilerplate Hider: analysing this function... */"
DEFAULT_MAX_STATEMENTS = 20000
CACHE_CAPACITY = 256
CACHE_MAX_STATEMENTS = 400_000
MAX_LISTING_STATEMENTS = 200_000  # the core's hard limit (core.context.MAX_STATEMENTS)
PREPARED_CAPACITY = 8
PREPARED_MAX_STATEMENTS = 100_000
# Functions with more HLIL instructions are analysed on the background worker
# (when the UI can be asked to repaint); smaller ones take a few milliseconds.
SYNC_INSTRUCTIONS = 1500
MAX_PENDING = 32
# Closed views whose epoch an AnalysisCache remembers (see AnalysisCache.epoch).
MAX_FORGOTTEN_VIEWS = 1024
MAX_LOGGED_ERRORS = 32
# Statements this long may defeat the text parser; ask BN which variables they use.
KNOWN_VARS_THRESHOLD = 2048
# A function of the binary that carries the name of a routine hidden by name alone
# (__security_check_cookie, the CFG checks, stack probes, the EH/SEH prolog helpers,
# the /RTC checks) but is larger than this is not that routine: calls to it stay
# visible.  The real routines are a few dozen to a few hundred bytes.
MAX_RUNTIME_ROUTINE_BYTES = 0x400
MAX_CODE_TARGETS = 64  # called routines checked per function (per kind: runtime names, default names)
MAX_CODE_ADDRESSES = 2 * MAX_CODE_TARGETS  # code addresses whose size is looked up per function (per kind)
MAX_UNMEASURED_TARGETS = MAX_DISTRUSTED - 2 * MAX_CODE_TARGETS  # callees that could not be measured

MARKERS_OFF = "off"
MARKERS_PER_RUN = "per run"
MARKERS_PER_FUNCTION = "per function"
MARKER_MODES = (MARKERS_OFF, MARKERS_PER_RUN, MARKERS_PER_FUNCTION)

_SYMBOL_TOKEN_TYPES = ("CodeSymbolToken", "DataSymbolToken", "ImportToken", "IndirectImportToken", "ExternalSymbolToken")
_PREFIX_TOKEN_TYPES = ("AddressDisplayToken", "AddressSeparatorToken", "CollapseStateIndicatorToken")
_HLIL_GRAPH_TYPES = ("HighLevelILFunctionGraph", "HighLevelLanguageRepresentationFunctionGraph")
_WHILE_OPS = ("HLIL_WHILE", "HLIL_WHILE_SSA")
_DO_WHILE_OPS = ("HLIL_DO_WHILE", "HLIL_DO_WHILE_SSA")
_FOR_OPS = ("HLIL_FOR", "HLIL_FOR_SSA")

EngineProvider = Callable[[Any], Tuple[Any, ...]]

_LOG_LOCK = threading.Lock()
_LOGGED: Dict[str, int] = {}


def log(level: str, message: str) -> None:
    """Write to the Binary Ninja log under :data:`LOGGER_NAME`."""
    function = getattr(bn, "log_" + level, None)
    if function is None:
        return
    try:
        function(message, LOGGER_NAME)
    except TypeError:
        function(message)


def log_once(message: str) -> None:
    """Log an error at most once per distinct message (render callbacks run often)."""
    with _LOG_LOCK:
        if message in _LOGGED or len(_LOGGED) >= MAX_LOGGED_ERRORS:
            return
        _LOGGED[message] = 1
    log("error", message)


def reset_logged_errors() -> None:
    with _LOG_LOCK:
        _LOGGED.clear()


# --------------------------------------------------------------------------
# HLIL -> statements
# --------------------------------------------------------------------------
def _operation_name(node: Any) -> str:
    operation = getattr(node, "operation", None)
    name = getattr(operation, "name", None)
    return name if isinstance(name, str) else str(operation)


def _token_types(names: Sequence[str]) -> FrozenSet[Any]:
    enum = getattr(bn, "InstructionTextTokenType", None)
    found = []
    for name in names:
        value = getattr(enum, name, None)
        if value is not None:
            found.append(value)
    return frozenset(found)


def _symbol_token_types() -> FrozenSet[Any]:
    return _token_types(_SYMBOL_TOKEN_TYPES)


def _render(node: Any, symbol_types: FrozenSet[Any], code_targets: Optional["CodeTargets"] = None) -> Tuple[str, List[str]]:
    """Text of ``node``'s tokens and the names of the symbols among them.

    With ``code_targets`` (a :class:`CodeTargets`), the address of each code
    symbol named like a routine that is hidden by name alone, or carrying a
    default name (``sub_401000``), is recorded there (name -> set of
    addresses, within its bounds).
    """
    if node is None:
        return "", []
    tokens = getattr(node, "tokens", None) or []
    parts: List[str] = []
    refs: List[str] = []
    seen = set()
    size = 0
    for token in tokens:
        text = getattr(token, "text", "")
        if not isinstance(text, str):
            text = str(text)
        size += len(text)
        if size > MAX_STATEMENT_TEXT:
            break
        parts.append(text)
        if getattr(token, "type", None) in symbol_types and text and text not in seen and len(refs) < MAX_REFS:
            seen.add(text)
            refs.append(text[:4096])
            if code_targets is not None:
                _record_code_target(token, text, code_targets)
    return "".join(parts), refs


class CodeTargets:
    """Code addresses of the callees whose size decides whether they are trusted.

    ``named`` maps names like a runtime routine hidden by name alone
    (``__chkstk``) to every code address a call token of that name points at:
    at most :data:`MAX_CODE_TARGETS` names and :data:`MAX_CODE_ADDRESSES`
    addresses.  Such a name that does not fit is ``unmeasured`` and never
    trusted (fail closed); past :data:`MAX_UNMEASURED_TARGETS` of those
    ``overflow`` is set and the function is not analysed.

    ``unnamed`` does the same, within its own bounds of the same size, for
    default names (``sub_401000``, matched only by where they are called), so
    that a large one is never taken for __security_check_cookie or
    __stack_chk_fail.  A default name that does not fit is simply not
    measured and stays trusted: a stripped function may call many more
    distinct ``sub_`` routines than are measured before its canary or cookie
    check, which comes last and must still be recognised.
    """

    __slots__ = ("named", "unnamed", "unmeasured", "overflow", "_named_addresses", "_unnamed_addresses")

    def __init__(self) -> None:
        self.named: Dict[str, Set[int]] = {}
        self.unnamed: Dict[str, Set[int]] = {}
        self.unmeasured: Set[str] = set()
        self.overflow = False
        self._named_addresses = 0
        self._unnamed_addresses = 0

    def add(self, text: str, address: int) -> None:
        if is_unconditional_routine(text):
            self._add_named(text, address)
        elif is_default_name(text):
            found = self.unnamed.get(text)
            if found is not None and address in found:
                return
            if (found is None and len(self.unnamed) >= MAX_CODE_TARGETS) or self._unnamed_addresses >= MAX_CODE_ADDRESSES:
                return  # no room to measure it: trusted by position, as without measuring
            self.unnamed.setdefault(text, set()).add(address)
            self._unnamed_addresses += 1

    def _add_named(self, text: str, address: int) -> None:
        if text in self.unmeasured:
            return
        found = self.named.get(text)
        if found is not None and address in found:
            return
        if (found is None and len(self.named) >= MAX_CODE_TARGETS) or self._named_addresses >= MAX_CODE_ADDRESSES:
            # no room to measure this target: fail closed (a name recorded before
            # is dropped as well, since one of its targets stays unknown)
            self.named.pop(text, None)
            if len(self.unmeasured) < MAX_UNMEASURED_TARGETS:
                self.unmeasured.add(text)
            else:
                self.overflow = True
            return
        self.named.setdefault(text, set()).add(address)
        self._named_addresses += 1


def _record_code_target(token: Any, text: str, code_targets: CodeTargets) -> None:
    kind = getattr(getattr(token, "type", None), "name", None)
    value = getattr(token, "value", None)
    if kind != "CodeSymbolToken" or not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return
    code_targets.add(text, value)


def _variable_names(variables: Any) -> Optional[List[str]]:
    names: List[str] = []
    try:
        for variable in variables or ():
            name = getattr(variable, "name", None)
            if isinstance(name, str) and name and len(name) <= 4096 and name not in names:
                names.append(name)
                if len(names) >= MAX_REFS:
                    break
    except Exception:
        return None
    return names


def _known_vars(node: Any, text: str) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    """``(reads, writes)`` from BN for statements the text parser may not handle.

    Only long statements are asked: computing ``vars_read`` walks the whole
    expression in Python.  ``(None, None)`` when BN has no answer.
    """
    if len(text) <= KNOWN_VARS_THRESHOLD and text.count("(") <= 48:
        return None, None
    try:
        reads = _variable_names(node.vars_read) if node is not None else None
        # vars_read leaves out variables whose address is taken (&var_10), but
        # code that takes a variable's address depends on it like a read does
        taken = _variable_names(getattr(node, "vars_address_taken", ())) if reads is not None else None
        writes = _variable_names(node.vars_written) if taken is not None else None
    except Exception:
        return None, None
    if reads is None or taken is None or writes is None:
        return None, None
    extra = [name for name in taken if name not in reads]
    if len(reads) + len(extra) > MAX_REFS:
        return None, None  # more names than a statement may list: treat it as unknown
    return reads + extra, writes


def _address_of(node: Any) -> Optional[int]:
    address = getattr(node, "address", None)
    if isinstance(address, int) and not isinstance(address, bool) and 0 <= address < (1 << 64):
        return address
    return None


def _instr_index_of(node: Any) -> Optional[int]:
    index = getattr(node, "instr_index", None)
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        return int(index)
    return None


def _is_nop(node: Any) -> bool:
    return node is None or _operation_name(node) == "HLIL_NOP"


def _is_empty_branch(node: Any) -> bool:
    """A missing ``else`` / ``default``: no node, ``HLIL_NOP`` or an empty block."""
    if _is_nop(node):
        return True
    return _operation_name(node) == "HLIL_BLOCK" and not list(getattr(node, "body", None) or [])


class _Truncated(Exception):
    pass


@dataclass
class HlilStatements:
    """Statements of one HLIL function and the instruction index of each."""

    statements: List[Statement]
    instructions: List[Optional[int]]
    truncated: bool = False
    #: runtime-routine names called and the code addresses they point at
    code_targets: Dict[str, Set[int]] = field(default_factory=dict)
    #: default names (``sub_...``) called and their code addresses
    unnamed_targets: Dict[str, Set[int]] = field(default_factory=dict)
    #: called runtime-routine names that could not be measured (never trusted)
    unmeasured_targets: FrozenSet[str] = frozenset()
    #: more runtime-routine names than can be measured or distrusted: the
    #: function is not analysed (see :func:`prepare_hlil`)
    too_many_targets: bool = False


def statements_from_hlil(hlil: Any, max_statements: int = DEFAULT_MAX_STATEMENTS) -> HlilStatements:
    """Walk ``hlil.root`` (AST form) without recursion and build the statement list.

    More than ``max_statements`` statements yields ``truncated=True`` and the
    statements collected so far.
    """
    statements: List[Statement] = []
    instructions: List[Optional[int]] = []
    root = getattr(hlil, "root", None)
    if root is None:
        return HlilStatements(statements, instructions)
    symbol_types = _symbol_token_types()
    code_targets = CodeTargets()
    budget = max(16, 8 * max_statements)
    stack: List[Tuple[Any, ...]] = [("visit", root, 0)]

    def emit(node: Any, kind: str, text: str, refs: List[str], depth: int, known: bool = False) -> None:
        if len(statements) >= max_statements:
            raise _Truncated()
        if depth > MAX_DEPTH:
            # clamping would turn the deeper statements into siblings of their
            # parent and change the structure the core reasons about
            raise LimitExceeded("HLIL nesting deeper than %d levels" % MAX_DEPTH)
        if len(text) > MAX_STATEMENT_TEXT:
            # a header ("if (", "for (", "case ") around expressions _render already
            # capped; text this long is beyond the parser's limit, so the core treats
            # the statement as opaque (it reads everything and is never an if)
            text = text[:MAX_STATEMENT_TEXT]
        reads, writes = _known_vars(node, text) if known else (None, None)
        try:
            statement = Statement(len(statements), text, kind, refs, depth, _address_of(node), reads, writes)
        except ParseError:  # the kind (an operation name the core does not accept): keep the text, drop the kind
            statement = Statement(len(statements), text, "", refs, depth, _address_of(node), reads, writes)
        statements.append(statement)
        instructions.append(_instr_index_of(node))

    def header(node: Any, kind: str, prefix: str, expression: Any, depth: int, suffix: str = ")") -> None:
        text, refs = _render(expression, symbol_types, code_targets)
        emit(node, kind, prefix + text + suffix, refs, depth)

    try:
        while stack:
            budget -= 1
            if budget < 0:
                raise _Truncated()
            item = stack.pop()
            if item[0] == "marker":
                _tag, node, kind, text, depth = item
                emit(node, kind, text, [], depth)
                continue
            if item[0] == "header":
                _tag, node, kind, prefix, expression, depth = item
                header(node, kind, prefix, expression, depth)
                continue
            _tag, node, depth = item
            if node is None:
                continue
            op = _operation_name(node)
            if op == "HLIL_BLOCK":
                body = list(getattr(node, "body", None) or [])
                stack.extend(("visit", child, depth) for child in reversed(body))
            elif op == "HLIL_IF":
                header(node, op, "if (", node.condition, depth)
                false = getattr(node, "false", None)
                if not _is_empty_branch(false):
                    stack.append(("visit", false, depth + 1))
                    stack.append(("marker", node, "else", "else", depth))
                stack.append(("visit", getattr(node, "true", None), depth + 1))
            elif op in _WHILE_OPS:
                header(node, op, "while (", node.condition, depth)
                stack.append(("visit", getattr(node, "body", None), depth + 1))
            elif op in _DO_WHILE_OPS:
                emit(node, op, "do", [], depth)
                stack.append(("header", node, "do_while_end", "while (", node.condition, depth))
                stack.append(("visit", getattr(node, "body", None), depth + 1))
            elif op in _FOR_OPS:
                parts = []
                refs: List[str] = []
                for part in (getattr(node, "init", None), node.condition, getattr(node, "update", None)):
                    text, part_refs = ("", []) if _is_nop(part) else _render(part, symbol_types, code_targets)
                    parts.append(text)
                    refs.extend(ref for ref in part_refs if ref not in refs)
                emit(node, op, "for (" + "; ".join(parts) + ")", refs[:MAX_REFS], depth)
                stack.append(("visit", getattr(node, "body", None), depth + 1))
            elif op == "HLIL_SWITCH":
                header(node, op, "switch (", node.condition, depth)
                default = getattr(node, "default", None)
                if not _is_empty_branch(default):
                    stack.append(("visit", default, depth + 2))
                    stack.append(("marker", node, "default", "default:", depth + 1))
                cases = list(getattr(node, "cases", None) or [])
                stack.extend(("visit", case, depth + 1) for case in reversed(cases))
            elif op == "HLIL_CASE":
                values = [_render(value, symbol_types, code_targets) for value in (getattr(node, "values", None) or [])]
                refs = []
                for _text, value_refs in values:
                    refs.extend(ref for ref in value_refs if ref not in refs)
                emit(node, op, "case " + ", ".join(text for text, _refs in values) + ":", refs[:MAX_REFS], depth)
                stack.append(("visit", getattr(node, "body", None), depth + 1))
            elif op == "HLIL_NOP":
                continue
            else:
                text, refs = _render(node, symbol_types, code_targets)
                emit(node, op, text, refs, depth, known=True)
        truncated = False
    except _Truncated:
        truncated = True
    return HlilStatements(
        statements,
        instructions,
        truncated,
        code_targets.named,
        code_targets.unnamed,
        frozenset(code_targets.unmeasured),
        code_targets.overflow,
    )


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RenderOptions:
    """How the render layer presents hidden lines.

    ``markers``: :data:`MARKERS_OFF` (no trace), :data:`MARKERS_PER_RUN` (one
    comment line such as ``/* 2 boilerplate statements hidden (MSVC_GS) */``
    in place of each run of hidden lines) or :data:`MARKERS_PER_FUNCTION`
    (one summary line at the top of the function).  ``True`` and ``False``
    are accepted for per run and off.
    """

    markers: Any = MARKERS_OFF

    def __post_init__(self) -> None:
        mode = self.markers
        if mode is True:
            mode = MARKERS_PER_RUN
        elif mode is False or mode is None:
            mode = MARKERS_OFF
        if mode not in MARKER_MODES:
            raise ParseError("marker mode must be one of %s, not %r" % (", ".join(MARKER_MODES), self.markers))
        object.__setattr__(self, "markers", mode)

    @property
    def per_run(self) -> bool:
        return self.markers == MARKERS_PER_RUN

    @property
    def per_function(self) -> bool:
        return self.markers == MARKERS_PER_FUNCTION

    @property
    def any(self) -> bool:
        return self.markers != MARKERS_OFF


@dataclass(frozen=True)
class RenderPlan:
    """What the render layer does with one function's lines.

    ``hidden``: HLIL instruction indices whose lines are dropped.
    ``dedent``: instruction index -> indentation levels its lines move up
    (their guard was folded away).  ``guards``: hidden instruction of each
    folded guard -> its own ``dedent`` level.  ``patterns``: hidden
    instruction -> pattern name.  ``statements``: the function's statement
    count.  ``skipped``: why the function was not
    analysed (``""`` otherwise).  ``pending``: the analysis is still running
    on the background worker (nothing is hidden yet).  :meth:`weight` is its
    cache weight.
    """

    hidden: FrozenSet[int] = frozenset()
    dedent: Mapping[int, int] = field(default_factory=dict)
    guards: Mapping[int, int] = field(default_factory=dict)
    patterns: Mapping[int, str] = field(default_factory=dict)
    statements: int = 0
    skipped: str = ""
    pending: bool = False

    def weight(self) -> int:
        """Cache weight: the data the plan holds.  A skipped or truncated plan weighs 1."""
        return 1 + len(self.hidden) + len(self.dedent) + len(self.guards) + len(self.patterns)

    def pattern_names(self) -> List[str]:
        """Patterns of the hidden instructions, in instruction order, each once."""
        names: List[str] = []
        for instruction in sorted(self.patterns):
            name = self.patterns[instruction]
            if name not in names:
                names.append(name)
        return names


EMPTY_PLAN = RenderPlan()
PENDING_PLAN = RenderPlan(pending=True)


@dataclass
class FunctionAnalysis:
    statements: List[Statement]
    instructions: List[Optional[int]]
    analysis: Analysis
    hidden_instructions: FrozenSet[int]
    truncated: bool = False
    plan: RenderPlan = EMPTY_PLAN


@dataclass
class PreparedFunction:
    """A converted and parsed function, reusable under any engine configuration.

    ``context`` is ``None`` when the function has more than ``max_statements``
    statements (``truncated``) or cannot be analysed for another reason
    (``skipped``, a skip reason such as :data:`~.core.engine.SKIP_TOO_COMPLEX`);
    such a function is never analysed.
    """

    statements: List[Statement]
    instructions: List[Optional[int]]
    truncated: bool
    max_statements: int
    context: Optional[FunctionContext] = None
    skipped: str = ""


def _hidden_instructions(statements: Sequence[Statement], instructions: Sequence[Optional[int]], hidden: FrozenSet[int]) -> FrozenSet[int]:
    owners: Dict[int, List[int]] = {}
    for statement, instruction in zip(statements, instructions):
        if instruction is not None:
            owners.setdefault(instruction, []).append(statement.index)
    return frozenset(
        instruction for instruction, indices in owners.items() if all(index in hidden for index in indices)
    )


def _unwrapped_levels(statements: Sequence[Statement], unwrapped: FrozenSet[int]) -> List[int]:
    """For each statement, how many of its ancestors are unwrapped guards."""
    levels: List[int] = []
    stack: List[Tuple[int, int]] = []  # (depth, levels including this statement if unwrapped)
    for statement in statements:
        while stack and stack[-1][0] >= statement.depth:
            stack.pop()
        inherited = stack[-1][1] if stack else 0
        levels.append(inherited)
        stack.append((statement.depth, inherited + (1 if statement.index in unwrapped else 0)))
    return levels


def build_plan(statements: Sequence[Statement], instructions: Sequence[Optional[int]], analysis: Analysis, hidden: FrozenSet[int]) -> RenderPlan:
    """The :class:`RenderPlan` for an analysed function."""
    roles = analysis.roles()
    patterns: Dict[int, str] = {}
    dedent: Dict[int, int] = {}
    guards: Dict[int, int] = {}
    levels = _unwrapped_levels(statements, analysis.unwrapped) if analysis.unwrapped else [0] * len(statements)
    for statement, instruction, level in zip(statements, instructions, levels):
        if instruction is None:
            continue
        if instruction in hidden:
            role = roles.get(statement.index)
            if role is not None:
                patterns.setdefault(instruction, role[0])
            if statement.index in analysis.unwrapped:
                guards.setdefault(instruction, level)
        if level and (instruction not in dedent or statement.index not in analysis.hidden):
            dedent[instruction] = level
    return RenderPlan(frozenset(hidden), dedent, guards, patterns, len(statements), analysis.skipped)


def _target_text(value: Any) -> str:
    return value[:MAX_TARGET_CHARS] if isinstance(value, str) else ""


def function_target(function: Any) -> Tuple[str, str]:
    """``(platform name, view type)`` of ``function``, e.g. ``("windows-x86_64", "PE")``.

    Empty strings when Binary Ninja cannot say; the core then assumes a
    target that may use thread-local canaries.
    """
    try:
        platform = _target_text(getattr(getattr(function, "platform", None), "name", ""))
    except Exception:
        platform = ""
    try:
        view_type = _target_text(getattr(getattr(function, "view", None), "view_type", ""))
    except Exception:
        view_type = ""
    return platform, view_type


def prepare_hlil(
    hlil: Any, engine: HiderEngine, max_statements: int = DEFAULT_MAX_STATEMENTS, platform: str = "", view_type: str = ""
) -> PreparedFunction:
    """Convert ``hlil`` and parse its statements once (see :meth:`HiderEngine.prepare`)."""
    collected = statements_from_hlil(hlil, max_statements)
    if collected.truncated:
        return PreparedFunction(collected.statements, collected.instructions, True, max_statements)
    if collected.too_many_targets:
        # more runtime-routine names than can be measured or distrusted: hide
        # nothing rather than trust them by name
        return PreparedFunction(collected.statements, collected.instructions, False, max_statements, None, SKIP_TOO_COMPLEX)
    context = engine.prepare(
        collected.statements,
        platform=_target_text(platform),
        view_type=_target_text(view_type),
        distrusted=distrusted_routines(
            hlil, collected.code_targets, collected.unmeasured_targets, collected.unnamed_targets
        ),
    )
    return PreparedFunction(collected.statements, collected.instructions, False, max_statements, context)


def _function_size(function: Any) -> Optional[int]:
    """Bytes of ``function`` (its basic blocks), or ``None`` when Binary Ninja cannot say."""
    size = getattr(function, "total_bytes", None)
    if isinstance(size, int) and not isinstance(size, bool) and size >= 0:
        return size
    return None


def distrusted_routines(
    hlil: Any,
    code_targets: Mapping[str, Any],
    unmeasured: Iterable[str] = (),
    unnamed_targets: Optional[Mapping[str, Any]] = None,
) -> FrozenSet[str]:
    """Called names that look like runtime routines but are large functions of this binary.

    ``code_targets`` maps a called name to the address (or the set of
    addresses) its code symbol tokens point at (from :func:`statements_from_hlil`);
    a name is distrusted when any of them is a large function.  A target
    without a function (an import, an external symbol) or without a known size
    is trusted.  ``unmeasured`` names (too many to look up) are always
    distrusted, and so is every name of ``code_targets`` past
    :data:`MAX_CODE_ADDRESSES` lookups.  ``unnamed_targets`` maps default names
    (``sub_401000``) the same way, with lookups of their own: a large one is
    distrusted, and one past the lookup bound stays trusted (see
    :class:`CodeTargets`).
    """
    distrusted = set(unmeasured)
    if not code_targets and not unnamed_targets:
        return frozenset(distrusted)
    try:
        view = getattr(getattr(hlil, "source_function", None), "view", None)
        get_function_at = getattr(view, "get_function_at", None)
    except Exception:
        return frozenset(distrusted)
    if not callable(get_function_at):
        return frozenset(distrusted)
    distrusted.update(_large_targets(get_function_at, code_targets, True))
    distrusted.update(_large_targets(get_function_at, unnamed_targets or {}, False))
    return frozenset(distrusted)


def _large_targets(get_function_at: Callable[[int], Any], targets: Mapping[str, Any], fail_closed: bool) -> Set[str]:
    """Names in ``targets`` with a target larger than :data:`MAX_RUNTIME_ROUTINE_BYTES`,
    after at most :data:`MAX_CODE_ADDRESSES` lookups; past them a name is
    included when ``fail_closed`` and left out otherwise."""
    found: Set[str] = set()
    lookups = 0
    for name, recorded in list(targets.items()):
        addresses = sorted(recorded) if isinstance(recorded, (set, frozenset, list, tuple)) else [recorded]
        for address in addresses:
            if lookups >= MAX_CODE_ADDRESSES:
                if fail_closed:
                    found.add(name)  # not measured: never trusted
                break
            lookups += 1
            try:
                size = _function_size(get_function_at(address))
            except Exception:
                continue
            if size is not None and size > MAX_RUNTIME_ROUTINE_BYTES:
                found.add(name)
                break
    return found


def analyze_prepared(prepared: PreparedFunction, engine: HiderEngine, function_name: str = "") -> FunctionAnalysis:
    """Run ``engine`` on a :class:`PreparedFunction`.

    Truncated functions hide nothing, and neither does a function the core
    finds too complex to analyse within its work budget or that calls more
    runtime-routine names than can be measured (skip reason
    :data:`~.core.engine.SKIP_TOO_COMPLEX`).
    """
    name = function_name[:4096] if isinstance(function_name, str) else ""
    if prepared.skipped and not prepared.truncated:
        # complete, but not analysable (e.g. too many callees to measure): say why
        analysis = Analysis(len(prepared.statements), frozenset(), (), engine.enabled_names(), prepared.skipped)
        plan = RenderPlan(statements=len(prepared.statements), skipped=prepared.skipped)
        return FunctionAnalysis(prepared.statements, prepared.instructions, analysis, frozenset(), False, plan)
    if prepared.truncated or prepared.context is None:
        analysis = Analysis(
            len(prepared.statements), frozenset(), (), engine.enabled_names(), "more than %d statements" % prepared.max_statements
        )
        plan = RenderPlan(statements=len(prepared.statements), skipped=analysis.skipped)
        return FunctionAnalysis(prepared.statements, prepared.instructions, analysis, frozenset(), True, plan)
    try:
        analysis = engine.analyze_context(prepared.context, name)
    except LimitExceeded:
        # the work budget ran out: show the function unchanged (the plan is cached like any other)
        analysis = Analysis(len(prepared.statements), frozenset(), (), engine.enabled_names(), SKIP_TOO_COMPLEX)
        plan = RenderPlan(statements=len(prepared.statements), skipped=SKIP_TOO_COMPLEX)
        return FunctionAnalysis(prepared.statements, prepared.instructions, analysis, frozenset(), False, plan)
    hidden = _hidden_instructions(prepared.statements, prepared.instructions, analysis.hidden)
    plan = build_plan(prepared.statements, prepared.instructions, analysis, hidden)
    return FunctionAnalysis(prepared.statements, prepared.instructions, analysis, hidden, False, plan)


def analyze_hlil(
    hlil: Any,
    engine: HiderEngine,
    function_name: str = "",
    max_statements: int = DEFAULT_MAX_STATEMENTS,
    platform: str = "",
    view_type: str = "",
) -> FunctionAnalysis:
    """Convert ``hlil`` and run ``engine`` on it.  Truncated functions hide nothing."""
    return analyze_prepared(prepare_hlil(hlil, engine, max_statements, platform, view_type), engine, function_name)


def _function_label(function: Any) -> str:
    name = getattr(function, "name", None)
    if isinstance(name, str) and name:
        return name
    start = getattr(function, "start", None)
    return "0x%x" % start if isinstance(start, int) and not isinstance(start, bool) and start >= 0 else "this function"


def _hlil_of(function: Any, generate: bool) -> Any:
    hlil = function.hlil if generate else function.hlil_if_available
    if hlil is None:
        raise HiderError(
            "no HLIL is available for %s (Binary Ninja may have skipped its analysis; see the function's "
            "analysis warnings)" % _function_label(function)
        )
    return hlil


def analyze_function(function: Any, engine: HiderEngine, max_statements: int = DEFAULT_MAX_STATEMENTS, generate: bool = True) -> FunctionAnalysis:
    """Analyse one function; raises :class:`HiderError` when it has no HLIL."""
    hlil = _hlil_of(function, generate)
    platform, view_type = function_target(function)
    return analyze_hlil(hlil, engine, str(getattr(function, "name", "")), max_statements, platform, view_type)


class AnalysisCache:
    """Small thread-safe LRU of render plans keyed by function and settings.

    At most ``capacity`` entries and about ``max_weight`` statements (the
    weight given to :meth:`store`) are kept, so a few huge functions cannot
    pin a lot of memory.  Each entry holds the HLIL object it was computed
    from and is dropped as soon as a different HLIL object is presented.
    Keys start with ``(function start, view token)``; :meth:`forget_view`
    drops every entry of a closed view.

    A job that is already computing when its view closes must not put its
    result back afterwards: it reads :meth:`epoch` of the view before it
    starts and passes it to :meth:`store`, which ignores the value when
    :meth:`forget_view` ran in between.
    """

    def __init__(self, capacity: int = CACHE_CAPACITY, max_weight: int = CACHE_MAX_STATEMENTS) -> None:
        self.capacity = max(1, int(capacity))
        self.max_weight = max(1, int(max_weight))
        self._lock = threading.Lock()
        self._items: "OrderedDict[Tuple[Any, ...], Tuple[Any, Any, int]]" = OrderedDict()
        self._weight = 0
        # epoch of each forgotten view; views not listed have epoch _base
        self._epochs: "OrderedDict[Any, int]" = OrderedDict()
        self._base = 0
        self._counter = 0

    def epoch(self, view_token: Any) -> int:
        """A number that changes whenever :meth:`forget_view` drops ``view_token``."""
        with self._lock:
            return self._epoch(view_token)

    def _epoch(self, view_token: Any) -> int:
        try:
            return self._epochs.get(view_token, self._base)
        except TypeError:  # an unhashable token is never forgotten
            return self._base

    def lookup(self, key: Tuple[Any, ...], hlil: Any) -> Optional[Any]:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            try:
                same = entry[0] == hlil
            except Exception:
                same = False
            if not same:
                self._drop(key)
                return None
            self._items.move_to_end(key)
            return entry[1]

    def store(self, key: Tuple[Any, ...], hlil: Any, value: Any, weight: int = 1, epoch: Optional[int] = None) -> bool:
        """Cache ``value``; with ``epoch`` (from :meth:`epoch`) only if the view was not forgotten since.

        Returns whether the value was stored.
        """
        weight = max(1, int(weight))
        with self._lock:
            if epoch is not None and len(key) > 1 and self._epoch(key[1]) != epoch:
                return False  # the view closed while the value was computed
            if key in self._items:
                self._drop(key)
            self._items[key] = (hlil, value, weight)
            self._weight += weight
            # the newest entry always stays, even when it alone exceeds max_weight
            while len(self._items) > 1 and (len(self._items) > self.capacity or self._weight > self.max_weight):
                self._drop(next(iter(self._items)))
            return True

    def _drop(self, key: Tuple[Any, ...]) -> None:
        entry = self._items.pop(key, None)
        if entry is not None:
            self._weight -= entry[2]

    def forget_view(self, view_token: Any) -> int:
        """Drop every entry of one view (key element 1); returns the number dropped."""
        with self._lock:
            keys = [key for key in self._items if len(key) > 1 and key[1] == view_token]
            for key in keys:
                self._drop(key)
            try:
                self._counter += 1
                self._epochs.pop(view_token, None)
                self._epochs[view_token] = self._counter
            except TypeError:
                pass
            if len(self._epochs) > MAX_FORGOTTEN_VIEWS:
                # forget the oldest epochs; every unlisted view gets a fresh one, so a
                # job that started before cannot store (it is simply requested again)
                while len(self._epochs) > MAX_FORGOTTEN_VIEWS // 2:
                    self._epochs.popitem(last=False)
                self._counter += 1
                self._base = self._counter
            return len(keys)

    @property
    def weight(self) -> int:
        with self._lock:
            return self._weight

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._weight = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def _instruction_count(hlil: Any) -> int:
    try:
        count = len(hlil)
    except Exception:
        return 0
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0


class BackgroundAnalyzer:
    """Runs the analysis of large functions on one daemon worker thread.

    ``notify`` is called (on the worker) after each finished job; the plugin
    passes a function that asks the UI to repaint, so the hidden lines
    disappear as soon as the result is cached.  Without ``notify`` nothing is
    deferred: there would be no way to show the result.  Jobs are keyed; a
    key that is queued or running is not queued again, the newest request
    runs first and at most ``max_pending`` jobs wait (the oldest are dropped
    and requested again by the next repaint that needs them).
    """

    def __init__(
        self, notify: Optional[Callable[[], None]] = None, sync_limit: int = SYNC_INSTRUCTIONS, max_pending: int = MAX_PENDING
    ) -> None:
        self.notify = notify
        self.sync_limit = max(0, int(sync_limit))
        self.max_pending = max(1, int(max_pending))
        self._lock = threading.Lock()
        self._pending: "OrderedDict[Tuple[Any, ...], Callable[[], None]]" = OrderedDict()
        self._running: Optional[Tuple[Any, ...]] = None
        self._thread: Optional[threading.Thread] = None
        self._idle = threading.Event()
        self._idle.set()

    def defers(self, hlil: Any) -> bool:
        """Should the analysis of ``hlil`` run on the worker?"""
        return self.notify is not None and _instruction_count(hlil) > self.sync_limit

    def request(self, key: Tuple[Any, ...], job: Callable[[], None]) -> bool:
        """Queue ``job`` under ``key``; ``False`` when that key is already queued or running."""
        with self._lock:
            if key == self._running or key in self._pending:
                return False
            self._pending[key] = job
            while len(self._pending) > self.max_pending:
                self._pending.popitem(last=False)
            self._idle.clear()
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="BoilerplateHider analysis", daemon=True)
                self._thread.start()
        return True

    def _work(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._thread = None
                    self._idle.set()
                    return
                key, job = self._pending.popitem(last=True)
                self._running = key
            try:
                job()
            except Exception as exc:
                log_once("%s: background analysis failed (%s: %s)" % (LAYER_NAME, type(exc).__name__, exc))
            finally:
                with self._lock:
                    self._running = None
            notify = self.notify
            if notify is not None:
                try:
                    notify()
                except Exception as exc:
                    log_once("%s: could not refresh the view (%s: %s)" % (LAYER_NAME, type(exc).__name__, exc))

    def forget_view(self, view_token: Any) -> int:
        """Drop the queued jobs of one view (key element 1); returns the number dropped."""
        with self._lock:
            keys = [key for key in self._pending if len(key) > 1 and key[1] == view_token]
            for key in keys:
                del self._pending[key]
            return len(keys)

    def pending(self) -> int:
        """Jobs queued or running."""
        with self._lock:
            return len(self._pending) + (1 if self._running is not None else 0)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until no job is queued or running; ``False`` on timeout."""
        return self._idle.wait(timeout)


DEFAULT_CACHE = AnalysisCache()
DEFAULT_PREPARED = AnalysisCache(PREPARED_CAPACITY, PREPARED_MAX_STATEMENTS)


def _view_token(view: Any) -> int:
    try:
        return hash(view)
    except Exception:
        return 0


def _provided(result: Any) -> Tuple[HiderEngine, int, RenderOptions]:
    """Normalise what an engine provider returns: ``(engine, limit[, options])``."""
    engine, limit = result[0], result[1]
    options = result[2] if len(result) > 2 and isinstance(result[2], RenderOptions) else RenderOptions()
    return engine, limit, options


def _compute_plan(
    function: Any,
    hlil: Any,
    engine: HiderEngine,
    max_statements: int,
    target: Tuple[str, str],
    plan_key: Tuple[Any, ...],
    cache: AnalysisCache,
    prepared_cache: AnalysisCache,
    epochs: Optional[Tuple[int, int]] = None,
) -> RenderPlan:
    """Analyse ``hlil`` (reusing a parsed copy when there is one) and cache the plan.

    ``epochs`` are the view's ``(cache, prepared_cache)`` epochs from before the
    work started; nothing is cached when the view was forgotten since.
    """
    if epochs is None:
        epochs = (cache.epoch(plan_key[1]), prepared_cache.epoch(plan_key[1]))
    prepared_key = plan_key[:2] + (max_statements,) + target
    prepared = prepared_cache.lookup(prepared_key, hlil)
    if prepared is None:
        try:
            prepared = prepare_hlil(hlil, engine, max_statements, *target)
        except LimitExceeded as exc:
            # e.g. nesting deeper than the core accepts: nothing is hidden, and the
            # result is cached so the next repaint does not walk the HLIL again
            plan = RenderPlan(statements=1, skipped=str(exc)[:256])
            cache.store(plan_key, hlil, plan, plan.weight(), epochs[0])
            log_once(
                "%s: %s not analysed (%s); lines left unchanged" % (LAYER_NAME, _function_label(function), exc)
            )
            return plan
        prepared_cache.store(prepared_key, hlil, prepared, len(prepared.statements), epochs[1])
    plan = analyze_prepared(prepared, engine, str(getattr(function, "name", ""))).plan
    # weighed by the data the plan holds: a skipped or truncated plan holds none, so
    # a few large visible functions cannot keep evicting each other (and be re-queued)
    cache.store(plan_key, hlil, plan, plan.weight(), epochs[0])
    return plan


def render_plan(
    function: Any,
    provider: EngineProvider,
    cache: Optional[AnalysisCache] = None,
    background: Optional[BackgroundAnalyzer] = None,
    prepared_cache: Optional[AnalysisCache] = None,
) -> Tuple[Any, RenderPlan, RenderOptions]:
    """``(hlil, plan, options)`` for ``function`` from existing HLIL only (never generates it).

    With a ``background`` analyzer, a large function that is not cached yet
    is queued and :data:`PENDING_PLAN` is returned; the plan is ready at a
    later repaint.
    """
    hlil = getattr(function, "hlil_if_available", None)
    if hlil is None:
        return None, EMPTY_PLAN, RenderOptions()
    view = getattr(function, "view", None)
    engine, max_statements, options = _provided(provider(view))
    target = function_target(function)
    plan_key = (int(function.start), _view_token(view), engine.enabled_names(), max_statements) + target
    cache = DEFAULT_CACHE if cache is None else cache
    prepared_cache = DEFAULT_PREPARED if prepared_cache is None else prepared_cache
    plan = cache.lookup(plan_key, hlil)
    if plan is not None:
        return hlil, plan, options
    if background is not None and background.defers(hlil):
        # taken now: a view closed while the job waits or runs gets nothing stored
        epochs = (cache.epoch(plan_key[1]), prepared_cache.epoch(plan_key[1]))

        def job() -> None:
            try:
                _compute_plan(function, hlil, engine, max_statements, target, plan_key, cache, prepared_cache, epochs)
            except Exception as exc:
                # cache the failure as "nothing hidden": the next repaint must not queue it again
                cache.store(plan_key, hlil, RenderPlan(statements=1), 1, epochs[0])
                log_once(
                    "%s: analysis failed for %s (%s: %s); lines left unchanged"
                    % (LAYER_NAME, _function_label(function), type(exc).__name__, exc)
                )

        background.request(plan_key, job)
        return hlil, PENDING_PLAN, options
    plan = _compute_plan(function, hlil, engine, max_statements, target, plan_key, cache, prepared_cache)
    return hlil, plan, options


def hidden_instructions(function: Any, provider: EngineProvider, cache: Optional[AnalysisCache] = None) -> Tuple[Any, FrozenSet[int]]:
    """``(hlil, hidden instruction indices)`` for ``function`` from existing HLIL only."""
    hlil, plan, _options = render_plan(function, provider, cache)
    return hlil, plan.hidden


def forget_view(view: Any, *caches: AnalysisCache, background: Optional[BackgroundAnalyzer] = None) -> int:
    """Drop the cached results and queued jobs of a closed view; returns the number dropped.

    Without explicit ``caches`` the default plan and parse caches are used.
    """
    token = _view_token(view)
    dropped = sum(cache.forget_view(token) for cache in (caches or (DEFAULT_CACHE, DEFAULT_PREPARED)))
    if background is not None:
        dropped += background.forget_view(token)
    return dropped


# --------------------------------------------------------------------------
# lines
# --------------------------------------------------------------------------
def _line_instruction(line: Any) -> Optional[int]:
    il = getattr(line, "il_instruction", None)
    if il is None:
        return None
    return _instr_index_of(il)


def _same_il_function(line: Any, hlil: Any) -> bool:
    il = getattr(line, "il_instruction", None)
    try:
        return il.function == hlil
    except Exception:
        return False


def _is_whitespace(token: Any) -> bool:
    text = getattr(token, "text", "")
    return isinstance(text, str) and (text == "" or text.isspace())


def _split_indent(tokens: Sequence[Any]) -> Tuple[List[Any], List[Any], List[Any]]:
    """``(prefix, indentation, rest)``: address tokens, leading whitespace, the code."""
    prefix_types = _token_types(_PREFIX_TOKEN_TYPES)
    indent_types = _token_types(("IndentationToken",))
    prefix: List[Any] = []
    indent: List[Any] = []
    index = 0
    while index < len(tokens) and getattr(tokens[index], "type", None) in prefix_types:
        prefix.append(tokens[index])
        index += 1
    while index < len(tokens) and (_is_whitespace(tokens[index]) or getattr(tokens[index], "type", None) in indent_types):
        indent.append(tokens[index])
        index += 1
    return prefix, indent, list(tokens[index:])


def _indent_width(tokens: Sequence[Any]) -> int:
    return sum(len(getattr(token, "text", "")) for token in _split_indent(tokens)[1])


def _text_token(template: Any, text: str) -> Any:
    try:
        return dataclasses.replace(template, text=text, width=len(text))
    except Exception:
        return bn.InstructionTextToken(bn.InstructionTextTokenType.TextToken, text)


def _dedent(tokens: Sequence[Any], amount: int) -> List[Any]:
    """``tokens`` with ``amount`` characters of leading indentation removed."""
    prefix, indent, rest = _split_indent(tokens)
    kept: List[Any] = []
    for token in indent:
        text = getattr(token, "text", "")
        if amount >= len(text):
            amount -= len(text)
            continue
        kept.append(_text_token(token, text[amount:]) if amount else token)
        amount = 0
    return prefix + kept + rest


def _indent_unit(contents: Sequence[Any], plan: RenderPlan) -> int:
    """Characters per indentation level, measured at a folded guard and its first kept line."""
    for position, line in enumerate(contents):
        guard = _line_instruction(line)
        if guard is None or guard not in plan.guards:
            continue
        level = plan.guards[guard]
        for following in contents[position + 1:]:
            instruction = _line_instruction(following)
            if instruction is None or instruction == guard or instruction in plan.hidden:
                continue
            if plan.dedent.get(instruction) == level + 1:
                width = _indent_width(following.tokens) - _indent_width(line.tokens)
                if width > 0:
                    return width
            break
    return 0


def skip_marker_text(reason: str) -> str:
    """``/* Boilerplate Hider: not applied (...) */`` for a function the engine skipped."""
    if reason == SKIP_RUNTIME:
        detail = "this is a compiler runtime routine"
    elif reason == SKIP_TOO_LARGE or reason.startswith("more than "):
        size = reason if reason.startswith("more than ") else "too many statements"
        detail = "%s; see the setting %s" % (size, MAX_SETTING_KEY)
    elif reason == SKIP_TOO_COMPLEX:
        detail = "this function is too complex to analyse"
    else:
        detail = reason
    return "/* Boilerplate Hider: not applied (%s) */" % detail


def marker_text(statements: int, patterns: Sequence[str]) -> str:
    """``/* 3 boilerplate statements hidden (GCC_STACK_PROTECTOR) */``."""
    noun = "statement" if statements == 1 else "statements"
    detail = " (%s)" % ", ".join(patterns) if patterns else ""
    return "/* %d boilerplate %s hidden%s */" % (statements, noun, detail)


def summary_text(plan: RenderPlan) -> str:
    """The one-per-function marker: ``/* Boilerplate Hider: 6 statements hidden (GCC_STACK_PROTECTOR) */``."""
    count = len(plan.hidden)
    noun = "statement" if count == 1 else "statements"
    patterns = plan.pattern_names()
    detail = " (%s)" % ", ".join(patterns) if patterns else ""
    return "/* Boilerplate Hider: %d %s hidden%s */" % (count, noun, detail)


def _comment_line(template: Any, text: str, dedent: int = 0) -> Any:
    """A ``DisassemblyTextLine`` with ``template``'s address, IL and indentation and one comment."""
    tokens = list(getattr(template, "tokens", None) or [])
    prefix, indent, _rest = _split_indent(tokens)
    collapse = getattr(getattr(bn, "InstructionTextTokenType", None), "CollapseStateIndicatorToken", None)
    head = [
        _text_token(token, " " * max(len(getattr(token, "text", "")), 1)) if getattr(token, "type", None) == collapse else token
        for token in prefix
    ]
    head += _dedent(indent, dedent) if dedent else indent
    comment = bn.InstructionTextToken(bn.InstructionTextTokenType.CommentToken, text)
    address = getattr(template, "address", None)
    if not isinstance(address, int) or isinstance(address, bool):
        address = 0  # the core line structure needs an integer address
    return bn.DisassemblyTextLine(head + [comment], address, getattr(template, "il_instruction", None))


def _placeholder(template: Any) -> Any:
    return _comment_line(template, PLACEHOLDER_TEXT)


def _run_marker(run: Sequence[Any], plan: RenderPlan, unit: int, reported: set) -> Optional[Any]:
    """The comment line for one run of hidden lines, or ``None``.

    Instructions already counted by an earlier marker (the closing brace or
    ``else`` line of a hidden ``if``) are not counted again; a run of only
    such lines gets no marker of its own.
    """
    instructions: List[int] = []
    patterns: List[str] = []
    for contents in run:
        instruction = _line_instruction(contents)
        if instruction is not None and instruction not in instructions and instruction not in reported:
            instructions.append(instruction)
            pattern = plan.patterns.get(instruction)
            if pattern and pattern not in patterns:
                patterns.append(pattern)
    if not instructions:
        return None
    reported.update(instructions)
    first = run[0]
    first_instruction = _line_instruction(first)
    level = plan.dedent.get(first_instruction, 0) if first_instruction is not None else 0
    return _comment_line(first, marker_text(len(instructions), patterns), level * unit)


def _filter(contents: Sequence[Any], plan: RenderPlan, markers: bool, dedent: bool) -> List[Tuple[int, Any]]:
    """Core of both filters: ``(source position, new contents or None for unchanged)``.

    With ``markers`` each run of hidden lines becomes one comment line,
    reported with the position of the first line it replaces.
    """
    unit = _indent_unit(contents, plan) if dedent and plan.dedent else 0
    out: List[Tuple[int, Any]] = []
    run: List[Any] = []
    run_start = -1
    held: List[int] = []  # blank lines without an instruction right after a hidden run
    reported: set = set()

    def flush() -> None:
        nonlocal run, run_start
        if run and markers:
            marker = _run_marker(run, plan, unit, reported)
            if marker is not None:
                out.append((run_start, marker))
        run = []
        run_start = -1

    for position, line in enumerate(contents):
        instruction = _line_instruction(line)
        if instruction is not None and instruction in plan.hidden:
            held = []  # blank lines between two hidden lines vanish with them
            if not run:
                run_start = position
            run.append(line)
            continue
        if run and instruction is None and all(_is_whitespace(token) for token in getattr(line, "tokens", None) or []):
            held.append(position)
            continue
        flush()
        for blank in held:
            out.append((blank, None))
        held = []
        levels = plan.dedent.get(instruction, 0) if instruction is not None else 0
        if unit and levels:
            new = bn.DisassemblyTextLine(
                _dedent(line.tokens, levels * unit), getattr(line, "address", None), getattr(line, "il_instruction", None)
            )
            for attribute in ("highlight", "tags", "type_info"):
                if hasattr(line, attribute):
                    try:
                        setattr(new, attribute, getattr(line, attribute))
                    except Exception:
                        pass
            out.append((position, new))
        else:
            out.append((position, None))
    flush()
    for blank in held:
        out.append((blank, None))
    return out


def filter_body_lines(
    function: Any,
    lines: List[Any],
    provider: EngineProvider,
    cache: Optional[AnalysisCache] = None,
    background: Optional[BackgroundAnalyzer] = None,
    prepared_cache: Optional[AnalysisCache] = None,
) -> List[Any]:
    """Linear view: drop the lines of hidden HLIL instructions (``LinearDisassemblyLine``).

    Lines of a folded guard's branch move up by one indentation level per
    folded guard.  Markers per run turn each run of hidden lines into one
    comment line; a marker per function puts one summary line on top.
    With any marker mode a skipped function gets a note saying why, and a
    function still analysed in the background a note saying so.
    """
    if not lines or function is None:
        return lines
    first = next((line for line in lines if getattr(getattr(line, "contents", None), "il_instruction", None) is not None), None)
    if first is None:
        return lines
    hlil, plan, options = render_plan(function, provider, cache, background, prepared_cache)
    if not _same_il_function(first.contents, hlil):
        return lines  # an SSA body, or lines of another HLIL generation
    if not plan.hidden:
        note = ""
        if options.any and plan.skipped:
            note = skip_marker_text(plan.skipped)
        elif options.any and plan.pending:
            note = PENDING_TEXT
        if note:
            return [_linear_line(first, function, _comment_line(first.contents, note))] + list(lines)
        return lines
    contents = [getattr(line, "contents", None) for line in lines]
    result: List[Any] = []
    for position, new in _filter(contents, plan, options.per_run, True):
        line = lines[position]
        result.append(line if new is None else _linear_line(line, function, new))
    if options.per_function:
        at = next((number for number, line in enumerate(result) if line is first or _line_instruction(getattr(line, "contents", None)) is not None), 0)
        result.insert(at, _linear_line(first, function, _comment_line(first.contents, summary_text(plan))))
    return result


def _linear_line(template: Any, function: Any, contents: Any) -> Any:
    """A ``LinearDisassemblyLine`` like ``template`` with new contents."""
    return bn.LinearDisassemblyLine(
        getattr(template, "type", bn.LinearDisassemblyLineType.CodeDisassemblyLineType),
        getattr(template, "function", function),
        getattr(template, "block", None),
        contents,
        getattr(template, "view", None),
    )


# block states of :func:`_filter_block`
_UNTOUCHED = "untouched"  # not an HLIL block of the current analysis, or nothing hidden
_FILTERED = "filtered"  # some lines hidden
_EMPTIED = "emptied"  # every line hidden; the result is a single placeholder line


def _filter_block(
    block: Any,
    lines: List[Any],
    provider: EngineProvider,
    cache: Optional[AnalysisCache] = None,
    background: Optional[BackgroundAnalyzer] = None,
    prepared_cache: Optional[AnalysisCache] = None,
) -> Tuple[List[Any], str, Optional[Tuple[RenderPlan, RenderOptions]]]:
    """``(lines, state, (plan, options))`` for one graph block; see :func:`filter_block_lines`."""
    if not lines or block is None:
        return lines, _UNTOUCHED, None
    graph_type = getattr(getattr(block, "function_graph_type", None), "name", "")
    if graph_type not in _HLIL_GRAPH_TYPES:
        return lines, _UNTOUCHED, None
    function = getattr(block, "function", None)
    if function is None:
        return lines, _UNTOUCHED, None
    hlil, plan, options = render_plan(function, provider, cache, background, prepared_cache)
    if not plan.hidden:
        return lines, _UNTOUCHED, (plan, options)
    # Only an HLIL block's own IL function is asked for: the generic
    # BasicBlock.il_function would generate HLIL for other block types.
    block_type = getattr(bn, "HighLevelILBasicBlock", None)
    il_function = getattr(block, "il_function", None) if block_type is not None and isinstance(block, block_type) else None
    if il_function is not None:
        try:
            same = il_function == hlil
        except Exception:
            same = False
        if not same:
            return lines, _UNTOUCHED, None
    else:
        first = next((line for line in lines if getattr(line, "il_instruction", None) is not None), None)
        if first is None or not _same_il_function(first, hlil):
            return lines, _UNTOUCHED, None
    result = [lines[position] if new is None else new for position, new in _filter(lines, plan, options.per_run, False)]
    if result:
        return result, _FILTERED, (plan, options)
    return [_placeholder(lines[0])], _EMPTIED, (plan, options)


def filter_block_lines(
    block: Any,
    lines: List[Any],
    provider: EngineProvider,
    cache: Optional[AnalysisCache] = None,
    background: Optional[BackgroundAnalyzer] = None,
    prepared_cache: Optional[AnalysisCache] = None,
) -> List[Any]:
    """Graph view: drop the lines of hidden instructions from one HLIL block.

    A block whose lines would all disappear keeps a single comment line so
    the graph never shows an empty node (:func:`filter_flow_graph` removes
    such nodes where it can).  Blocks of another IL function (a stale HLIL
    generation) are left alone.
    """
    return _filter_block(block, lines, provider, cache, background, prepared_cache)[0]


def _unconditional_branch() -> Any:
    kinds = getattr(bn, "BranchType", None)
    return getattr(kinds, "UnconditionalBranch", 0)


def _prune_graph(emptied: Sequence[bool], edges: Dict[int, List[Tuple[int, Any, Any]]]) -> Set[int]:
    """Nodes to drop, editing ``edges`` (``source -> [(target, type, style)]``) in place.

    A node whose lines were all hidden goes when that cannot disconnect the
    graph: a leaf (no outgoing edges, typically ``__stack_chk_fail();
    noreturn``) whose predecessors all keep another edge, or a pass-through
    (one outgoing edge) whose incoming edges are redirected to its
    successor.  Node 0 (the entry) and nodes without predecessors stay.  A
    predecessor left with a single edge gets an unconditional one: its
    condition was hidden.
    """
    removed: Set[int] = set()
    # target -> sources with an edge to it, kept in step with ``edges`` (built once,
    # so finding a node's predecessors does not scan every edge list)
    preds: Dict[int, Set[int]] = {}
    for source, targets in edges.items():
        for edge in targets:
            preds.setdefault(edge[0], set()).add(source)
    changed = True
    while changed:
        changed = False
        for node in range(1, len(emptied)):
            if node in removed or not emptied[node]:
                continue
            sources = sorted(source for source in preds.get(node, ()) if source not in removed and source in edges)
            if not sources or node in sources:
                continue  # an entry, an unreachable node, or a loop on itself
            outgoing = edges.get(node, [])
            if not outgoing:
                if any(all(edge[0] == node for edge in edges[source]) for source in sources):
                    continue  # a predecessor would be left without any edge
                for source in sources:
                    edges[source] = [edge for edge in edges[source] if edge[0] != node]
                preds.pop(node, None)
            elif len(outgoing) == 1:
                target = outgoing[0][0]
                for source in sources:
                    redirected: List[Tuple[int, Any, Any]] = []
                    for edge in edges[source]:
                        edge = (target, edge[1], edge[2]) if edge[0] == node else edge
                        if all(other[0] != edge[0] for other in redirected):
                            redirected.append(edge)
                    edges[source] = redirected
                incoming = preds.setdefault(target, set())
                incoming.update(sources)
                incoming.discard(node)
                preds.pop(node, None)
            else:
                continue
            removed.add(node)
            edges.pop(node, None)
            for source in sources:
                if len(edges[source]) == 1 and edges[source][0][1] != _unconditional_branch():
                    target, _kind, style = edges[source][0]
                    edges[source] = [(target, _unconditional_branch(), style)]
            changed = True
    return removed


def filter_flow_graph(
    graph: Any,
    provider: EngineProvider,
    cache: Optional[AnalysisCache] = None,
    background: Optional[BackgroundAnalyzer] = None,
    prepared_cache: Optional[AnalysisCache] = None,
) -> bool:
    """Graph view: filter every HLIL node's lines and drop the nodes that held only boilerplate.

    Nodes whose lines were all hidden are removed together with their edges
    where :func:`_prune_graph` allows it; the others keep one placeholder
    line.  With a marker per function the first node starts with the
    summary.  Everything is computed before the graph is touched.  Returns
    ``True`` when the graph was changed.
    """
    nodes = list(getattr(graph, "nodes", None) or [])
    if not nodes:
        return False
    new_lines: List[List[Any]] = []
    emptied: List[bool] = []
    changed = False
    applied: Optional[Tuple[RenderPlan, RenderOptions]] = None
    for node in nodes:
        result, state, details = _filter_block(node.basic_block, list(node.lines), provider, cache, background, prepared_cache)
        if details is not None and details[0].hidden:
            applied = details
        new_lines.append(result)
        emptied.append(state == _EMPTIED)
        changed = changed or state != _UNTOUCHED
    if not changed or applied is None:
        return False
    plan, options = applied
    index = {node: number for number, node in enumerate(nodes)}
    edges: Dict[int, List[Tuple[int, Any, Any]]] = {}
    closed = True  # every edge stays inside the graph
    for number, node in enumerate(nodes):
        targets: List[Tuple[int, Any, Any]] = []
        for edge in node.outgoing_edges:
            target = index.get(edge.target)
            if target is None:
                closed = False
                break
            # The style is not carried over: FlowGraphNode.outgoing_edges wraps the
            # core style struct in EdgeStyle(style=<struct>), which add_outgoing_edge
            # cannot convert back.  HLIL graphs use the default style anyway.
            targets.append((target, edge.type, None))
        edges[number] = targets
    removed = _prune_graph(emptied, edges) if closed else set()
    if options.per_function:
        summary = _comment_line(new_lines[0][0], summary_text(plan))
        new_lines[0] = [summary] + (new_lines[0][1:] if emptied[0] else new_lines[0])
    if removed:
        _rebuild_graph(graph, nodes, new_lines, edges, removed)
    else:
        for node, lines in zip(nodes, new_lines):
            node.lines = lines
    return True


def _rebuild_graph(graph: Any, nodes: Sequence[Any], new_lines: Sequence[List[Any]], edges: Dict[int, List[Tuple[int, Any, Any]]], removed: Set[int]) -> None:
    """Replace the graph's nodes by fresh copies of the kept ones, wired by ``edges``.

    ``FlowGraph`` cannot delete a single node or edge, so the node list is
    cleared and rebuilt (``FlowGraph.clear`` / ``append``; an edge needs
    both ends in the graph).  If that fails half-way the original nodes,
    which still hold their edges, are put back with the filtered lines.
    """
    graph.clear()
    try:
        fresh: Dict[int, Any] = {}
        for number, node in enumerate(nodes):
            if number in removed:
                continue
            copy = bn.FlowGraphNode(graph)
            copy.lines = new_lines[number]
            block = node.basic_block
            if block is not None:
                copy.basic_block = block
            try:
                copy.highlight = node.highlight
            except Exception:
                pass  # no highlight, or one the setter does not take
            graph.append(copy)
            fresh[number] = copy
        for number, copy in fresh.items():
            for target, kind, style in edges.get(number, []):
                copy.add_outgoing_edge(kind, fresh[target], style)
    except Exception as exc:
        graph.clear()
        for node, lines in zip(nodes, new_lines):
            node.lines = lines
            graph.append(node)
        log_once("%s: could not remove hidden graph blocks (%s: %s); they show a placeholder" % (LAYER_NAME, type(exc).__name__, exc))


def make_render_layer_class(
    provider: EngineProvider,
    cache: Optional[AnalysisCache] = None,
    background: Optional[BackgroundAnalyzer] = None,
    prepared_cache: Optional[AnalysisCache] = None,
) -> Optional[type]:
    """A ``binaryninja.RenderLayer`` subclass, or ``None`` if the API lacks render layers."""
    base = getattr(bn, "RenderLayer", None)
    if base is None:
        return None
    states = getattr(bn, "RenderLayerDefaultEnableState", None)
    enabled_by_default = getattr(states, "EnabledByDefaultRenderLayerDefaultEnableState", None)

    class BoilerplateHiderRenderLayer(base):  # type: ignore[misc, valid-type]
        name = LAYER_NAME
        if enabled_by_default is not None:
            default_enable_state = enabled_by_default

        def apply_to_flow_graph(self, graph: Any) -> None:
            try:
                filter_flow_graph(graph, provider, cache, background, prepared_cache)
            except Exception as exc:
                log_once("%s: render layer failed on a graph (%s: %s); graph left unchanged" % (LAYER_NAME, type(exc).__name__, exc))

        def apply_to_high_level_il_body(self, function: Any, lines: List[Any]) -> List[Any]:
            try:
                return filter_body_lines(function, lines, provider, cache, background, prepared_cache)
            except Exception as exc:
                log_once("%s: render layer failed on a function body (%s: %s); lines left unchanged" % (LAYER_NAME, type(exc).__name__, exc))
                return lines

        def apply_to_high_level_il_block(self, block: Any, lines: List[Any]) -> List[Any]:
            try:
                return filter_block_lines(block, lines, provider, cache, background, prepared_cache)
            except Exception as exc:
                log_once("%s: render layer failed on a graph block (%s: %s); lines left unchanged" % (LAYER_NAME, type(exc).__name__, exc))
                return lines

    return BoilerplateHiderRenderLayer


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------
def view_name(bv: Any) -> str:
    try:
        name = os.path.basename(bv.file.filename)
    except Exception:
        name = ""
    return name or "binary view"


def _function_identity(function: Any) -> Tuple[str, Optional[int]]:
    name = getattr(function, "name", "")
    start = getattr(function, "start", None)
    name = name if isinstance(name, str) else str(name)
    address = start if isinstance(start, int) and not isinstance(start, bool) and 0 <= start < (1 << 64) else None
    return name[:4096], address


def build_function_report(function: Any, engine: HiderEngine, max_statements: int = DEFAULT_MAX_STATEMENTS) -> FunctionReport:
    """Report for one function; failures become a report with ``error`` set."""
    name, address = _function_identity(function)
    try:
        result = analyze_function(function, engine, max_statements)
    except Exception as exc:
        return FunctionReport(name, address, 0, (), error=("%s: %s" % (type(exc).__name__, exc))[:4096], patterns=engine.enabled_names())
    return function_report(name, address, result.statements, result.analysis)


def build_listing(function: Any, engine: HiderEngine, max_statements: int = DEFAULT_MAX_STATEMENTS) -> str:
    """Plain-text HLIL of ``function`` with the boilerplate removed.

    A skipped function is listed unchanged, under a header that says why and
    what to do; a function over ``max_statements`` is still listed in full
    (up to the core's hard limit, which the header then mentions).
    """
    hlil = _hlil_of(function, True)
    platform, view_type = function_target(function)
    result = analyze_hlil(hlil, engine, str(getattr(function, "name", "")), max_statements, platform, view_type)
    analysis = result.analysis
    statements = result.statements
    if analysis.skipped:
        header = "Boilerplate Hider: nothing hidden: %s." % explain_skip(analysis.skipped)
        if result.truncated:
            full = statements_from_hlil(hlil, MAX_LISTING_STATEMENTS)
            statements = full.statements
            if full.truncated:
                header += "\nOnly the first %d statements are listed." % len(statements)
    else:
        counts = analysis.counts()
        detail = ", ".join("%s: %d" % item for item in counts.items())
        header = "Boilerplate Hider: %d of %d statements hidden%s" % (
            len(analysis.hidden),
            analysis.statement_count,
            " (%s)" % detail if detail else "",
        )
    return render_listing(statements, analysis.hidden, header, analysis.unwrapped)


def scan_view(
    bv: Any,
    engine: HiderEngine,
    max_statements: int = DEFAULT_MAX_STATEMENTS,
    progress: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> ScanReport:
    """Analyse every function of ``bv`` (generating HLIL where needed)."""
    functions = list(bv.functions)
    reports: List[FunctionReport] = []
    truncated = False
    total = len(functions)
    for number, function in enumerate(functions):
        if cancelled is not None and cancelled():
            truncated = True
            break
        if progress is not None and number % 25 == 0:
            progress("%d/%d functions" % (number, total))
        reports.append(build_function_report(function, engine, max_statements))
    notes: List[str] = []
    if truncated:
        notes.append("Scan cancelled after %d of %d functions." % (len(reports), total))
    return ScanReport(view_name(bv), engine.enabled_names(), tuple(reports), truncated, tuple(notes), total)


# --------------------------------------------------------------------------
# runtime prototypes (modifies the database; only on explicit request)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PrototypeChange:
    """One function or import whose type the 'Apply Runtime Prototypes' command corrects.

    For a function ``function`` is the function object.  For an import or
    external symbol without a function (``__imp___stack_chk_fail``, an ELF
    extern) ``function`` is ``None`` and ``var_type`` is the type of the data
    variable at ``address``: a function type, or a pointer to one.
    """

    function: Any
    name: str
    address: Optional[int]
    void_return: bool
    no_return: bool
    var_type: Any = None

    @property
    def is_import(self) -> bool:
        return self.function is None and self.var_type is not None

    def describe(self) -> str:
        changes = []
        if self.void_return:
            changes.append("return type void")
        if self.no_return:
            changes.append("does not return")
        where = "" if self.address is None else " at 0x%x" % self.address
        kind = " (import)" if self.is_import else ""
        return "%s%s%s: %s" % (self.name, kind, where, ", ".join(changes))


# CFG check routines that are functions (the *_fptr names are pointers).
_CFG_CHECK_FUNCTIONS = frozenset(
    name for name in CFG_CHECK_SYMBOLS if not name.endswith("_fptr") and not name.startswith("os_arm64x")
)
_VOID_FAMILIES = GS_CHECK_SYMBOLS | GS_FAILURE_SYMBOLS | STACK_FAIL_SYMBOLS | _CFG_CHECK_FUNCTIONS
_NORETURN_FAMILIES = GS_FAILURE_SYMBOLS | STACK_FAIL_SYMBOLS
# The routines the command looks for, as they are usually spelled.
RUNTIME_PROTOTYPE_NAMES: Tuple[str, ...] = tuple(
    ("_" if name.startswith("guard_") else "__") + name for name in sorted(_VOID_FAMILIES, key=lambda item: (item.startswith("guard_"), item))
)
# Symbols of imported routines; their type lives on the data variable at the symbol.
_IMPORT_SYMBOL_TYPES = ("ImportAddressSymbol", "ImportedFunctionSymbol", "ExternalSymbol")


def _returns_void(function: Any) -> bool:
    try:
        return_type = function.return_type
    except Exception:
        return True  # unknown: leave it alone
    return return_type is None or str(return_type).strip() == "void"


def _can_return(function: Any) -> bool:
    try:
        return bool(function.can_return)
    except Exception:
        return False


def _symbols_of_type(bv: Any, type_name: str) -> List[Any]:
    kind = getattr(getattr(bn, "SymbolType", None), type_name, None)
    getter = getattr(bv, "get_symbols_of_type", None)
    if kind is None or not callable(getter):
        return []
    try:
        return list(getter(kind) or [])
    except Exception:
        return []


def _function_type_of(var_type: Any) -> Tuple[Any, bool]:
    """``(function type, through a pointer)`` for a data variable's type, ``(None, False)`` otherwise."""
    function_type = getattr(bn, "FunctionType", None)
    pointer_type = getattr(bn, "PointerType", None)
    if function_type is None or var_type is None:
        return None, False
    if isinstance(var_type, function_type):
        return var_type, False
    if pointer_type is not None and isinstance(var_type, pointer_type):
        try:
            target = var_type.target
        except Exception:
            return None, False
        if isinstance(target, function_type):
            return target, True
    return None, False


def _import_change(bv: Any, symbol: Any) -> Optional[PrototypeChange]:
    name = getattr(symbol, "full_name", None) or getattr(symbol, "name", None)
    address = getattr(symbol, "address", None)
    if not isinstance(name, str) or not isinstance(address, int) or isinstance(address, bool):
        return None
    family = canonical(name, _VOID_FAMILIES)
    if family is None:
        return None
    try:
        if bv.get_function_at(address) is not None:
            return None  # a thunk or stub: handled as a function
        variable = bv.get_data_var_at(address)
    except Exception:
        return None
    var_type = getattr(variable, "type", None)
    signature, _pointer = _function_type_of(var_type)
    if signature is None:
        return None  # no function type to correct (its parameters are unknown)
    try:
        void_return = str(signature.return_value).strip() != "void"
        no_return = family in _NORETURN_FAMILIES and bool(signature.can_return)
    except Exception:
        return None
    if not (void_return or no_return):
        return None
    return PrototypeChange(None, name[:4096], address, void_return, no_return, var_type)


def runtime_prototype_changes(bv: Any) -> List[PrototypeChange]:
    """Functions and imports named like a runtime routine whose type makes BN keep the boilerplate.

    ``__security_check_cookie`` typed with a return value gives
    ``return __security_check_cookie(...)``; ``__stack_chk_fail`` without
    "does not return" lets BN run on into the next function.  Imports and
    external symbols without a function object (a call through
    ``__imp___stack_chk_fail``) are checked through the function type of
    their data variable.
    """
    changes: List[PrototypeChange] = []
    seen: Set[int] = set()
    for function in list(getattr(bv, "functions", None) or []):
        name, address = _function_identity(function)
        family = canonical(name, _VOID_FAMILIES)
        if family is None:
            continue
        if address is not None:
            seen.add(address)
        void_return = not _returns_void(function)
        no_return = family in _NORETURN_FAMILIES and _can_return(function)
        if void_return or no_return:
            changes.append(PrototypeChange(function, name, address, void_return, no_return))
    for type_name in _IMPORT_SYMBOL_TYPES:
        for symbol in _symbols_of_type(bv, type_name):
            change = _import_change(bv, symbol)
            if change is not None and change.address not in seen:
                seen.add(change.address)  # type: ignore[arg-type]
                changes.append(change)
    return changes


def _corrected_import_type(bv: Any, change: PrototypeChange) -> Any:
    """The import's type with a void return value and/or "does not return"."""
    signature, through_pointer = _function_type_of(change.var_type)
    if signature is None:
        raise HiderError("%s has no function type" % change.name)
    builder = signature.mutable_copy()
    if change.void_return:
        builder.return_value = bn.Type.void()
    if change.no_return:
        builder.can_return = False
    corrected = builder.immutable_copy()
    if not through_pointer:
        return corrected
    arch = getattr(bv, "arch", None)
    if arch is None:
        raise HiderError("the view has no architecture for the pointer to %s" % change.name)
    pointer = bn.Type.pointer(arch, corrected, change.var_type.const, change.var_type.volatile)
    return pointer.immutable_copy() if hasattr(pointer, "immutable_copy") else pointer


def apply_runtime_prototypes(bv: Any, changes: Sequence[PrototypeChange], failures: Optional[List[str]] = None) -> int:
    """Apply ``changes`` as one undoable action and start re-analysis; returns the number applied.

    A change that Binary Ninja rejects is skipped; its description and the
    reason are appended to ``failures`` (when given) and logged.
    """
    if not changes:
        return 0
    void = bn.Type.void()
    applied = 0
    with bv.undoable_transaction():
        for change in changes:
            try:
                if change.is_import:
                    bv.define_user_data_var(change.address, _corrected_import_type(bv, change))
                else:
                    if change.void_return:
                        change.function.return_type = void
                    if change.no_return:
                        change.function.can_return = False
            except Exception as exc:
                text = "%s (%s: %s)" % (change.describe(), type(exc).__name__, exc)
                log("error", "%s: could not apply %s" % (LAYER_NAME, text))
                if failures is not None:
                    failures.append(text)
                continue
            applied += 1
    update = getattr(bv, "update_analysis", None)
    if callable(update) and applied:
        update()
    return applied
