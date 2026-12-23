"""Run the enabled recognizers over a function and combine their results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .context import MAX_STATEMENTS, REASON_NESTED, FunctionContext
from .errors import ParseError
from .models import MatchResult, Statement, _check_int, _check_keys, _check_str
from .names import MAX_TARGET_CHARS, is_runtime_routine, is_unconditional_routine, tls_canaries_used
from .recognizers import Recognizer, _settle_optional, builtin_recognizers, capped_notes

__all__ = ["HiderEngine", "Analysis", "SKIP_RUNTIME", "SKIP_TOO_LARGE", "SKIP_TOO_COMPLEX", "MAX_NOTES", "MAX_REASON"]

SKIP_RUNTIME = "runtime routine"
SKIP_TOO_LARGE = "too many statements"
# Used by callers that turn the core's LimitExceeded (work budget) into a skip.
SKIP_TOO_COMPLEX = "too complex"
MAX_FUNCTION_NAME = 4096
MAX_NOTES = 64
MAX_REASON = 256


@dataclass(frozen=True)
class Analysis:
    """Result of :meth:`HiderEngine.analyze_detailed` for one function.

    ``hidden`` holds statement indices.  ``matches`` lists every recognised
    role; a match with ``hidden=False`` was recognised but stays visible, and
    ``reasons`` says why (``index -> reason``).  ``unwrapped`` holds hidden
    guard statements (a canary-check ``if`` or its ``else``) whose nested
    branch stays visible one level up.  ``notes`` are hints for the user;
    ``skipped`` explains why nothing was analysed (``""`` otherwise).
    """

    statement_count: int
    hidden: FrozenSet[int]
    matches: Tuple[MatchResult, ...]
    patterns: Tuple[str, ...]
    skipped: str = ""
    unwrapped: FrozenSet[int] = frozenset()
    reasons: Mapping[int, str] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()

    def counts(self) -> Dict[str, int]:
        """Number of hidden statements per pattern (patterns with none omitted).

        A statement claimed by several patterns counts once, for the pattern
        :meth:`roles` gives it (first claim wins), so the counts add up to the
        number of distinct hidden statements the matches name.
        """
        counts: Dict[str, int] = {}
        for pattern, _role in self.roles().values():
            counts[pattern] = counts.get(pattern, 0) + 1
        return dict(sorted(counts.items()))

    def roles(self) -> Dict[int, Tuple[str, str]]:
        """``index -> (pattern, role)`` for every hidden statement (first claim wins)."""
        roles: Dict[int, Tuple[str, str]] = {}
        for match in self.matches:
            if match.hidden:
                for index in match.stmt_indices:
                    roles.setdefault(index, (match.pattern_name, match.role))
        return roles

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statements": self.statement_count,
            "hidden": sorted(self.hidden),
            "matches": [match.to_dict() for match in self.matches],
            "patterns": list(self.patterns),
            "skipped": self.skipped,
            "unwrapped": sorted(self.unwrapped),
            "reasons": {str(index): reason for index, reason in sorted(self.reasons.items())},
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Analysis":
        data = _check_keys(
            data, "analysis", ("statements", "hidden", "matches", "patterns"), ("skipped", "unwrapped", "reasons", "notes")
        )
        count = _check_int("statement count", data["statements"], 0, MAX_STATEMENTS)
        hidden = data["hidden"]
        matches = data["matches"]
        patterns = data["patterns"]
        if not isinstance(hidden, list) or not isinstance(matches, list) or not isinstance(patterns, list):
            raise ParseError("analysis 'hidden', 'matches' and 'patterns' must be lists")
        indices = frozenset(_check_int("hidden index", value, 0, (1 << 63) - 1) for value in hidden)
        names = tuple(_check_str("pattern", value, 64) for value in patterns)
        unwrapped = data.get("unwrapped", [])
        reasons = data.get("reasons", {})
        notes = data.get("notes", [])
        if not isinstance(unwrapped, list) or not isinstance(notes, list) or len(notes) > MAX_NOTES:
            raise ParseError("analysis 'unwrapped' and 'notes' must be lists (at most %d notes)" % MAX_NOTES)
        if not isinstance(reasons, Mapping):
            raise ParseError("analysis 'reasons' must be an object")
        parsed_reasons: Dict[int, str] = {}
        for key, reason in reasons.items():
            # ASCII digits only: str.isdigit() also accepts a superscript two (int() fails)
            # and other scripts' digits
            if not isinstance(key, str) or not (key.isascii() and key.isdigit()) or len(key) > 19:
                raise ParseError("analysis reason key %r is not a statement index" % (key,))
            index = _check_int("reason index", int(key), 0, (1 << 63) - 1)
            parsed_reasons[index] = _check_str("reason", reason, MAX_REASON)
        return cls(
            statement_count=count,
            hidden=indices,
            matches=tuple(MatchResult.from_dict(item) for item in matches),
            patterns=names,
            skipped=_check_str("skip reason", data.get("skipped", ""), 256),
            unwrapped=frozenset(_check_int("unwrapped index", value, 0, (1 << 63) - 1) for value in unwrapped),
            reasons=parsed_reasons,
            notes=tuple(_check_str("note", value, 4096) for value in notes),
        )


def _check_name(function_name: object) -> None:
    if not isinstance(function_name, str) or len(function_name) > MAX_FUNCTION_NAME:
        raise ParseError("function_name must be a string of at most %d characters" % MAX_FUNCTION_NAME)


def _distrust_notes(ctx: FunctionContext) -> List[str]:
    """One hint per distrusted callee this function refers to whose calls would otherwise be hidden by name."""
    if not ctx.distrusted:
        return []
    referenced = {ref for statement in ctx.statements for ref in statement.refs if is_unconditional_routine(ref)}
    return [
        "%s is a routine of this binary that does not look like the runtime routine it is named after, "
        "so calls to it are not hidden" % name
        for name in sorted(ctx.distrusted & referenced)
    ]


class HiderEngine:
    """A set of recognizers that can be enabled and disabled individually.

    ``recognizers`` defaults to :func:`~.recognizers.builtin_recognizers`.
    ``enabled`` (optional) lists the pattern names to enable; all others are
    disabled.  By default every recognizer whose ``default_enabled`` is true
    is enabled (the four built-in ones; the opt-in patterns are not).
    """

    def __init__(
        self,
        recognizers: Optional[Sequence[Recognizer]] = None,
        *,
        enabled: Optional[Iterable[str]] = None,
        max_statements: int = MAX_STATEMENTS,
    ) -> None:
        items = builtin_recognizers() if recognizers is None else list(recognizers)
        seen: Set[str] = set()
        for recognizer in items:
            if not isinstance(recognizer, Recognizer):
                raise ParseError("recognizers must be Recognizer instances, not %s" % type(recognizer).__name__)
            name = recognizer.name
            if not isinstance(name, str) or not name:
                raise ParseError("recognizer %r has no name" % (recognizer,))
            if name in seen:
                raise ParseError("duplicate recognizer name %r" % name)
            seen.add(name)
        self._recognizers: Tuple[Recognizer, ...] = tuple(items)
        self._enabled: Dict[str, bool] = {recognizer.name: bool(recognizer.default_enabled) for recognizer in items}
        self.max_statements = _check_int("max_statements", max_statements, 1, MAX_STATEMENTS)
        if enabled is not None:
            if isinstance(enabled, (str, bytes)):
                raise ParseError("enabled must be a list of pattern names")
            wanted = list(enabled)
            for name in self._enabled:
                self._enabled[name] = False
            for name in wanted:
                self.enable(name)

    # configuration ------------------------------------------------------
    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(recognizer.name for recognizer in self._recognizers)

    @property
    def recognizers(self) -> Tuple[Recognizer, ...]:
        return self._recognizers

    def get(self, name: str) -> Recognizer:
        for recognizer in self._recognizers:
            if recognizer.name == name:
                return recognizer
        raise KeyError(name)

    def set_enabled(self, name: str, enabled: bool) -> None:
        if not isinstance(name, str) or name not in self._enabled:
            raise KeyError(name)
        if not isinstance(enabled, bool):
            raise ParseError("enabled flag must be a boolean")
        self._enabled[name] = enabled

    def enable(self, name: str) -> None:
        self.set_enabled(name, True)

    def disable(self, name: str) -> None:
        self.set_enabled(name, False)

    def is_enabled(self, name: str) -> bool:
        if not isinstance(name, str) or name not in self._enabled:
            raise KeyError(name)
        return self._enabled[name]

    def enabled_names(self) -> Tuple[str, ...]:
        return tuple(name for name in self.names if self._enabled[name])

    def config(self) -> Dict[str, List[str]]:
        """``{"enabled": [...], "disabled": [...]}`` in recognizer order."""
        return {
            "enabled": [name for name in self.names if self._enabled[name]],
            "disabled": [name for name in self.names if not self._enabled[name]],
        }

    def apply_config(self, config: Mapping[str, Any]) -> None:
        """Apply a mapping produced by :meth:`config`; unknown names raise :class:`ParseError`."""
        data = _check_keys(config, "engine config", (), ("enabled", "disabled"))
        updates: Dict[str, bool] = {}
        for key, flag in (("enabled", True), ("disabled", False)):
            names = data.get(key, [])
            if not isinstance(names, list):
                raise ParseError("engine config %r must be a list" % key)
            for name in names:
                if not isinstance(name, str) or name not in self._enabled:
                    raise ParseError("unknown pattern %r in engine config" % (name,))
                if name in updates and updates[name] != flag:
                    raise ParseError("pattern %r is both enabled and disabled" % name)
                updates[name] = flag
        self._enabled.update(updates)

    # analysis -----------------------------------------------------------
    def analyze(self, stmts: Sequence[Statement], function_name: str = "") -> Set[int]:
        """Indices of the statements to hide: the union of the enabled recognizers'
        matches, reduced by the consistency rules where recognizers interact."""
        return set(self.analyze_detailed(stmts, function_name).hidden)

    def analyze_detailed(
        self,
        stmts: Sequence[Statement],
        function_name: str = "",
        *,
        platform: str = "",
        view_type: str = "",
        distrusted: Iterable[str] = (),
    ) -> Analysis:
        """Like :meth:`analyze`, with per-pattern matches and the skip reason.

        ``platform`` (``linux-x86_64``, ``windows-x86_64`` ...) and
        ``view_type`` (``ELF``, ``PE`` ...) describe the target; on Windows
        and UEFI targets thread-local canary slots are not recognised (see
        :func:`~.names.tls_canaries_used`).  ``distrusted`` names callees
        that are not the runtime routines they are named after (see
        :class:`~.context.FunctionContext`).
        """
        _check_name(function_name)
        if isinstance(stmts, (list, tuple)) and len(stmts) > self.max_statements:
            return Analysis(len(stmts), frozenset(), (), self.enabled_names(), SKIP_TOO_LARGE)
        context = self.prepare(stmts, platform=platform, view_type=view_type, distrusted=distrusted)
        return self.analyze_context(context, function_name)

    def prepare(
        self, stmts: Sequence[Statement], *, platform: str = "", view_type: str = "", distrusted: Iterable[str] = ()
    ) -> FunctionContext:
        """The :class:`FunctionContext` for ``stmts``, reusable with :meth:`analyze_context`.

        Parsing the statements is most of the work, so a caller that analyses
        the same function under several configurations prepares it once.
        """
        for label, value in (("platform", platform), ("view_type", view_type)):
            if not isinstance(value, str) or len(value) > MAX_TARGET_CHARS:
                raise ParseError("%s must be a string of at most %d characters" % (label, MAX_TARGET_CHARS))
        return FunctionContext(
            stmts, max_statements=MAX_STATEMENTS, tls_canaries=tls_canaries_used(platform, view_type), distrusted=distrusted
        )

    def analyze_context(self, ctx: FunctionContext, function_name: str = "") -> Analysis:
        """Analyse a context from :meth:`prepare` (it may be shared between engines).

        Raises :class:`~.errors.LimitExceeded` when the function is too
        complex to analyse within the context's work budget (each call gets a
        fresh budget).
        """
        _check_name(function_name)
        if not isinstance(ctx, FunctionContext):
            raise ParseError("context must be a FunctionContext")
        ctx.reset_work()
        patterns = self.enabled_names()
        if ctx.n > self.max_statements:
            return Analysis(ctx.n, frozenset(), (), patterns, SKIP_TOO_LARGE)
        if function_name and is_runtime_routine(function_name):
            return Analysis(ctx.n, frozenset(), (), patterns, SKIP_RUNTIME)
        matches: List[MatchResult] = []
        reasons: Dict[int, str] = {}
        unwrap: Set[int] = set()
        # an insertion-ordered set of the distinct notes; capped (with a marker) at the end
        notes: Dict[str, None] = dict.fromkeys(_distrust_notes(ctx))
        optional: Set[int] = set()
        required: Set[int] = set()
        # patterns whose claims may rest on optional statements (a guard
        # folded because a declaration counted towards its body), and those claims
        settling: Set[str] = set()
        foldable: Set[int] = set()
        for recognizer in self._recognizers:
            if not self._enabled[recognizer.name]:
                continue
            if recognizer.optional_roles:
                settling.add(recognizer.name)
            result = recognizer.analyze(ctx.statements, ctx)
            matches.extend(result.matches)
            for match in result.matches:
                if match.hidden:
                    positions = [ctx.position(index) for index in match.stmt_indices]
                    if match.role in recognizer.optional_roles:
                        optional.update(positions)
                    else:
                        required.update(positions)
                        if recognizer.optional_roles:
                            foldable.update(positions)
            for index, reason in result.reasons.items():
                reasons.setdefault(index, reason[:MAX_REASON])
            unwrap.update(ctx.position(index) for index in result.unwrapped)
            for note in result.notes:
                notes.setdefault(note[:4096], None)
        # an optional statement (a stack probe result's declaration ...) whose
        # hiding, with every pattern's hidden statements combined, would empty
        # a visible block or the function body stays visible instead of
        # making the consistency rules reveal that whole block again; the
        # hidden guards around it fall with it (they cannot hide visible code)
        dropped, dependent = _settle_optional(ctx, optional, required, foldable, unwrap)
        wanted = (optional | required) - dropped - dependent
        kept, why = ctx.enforce_detailed(wanted, unwrap)
        for position in dependent:
            why.setdefault(position, REASON_NESTED)
        hidden = frozenset(ctx.indices(kept))
        unwrapped = frozenset(ctx.indices(ctx.unwrapped_after(kept, unwrap)))
        final: List[MatchResult] = []
        for match in matches:
            if not match.hidden:
                final.append(match)
                continue
            shown = [index for index in match.stmt_indices if index in hidden]
            # a dropped optional statement was never hidden, and neither was a
            # guard of the same pattern that only folded with it, so neither is reported
            quiet = dropped | dependent if match.pattern_name in settling else dropped
            revealed = [index for index in match.stmt_indices if index not in hidden and ctx.position(index) not in quiet]
            if shown:
                final.append(MatchResult(shown, match.pattern_name, match.role, True))
            if revealed:
                final.append(MatchResult(revealed, match.pattern_name, match.role, False))
                for index in revealed:
                    reasons[index] = why.get(ctx.position(index), reasons.get(index, ""))[:MAX_REASON]
        kept_reasons = {index: reason for index, reason in reasons.items() if index not in hidden and reason}
        return Analysis(ctx.n, hidden, tuple(final), patterns, "", unwrapped, kept_reasons, capped_notes(list(notes), MAX_NOTES))
