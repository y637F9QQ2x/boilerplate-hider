"""Reports: per-function and whole-binary summaries, Markdown, listings, JSON.

The JSON written by :func:`scan_to_json` can be read back with
:func:`scan_from_json`, which validates the whole document and raises
:class:`~.errors.ParseError` on anything unexpected.  Version 1 documents
(the earlier layout, whose totals lack ``functions_analysed`` and
``functions_skipped_runtime``) are accepted too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .engine import SKIP_RUNTIME, SKIP_TOO_COMPLEX, SKIP_TOO_LARGE, Analysis
from .errors import ParseError
from .jsonio import DEFAULT_MAX_BYTES, dumps, loads_bounded
from .models import MAX_ADDRESS, MAX_DEPTH, MAX_INDEX, MAX_STATEMENT_TEXT, Statement, _check_int, _check_keys, _check_str

__all__ = [
    "ReportItem",
    "FunctionReport",
    "ScanReport",
    "function_report",
    "explain_skip",
    "render_function_markdown",
    "render_listing",
    "render_scan_markdown",
    "scan_to_json",
    "scan_from_json",
    "address_link",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "NOTHING_FOUND_HINT",
]

FORMAT_NAME = "boilerplate-hider-scan"
FORMAT_VERSION = 2
SUPPORTED_VERSIONS = (1, 2)
MAX_TEXT = 65536
MAX_ITEM_TEXT = MAX_STATEMENT_TEXT  # an item keeps its statement's whole text
MAX_NAME = 4096
MAX_ITEMS = 1_000_000
MAX_FUNCTIONS = 10_000_000
MAX_NOTES = 10_000
MARKDOWN_TEXT_LIMIT = 160
LINK_PREFIX = "binaryninja://?expr="
MAX_SETTING_KEY = "boilerplate_hider.maxStatements"

NOTHING_FOUND_HINT = (
    "Recognition relies on symbol names such as __security_cookie, __security_check_cookie and "
    "__stack_chk_fail (or on their exact place next to a canary check). A stripped binary, a routine "
    "Binary Ninja could not name, or a disabled pattern hides nothing."
)
_V1_TOTALS = (
    "functions",
    "functions_with_hidden",
    "functions_skipped",
    "functions_failed",
    "hidden_statements",
    "hidden_per_pattern",
    "functions_per_pattern",
)


def address_link(value: Optional[int]) -> str:
    """``[0x140001000](binaryninja://?expr=0x140001000)``, or ``-`` without an address."""
    if value is None:
        return "-"
    text = "0x%x" % value
    return "[%s](%s%s)" % (text, LINK_PREFIX, text)


def _check_address(value: Any) -> Optional[int]:
    if value is None:
        return None
    return _check_int("address", value, 0, MAX_ADDRESS)


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ParseError("%s must be a boolean" % name)
    return value


def _check_list(name: str, value: Any, limit: int) -> List[Any]:
    if not isinstance(value, list):
        raise ParseError("%s must be a list" % name)
    if len(value) > limit:
        raise ParseError("%s has more than %d entries" % (name, limit))
    return value


def _check_strings(name: str, value: Any, limit: int, length: int) -> Tuple[str, ...]:
    if not isinstance(value, tuple):
        raise ParseError("%s must be a tuple" % name)
    if len(value) > limit:
        raise ParseError("%s has more than %d entries" % (name, limit))
    for item in value:
        _check_str(name[:-1] if name.endswith("s") else name, item, length)
    return value


# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ReportItem:
    """One recognised statement.  ``hidden`` is false when it stays visible; ``reason`` says why."""

    index: int
    address: Optional[int]
    depth: int
    pattern: str
    role: str
    text: str
    hidden: bool = True
    reason: str = ""

    def __post_init__(self) -> None:
        _check_int("item index", self.index, 0, MAX_INDEX)
        _check_address(self.address)
        _check_int("item depth", self.depth, 0, MAX_DEPTH)
        _check_str("item pattern", self.pattern, 64)
        _check_str("item role", self.role, 128)
        _check_str("item text", self.text, MAX_ITEM_TEXT)
        _check_bool("item hidden", self.hidden)
        _check_str("item reason", self.reason, 256)

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "index": self.index,
            "address": self.address,
            "depth": self.depth,
            "pattern": self.pattern,
            "role": self.role,
            "text": self.text,
            "hidden": self.hidden,
        }
        if self.reason:
            data["reason"] = self.reason
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "ReportItem":
        data = _check_keys(data, "item", ("index", "pattern", "role", "text", "hidden"), ("address", "depth", "reason"))
        return cls(
            index=data["index"],
            address=data.get("address"),
            depth=data.get("depth", 0),
            pattern=data["pattern"],
            role=data["role"],
            text=data["text"],
            hidden=data["hidden"],
            reason=data.get("reason", ""),
        )


@dataclass(frozen=True)
class FunctionReport:
    """What the engine did with one function.

    ``patterns`` are the patterns that were enabled; ``notes`` hints such as
    an unnamed routine that looks like ``__stack_chk_fail``.
    """

    name: str
    address: Optional[int]
    statements: int
    items: Tuple[ReportItem, ...] = ()
    skipped: str = ""
    error: str = ""
    patterns: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()
    folded: int = 0

    def __post_init__(self) -> None:
        _check_str("function name", self.name, MAX_NAME)
        _check_address(self.address)
        _check_int("statement count", self.statements, 0, MAX_INDEX)
        if not isinstance(self.items, tuple) or not all(isinstance(item, ReportItem) for item in self.items):
            raise ParseError("function items must be a tuple of ReportItem")
        _check_str("skip reason", self.skipped, 256)
        _check_str("error", self.error, MAX_TEXT)
        _check_strings("patterns", self.patterns, 1024, 64)
        _check_strings("notes", self.notes, MAX_NOTES, MAX_TEXT)
        _check_int("folded guard count", self.folded, 0, MAX_INDEX)

    @property
    def hidden_items(self) -> Tuple[ReportItem, ...]:
        return tuple(item for item in self.items if item.hidden)

    @property
    def kept_items(self) -> Tuple[ReportItem, ...]:
        return tuple(item for item in self.items if not item.hidden)

    @property
    def hidden_count(self) -> int:
        return len({item.index for item in self.items if item.hidden})

    def counts(self) -> Dict[str, int]:
        counts: Dict[str, Set[int]] = {}
        for item in self.items:
            if item.hidden:
                counts.setdefault(item.pattern, set()).add(item.index)
        return {pattern: len(indices) for pattern, indices in sorted(counts.items())}

    def to_dict(self, include_patterns: bool = True) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "name": self.name,
            "address": self.address,
            "statements": self.statements,
            "skipped": self.skipped,
            "error": self.error,
            "items": [item.to_dict() for item in self.items],
        }
        if include_patterns:
            data["patterns"] = list(self.patterns)
        if self.notes:
            data["notes"] = list(self.notes)
        if self.folded:
            data["folded"] = self.folded
        return data

    @classmethod
    def from_dict(cls, data: Any, patterns: Sequence[str] = ()) -> "FunctionReport":
        """Parse :meth:`to_dict` output; ``patterns`` applies when the entry has none."""
        data = _check_keys(
            data, "function", ("name", "statements", "items"), ("address", "skipped", "error", "patterns", "notes", "folded")
        )
        items = _check_list("function items", data["items"], MAX_ITEMS)
        notes = _check_list("function notes", data.get("notes", []), MAX_NOTES)
        own = _check_list("function patterns", data.get("patterns", list(patterns)), 1024)
        return cls(
            name=data["name"],
            address=data.get("address"),
            statements=data["statements"],
            items=tuple(ReportItem.from_dict(item) for item in items),
            skipped=data.get("skipped", ""),
            error=data.get("error", ""),
            patterns=tuple(own),
            notes=tuple(notes),
            folded=data.get("folded", 0),
        )


@dataclass(frozen=True)
class ScanReport:
    """Result of scanning many functions of one binary."""

    binary: str
    patterns: Tuple[str, ...]
    functions: Tuple[FunctionReport, ...]
    truncated: bool = False
    notes: Tuple[str, ...] = ()
    total: int = -1

    def __post_init__(self) -> None:
        _check_str("binary name", self.binary, MAX_NAME)
        if not isinstance(self.patterns, tuple):
            raise ParseError("patterns must be a tuple")
        for pattern in self.patterns:
            _check_str("pattern", pattern, 64)
        if not isinstance(self.functions, tuple) or not all(isinstance(item, FunctionReport) for item in self.functions):
            raise ParseError("functions must be a tuple of FunctionReport")
        _check_bool("truncated", self.truncated)
        if not isinstance(self.notes, tuple):
            raise ParseError("notes must be a tuple")
        for note in self.notes:
            _check_str("note", note, MAX_TEXT)
        _check_int("function total", self.total, -1, MAX_FUNCTIONS)

    def totals(self) -> Dict[str, Any]:
        per_pattern: Dict[str, int] = {}
        functions_per_pattern: Dict[str, int] = {}
        hidden = 0
        affected = 0
        skipped = 0
        runtime = 0
        errors = 0
        for function in self.functions:
            if function.error:
                errors += 1
            elif function.skipped:
                skipped += 1
                if function.skipped == SKIP_RUNTIME:
                    runtime += 1
            counts = function.counts()
            if counts:
                affected += 1
            hidden += function.hidden_count
            for pattern, count in counts.items():
                per_pattern[pattern] = per_pattern.get(pattern, 0) + count
                functions_per_pattern[pattern] = functions_per_pattern.get(pattern, 0) + 1
        return {
            "functions": len(self.functions),
            "functions_analysed": len(self.functions) - skipped - errors,
            "functions_with_hidden": affected,
            "functions_skipped": skipped,
            "functions_skipped_runtime": runtime,
            "functions_failed": errors,
            "hidden_statements": hidden,
            "hidden_per_pattern": dict(sorted(per_pattern.items())),
            "functions_per_pattern": dict(sorted(functions_per_pattern.items())),
        }

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "binary": self.binary,
            "patterns": list(self.patterns),
            "truncated": self.truncated,
            "notes": list(self.notes),
            "totals": self.totals(),
            "functions": [function.to_dict(function.patterns != self.patterns) for function in self.functions],
        }
        if self.total >= 0:
            data["total_functions"] = self.total
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "ScanReport":
        data = _check_keys(
            data,
            "scan report",
            ("format", "version", "binary", "patterns", "functions"),
            ("truncated", "notes", "totals", "total_functions"),
        )
        if data["format"] != FORMAT_NAME:
            raise ParseError("not a %s document" % FORMAT_NAME)
        version = data["version"]
        if isinstance(version, bool) or version not in SUPPORTED_VERSIONS:
            raise ParseError("unsupported %s version %r" % (FORMAT_NAME, version))
        patterns = _check_list("patterns", data["patterns"], 1024)
        functions = _check_list("functions", data["functions"], MAX_FUNCTIONS)
        notes = _check_list("notes", data.get("notes", []), MAX_NOTES)
        report = cls(
            binary=data["binary"],
            patterns=tuple(patterns),
            functions=tuple(FunctionReport.from_dict(item, tuple(patterns)) for item in functions),
            truncated=data.get("truncated", False),
            notes=tuple(notes),
            total=data.get("total_functions", -1),
        )
        totals = data.get("totals")
        if totals is not None:
            if not isinstance(totals, Mapping):
                raise ParseError("totals must be an object")
            expected = report.totals()
            if version == 1:
                expected = {key: expected[key] for key in _V1_TOTALS}
            if dict(totals) != expected:
                raise ParseError("totals do not match the function entries")
        return report


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------
def function_report(
    name: str,
    address: Optional[int],
    statements: Sequence[Statement],
    analysis: Analysis,
) -> FunctionReport:
    """Build a :class:`FunctionReport` from statements and their analysis."""
    by_index = {statement.index: statement for statement in statements}
    items: List[ReportItem] = []
    seen: Set[Tuple[int, bool]] = set()
    for match in analysis.matches:
        for index in match.stmt_indices:
            statement = by_index.get(index)
            if statement is None:
                raise ParseError("analysis refers to unknown statement %d" % index)
            hidden = index in analysis.hidden
            key = (index, hidden)
            if key in seen:
                continue
            seen.add(key)
            items.append(
                ReportItem(
                    index=index,
                    address=statement.address,
                    depth=statement.depth,
                    pattern=match.pattern_name,
                    role=match.role,
                    text=statement.text,
                    hidden=hidden,
                    reason="" if hidden else analysis.reasons.get(index, "")[:256],
                )
            )
    items.sort(key=lambda item: (not item.hidden, item.index, item.pattern))
    return FunctionReport(
        name=name[:MAX_NAME],
        address=address,
        statements=analysis.statement_count,
        items=tuple(items),
        skipped=analysis.skipped,
        patterns=tuple(analysis.patterns),
        notes=tuple(note[:MAX_TEXT] for note in analysis.notes),
        folded=len(analysis.unwrapped),
    )


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def _cell(text: str, limit: int = MARKDOWN_TEXT_LIMIT) -> str:
    """Text as an inline code span that is safe inside a Markdown table cell."""
    flat = " ".join(text.split())
    if len(flat) > limit:
        flat = flat[: limit - 3] + "..."
    if not flat:
        return ""
    longest = 0
    run = 0
    for ch in flat:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    fence = "`" * (longest + 1)
    padding = " " if flat.startswith("`") or flat.endswith("`") or longest else ""
    return (fence + padding + flat + padding + fence).replace("|", "\\|")


def _plain(text: str) -> str:
    """Plugin-generated text on one line, safe inside a table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def _note(text: str) -> str:
    """A hint on one line.  Hints embed callee names from the binary, so every
    character that could start a link, an autolink, HTML or code is
    backslash-escaped (``_`` and ``*`` are left alone: emphasis cannot link)."""
    flat = " ".join(text.split())
    for ch in "\\`[]<>|":  # the backslash first
        flat = flat.replace(ch, "\\" + ch)
    return flat


def _escape(text: str) -> str:
    """Text from the binary (function and file names, errors naming them) on one line, with
    every Markdown character that could start a link, HTML, emphasis or code backslash-escaped."""
    flat = " ".join(text.split())
    for ch in "\\`*_[]<>|":  # the backslash first
        flat = flat.replace(ch, "\\" + ch)
    return flat


def _link_text(text: str, limit: int = 80) -> str:
    flat = " ".join(text.split())
    if len(flat) > limit:
        flat = flat[: limit - 3] + "..."
    return _escape(flat)


def _function_cell(name: str, address: Optional[int]) -> str:
    """The function name, linked to the function when its address is known."""
    if address is None:
        return _cell(name, 80)
    return "[%s](%s0x%x)" % (_link_text(name or "0x%x" % address), LINK_PREFIX, address)


def explain_skip(reason: str) -> str:
    """A sentence that explains a skip reason and says what to do about it."""
    if reason == SKIP_RUNTIME:
        return (
            "this function is itself a compiler runtime routine (such as __security_check_cookie or "
            "__chkstk), so its body is never filtered"
        )
    if reason == SKIP_TOO_LARGE or reason.startswith("more than "):
        limit = reason[len("more than "):].split(" ")[0] if reason.startswith("more than ") else ""
        size = "more than %s HLIL statements" % limit if limit.isdigit() else "too many HLIL statements"
        return "it has %s; raise the limit with the setting %s (Settings > Boilerplate Hider)" % (size, MAX_SETTING_KEY)
    if reason == SKIP_TOO_COMPLEX:
        return "it is too complex to analyse within the plugin's work limit, so nothing is hidden"
    return reason


def _summary_line(report: FunctionReport) -> str:
    counts = report.counts()
    detail = ", ".join("%s: %d" % (pattern, count) for pattern, count in counts.items())
    line = "%d of %d statements hidden" % (report.hidden_count, report.statements)
    return line + (" (%s)" % detail if detail else "")


def _patterns_line(patterns: Sequence[str]) -> str:
    return "Patterns: %s." % (", ".join(patterns) if patterns else "none enabled (see Settings > Boilerplate Hider)")


def render_function_markdown(report: FunctionReport, title: str = "") -> str:
    """Markdown description of what is hidden in one function and why."""
    lines = ["# " + _escape(title or ("Boilerplate Hider: " + report.name)), ""]
    lines.append("Function `%s` at %s." % (_plain(report.name).replace("`", "'"), address_link(report.address)))
    lines.append("")
    if report.patterns:
        lines.extend([_patterns_line(report.patterns), ""])
    if report.error:
        lines.extend(["Not analysed: " + _escape(report.error), ""])
        return "\n".join(lines)
    if report.skipped:
        lines.extend(["Not analysed: " + _plain(explain_skip(report.skipped)) + ".", ""])
        return "\n".join(lines)
    lines.extend([_summary_line(report) + ".", ""])
    if report.folded:
        lines.extend(
            [
                "%d canary check%s folded: the `if` is hidden and the code it guarded is shown one "
                "indentation level higher." % (report.folded, " is" if report.folded == 1 else "s are"),
                "",
            ]
        )
    hidden = report.hidden_items
    if hidden:
        lines.extend(["## Hidden", "", "| Address | Pattern | Role | Statement |", "|---|---|---|---|"])
        for item in hidden:
            lines.append("| %s | %s | %s | %s |" % (address_link(item.address), item.pattern, _plain(item.role), _cell(item.text)))
        lines.append("")
    kept = report.kept_items
    if kept:
        lines.extend(
            [
                "## Recognised but kept visible",
                "",
                "| Address | Pattern | Role | Statement | Why kept |",
                "|---|---|---|---|---|",
            ]
        )
        for item in kept:
            lines.append(
                "| %s | %s | %s | %s | %s |"
                % (address_link(item.address), item.pattern, _plain(item.role), _cell(item.text), _plain(item.reason or "-"))
            )
        lines.append("")
    if report.notes:
        lines.extend(["## Hints", ""])
        lines.extend("- " + _note(note) for note in report.notes)
        lines.append("")
    if not hidden and not kept:
        lines.extend(["No boilerplate recognised.", "", NOTHING_FOUND_HINT, ""])
    return "\n".join(lines)


def _unwrapped_levels(statements: Sequence[Statement], unwrapped: Iterable[int]) -> List[int]:
    marks = set(unwrapped)
    levels: List[int] = []
    stack: List[Tuple[int, int]] = []
    for statement in statements:
        while stack and stack[-1][0] >= statement.depth:
            stack.pop()
        inherited = stack[-1][1] if stack else 0
        levels.append(inherited)
        stack.append((statement.depth, inherited + (1 if statement.index in marks else 0)))
    return levels


def render_listing(statements: Sequence[Statement], hidden: Iterable[int], header: str = "", unwrapped: Iterable[int] = ()) -> str:
    """Plain-text listing of ``statements`` without the ``hidden`` indices.

    Statements under an ``unwrapped`` (folded) guard move up one level per guard.
    """
    hidden_set = set(hidden)
    levels = _unwrapped_levels(statements, unwrapped)
    lines: List[str] = []
    if header:
        lines.extend("// " + line for line in header.splitlines() or [""])
    for statement, level in zip(statements, levels):
        if statement.index in hidden_set:
            continue
        indent = "    " * min(max(0, statement.depth - level), 64)
        text_lines = statement.text.splitlines() or [""]
        for line in text_lines:
            lines.append((indent + line).rstrip())
    return "\n".join(lines) + "\n"


def render_scan_markdown(report: ScanReport, title: str = "", max_rows: int = 500) -> str:
    """Markdown summary of a whole-binary scan."""
    totals = report.totals()
    lines = ["# " + _escape(title or ("Boilerplate Hider scan: " + report.binary)), ""]
    lines.extend([_patterns_line(report.patterns), ""])
    lines.append(
        "Functions scanned: %d (analysed: %d, skipped: %d, failed: %d) - with hidden statements: %d - "
        "hidden statements: %d."
        % (
            totals["functions"],
            totals["functions_analysed"],
            totals["functions_skipped"],
            totals["functions_failed"],
            totals["functions_with_hidden"],
            totals["hidden_statements"],
        )
    )
    lines.append("")
    if report.truncated:
        lines.extend(["The scan was stopped early; the numbers cover the functions listed only.", ""])
    for note in report.notes:
        lines.append("- " + _note(note))
    if report.notes:
        lines.append("")
    if totals["hidden_per_pattern"]:
        lines.extend(["| Pattern | Hidden statements | Functions |", "|---|---|---|"])
        for pattern, count in totals["hidden_per_pattern"].items():
            lines.append("| %s | %d | %d |" % (pattern, count, totals["functions_per_pattern"].get(pattern, 0)))
        lines.append("")
    elif not report.truncated and totals["functions_analysed"]:
        lines.extend(["No boilerplate recognised.", "", NOTHING_FOUND_HINT, ""])
    affected = [function for function in report.functions if function.hidden_count]
    affected.sort(key=lambda function: (-function.hidden_count, function.address if function.address is not None else -1, function.name))
    rows = max(0, max_rows)
    if affected:
        columns = list(totals["hidden_per_pattern"])
        lines.extend(["## Functions", ""])
        lines.append("| Function | Address | Hidden | " + " | ".join(columns) + " |")
        lines.append("|---|---|---|" + "---|" * len(columns))
        for function in affected[:rows]:
            counts = function.counts()
            cells = " | ".join(str(counts.get(column, 0)) for column in columns)
            lines.append(
                "| %s | %s | %d | %s |"
                % (_function_cell(function.name, function.address), address_link(function.address), function.hidden_count, cells)
            )
        if len(affected) > rows:
            lines.append("")
            lines.append("%d more function(s) not listed." % (len(affected) - rows))
        lines.append("")
    hints = [(function, note) for function in report.functions for note in function.notes]
    if hints:
        lines.extend(["## Hints", ""])
        for function, note in hints[:rows]:
            lines.append("- %s: %s" % (_function_cell(function.name, function.address), _note(note)))
        if len(hints) > rows:
            lines.append("- %d more" % (len(hints) - rows))
        lines.append("")
    skipped = [function for function in report.functions if function.skipped and not function.error]
    if skipped:
        lines.extend(["## Skipped", ""])
        for function in skipped[:rows]:
            lines.append("- %s: %s" % (_function_cell(function.name, function.address), _plain(explain_skip(function.skipped))))
        if len(skipped) > rows:
            lines.append("- %d more" % (len(skipped) - rows))
        lines.append("")
    problems = [function for function in report.functions if function.error]
    if problems:
        lines.extend(["## Not analysed", ""])
        for function in problems[:rows]:
            lines.append("- %s %s: %s" % (_function_cell(function.name, function.address), address_link(function.address), _escape(function.error)))
        if len(problems) > rows:
            lines.append("- %d more" % (len(problems) - rows))
        lines.append("")
    return "\n".join(lines)


def scan_to_json(report: ScanReport) -> str:
    return dumps(report.to_dict())


def scan_from_json(data: Union[str, bytes, bytearray, memoryview], max_bytes: int = DEFAULT_MAX_BYTES) -> ScanReport:
    """Parse and validate a document written by :func:`scan_to_json`."""
    return ScanReport.from_dict(loads_bounded(data, max_bytes=max_bytes))
