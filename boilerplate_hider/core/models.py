"""Data model shared by the recognizers, the engine and the reports.

``Statement`` is one HLIL statement as the engine sees it.  ``index`` is the
caller's identifier for the statement (the engine reports indices, never
list positions); the *order* of the list is program order.  ``depth`` is the
nesting level in the AST (the body of ``if (x)`` at depth 0 is at depth 1),
``kind`` the HLIL operation (``HLIL_VAR_INIT``, ``var_init`` ... normalised by
:func:`normalize_kind`) and ``refs`` the names of the symbols the statement
references, as reported by the disassembler (optional; the statement text is
always analysed as well).  ``reads`` and ``writes`` (optional, ``None`` when
unknown) name the variables the disassembler says the statement reads and
writes; the core relies on them when it cannot parse the text itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .errors import ParseError

__all__ = [
    "Statement",
    "MatchResult",
    "normalize_kind",
    "MAX_STATEMENT_TEXT",
    "MAX_REFS",
    "MAX_REF_CHARS",
    "MAX_DEPTH",
    "MAX_INDEX",
    "MARKER_KINDS",
]

MAX_STATEMENT_TEXT = 1_000_000
MAX_REFS = 4096
MAX_REF_CHARS = 4096
MAX_DEPTH = 10_000
MAX_INDEX = (1 << 63) - 1
MAX_ADDRESS = (1 << 64) - 1
MAX_PATTERN_CHARS = 64
MAX_ROLE_CHARS = 128
MAX_MATCH_INDICES = 1_000_000

# Synthetic statement kinds an adapter emits for lines that are not HLIL
# instructions of their own.
MARKER_KINDS = frozenset({"else", "default", "do_while_end"})

_KIND_RE = re.compile(r"\A[a-z0-9_]{0,64}\Z")
_PATTERN_RE = re.compile(r"\A[A-Z][A-Z0-9_]{0,63}\Z")
_KIND_ALIASES = MappingProxyType({
    "assign_mem": "assign",
    "assign_unpack_mem": "assign_unpack",
    "return": "ret",
    "noreturn": "noret",
})


def normalize_kind(kind: Any) -> str:
    """Lower-case ``kind``, drop an ``hlil_`` prefix and an ``_ssa`` suffix.

    ``HLIL_VAR_INIT_SSA`` becomes ``var_init``; ``None`` becomes ``""``.
    Raises :class:`ParseError` for non-strings and names that are not
    ``[a-z0-9_]`` after normalisation.
    """
    if kind is None:
        return ""
    if not isinstance(kind, str):
        raise ParseError("statement kind must be a string, not %s" % type(kind).__name__)
    text = kind.strip().lower()
    if len(text) > 80:
        raise ParseError("statement kind is too long")
    if text.startswith("hlil_"):
        text = text[5:]
    if text.endswith("_ssa"):
        text = text[:-4]
    text = _KIND_ALIASES.get(text, text)
    if not _KIND_RE.match(text):
        raise ParseError("invalid statement kind %r" % kind)
    return text


def _check_int(name: str, value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParseError("%s must be an integer, not %s" % (name, type(value).__name__))
    if value < low or value > high:
        raise ParseError("%s %d is outside %d..%d" % (name, value, low, high))
    return value


def _check_str(name: str, value: Any, limit: int) -> str:
    if not isinstance(value, str):
        raise ParseError("%s must be a string, not %s" % (name, type(value).__name__))
    if len(value) > limit:
        raise ParseError("%s is longer than %d characters" % (name, limit))
    return value


def _check_keys(data: Any, what: str, required: Iterable[str], optional: Iterable[str] = ()) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ParseError("%s must be an object, not %s" % (what, type(data).__name__))
    required = tuple(required)
    allowed = set(required) | set(optional)
    for key in data:
        if not isinstance(key, str) or key not in allowed:
            raise ParseError("unexpected key %r in %s" % (key, what))
    for key in required:
        if key not in data:
            raise ParseError("missing key %r in %s" % (key, what))
    return data


@dataclass
class Statement:
    """One statement of a function body (see the module docstring)."""

    index: int
    text: str
    kind: str = ""
    refs: List[str] = field(default_factory=list)
    depth: int = 0
    address: Optional[int] = None
    reads: Optional[List[str]] = None
    writes: Optional[List[str]] = None

    def __post_init__(self) -> None:
        _check_int("statement index", self.index, 0, MAX_INDEX)
        _check_str("statement text", self.text, MAX_STATEMENT_TEXT)
        self.kind = normalize_kind(self.kind)
        if self.refs is None:
            self.refs = []
        if isinstance(self.refs, (str, bytes)) or not isinstance(self.refs, (list, tuple)):
            raise ParseError("statement refs must be a list of strings")
        if len(self.refs) > MAX_REFS:
            raise ParseError("statement has more than %d refs" % MAX_REFS)
        self.refs = [_check_str("statement ref", ref, MAX_REF_CHARS) for ref in self.refs]
        _check_int("statement depth", self.depth, 0, MAX_DEPTH)
        if self.address is not None:
            _check_int("statement address", self.address, 0, MAX_ADDRESS)
        self.reads = _optional_names("statement reads", self.reads)
        self.writes = _optional_names("statement writes", self.writes)

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "index": self.index,
            "text": self.text,
            "kind": self.kind,
            "refs": list(self.refs),
            "depth": self.depth,
            "address": self.address,
        }
        if self.reads is not None:
            data["reads"] = list(self.reads)
        if self.writes is not None:
            data["writes"] = list(self.writes)
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "Statement":
        data = _check_keys(data, "statement", ("index", "text"), ("kind", "refs", "depth", "address", "reads", "writes"))
        refs = data.get("refs", [])
        if not isinstance(refs, list):
            raise ParseError("statement refs must be a list")
        return cls(
            index=data["index"],
            text=data["text"],
            kind=data.get("kind", ""),
            refs=list(refs),
            depth=data.get("depth", 0),
            address=data.get("address"),
            reads=data.get("reads"),
            writes=data.get("writes"),
        )


def _optional_names(what: str, value: Any) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, set, frozenset)):
        raise ParseError("%s must be a list of strings" % what)
    if len(value) > MAX_REFS:
        raise ParseError("%s has more than %d names" % (what, MAX_REFS))
    return sorted({_check_str(what[:-1] if what.endswith("s") else what, name, MAX_REF_CHARS) for name in value})


@dataclass
class MatchResult:
    """Statements one recognizer attributes to one role of one pattern.

    ``stmt_indices`` holds statement *indices* (``Statement.index``) in
    ascending order without duplicates.  ``hidden`` is false for statements
    that were recognised but stay visible: a CFG dispatch call (it performs
    the real call) or a match the consistency rules had to keep.
    """

    stmt_indices: List[int]
    pattern_name: str
    role: str = ""
    hidden: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.stmt_indices, (str, bytes)) or not isinstance(self.stmt_indices, (list, tuple, set, frozenset)):
            raise ParseError("stmt_indices must be a list of integers")
        if len(self.stmt_indices) > MAX_MATCH_INDICES:
            raise ParseError("match has more than %d statements" % MAX_MATCH_INDICES)
        indices = [_check_int("statement index", value, 0, MAX_INDEX) for value in self.stmt_indices]
        self.stmt_indices = sorted(set(indices))
        _check_str("pattern name", self.pattern_name, MAX_PATTERN_CHARS)
        if not _PATTERN_RE.match(self.pattern_name):
            raise ParseError("invalid pattern name %r" % self.pattern_name)
        _check_str("match role", self.role, MAX_ROLE_CHARS)
        if not isinstance(self.hidden, bool):
            raise ParseError("match 'hidden' must be a boolean")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern": self.pattern_name,
            "role": self.role,
            "statements": list(self.stmt_indices),
            "hidden": self.hidden,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "MatchResult":
        data = _check_keys(data, "match", ("pattern", "statements"), ("role", "hidden"))
        statements = data["statements"]
        if not isinstance(statements, list):
            raise ParseError("match statements must be a list")
        return cls(
            stmt_indices=list(statements),
            pattern_name=data["pattern"],
            role=data.get("role", ""),
            hidden=data.get("hidden", True),
        )
