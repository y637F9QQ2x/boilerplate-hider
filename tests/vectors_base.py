"""Notation shared by the known-answer vector modules (``vectors.py``, ``captured_vectors.py``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Sequence, Tuple

Row = Tuple[int, str, str, Tuple[str, ...]]

VD, VI, AS, CALL, IF, ELSE, RET = "HLIL_VAR_DECLARE", "HLIL_VAR_INIT", "HLIL_ASSIGN", "HLIL_CALL", "HLIL_IF", "else", "HLIL_RET"
WHILE, DO, DO_END, GOTO, LABEL, BREAK, NORET, TAIL = (
    "HLIL_WHILE", "HLIL_DO_WHILE", "do_while_end", "HLIL_GOTO", "HLIL_LABEL", "HLIL_BREAK", "HLIL_NORET", "HLIL_TAILCALL"
)
DEREF, UNDEF, BP = "HLIL_DEREF", "HLIL_UNDEF", "HLIL_BP"


@dataclass(frozen=True)
class Vector:
    name: str
    source: str
    rows: Tuple[Row, ...]
    hidden: FrozenSet[int]
    by_pattern: Dict[str, FrozenSet[int]] = field(default_factory=dict)
    function_name: str = ""
    unwrapped: FrozenSet[int] = frozenset()


def _rows(*rows: Sequence[object]) -> Tuple[Row, ...]:
    out = []
    for row in rows:
        depth, kind, text = row[0], row[1], row[2]
        refs = tuple(row[3]) if len(row) > 3 else ()
        out.append((int(depth), str(kind), str(text), refs))  # type: ignore[arg-type]
    return tuple(out)


COOKIE = ("__security_cookie",)
CHECK = ("__security_check_cookie",)
FAIL = ("__stack_chk_fail",)
GUARD = ("__stack_chk_guard",)
