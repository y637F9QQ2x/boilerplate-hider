"""Print known-answer rows for ``tests/captured_vectors.py`` from a binary open in Binary Ninja.

Capture only binaries built from sources that may be published under the
repository's license (such as ``tests/fixtures/src``) and record them in
``tests/fixtures/README.md`` and ``tests/PROVENANCE.md``.

Run it with **File > Run Script...** while a function is selected (it prints the
rows of ``current_function``), or import it in the scripting console::

    >>> import sys; sys.path.insert(0, r".../boilerplate-hider/tools")
    >>> import capture_vectors
    >>> print(capture_vectors.capture(bv, [current_function]))

or call :func:`capture` with function names or start addresses.  The output is a
``Vector(...)`` literal with the rows exactly as the plugin's adapter produces
them and the hidden set the engine computes today; check the expectation by hand
before committing it.  The script only reads the database.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Iterable, List, Optional

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from boilerplate_hider.bn_adapter import analyze_hlil  # noqa: E402
from boilerplate_hider.core.engine import HiderEngine  # noqa: E402
from boilerplate_hider.core.models import MARKER_KINDS  # noqa: E402

__all__ = ["capture", "rows_for", "operation_name"]


def operation_name(kind: str) -> str:
    """The HLIL operation name ``tests/hlil_builder.py`` expects for a statement kind."""
    if kind in MARKER_KINDS or not kind:
        return kind
    return "HLIL_" + kind.upper()


def _function(bv: Any, item: Any) -> Optional[Any]:
    if isinstance(item, str):
        found = list(bv.get_functions_by_name(item)) if hasattr(bv, "get_functions_by_name") else []
        if not found:
            found = [function for function in bv.functions if function.name == item]
        return found[0] if found else None
    if isinstance(item, int) and not isinstance(item, bool):
        return bv.get_function_at(item)
    return item


def rows_for(function: Any, engine: Optional[HiderEngine] = None) -> str:
    """The ``Vector(...)`` literal for one function."""
    engine = engine or HiderEngine()
    hlil = function.hlil
    if hlil is None:
        return "# %s: no HLIL\n" % getattr(function, "name", "?")
    result = analyze_hlil(hlil, engine, str(function.name))
    lines: List[str] = []
    for statement in result.statements:
        row = (statement.depth, operation_name(statement.kind), statement.text, tuple(statement.refs))
        lines.append("            %r," % (row,))
    name = str(function.name)
    view = getattr(function, "view", None)
    source = os.path.basename(getattr(getattr(view, "file", None), "filename", "") or "binary")
    return "\n".join(
        [
            "    Vector(",
            "        %r," % name,
            "        %r," % ("%s 0x%x" % (source, function.start)),
            "        _rows(",
            *lines,
            "        ),",
            "        frozenset(%r)," % (sorted(result.analysis.hidden),),
            "        {},  # fill in the per-pattern expectation",
            "        unwrapped=frozenset(%r)," % (sorted(result.analysis.unwrapped),),
            "    ),",
        ]
    ) + "\n"


def capture(bv: Any, items: Iterable[Any]) -> str:
    """Vector literals for several functions (names, addresses or Function objects)."""
    parts = []
    for item in items:
        function = _function(bv, item)
        parts.append(rows_for(function) if function is not None else "# %r: no such function\n" % (item,))
    return "".join(parts)


if __name__ == "__main__":  # pragma: no cover - only inside Binary Ninja
    _bv = globals().get("bv")
    _current = globals().get("current_function")
    if _bv is not None and _current is not None:
        print(capture(_bv, [_current]))
    else:
        print(__doc__)
