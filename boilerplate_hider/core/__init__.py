"""Pure-Python core of Boilerplate Hider (standard library only, no Binary Ninja imports)."""

from __future__ import annotations

from .engine import Analysis, HiderEngine
from .errors import HiderError, LimitExceeded, ParseError
from .models import MatchResult, Statement
from .recognizers import (
    BUILTIN_PATTERNS,
    CfgRecognizer,
    ChkstkRecognizer,
    GccStackProtectorRecognizer,
    MsvcGsRecognizer,
    Recognizer,
    builtin_recognizers,
)

__all__ = [
    "Analysis",
    "HiderEngine",
    "HiderError",
    "LimitExceeded",
    "ParseError",
    "MatchResult",
    "Statement",
    "BUILTIN_PATTERNS",
    "CfgRecognizer",
    "ChkstkRecognizer",
    "GccStackProtectorRecognizer",
    "MsvcGsRecognizer",
    "Recognizer",
    "builtin_recognizers",
]
