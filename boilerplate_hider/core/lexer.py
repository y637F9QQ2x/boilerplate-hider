"""Bounded tokenizer for one Binary Ninja HLIL or pseudo-C statement.

The tokenizer accepts *any* string and never raises anything but
:class:`~.errors.ParseError` / :class:`~.errors.LimitExceeded`: characters it
does not understand become ``other`` tokens.  It knows the places where HLIL
text differs from C:

* identifiers may contain ``$``, ``@`` and ``?`` (MSVC decorated and mangled
  names such as ``@__security_check_cookie@4`` or ``?Foo@@YAXXZ``);
* a sub-variable suffix is part of the identifier: ``var_48:4``, ``cond:0_1``,
  ``zmm0:2`` (and the disassembly-style ``fs:0x28``);
* signed / unsigned operators are single tokens: ``u>=``, ``s<``, ``u>>``;
* the MinGW indirection prefix ``.refptr.`` belongs to the following name,
  and so do PPC64 linker-stub prefixes (``_00000038.plt_call.puts``) and
  the dots of an ELF symbol version (``puts@@GLIBC_2.2.5``).

Comments (``//`` and ``/* */``) are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .errors import LimitExceeded, ParseError

__all__ = [
    "Token",
    "tokenize",
    "split_suffix",
    "IDENT",
    "NUMBER",
    "STRING",
    "CHAR",
    "OP",
    "OTHER",
    "MAX_TEXT_CHARS",
    "MAX_TOKENS",
]

MAX_TEXT_CHARS = 65536
MAX_TOKENS = 16384
MAX_CHAR_LITERAL = 16

IDENT = "ident"
NUMBER = "number"
STRING = "string"
CHAR = "char"
OP = "op"
OTHER = "other"

_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_DIGITS = frozenset("0123456789")
_HEX = frozenset("0123456789abcdefABCDEF")
_IDENT_START = _LETTERS | frozenset("_$@")
_IDENT_BODY = _IDENT_START | _DIGITS | frozenset("?")
_SUFFIX_BODY = _LETTERS | _DIGITS | frozenset("_")
_WHITESPACE = frozenset(" \t\r\n\f\v")
_MULTI_OPS = (
    "<<=", ">>=", "...",
    "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "::",
)
_SINGLE_OPS = frozenset("+-*/%&|^~!=<>?:;,.()[]{}")
# BN prints unsigned/signed comparisons and shifts as ``u>=``, ``s<``, ``u>>`` ...
_SIGNED_SUFFIXES = (">>=", "<<=", ">>", "<<", ">=", "<=", ">", "<")
_STRING_PREFIXES = frozenset({"L", "u", "U", "u8"})
_REFPTR = ".refptr."
_PLT_CALL = ".plt_call."


@dataclass(frozen=True)
class Token:
    """One lexical token.

    ``spaced`` is true when whitespace (or the start of the text) precedes
    the token.
    """

    kind: str
    text: str
    pos: int
    spaced: bool = True

    @property
    def base(self) -> str:
        """Identifier text without a ``:<offset>`` sub-variable suffix."""
        if self.kind != IDENT:
            return self.text
        return split_suffix(self.text)[0]


def split_suffix(name: str) -> Tuple[str, str]:
    """Split ``var_48:4`` into ``("var_48", "4")``; other names get ``""``."""
    index = name.find(":")
    if index <= 0:
        return name, ""
    return name[:index], name[index + 1:]


def _is_ident_start(ch: str) -> bool:
    return ch in _IDENT_START or (ch > "\x7f" and ch.isalpha())


def _is_ident_body(ch: str) -> bool:
    return ch in _IDENT_BODY or (ch > "\x7f" and ch.isalnum())


class _Cursor:
    """Bounds-checked character access over a string (``""`` past either end)."""

    __slots__ = ("text", "length", "pos")

    def __init__(self, text: str) -> None:
        self.text = text
        self.length = len(text)
        self.pos = 0

    def peek(self, offset: int = 0) -> str:
        index = self.pos + offset
        if 0 <= index < self.length:
            return self.text[index]
        return ""

    def startswith(self, prefix: str, offset: int = 0) -> bool:
        return self.text.startswith(prefix, self.pos + offset)

    def advance(self, count: int) -> None:
        self.pos = min(self.length, self.pos + max(1, count))

    @property
    def at_end(self) -> bool:
        return self.pos >= self.length


def _scan_ident(cur: _Cursor, offset: int = 0, join_stub: bool = True) -> int:
    """Length of the identifier ``offset`` characters ahead (0 when none)."""
    ch = cur.peek(offset)
    if _is_ident_start(ch):
        length = 1
    elif ch == "?" and (_is_ident_body(cur.peek(offset + 1)) or cur.peek(offset + 1) == "?"):
        length = 2  # MSVC mangled name: ?Foo@@... or ??0Foo@@...
    else:
        return 0
    while _is_ident_body(cur.peek(offset + length)):
        length += 1
    # PPC64 linker stub: ``_00000038.plt_call.__stack_chk_fail`` is one name
    if join_stub and length in (8, 9) and cur.startswith(_PLT_CALL, offset + length):
        word = cur.text[cur.pos + offset:cur.pos + offset + length].lstrip("_")
        if len(word) == 8 and all(ch in _HEX for ch in word):
            rest = _scan_ident(cur, offset + length + len(_PLT_CALL), False)
            if rest:
                length += len(_PLT_CALL) + rest
    # ELF symbol versions contain dots: ``puts@@GLIBC_2.2.5``
    if "@" in cur.text[cur.pos + offset:cur.pos + offset + length]:
        while cur.peek(offset + length) == "." and cur.peek(offset + length + 1) in _DIGITS:
            length += 1
            while cur.peek(offset + length) in _SUFFIX_BODY:
                length += 1
    # BN sub-variable / segment suffix: var_48:4, cond:0_1, fs:0x28 (never ``::``)
    if cur.peek(offset + length) == ":" and cur.peek(offset + length + 1) in _DIGITS:
        length += 1
        while cur.peek(offset + length) in _SUFFIX_BODY:
            length += 1
    return length


def _scan_number(cur: _Cursor) -> int:
    if cur.peek() == "0" and cur.peek(1) in ("x", "X") and cur.peek(2) in _HEX:
        length = 2
        while cur.peek(length) in _HEX:
            length += 1
        return length
    length = 0
    while cur.peek(length) in _DIGITS:
        length += 1
    if cur.peek(length) == "." and cur.peek(length + 1) in _DIGITS:
        length += 1
        while cur.peek(length) in _DIGITS:
            length += 1
    if cur.peek(length) in ("e", "E"):
        sign = 1 if cur.peek(length + 1) in ("+", "-") else 0
        if cur.peek(length + 1 + sign) in _DIGITS:
            length += 1 + sign
            while cur.peek(length) in _DIGITS:
                length += 1
    while cur.peek(length) in ("f", "F", "u", "U", "l", "L"):
        length += 1
    return max(1, length)


def _scan_string(cur: _Cursor, start: int) -> int:
    """Length of a double-quoted string whose quote is ``start`` characters ahead."""
    length = start + 1
    while True:
        ch = cur.peek(length)
        if ch == "":
            return length  # unterminated: the rest of the text
        if ch == "\\":
            length += 2 if cur.peek(length + 1) != "" else 1
            continue
        length += 1
        if ch == '"':
            return length


def _scan_char(cur: _Cursor) -> int:
    """Length of a character literal, or 0 if the quote does not start one."""
    length = 1
    while length <= MAX_CHAR_LITERAL:
        ch = cur.peek(length)
        if ch == "" or ch == "\n":
            return 0
        if ch == "\\":
            length += 2
            continue
        length += 1
        if ch == "'":
            return length if length > 2 else 0
    return 0


def _scan_comment(cur: _Cursor) -> int:
    if cur.startswith("//"):
        end = cur.text.find("\n", cur.pos)
        return (cur.length if end < 0 else end) - cur.pos
    if cur.startswith("/*"):
        end = cur.text.find("*/", cur.pos + 2)
        return (cur.length if end < 0 else end + 2) - cur.pos
    return 0


def tokenize(text: str, max_chars: int = MAX_TEXT_CHARS, max_tokens: int = MAX_TOKENS) -> Tuple[Token, ...]:
    """Split ``text`` into tokens.

    Raises :class:`LimitExceeded` when ``text`` is longer than ``max_chars``
    or produces more than ``max_tokens`` tokens, and :class:`ParseError` when
    ``text`` is not a string.  Never raises anything else.
    """
    if not isinstance(text, str):
        raise ParseError("statement text must be a string, not %s" % type(text).__name__)
    if len(text) > max_chars:
        raise LimitExceeded("statement text is %d characters (limit %d)" % (len(text), max_chars))
    cur = _Cursor(text)
    tokens: List[Token] = []
    spaced = True

    def emit(kind: str, length: int) -> None:
        nonlocal spaced
        if len(tokens) >= max_tokens:
            raise LimitExceeded("statement has more than %d tokens" % max_tokens)
        start = cur.pos
        length = max(1, min(length, cur.length - start))
        tokens.append(Token(kind, text[start:start + length], start, spaced))
        cur.advance(length)
        spaced = False

    while not cur.at_end:
        ch = cur.peek()
        if ch in _WHITESPACE:
            cur.advance(1)
            spaced = True
            continue
        comment = _scan_comment(cur)
        if comment:
            cur.advance(comment)
            spaced = True
            continue
        if ch == "." and cur.startswith(_REFPTR):
            length = _scan_ident(cur, len(_REFPTR))
            if length:
                emit(IDENT, len(_REFPTR) + length)
                continue
        if ch in _DIGITS:
            emit(NUMBER, _scan_number(cur))
            continue
        ident = _scan_ident(cur)
        if ident:
            word = text[cur.pos:cur.pos + ident]
            follow = cur.peek(ident)
            if word in _STRING_PREFIXES and follow == '"':
                emit(STRING, _scan_string(cur, ident))
                continue
            if word in ("u", "s") and follow in ("<", ">"):
                for suffix in _SIGNED_SUFFIXES:
                    if cur.startswith(suffix, 1):
                        emit(OP, 1 + len(suffix))
                        break
                else:  # pragma: no cover - follow is always '<' or '>'
                    emit(IDENT, ident)
                continue
            emit(IDENT, ident)
            continue
        if ch == '"':
            emit(STRING, _scan_string(cur, 0))
            continue
        if ch == "'":
            length = _scan_char(cur)
            emit(CHAR if length else OTHER, length or 1)
            continue
        for op in _MULTI_OPS:
            if cur.startswith(op):
                emit(OP, len(op))
                break
        else:
            emit(OP if ch in _SINGLE_OPS else OTHER, 1)
    return tuple(tokens)
