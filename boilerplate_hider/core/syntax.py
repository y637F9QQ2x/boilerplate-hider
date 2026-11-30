"""Parse one HLIL / pseudo-C statement into a small syntax tree.

:func:`parse_statement` turns statement text into a :class:`Shape`: the form
of the statement (call, assignment, declaration, ``if`` header ...), the
expression trees involved, the plain variables it writes and every variable
it reads.  The grammar is C expressions plus Binary Ninja's additions
(``zx.q(x)``, ``modu.dp.d(a, b)``, ``x u>= y``, ``hi:lo`` pairs,
``var_48:4``, ``ref x``, ``return f() __tailcall``, ``noreturn``).

Parsing is total: text that does not fit the grammar becomes an
:class:`Opaque` node that still records the identifiers it mentions, so the
consistency rules downstream stay conservative.  Expression nesting is
capped at :data:`MAX_EXPR_DEPTH`; deeper input raises
:class:`~.errors.LimitExceeded` like over-long text does.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from .errors import LimitExceeded, ParseError
from .lexer import CHAR, IDENT, NUMBER, OP, STRING, Token, split_suffix, tokenize
from .models import normalize_kind

__all__ = [
    "Node",
    "Name",
    "Num",
    "Str",
    "Unary",
    "Postfix",
    "Binary",
    "Ternary",
    "Call",
    "Index",
    "Member",
    "Cast",
    "BnOp",
    "Init",
    "Opaque",
    "Shape",
    "parse_statement",
    "parse_tokens",
    "parse_expression",
    "node_reads",
    "children",
    "side_effect_free",
    "PURE_INTRINSICS",
    "strip_value_casts",
    "call_of",
    "callee_name",
    "iter_calls",
    "MAX_EXPR_DEPTH",
    "MAX_TREE_HEIGHT",
    "FORMS",
    "CONTROL_FORMS",
    "TERMINATOR_FORMS",
]

MAX_EXPR_DEPTH = 64
MAX_TREE_HEIGHT = 256

# statement forms
EXPR = "expr"
ASSIGN = "assign"
VAR_INIT = "var_init"
DECLARE = "declare"
UNPACK = "unpack"
RETURN = "return"
IF = "if"
ELSE = "else"
WHILE = "while"
DO = "do"
DO_WHILE_END = "do_while_end"
FOR = "for"
SWITCH = "switch"
CASE = "case"
DEFAULT = "default"
BREAK = "break"
CONTINUE = "continue"
GOTO = "goto"
LABEL = "label"
NORET = "noret"
TRAP = "trap"
EMPTY = "empty"
OPAQUE = "opaque"

FORMS = frozenset(
    {
        EXPR, ASSIGN, VAR_INIT, DECLARE, UNPACK, RETURN, IF, ELSE, WHILE, DO, DO_WHILE_END, FOR,
        SWITCH, CASE, DEFAULT, BREAK, CONTINUE, GOTO, LABEL, NORET, TRAP, EMPTY, OPAQUE,
    }
)
# Forms that transfer control or introduce structure.
CONTROL_FORMS = frozenset(
    {RETURN, IF, ELSE, WHILE, DO, DO_WHILE_END, FOR, SWITCH, CASE, DEFAULT, BREAK, CONTINUE, GOTO, LABEL, TRAP}
)
# Statements after which control never continues with the next statement.
TERMINATOR_FORMS = frozenset({RETURN, NORET, TRAP, GOTO, BREAK, CONTINUE})
# HLIL operations that stop execution: ``breakpoint`` (HLIL_BP), ``trap(0x29)``
# (HLIL_TRAP), ``undefined`` (HLIL_UNDEF) and ``unreachable``.
_TRAP_KINDS = frozenset({"bp", "trap", "undef", "unreachable"})
_TRAP_WORDS = frozenset({"breakpoint", "undefined", "unreachable"})


# --------------------------------------------------------------------------
# syntax tree
# --------------------------------------------------------------------------
class Node:
    """Base class of syntax-tree nodes.  Nodes are immutable values."""

    __slots__ = ("height",)
    _fields: Tuple[str, ...] = ()

    def _values(self) -> tuple:
        return tuple(getattr(self, name) for name in self._fields)

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self._values() == other._values()  # type: ignore[union-attr]

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return hash((type(self).__name__,) + self._values())

    def __repr__(self) -> str:
        return "%s(%s)" % (type(self).__name__, ", ".join(repr(value) for value in self._values()))


def _height(*parts: object) -> int:
    best = 0
    for part in parts:
        if isinstance(part, Node):
            best = max(best, part.height)
        elif isinstance(part, tuple):
            for item in part:
                if isinstance(item, Node):
                    best = max(best, item.height)
    height = best + 1
    if height > MAX_TREE_HEIGHT:
        raise LimitExceeded("expression tree is deeper than %d" % MAX_TREE_HEIGHT)
    return height


class Name(Node):
    __slots__ = ("text",)
    _fields = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text
        self.height = 1

    @property
    def base(self) -> str:
        return split_suffix(self.text)[0]

    @property
    def suffix(self) -> str:
        return split_suffix(self.text)[1]


class Num(Node):
    __slots__ = ("text", "value")
    _fields = ("text", "value")

    def __init__(self, text: str, value: Optional[int]) -> None:
        self.text = text
        self.value = value
        self.height = 1


class Str(Node):
    __slots__ = ("text",)
    _fields = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text
        self.height = 1


class Unary(Node):
    __slots__ = ("op", "operand")
    _fields = ("op", "operand")

    def __init__(self, op: str, operand: Node) -> None:
        self.op = op
        self.operand = operand
        self.height = _height(operand)


class Postfix(Node):
    __slots__ = ("op", "operand")
    _fields = ("op", "operand")

    def __init__(self, op: str, operand: Node) -> None:
        self.op = op
        self.operand = operand
        self.height = _height(operand)


class Binary(Node):
    __slots__ = ("op", "left", "right")
    _fields = ("op", "left", "right")

    def __init__(self, op: str, left: Node, right: Node) -> None:
        self.op = op
        self.left = left
        self.right = right
        self.height = _height(left, right)


class Ternary(Node):
    __slots__ = ("cond", "then", "other")
    _fields = ("cond", "then", "other")

    def __init__(self, cond: Node, then: Node, other: Node) -> None:
        self.cond = cond
        self.then = then
        self.other = other
        self.height = _height(cond, then, other)


class Call(Node):
    __slots__ = ("func", "args")
    _fields = ("func", "args")

    def __init__(self, func: Node, args: Tuple[Node, ...]) -> None:
        self.func = func
        self.args = tuple(args)
        self.height = _height(func, self.args)


class Index(Node):
    __slots__ = ("base", "index")
    _fields = ("base", "index")

    def __init__(self, base: Node, index: Node) -> None:
        self.base = base
        self.index = index
        self.height = _height(base, index)


class Member(Node):
    __slots__ = ("base", "name", "arrow")
    _fields = ("base", "name", "arrow")

    def __init__(self, base: Node, name: str, arrow: bool) -> None:
        self.base = base
        self.name = name
        self.arrow = arrow
        self.height = _height(base)


class Cast(Node):
    __slots__ = ("type_text", "operand")
    _fields = ("type_text", "operand")

    def __init__(self, type_text: str, operand: Node) -> None:
        self.type_text = type_text
        self.operand = operand
        self.height = _height(operand)


class BnOp(Node):
    """Binary Ninja pseudo-operator such as ``zx.q(x)`` or ``modu.dp.d(a, b)``."""

    __slots__ = ("name", "args")
    _fields = ("name", "args")

    def __init__(self, name: str, args: Tuple[Node, ...]) -> None:
        self.name = name
        self.args = tuple(args)
        self.height = _height(self.args)


class Init(Node):
    """Braced initializer (``struct STRING { ... }``, ``{0}``) - kept opaque."""

    __slots__ = ("names",)
    _fields = ("names",)

    def __init__(self, names: FrozenSet[str]) -> None:
        self.names = frozenset(names)
        self.height = 1


class Opaque(Node):
    """Text the grammar does not cover; ``names`` are the identifiers in it."""

    __slots__ = ("names",)
    _fields = ("names",)

    def __init__(self, names: FrozenSet[str]) -> None:
        self.names = frozenset(names)
        self.height = 1


def children(node: Node) -> Tuple[Node, ...]:
    """Direct sub-expressions of ``node``."""
    kind = type(node)
    if kind in (Unary, Postfix, Cast):
        return (node.operand,)  # type: ignore[attr-defined]
    if kind is Binary:
        return (node.left, node.right)  # type: ignore[attr-defined]
    if kind is Ternary:
        return (node.cond, node.then, node.other)  # type: ignore[attr-defined]
    if kind is Call:
        return (node.func,) + node.args  # type: ignore[attr-defined]
    if kind is Index:
        return (node.base, node.index)  # type: ignore[attr-defined]
    if kind is Member:
        return (node.base,)  # type: ignore[attr-defined]
    if kind is BnOp:
        return node.args  # type: ignore[attr-defined]
    return ()


def iter_nodes(node: Node) -> Iterator[Node]:
    """Pre-order walk without recursion."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(children(current)))


# --------------------------------------------------------------------------
# lexical helpers
# --------------------------------------------------------------------------
_PRECEDENCE: Mapping[str, int] = MappingProxyType({
    "||": 1,
    "&&": 2,
    "|": 3,
    "^": 4,
    "&": 5,
    "==": 6, "!=": 6,
    "<": 7, "<=": 7, ">": 7, ">=": 7,
    "u<": 7, "u<=": 7, "u>": 7, "u>=": 7, "s<": 7, "s<=": 7, "s>": 7, "s>=": 7,
    "<<": 8, ">>": 8, "u>>": 8, "s>>": 8, "u<<": 8, "s<<": 8,
    "+": 9, "-": 9,
    "*": 10, "/": 10, "%": 10,
})
_ASSIGN_OPS = frozenset({"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "u>>=", "s>>=", "u<<=", "s<<="})
_PREFIX_OPS = frozenset({"&", "*", "-", "+", "~", "!", "++", "--"})
_CONSTANTS = MappingProxyType({"nullptr": 0, "NULL": 0, "true": 1, "false": 0})
_CONTROL_WORDS = frozenset(
    {"if", "else", "while", "do", "for", "switch", "case", "default", "break", "continue", "goto", "return", "noreturn"}
)
_TYPE_KEYWORDS = frozenset({"struct", "union", "enum", "class", "const", "volatile", "unsigned", "signed"})
_TYPE_WORDS = frozenset(
    {
        "void", "char", "short", "int", "long", "float", "double", "bool", "_Bool", "signed", "unsigned",
        "const", "volatile", "struct", "union", "enum", "class", "wchar_t", "char8_t", "char16_t", "char32_t",
        "size_t", "ssize_t", "uintptr_t", "intptr_t", "ptrdiff_t",
    }
)
_TYPE_NAME = re.compile(r"\A(?:u?int(?:8|16|32|64|128|256|512)_t|float(?:16|32|64|80|128)|[A-Z][A-Z0-9_]*)\Z")
_BN_OPERATORS = frozenset(
    {
        "zx", "sx", "sbb", "adc", "rlc", "rrc", "rol", "ror", "modu", "mods", "divu", "divs", "mulu", "muls",
        "mulu_dp", "muls_dp", "not", "neg", "low", "high", "fconvert", "float", "int", "trunc", "ftrunc",
        "round", "floor", "ceil", "fabs", "fneg", "fsqrt", "bswap", "popcnt", "clz", "ctz", "rbit", "cls",
        "mins", "maxs", "minu", "maxu", "abs", "lsl", "lsr", "asr",
    }
)
_SEGMENTS = frozenset({"fs", "gs", "es", "ds", "cs", "ss"})
_OPENERS = MappingProxyType({"(": ")", "[": "]", "{": "}"})
_CLOSERS = frozenset(_OPENERS.values())


class _Fail(Exception):
    """Internal: the tokens do not fit the grammar."""


def _number_value(text: str) -> Optional[int]:
    lowered = text.lower()
    try:
        if lowered.startswith("0x"):
            digits = lowered[2:].rstrip("ul")
            return int(digits, 16) if 0 < len(digits) <= 32 else None
        digits = lowered.rstrip("ul")
        if digits.isdigit() and len(digits) <= 39:
            return int(digits, 10)
    except ValueError:
        return None
    return None


def _match_close(tokens: Sequence[Token], start: int, end: int) -> int:
    """Index of the bracket closing ``tokens[start]`` (searching below ``end``), or -1."""
    stack: List[str] = []
    index = start
    while index < end:
        text = tokens[index].text if tokens[index].kind == OP else ""
        if text in _OPENERS:
            stack.append(_OPENERS[text])
        elif text in _CLOSERS:
            if not stack or stack[-1] != text:
                return -1
            stack.pop()
            if not stack:
                return index
        index += 1
    return -1


def _top_level_split(tokens: Sequence[Token], separator: str) -> List[Sequence[Token]]:
    parts: List[Sequence[Token]] = []
    level = 0
    start = 0
    for index, token in enumerate(tokens):
        if token.kind != OP:
            continue
        if token.text in _OPENERS:
            level += 1
        elif token.text in _CLOSERS:
            level = max(0, level - 1)
        elif token.text == separator and level == 0:
            parts.append(tokens[start:index])
            start = index + 1
    parts.append(tokens[start:])
    return parts


def _name_keys(text: str) -> Tuple[str, ...]:
    """Names a reference to ``text`` counts as: ``var_48:4`` reads ``var_48`` too."""
    base, suffix = split_suffix(text)
    return (text, base) if suffix else (text,)


def _identifier_names(tokens: Iterable[Token]) -> FrozenSet[str]:
    """Identifiers in ``tokens`` except member names and keywords."""
    names = set()
    previous = ""
    for token in tokens:
        if token.kind == IDENT and previous not in (".", "->", "::"):
            text = token.text
            if text not in _CONTROL_WORDS and text not in _CONSTANTS and text != "__tailcall":
                names.update(_name_keys(text))
        previous = token.text if token.kind == OP else ""
    return frozenset(names)


# --------------------------------------------------------------------------
# expression parser
# --------------------------------------------------------------------------
class _Parser:
    def __init__(self, tokens: Sequence[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.end = len(tokens)
        self.depth = 0

    # token access -------------------------------------------------------
    def peek(self, offset: int = 0) -> Optional[Token]:
        index = self.pos + offset
        if 0 <= index < self.end:
            return self.tokens[index]
        return None

    def peek_text(self, offset: int = 0) -> str:
        token = self.peek(offset)
        return token.text if token is not None else ""

    def peek_op(self, offset: int = 0) -> str:
        token = self.peek(offset)
        return token.text if token is not None and token.kind == OP else ""

    def take(self) -> Token:
        token = self.peek()
        if token is None:
            raise _Fail()
        self.pos += 1
        return token

    def expect_op(self, text: str) -> None:
        if self.peek_op() != text:
            raise _Fail()
        self.pos += 1

    def enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_EXPR_DEPTH:
            raise LimitExceeded("expression nesting deeper than %d" % MAX_EXPR_DEPTH)

    def leave(self) -> None:
        self.depth -= 1

    def starts_operand(self, offset: int = 0) -> bool:
        token = self.peek(offset)
        if token is None:
            return False
        if token.kind in (IDENT, NUMBER, STRING, CHAR):
            return token.text not in _CONTROL_WORDS
        return token.kind == OP and token.text in ("(", "[", "{", "&", "*", "-", "+", "~", "!", "++", "--")

    # grammar ------------------------------------------------------------
    def expression(self, allow_pair: bool = True) -> Node:
        self.enter()
        try:
            node = self.binary(1)
            if self.peek_op() == "?":
                self.pos += 1
                then = self.expression(False)
                self.expect_op(":")
                other = self.expression(False)
                node = Ternary(node, then, other)
            if allow_pair and self.peek_op() == ":":
                self.pos += 1
                node = Binary(":", node, self.expression(True))
            return node
        finally:
            self.leave()

    def binary(self, min_prec: int) -> Node:
        left = self.unary()
        while True:
            op = self.peek_op()
            prec = _PRECEDENCE.get(op)
            if prec is None or prec < min_prec:
                return left
            self.pos += 1
            self.enter()
            try:
                right = self.binary(prec + 1)
            finally:
                self.leave()
            left = Binary(op, left, right)

    def unary(self) -> Node:
        token = self.peek()
        if token is None:
            raise _Fail()
        if token.kind == OP and token.text in _PREFIX_OPS:
            self.pos += 1
            self.enter()
            try:
                return Unary(token.text, self.unary())
            finally:
                self.leave()
        if token.kind == IDENT and token.text == "ref" and self.starts_operand(1):
            self.pos += 1  # BN: HLIL_PASS_BY_REF
            self.enter()
            try:
                return Unary("ref", self.unary())
            finally:
                self.leave()
        return self.postfix(self.primary())

    def arguments(self, closer: str) -> Tuple[Node, ...]:
        args: List[Node] = []
        if self.peek_op() == closer:
            self.pos += 1
            return ()
        while True:
            args.append(self.expression(True))
            op = self.peek_op()
            self.pos += 1
            if op == closer:
                return tuple(args)
            if op != ",":
                raise _Fail()

    def postfix(self, node: Node) -> Node:
        while True:
            op = self.peek_op()
            if op == "(":
                self.pos += 1
                self.enter()
                try:
                    node = Call(node, self.arguments(")"))
                finally:
                    self.leave()
            elif op == "[":
                self.pos += 1
                self.enter()
                try:
                    index = self.expression(True)
                finally:
                    self.leave()
                self.expect_op("]")
                node = Index(node, index)
            elif op in (".", "->"):
                self.pos += 1
                name = self.take()
                if name.kind != IDENT:
                    raise _Fail()
                if name.text == "__offset" and self.peek_op() == "(":
                    close = _match_close(self.tokens, self.pos, self.end)
                    if close < 0:
                        raise _Fail()
                    self.pos = close + 1  # BN raw-offset access, not a call
                node = Member(node, name.text, op == "->")
            elif op in ("++", "--"):
                self.pos += 1
                node = Postfix(op, node)
            else:
                return node

    def braced(self) -> Node:
        close = _match_close(self.tokens, self.pos, self.end)
        if close < 0:
            raise _Fail()
        names = _identifier_names(self.tokens[self.pos + 1:close])
        self.pos = close + 1
        return Init(names)

    def primary(self) -> Node:
        token = self.take()
        if token.kind == NUMBER:
            return Num(token.text, _number_value(token.text))
        if token.kind in (STRING, CHAR):
            return Str(token.text)
        if token.kind == IDENT:
            return self.identifier(token)
        if token.kind == OP:
            if token.text == "(":
                return self.parenthesised()
            if token.text == "[":  # disassembly-style memory operand
                self.enter()
                try:
                    inner = self.expression(True)
                finally:
                    self.leave()
                self.expect_op("]")
                return Unary("*", inner)
            if token.text == "{":
                self.pos -= 1
                return self.braced()
        raise _Fail()

    def identifier(self, token: Token) -> Node:
        text = token.text
        if text in _CONSTANTS:
            return Num(text, _CONSTANTS[text])
        if text in _CONTROL_WORDS:
            raise _Fail()
        if text == "sizeof":
            if self.peek_op() == "(":
                close = _match_close(self.tokens, self.pos, self.end)
                if close < 0:
                    raise _Fail()
                self.pos = close + 1
            elif self.peek() is not None:
                self.pos += 1
            return Num("sizeof", None)
        if text in ("struct", "union", "enum", "class"):
            while self.peek() is not None and (self.peek().kind == IDENT or self.peek_op() == "::"):  # type: ignore[union-attr]
                self.pos += 1
            if self.peek_op() == "{":
                return self.braced()
            raise _Fail()
        if text in _BN_OPERATORS and self.peek_op() == "." and not self.peek(0).spaced:  # type: ignore[union-attr]
            parts = [text]
            offset = 0
            while self.peek_op(offset) == "." and self.peek(offset + 1) is not None and self.peek(offset + 1).kind == IDENT:  # type: ignore[union-attr]
                parts.append(self.peek_text(offset + 1))
                offset += 2
            if len(parts) > 1 and self.peek_op(offset) == "(":
                self.pos += offset + 1
                self.enter()
                try:
                    return BnOp(".".join(parts), self.arguments(")"))
                finally:
                    self.leave()
        if text in _SEGMENTS and self.peek_op() == ":" and self.peek_op(1) == "[":
            self.pos += 2  # fs:[0x28] -> *(fsbase + 0x28)
            self.enter()
            try:
                inner = self.expression(True)
            finally:
                self.leave()
            self.expect_op("]")
            return Unary("*", Binary("+", Name(text + "base"), inner))
        return Name(text)

    def parenthesised(self) -> Node:
        close = _match_close(self.tokens, self.pos - 1, self.end)
        if close < 0:
            raise _Fail()
        inner = self.tokens[self.pos:close]
        if inner and _looks_like_type(inner):
            saved = self.pos
            self.pos = close + 1
            if self.starts_operand():
                self.enter()
                try:
                    return Cast(" ".join(token.text for token in inner), self.unary())
                finally:
                    self.leave()
            self.pos = saved
        self.enter()
        try:
            node = self.expression(True)
        finally:
            self.leave()
        self.expect_op(")")
        return node


def _looks_like_type(tokens: Sequence[Token]) -> bool:
    """Heuristic: is the content of a parenthesis a type (making it a cast)?"""
    words = 0
    pointer = False
    angle = 0
    first = tokens[0]
    if first.kind != IDENT or first.text in _CONTROL_WORDS:
        return False
    single_type_word = False
    for token in tokens:
        if token.kind == IDENT:
            if token.text in _CONTROL_WORDS or ":" in token.text:
                return False
            words += 1
            if token.text in _TYPE_WORDS or _TYPE_NAME.match(token.text):
                single_type_word = True
        elif token.kind == OP and token.text in ("*", "&"):
            pointer = True
        elif token.kind == OP and token.text == "::":
            continue
        elif token.kind == OP and token.text == "<":
            angle += 1
        elif token.kind == OP and token.text == ">":
            angle -= 1
            if angle < 0:
                return False
        elif token.kind == NUMBER and angle > 0:
            continue
        elif token.kind == OP and token.text == "," and angle > 0:
            continue
        else:
            return False
    if angle != 0:
        return False
    if pointer and tokens[-1].kind == OP and tokens[-1].text in ("*", "&"):
        return True
    if words >= 2 and not pointer:
        return True
    return words == 1 and single_type_word and not pointer


def parse_expression(tokens: Sequence[Token]) -> Node:
    """Parse ``tokens`` as one expression; non-grammatical input gives :class:`Opaque`."""
    if not tokens:
        return Opaque(frozenset())
    parser = _Parser(tokens)
    try:
        node = parser.expression(True)
        if parser.pos != parser.end:
            raise _Fail()
        return node
    except _Fail:
        return Opaque(_identifier_names(tokens))
    except RecursionError as exc:  # pragma: no cover - MAX_EXPR_DEPTH keeps the stack shallow
        raise LimitExceeded("expression nesting too deep") from exc


# --------------------------------------------------------------------------
# analysis helpers
# --------------------------------------------------------------------------
def node_reads(node: Optional[Node]) -> FrozenSet[str]:
    """Every variable / symbol name ``node`` reads (member names excluded).

    A sub-variable view such as ``var_48:4`` counts as a read of both
    ``var_48:4`` and ``var_48``.
    """
    if node is None:
        return frozenset()
    names = set()
    stack = [node]
    while stack:
        current = stack.pop()
        kind = type(current)
        if kind is Name:
            names.update(_name_keys(current.text))  # type: ignore[attr-defined]
        elif kind in (Init, Opaque):
            names.update(current.names)  # type: ignore[attr-defined]
        else:
            stack.extend(children(current))
    return frozenset(names)


# Intrinsics that only read a system register (``_ReadMSR(tpidr_el0)``).
PURE_INTRINSICS = frozenset({"_ReadMSR", "_ReadStatusReg"})


def _pure_intrinsic(node: Node) -> bool:
    func = node.func  # type: ignore[attr-defined]
    args = node.args  # type: ignore[attr-defined]
    return type(func) is Name and func.text in PURE_INTRINSICS and all(type(arg) is Name for arg in args)  # type: ignore[attr-defined]


def side_effect_free(node: Optional[Node]) -> bool:
    """True if evaluating ``node`` calls nothing and modifies nothing.

    Opaque text and braced initializers count as having side effects; a
    system-register read (:data:`PURE_INTRINSICS`) does not.
    """
    if node is None:
        return True
    for current in iter_nodes(node):
        kind = type(current)
        if kind is Call and _pure_intrinsic(current):
            continue
        if kind in (Call, Opaque, Init, Postfix):
            return False
        if kind is Unary and current.op in ("++", "--"):  # type: ignore[attr-defined]
            return False
    return True


def strip_value_casts(node: Node) -> Node:
    """Remove casts and single-operand zero/sign extensions around ``node``."""
    while True:
        if type(node) is Cast:
            node = node.operand  # type: ignore[attr-defined]
        elif type(node) is BnOp and len(node.args) == 1 and node.name.split(".")[0] in ("zx", "sx", "low"):  # type: ignore[attr-defined]
            node = node.args[0]  # type: ignore[attr-defined]
        else:
            return node


def call_of(node: Optional[Node]) -> Optional[Call]:
    """``node`` itself if it is a call (casts ignored), else ``None``."""
    if node is None:
        return None
    node = strip_value_casts(node)
    return node if type(node) is Call else None  # type: ignore[return-value]


def callee_name(call: Call) -> Optional[str]:
    """Name of the called symbol for ``f(...)`` and ``(*f)(...)``."""
    func = strip_value_casts(call.func)
    if type(func) is Unary and func.op == "*":  # type: ignore[attr-defined]
        func = strip_value_casts(func.operand)  # type: ignore[attr-defined]
    if type(func) is Name:
        return func.text  # type: ignore[attr-defined]
    return None


def iter_calls(node: Optional[Node]) -> Iterator[Call]:
    """Every call expression inside ``node``."""
    if node is None:
        return
    for current in iter_nodes(node):
        if type(current) is Call:
            yield current  # type: ignore[misc]


# --------------------------------------------------------------------------
# statements
# --------------------------------------------------------------------------
class Shape:
    """Parsed statement.

    ``reads`` is ``None`` when the statement could not be analysed at all
    (callers must then assume it reads every variable).  ``writes`` holds
    the plain variables the statement defines or declares; writes through
    pointers, fields, indices or sub-variable views (``var_48:4 = x``) are
    not definitions and appear in ``reads`` instead.
    """

    __slots__ = ("form", "expr", "target", "op", "dest", "values", "reads", "writes", "tail", "label")

    def __init__(
        self,
        form: str,
        expr: Optional[Node] = None,
        target: Optional[Node] = None,
        op: str = "",
        dest: Optional[str] = None,
        values: Tuple[Node, ...] = (),
        reads: Optional[FrozenSet[str]] = frozenset(),
        writes: FrozenSet[str] = frozenset(),
        tail: bool = False,
        label: str = "",
    ) -> None:
        self.form = form
        self.expr = expr
        self.target = target
        self.op = op
        self.dest = dest
        self.values = tuple(values)
        self.reads = reads
        self.writes = frozenset(writes)
        self.tail = tail
        self.label = label

    @property
    def opaque(self) -> bool:
        return self.reads is None

    def __repr__(self) -> str:
        return "Shape(form=%r, dest=%r, op=%r, expr=%r)" % (self.form, self.dest, self.op, self.expr)


OPAQUE_SHAPE = Shape(OPAQUE, reads=None)


def _declarable(token: Token) -> Optional[str]:
    """Text of ``token`` if it can name a variable in a declaration.

    Declarations may name ``cond:0_1`` (BN's condition variables), so a
    ``:`` suffix is accepted here.
    """
    if token.kind == IDENT:
        text = token.text
        if text not in _CONTROL_WORDS and text not in _CONSTANTS and text not in _TYPE_WORDS and text != "ref":
            return text
    return None


def _plain_name(tokens: Sequence[Token]) -> Optional[str]:
    """The variable written by a plain assignment target, if it is one.

    ``var_48:4 = x`` writes a *view* of ``var_48`` and is not a plain
    definition, so names with a ``:`` suffix are rejected.
    """
    if len(tokens) == 1:
        text = _declarable(tokens[0])
        if text is not None and ":" not in text:
            return text
    return None


def _type_prefix_ok(tokens: Sequence[Token]) -> bool:
    if not tokens or tokens[0].kind != IDENT or tokens[0].text in _CONTROL_WORDS:
        return False
    angle = 0
    for token in tokens:
        if token.kind == IDENT:
            if token.text in _CONTROL_WORDS or ":" in token.text:
                return False
        elif token.kind == OP and token.text in ("*", "&", "::"):
            continue
        elif token.kind == OP and token.text == "<":
            angle += 1
        elif token.kind == OP and token.text == ">":
            angle -= 1
            if angle < 0:
                return False
        elif angle > 0 and (token.kind == NUMBER or (token.kind == OP and token.text == ",")):
            continue
        else:
            return False
    return angle == 0


def _function_pointer_name(tokens: Sequence[Token]) -> Optional[str]:
    """``int32_t (* var_18)(int32_t)`` -> ``var_18``."""
    for index, token in enumerate(tokens):
        if token.kind == OP and token.text == "(":
            break
    else:
        return None
    if not _type_prefix_ok(tokens[:index]):
        return None
    close = _match_close(tokens, index, len(tokens))
    if close < 0:
        return None
    inner = tokens[index + 1:close]
    stars = 0
    while stars < len(inner) and inner[stars].kind == OP and inner[stars].text == "*":
        stars += 1
    rest = [token for token in inner[stars:] if not (token.kind == IDENT and token.text in ("const", "volatile"))]
    if stars == 0 or len(rest) != 1:
        return None
    name = _declarable(rest[0])
    if name is None:
        return None
    after = close + 1
    if after >= len(tokens) or tokens[after].text != "(":
        return None
    if _match_close(tokens, after, len(tokens)) != len(tokens) - 1:
        return None
    return name


def _declared_name(tokens: Sequence[Token]) -> Optional[str]:
    """Name declared by ``<type> <name>[<dims>]`` tokens, else ``None``."""
    end = len(tokens)
    while end > 0 and tokens[end - 1].kind == OP and tokens[end - 1].text == "]":
        opener = -1
        level = 0
        for index in range(end - 1, -1, -1):
            text = tokens[index].text if tokens[index].kind == OP else ""
            if text == "]":
                level += 1
            elif text == "[":
                level -= 1
                if level == 0:
                    opener = index
                    break
        if opener <= 0:
            return None
        end = opener
    if end >= 2:
        name = _declarable(tokens[end - 1])
        if name is not None and _type_prefix_ok(tokens[:end - 1]):
            return name
    return _function_pointer_name(tokens)


def _find_assignment(tokens: Sequence[Token]) -> int:
    level = 0
    for index, token in enumerate(tokens):
        if token.kind != OP:
            continue
        if token.text in _OPENERS:
            level += 1
        elif token.text in _CLOSERS:
            level = max(0, level - 1)
        elif level == 0 and token.text in _ASSIGN_OPS:
            return index
    return -1


def _incdec_writes(expr: Node) -> FrozenSet[str]:
    if type(expr) is Postfix or (type(expr) is Unary and expr.op in ("++", "--")):  # type: ignore[attr-defined]
        operand = expr.operand  # type: ignore[attr-defined]
        if type(operand) is Name and not operand.suffix:  # type: ignore[attr-defined]
            return frozenset({operand.text})  # type: ignore[attr-defined]
    return frozenset()


def _condition(tokens: Sequence[Token], start: int) -> Tuple[Node, FrozenSet[str]]:
    """Parse ``( cond )`` beginning at ``tokens[start]``; extra tokens only add reads."""
    if start < len(tokens) and tokens[start].kind == OP and tokens[start].text == "(":
        close = _match_close(tokens, start, len(tokens))
        if close > start:
            cond = parse_expression(tokens[start + 1:close])
            extra = _identifier_names(tokens[close + 1:])
            return cond, node_reads(cond) | extra
    cond = parse_expression(tokens[start:])
    return cond, node_reads(cond)


def _parse_assignment(tokens: Sequence[Token], at: int) -> Shape:
    op = tokens[at].text
    lhs = tokens[:at]
    value = parse_expression(tokens[at + 1:])
    value_reads = node_reads(value)
    if not lhs:
        return Shape(EXPR, expr=value, reads=value_reads)
    name = _plain_name(lhs)
    if name is not None:
        reads = value_reads | {name} if op != "=" else value_reads
        return Shape(ASSIGN, expr=value, target=Name(name), op=op, dest=name, reads=reads, writes=frozenset({name}))
    if op == "=" and not any(token.kind == OP and token.text == "<" for token in lhs):
        parts = _top_level_split(lhs, ",")
        if len(parts) > 1:
            targets = tuple(parse_expression(part) for part in parts)
            dests = frozenset(target.text for target in targets if type(target) is Name and not target.suffix)  # type: ignore[attr-defined]
            reads = value_reads.union(*(node_reads(t) for t in targets if not (type(t) is Name and not t.suffix)))  # type: ignore[attr-defined]
            return Shape(UNPACK, expr=value, op=op, values=targets, reads=reads, writes=dests)
    declared = _declared_name(lhs) if op == "=" else None
    if declared is not None:
        return Shape(VAR_INIT, expr=value, target=Name(declared), op=op, dest=declared, reads=value_reads, writes=frozenset({declared}))
    target = parse_expression(lhs)
    return Shape(ASSIGN, expr=value, target=target, op=op, reads=value_reads | node_reads(target))


def _parse_return(tokens: Sequence[Token]) -> Shape:
    body = list(tokens[1:])
    tail = False
    if body and body[-1].kind == IDENT and body[-1].text == "__tailcall":
        tail = True
        body.pop()
    if not body:
        return Shape(RETURN, tail=tail)
    values = tuple(parse_expression(part) for part in _top_level_split(body, ","))
    reads = frozenset().union(*(node_reads(value) for value in values))
    expr = values[0] if len(values) == 1 else None
    return Shape(RETURN, expr=expr, values=values, reads=reads, tail=tail)


def parse_tokens(tokens: Sequence[Token], kind: str = "") -> Shape:
    """Build the :class:`Shape` of a tokenized statement (``kind`` is a hint)."""
    kind = normalize_kind(kind)
    try:
        return _parse_tokens(tokens, kind)
    except RecursionError as exc:  # pragma: no cover - depth caps keep recursion bounded
        raise LimitExceeded("statement nesting too deep") from exc


def _parse_tokens(tokens: Sequence[Token], kind: str) -> Shape:
    end = len(tokens)
    while end > 0 and tokens[end - 1].kind == OP and tokens[end - 1].text == ";":
        end -= 1  # pseudo-C statements end with ';'
    tokens = tokens[:end]
    if not tokens:
        if kind == "noret":
            return Shape(NORET)
        if kind in ("else", "default"):
            return Shape(kind)
        return Shape(EMPTY)
    first = tokens[0]
    word = first.text if first.kind == IDENT else ""
    if kind in _TRAP_KINDS or (word in _TRAP_WORDS and len(tokens) == 1):
        expr = parse_expression(tokens)
        return Shape(TRAP, expr=expr, reads=node_reads(expr) - {word})
    if word == "if":
        cond, reads = _condition(tokens, 1)
        return Shape(IF, expr=cond, reads=reads)
    if word == "else":
        if len(tokens) > 1 and tokens[1].kind == IDENT and tokens[1].text == "if":
            cond, reads = _condition(tokens, 2)
            return Shape(IF, expr=cond, reads=reads)
        return Shape(ELSE, reads=_identifier_names(tokens[1:]))
    if word == "while":
        cond, reads = _condition(tokens, 1)
        return Shape(DO_WHILE_END if kind == "do_while_end" else WHILE, expr=cond, reads=reads)
    if word == "switch":
        cond, reads = _condition(tokens, 1)
        return Shape(SWITCH, expr=cond, reads=reads)
    if word == "do":
        return Shape(DO, reads=_identifier_names(tokens[1:]))
    if word == "for":
        return Shape(FOR, reads=_identifier_names(tokens[1:]))
    if word == "case":
        return Shape(CASE, reads=_identifier_names(tokens[1:]))
    if word == "default":
        return Shape(DEFAULT, reads=_identifier_names(tokens[1:]))
    if word in ("break", "continue") and len(tokens) == 1:
        return Shape(BREAK if word == "break" else CONTINUE)
    if word == "goto":
        label = tokens[1].text if len(tokens) > 1 else ""
        return Shape(GOTO, label=label)
    if word == "return":
        return _parse_return(tokens)
    if word == "noreturn":
        if len(tokens) == 1:
            return Shape(NORET)
        # ``noreturn __report_gsfailure() __tailcall``: a tail call that never returns
        return _parse_return(tokens)
    if word and len(tokens) == 2 and tokens[1].kind == OP and tokens[1].text == ":":
        return Shape(LABEL, label=word)
    at = _find_assignment(tokens)
    if at >= 0:
        return _parse_assignment(tokens, at)
    declared = _declared_name(tokens)
    if declared is not None:
        return Shape(DECLARE, dest=declared, writes=frozenset({declared}))
    if kind == "var_declare" and len(tokens) == 1:
        name = _declarable(tokens[0])
        if name is not None:
            return Shape(DECLARE, dest=name, writes=frozenset({name}))
    expr = parse_expression(tokens)
    return Shape(EXPR, expr=expr, reads=node_reads(expr), writes=_incdec_writes(expr))


def parse_statement(text: str, kind: str = "") -> Shape:
    """Tokenize and parse one statement.

    Raises :class:`~.errors.LimitExceeded` for text over the lexer limits or
    nesting beyond :data:`MAX_EXPR_DEPTH`, :class:`~.errors.ParseError` for
    non-string text or an invalid ``kind``; anything else parses.
    """
    return parse_tokens(tokenize(text), kind)
