"""Build fake HLIL functions for the adapter and plugin tests.

``Builder`` creates AST-form instructions with Binary-Ninja-like token lists.
``from_rows`` turns the flat ``(depth, kind, text, refs)`` rows of
``tests/vectors.py`` back into an AST, so the adapter can be checked to
reproduce exactly the rows it was built from.  ``linear_lines`` and
``graph_block`` render the AST the way linear and graph view hand lines to a
render layer.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import binaryninja as bn

TT = bn.InstructionTextTokenType
OP = bn.HighLevelILOperation

_TOKEN_RE = re.compile(
    r"\s+"
    r'|"(?:\\.|[^"\\])*"?'
    r"|0x[0-9a-fA-F]+"
    r"|\d+"
    r"|\.refptr\.[A-Za-z_@$?][A-Za-z0-9_@$?]*"
    r"|_?[0-9a-fA-F]{8}\.plt_call\.[A-Za-z_@$?][A-Za-z0-9_@$?.]*"
    r"|[A-Za-z_@$?][A-Za-z0-9_@$?]*(?::[0-9][0-9A-Za-z_]*)?"
    r"|."
)
_KEYWORDS = {"if", "else", "while", "do", "for", "switch", "case", "default", "return", "noreturn", "goto", "break", "continue", "__tailcall"}
_TYPES = {"void", "char", "bool", "int", "long", "short", "unsigned", "signed", "struct", "const"}


def tokens_for(text: str, symbols: Iterable[str] = ()) -> List[Any]:
    """Tokenize ``text`` like BN would: symbols become code/data symbol tokens."""
    symbols = set(symbols)
    pieces = [match.group(0) for match in _TOKEN_RE.finditer(text)]
    tokens = []
    for position, piece in enumerate(pieces):
        rest = "".join(pieces[position + 1:]).lstrip()
        if piece.isspace():
            kind, value = TT.TextToken, 0
        elif piece.startswith('"'):
            kind, value = TT.StringToken, 0
        elif piece[0].isdigit():
            kind, value = TT.IntegerToken, int(piece, 0) if piece.isdigit() or piece.lower().startswith("0x") else 0
        elif piece in symbols:
            kind, value = (TT.CodeSymbolToken if rest.startswith("(") else TT.DataSymbolToken), 0x140000000
        elif re.match(r"[A-Za-z_@$?.]", piece):
            if piece in _KEYWORDS:
                kind = TT.KeywordToken
            elif piece in _TYPES or piece.endswith("_t"):
                kind = TT.TypeNameToken
            else:
                kind = TT.LocalVariableToken
            value = 0
        else:
            kind, value = TT.TextToken, 0
        tokens.append(bn.InstructionTextToken(kind, piece, value))
    return tokens


class Builder:
    """Allocates expression and instruction indices for one fake HLIL function."""

    def __init__(self, start: int = 0x140001000, ssa: bool = False) -> None:
        self.hlil = bn.HighLevelILFunction(ssa=ssa)
        self.address = start
        self._expr = 0
        self._instr = 0

    def _next_address(self) -> int:
        address = self.address
        self.address += 4
        return address

    def _node(self, op: Any, tokens: Sequence[Any], instr_index: int, address: Optional[int] = None, **operands: Any) -> Any:
        node = bn.HighLevelILInstruction(
            self.hlil, op, self._expr, instr_index, self._next_address() if address is None else address, list(tokens), **operands
        )
        self._expr += 1
        return node

    def _statement_index(self) -> int:
        index = self._instr
        self._instr += 1
        return index

    def _register(self, node: Any) -> Any:
        self.hlil.instructions_by_index[node.instr_index] = node
        return node

    # expressions --------------------------------------------------------
    def expr(self, text: str, symbols: Iterable[str] = (), owner: int = 0) -> Any:
        return self._node(OP.HLIL_VAR, tokens_for(text, symbols), owner)

    def nop(self) -> Any:
        return self._node(OP.HLIL_NOP, [], 0)

    # statements ---------------------------------------------------------
    def stmt(self, op: Any, text: str, symbols: Iterable[str] = (), address: Optional[int] = None) -> Any:
        if isinstance(op, str):
            op = OP[op]
        return self._register(self._node(op, tokens_for(text, symbols), self._statement_index(), address))

    def block(self, children: Sequence[Any]) -> Any:
        return self._node(OP.HLIL_BLOCK, [], 0, body=list(children))

    def if_(self, cond: str, true: Sequence[Any], false: Optional[Sequence[Any]] = None, symbols: Iterable[str] = ()) -> Any:
        index = self._statement_index()
        condition = self.expr(cond, symbols, index)
        node = self._node(
            OP.HLIL_IF,
            tokens_for("if (" + cond + ")", symbols),
            index,
            condition=condition,
            true=self.block(true),
            false=self.block(false) if false else self.nop(),
        )
        return self._register(node)

    def while_(self, cond: str, body: Sequence[Any], symbols: Iterable[str] = (), ssa: bool = False) -> Any:
        index = self._statement_index()
        condition = self.expr(cond, symbols, index)
        op = OP.HLIL_WHILE_SSA if ssa else OP.HLIL_WHILE
        return self._register(self._node(op, tokens_for("while (" + cond + ")", symbols), index, condition=condition, body=self.block(body)))

    def do_while(self, body: Sequence[Any], cond: str, symbols: Iterable[str] = ()) -> Any:
        index = self._statement_index()
        condition = self.expr(cond, symbols, index)
        return self._register(self._node(OP.HLIL_DO_WHILE, tokens_for("do"), index, condition=condition, body=self.block(body)))

    def for_(self, init: str, cond: str, update: str, body: Sequence[Any], symbols: Iterable[str] = ()) -> Any:
        index = self._statement_index()
        parts = [self.expr(part, symbols, index) if part else self.nop() for part in (init, cond, update)]
        return self._register(
            self._node(OP.HLIL_FOR, tokens_for("for"), index, init=parts[0], condition=parts[1], update=parts[2], body=self.block(body))
        )

    def case(self, values: Sequence[str], body: Sequence[Any]) -> Any:
        index = self._statement_index()
        exprs = [self.expr(value, (), index) for value in values]
        return self._register(self._node(OP.HLIL_CASE, tokens_for("case"), index, values=exprs, body=self.block(body)))

    def switch(self, cond: str, cases: Sequence[Any], default: Optional[Sequence[Any]] = None, symbols: Iterable[str] = ()) -> Any:
        index = self._statement_index()
        condition = self.expr(cond, symbols, index)
        return self._register(
            self._node(
                OP.HLIL_SWITCH,
                tokens_for("switch (" + cond + ")", symbols),
                index,
                condition=condition,
                cases=list(cases),
                default=self.block(default) if default else self.nop(),
            )
        )

    def finish(self, statements: Sequence[Any], function: Any = None) -> Any:
        self.hlil.root = self.block(statements)
        if function is not None:
            function.set_hlil(self.hlil)
        return self.hlil


# --------------------------------------------------------------------------
# rows <-> AST
# --------------------------------------------------------------------------
Row = Tuple[int, str, str, Sequence[str]]


def _inner(text: str, prefix: str, suffix: str = ")") -> str:
    assert text.startswith(prefix) and text.endswith(suffix), (text, prefix)
    return text[len(prefix): len(text) - len(suffix)]


def from_rows(rows: Sequence[Row], start: int = 0x140001000, function: Any = None) -> Any:
    """Rebuild the AST that :func:`statements_from_hlil` flattens into ``rows``."""
    builder = Builder(start)
    position = 0

    def take_block(depth: int) -> List[Any]:
        nonlocal position
        nodes: List[Any] = []
        while position < len(rows) and rows[position][0] == depth:
            level, kind, text, refs = rows[position]
            if kind in ("else", "default", "do_while_end"):
                break
            position += 1
            if kind == "HLIL_IF":
                cond = _inner(text, "if (")
                true = take_block(depth + 1)
                false = None
                if position < len(rows) and rows[position][0] == depth and rows[position][1] == "else":
                    position += 1
                    false = take_block(depth + 1)
                nodes.append(builder.if_(cond, true, false, refs))
            elif kind == "HLIL_WHILE":
                nodes.append(builder.while_(_inner(text, "while ("), take_block(depth + 1), refs))
            elif kind == "HLIL_DO_WHILE":
                body = take_block(depth + 1)
                end = rows[position]
                assert end[0] == depth and end[1] == "do_while_end", end
                position += 1
                nodes.append(builder.do_while(body, _inner(end[2], "while ("), end[3]))
            elif kind == "HLIL_FOR":
                init, cond, update = _inner(text, "for (").split("; ")
                nodes.append(builder.for_(init, cond, update, take_block(depth + 1), refs))
            elif kind == "HLIL_SWITCH":
                cond = _inner(text, "switch (")
                cases = []
                default = None
                while position < len(rows) and rows[position][0] == depth + 1:
                    _level, case_kind, case_text, _refs = rows[position]
                    position += 1
                    if case_kind == "default":
                        default = take_block(depth + 2)
                    else:
                        values = _inner(case_text, "case ", ":").split(", ")
                        cases.append(builder.case(values, take_block(depth + 2)))
                nodes.append(builder.switch(cond, cases, default, refs))
            else:
                nodes.append(builder.stmt(kind, text, refs))
        return nodes

    statements = take_block(0)
    assert position == len(rows), "rows not consumed: %r" % (rows[position:],)
    return builder.finish(statements, function)


# --------------------------------------------------------------------------
# rendering the way views hand lines to a render layer
# --------------------------------------------------------------------------
_STYLE = {"indentation": "text", "addresses": False}


def _line(tokens: Sequence[Any], depth: int, address: Optional[int], il: Any) -> Any:
    if _STYLE["indentation"] == "tokens":
        indent = [bn.InstructionTextToken(TT.IndentationToken, "    ") for _ in range(depth)]
    else:
        indent = [bn.InstructionTextToken(TT.TextToken, "    " * depth)] if depth else []
    prefix = []
    if _STYLE["addresses"]:
        prefix = [
            bn.InstructionTextToken(TT.AddressDisplayToken, "%08x" % (address or 0)),
            bn.InstructionTextToken(TT.AddressSeparatorToken, "  "),
        ]
    return bn.DisassemblyTextLine(prefix + indent + list(tokens), address, il)


def body_lines(hlil: Any, pseudo_c: bool = False, indentation: str = "text", addresses: bool = False) -> List[Any]:
    """``DisassemblyTextLine`` objects for the whole body, in linear-view order.

    ``indentation`` is ``"text"`` (one whitespace token per line) or
    ``"tokens"`` (one ``IndentationToken`` per level, as BN's token emitter
    produces); ``addresses`` adds the address column tokens.
    """
    _STYLE["indentation"] = indentation
    _STYLE["addresses"] = addresses
    lines: List[Any] = []

    def il_of(node: Any) -> Any:
        return hlil[node.instr_index]

    def walk(node: Any, depth: int) -> None:
        op = node.operation
        if op == OP.HLIL_BLOCK:
            for child in node.body:
                walk(child, depth)
            return
        if op == OP.HLIL_NOP:
            return
        if op == OP.HLIL_IF:
            lines.append(_line(tokens_for("if (") + node.condition.tokens + tokens_for(")"), depth, node.address, il_of(node)))
            if pseudo_c:
                lines.append(_line(tokens_for("{"), depth, node.address, il_of(node)))
            walk(node.true, depth + 1)
            if pseudo_c:
                lines.append(_line(tokens_for("}"), depth, node.address, il_of(node)))
            if node.false.operation != OP.HLIL_NOP:
                lines.append(_line(tokens_for("else"), depth, node.address, il_of(node)))
                walk(node.false, depth + 1)
            lines.append(_line([], 0, node.address, None))  # blank separator line
            return
        if op in (OP.HLIL_WHILE, OP.HLIL_WHILE_SSA):
            lines.append(_line(tokens_for("while (") + node.condition.tokens + tokens_for(")"), depth, node.address, il_of(node)))
            walk(node.body, depth + 1)
            return
        if op == OP.HLIL_DO_WHILE:
            lines.append(_line(tokens_for("do"), depth, node.address, il_of(node)))
            walk(node.body, depth + 1)
            lines.append(_line(tokens_for("while (") + node.condition.tokens + tokens_for(")"), depth, node.address, il_of(node)))
            return
        if op == OP.HLIL_SWITCH:
            lines.append(_line(tokens_for("switch (") + node.condition.tokens + tokens_for(")"), depth, node.address, il_of(node)))
            for case in node.cases:
                walk(case, depth + 1)
            if node.default.operation != OP.HLIL_NOP:
                lines.append(_line(tokens_for("default:"), depth + 1, node.address, il_of(node)))
                walk(node.default, depth + 2)
            return
        if op == OP.HLIL_CASE:
            lines.append(_line(tokens_for("case:"), depth, node.address, il_of(node)))
            walk(node.body, depth + 1)
            return
        if op == OP.HLIL_FOR:
            lines.append(_line(tokens_for("for (...)"), depth, node.address, il_of(node)))
            walk(node.body, depth + 1)
            return
        semicolon = tokens_for(";") if pseudo_c else []
        lines.append(_line(list(node.tokens) + semicolon, depth, node.address, il_of(node)))

    walk(hlil.root, 0)
    return lines


def linear_lines(hlil: Any, function: Any, pseudo_c: bool = False, indentation: str = "text", addresses: bool = False) -> List[Any]:
    """``LinearDisassemblyLine`` objects as an ``HLIL Function Body`` object yields them."""
    return [
        bn.LinearDisassemblyLine(bn.LinearDisassemblyLineType.CodeDisassemblyLineType, function, None, line)
        for line in body_lines(hlil, pseudo_c, indentation, addresses)
    ]


def rendered(lines: Sequence[Any]) -> List[str]:
    """Rendered text of linear or graph lines, indentation kept, address column dropped."""
    result = []
    for line in lines:
        contents = getattr(line, "contents", line)
        result.append(
            "".join(
                token.text for token in contents.tokens
                if token.type not in (TT.AddressDisplayToken, TT.AddressSeparatorToken)
            ).rstrip()
        )
    return result


def text_of(lines: Sequence[Any]) -> List[str]:
    """Rendered text of linear or graph lines (indentation stripped)."""
    result = []
    for line in lines:
        contents = getattr(line, "contents", line)
        result.append("".join(token.text for token in contents.tokens).strip())
    return result


def graph_block(hlil: Any, function: Any, instr_indices: Sequence[int], graph_type: Any = None) -> Tuple[Any, List[Any]]:
    """A fake HLIL basic block and its non-AST lines for the given instructions."""
    graph_type = bn.FunctionGraphType.HighLevelILFunctionGraph if graph_type is None else graph_type
    block = bn.HighLevelILBasicBlock(function, graph_type, hlil)
    lines = []
    for index in instr_indices:
        node = hlil[index]
        if node.operation == OP.HLIL_IF:
            tokens = tokens_for("if (") + node.condition.tokens + tokens_for(")")
        else:
            tokens = node.tokens
        lines.append(bn.DisassemblyTextLine(list(tokens), node.address, node))
    return block, lines


def flow_graph(nodes: Sequence[Tuple[List[Any], Any]], edges: Sequence[Tuple[int, int, Any]] = ()) -> Any:
    """A fake ``FlowGraph`` with one node per ``(lines, block)`` and the ``(source, target, type)`` edges."""
    graph = bn.FlowGraph()
    made = []
    for lines, block in nodes:
        node = bn.FlowGraphNode(graph)
        node.lines = list(lines)
        node.basic_block = block
        graph.append(node)
        made.append(node)
    for source, target, kind in edges:
        made[source].add_outgoing_edge(kind, made[target])
    return graph


def graph_shape(graph: Any) -> List[Tuple[List[str], List[Tuple[int, str]]]]:
    """``[(node text, [(target node, branch type name)])]`` for comparing graphs."""
    nodes = graph.nodes
    shape = []
    for node in nodes:
        targets = [(next(i for i, other in enumerate(nodes) if other is edge.target), edge.type.name) for edge in node.outgoing_edges]
        shape.append((text_of(node.lines), targets))
    return shape
