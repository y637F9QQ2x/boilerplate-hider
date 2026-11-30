from __future__ import annotations

import pytest

from boilerplate_hider.core import syntax
from boilerplate_hider.core.errors import LimitExceeded, ParseError
from boilerplate_hider.core.lexer import tokenize
from boilerplate_hider.core.syntax import (
    Binary,
    BnOp,
    Call,
    Cast,
    Index,
    Init,
    Member,
    Name,
    Num,
    Opaque,
    Postfix,
    Str,
    Ternary,
    Unary,
    call_of,
    callee_name,
    children,
    iter_calls,
    node_reads,
    parse_expression,
    parse_statement,
    side_effect_free,
    strip_value_casts,
)


def expr(text):
    return parse_expression(tokenize(text))


# --------------------------------------------------------------------------
# expressions
# --------------------------------------------------------------------------
def test_precedence_and_associativity():
    assert expr("a + b * c") == Binary("+", Name("a"), Binary("*", Name("b"), Name("c")))
    assert expr("a - b - c") == Binary("-", Binary("-", Name("a"), Name("b")), Name("c"))
    assert expr("a ^ b & c") == Binary("^", Name("a"), Binary("&", Name("b"), Name("c")))
    assert expr("a || b && c") == Binary("||", Name("a"), Binary("&&", Name("b"), Name("c")))
    assert expr("a == b u< c") == Binary("==", Name("a"), Binary("u<", Name("b"), Name("c")))
    assert expr("x u>> 3 + 1") == Binary("u>>", Name("x"), Binary("+", Num("3", 3), Num("1", 1)))
    assert expr("(a + b) * c") == Binary("*", Binary("+", Name("a"), Name("b")), Name("c"))


def test_unary_postfix_and_members():
    assert expr("&var_88") == Unary("&", Name("var_88"))
    assert expr("*(fsbase + 0x28)") == Unary("*", Binary("+", Name("fsbase"), Num("0x28", 0x28)))
    assert expr("-0x989680") == Unary("-", Num("0x989680", 0x989680))
    assert expr("!x") == Unary("!", Name("x"))
    assert expr("~x") == Unary("~", Name("x"))
    assert expr("i++") == Postfix("++", Name("i"))
    assert expr("--i") == Unary("--", Name("i"))
    assert expr("rcx_8.d") == Member(Name("rcx_8"), "d", False)
    assert expr("arg2->DeviceType") == Member(Name("arg2"), "DeviceType", True)
    assert expr("rdx[2]") == Index(Name("rdx"), Num("2", 2))
    assert expr("(*(arg1 + 0x1e0)).b") == Member(Unary("*", Binary("+", Name("arg1"), Num("0x1e0", 0x1e0))), "b", False)
    assert expr("rdx_1->__offset(0x0).b") == Member(Member(Name("rdx_1"), "__offset", True), "b", False)


def test_calls_and_bn_operators():
    assert expr("f()") == Call(Name("f"), ())
    assert expr("f(a, g(b))") == Call(Name("f"), (Name("a"), Call(Name("g"), (Name("b"),))))
    assert expr("zx.q(*rdx)") == BnOp("zx.q", (Unary("*", Name("rdx")),))
    assert expr("modu.dp.d(0:r14_3, r12_1)") == BnOp(
        "modu.dp.d", (Binary(":", Num("0", 0), Name("r14_3")), Name("r12_1"))
    )
    assert expr("sbb.q(arg2, arg2, rax_2 != 0)").name == "sbb.q"
    assert expr("not.q(zx.q(x.d))") == BnOp("not.q", (BnOp("zx.q", (Member(Name("x"), "d", False),)),))
    # a BN operator name without arguments is an ordinary member access
    assert expr("zx.q") == Member(Name("zx"), "q", False)
    assert expr("(*__guard_check_icall_fptr)(x)") == Call(Unary("*", Name("__guard_check_icall_fptr")), (Name("x"),))
    assert expr("f(ref DbcsName)") == Call(Name("f"), (Unary("ref", Name("DbcsName")),))
    assert expr("ref") == Name("ref")


def test_constants_strings_and_sizeof():
    assert expr("nullptr") == Num("nullptr", 0)
    assert expr("true") == Num("true", 1)
    assert expr('"Hello, world!\\n"') == Str('"Hello, world!\\n"')
    assert expr("'A'") == Str("'A'")
    assert expr("sizeof(int)") == Num("sizeof", None)
    assert expr("sizeof x") == Num("sizeof", None)
    assert expr("0x" + "f" * 40) == Num("0x" + "f" * 40, None)
    assert expr("1.5").value is None
    assert expr("12ull").value == 12


def test_casts_versus_groups():
    assert expr("(uint64_t)x") == Cast("uint64_t", Name("x"))
    assert expr("(int64_t*)&x") == Cast("int64_t *", Unary("&", Name("x")))
    assert expr("(unsigned int)x") == Cast("unsigned int", Name("x"))
    assert expr("(DWORD)x") == Cast("DWORD", Name("x"))
    assert expr("(struct Foo*)p") == Cast("struct Foo *", Name("p"))
    assert expr("(std::vector<int, 4>*)p") == Cast("std :: vector < int , 4 > *", Name("p"))
    assert expr("(rax_1)") == Name("rax_1")
    assert expr("(rax)(x)") == Call(Name("rax"), (Name("x"),))
    assert expr("(a * b)") == Binary("*", Name("a"), Name("b"))
    assert expr("(uint64_t)") == Name("uint64_t")
    # two words look like a type, but without an operand after ')' it is not a cast either
    assert isinstance(expr("(a b)"), Opaque)
    assert expr("(a b)x") == Cast("a b", Name("x"))
    assert expr("(a > b)") == Binary(">", Name("a"), Name("b"))


def test_ternary_and_pairs():
    assert expr("a ? b : c") == Ternary(Name("a"), Name("b"), Name("c"))
    assert expr("(x & 0xf) == 0 ? 0 : y & 0xf0") == Ternary(
        Binary("==", Binary("&", Name("x"), Num("0xf", 15)), Num("0", 0)),
        Num("0", 0),
        Binary("&", Name("y"), Num("0xf0", 0xF0)),
    )
    assert expr("f(a ? b : c, d)") == Call(Name("f"), (Ternary(Name("a"), Name("b"), Name("c")), Name("d")))
    assert expr("rdx:rax") == Binary(":", Name("rdx"), Name("rax"))


def test_initializers_segments_and_memory_operands():
    assert expr("struct STRING {.Length = 0.MaximumLength = x}") == Init(frozenset({"x"}))
    assert expr("{0}") == Init(frozenset())
    assert expr("fs:[0x28]") == Unary("*", Binary("+", Name("fsbase"), Num("0x28", 0x28)))
    assert expr("[rsp + 8]") == Unary("*", Binary("+", Name("rsp"), Num("8", 8)))
    assert expr("fs:0x28") == Name("fs:0x28")


@pytest.mark.parametrize(
    "text",
    ["", "a b", "f(", "f(a b)", "(", ")", "a +", "[a", "{a", "struct X", "x[1", "a ? b", "if", "x.(", "x->1",
     "x.__offset(", "sizeof(", "fs:[1", "a ? b c", "__GetV3FrameOffset<struct x::y>(r)"],
)
def test_unparseable_expressions_become_opaque(text):
    node = expr(text)
    assert isinstance(node, Opaque)
    assert node.names == syntax._identifier_names(tokenize(text))


def test_nesting_limits():
    deep = "(" * (syntax.MAX_EXPR_DEPTH + 5) + "x" + ")" * (syntax.MAX_EXPR_DEPTH + 5)
    with pytest.raises(LimitExceeded):
        parse_statement(deep)
    long_chain = " + ".join("a%d" % i for i in range(syntax.MAX_TREE_HEIGHT + 10))
    with pytest.raises(LimitExceeded):
        parse_statement(long_chain)
    prefix = "!" * (syntax.MAX_EXPR_DEPTH + 5) + "x"
    with pytest.raises(LimitExceeded):
        parse_statement(prefix)
    calls = "f(" * (syntax.MAX_EXPR_DEPTH + 5) + "x" + ")" * (syntax.MAX_EXPR_DEPTH + 5)
    with pytest.raises(LimitExceeded):
        parse_statement(calls)
    shallow = "(" * 20 + "x" + ")" * 20
    assert parse_statement(shallow).expr == Name("x")


def test_node_value_semantics():
    a = expr("f(a, b + 1)")
    b = expr("f(a, b + 1)")
    assert a == b and hash(a) == hash(b)
    assert a != expr("f(a, b + 2)")
    assert (Name("x") == Num("x", 0)) is False
    assert Name("x") != Num("x", None)
    assert repr(Name("x")) == "Name('x')"
    assert Name("var_48:4").base == "var_48" and Name("var_48:4").suffix == "4"
    assert children(Name("x")) == ()
    assert children(Ternary(Name("a"), Name("b"), Name("c"))) == (Name("a"), Name("b"), Name("c"))
    assert children(Index(Name("a"), Name("b"))) == (Name("a"), Name("b"))


def test_helpers():
    node = expr("x = f(g(a), *p)") if False else expr("f(g(a), *p)")
    assert [callee_name(call) for call in iter_calls(node)] == ["f", "g"]
    assert list(iter_calls(None)) == []
    assert node_reads(node) == frozenset({"f", "g", "a", "p"})
    assert node_reads(expr("&var_48:4")) == frozenset({"var_48:4", "var_48"})
    assert node_reads(expr("x.field->other")) == frozenset({"x"})
    assert node_reads(None) == frozenset()
    assert side_effect_free(expr("a ^ &b + zx.q(c)"))
    assert not side_effect_free(expr("a ^ f()"))
    assert not side_effect_free(expr("a++"))
    assert not side_effect_free(expr("++a"))
    assert not side_effect_free(expr("{0}"))
    assert not side_effect_free(expr("a b"))
    assert side_effect_free(None)
    assert strip_value_casts(expr("(uint64_t)zx.q(sx.d(x))")) == Name("x")
    assert strip_value_casts(expr("zx.q(a, b)")) == BnOp("zx.q", (Name("a"), Name("b")))
    assert call_of(expr("(void)f(x)")) == Call(Name("f"), (Name("x"),))
    assert call_of(expr("x + f()")) is None
    assert call_of(None) is None
    assert callee_name(expr("(*(arg1 + 0x10))(arg1)")) is None
    assert callee_name(expr("obj.method(x)")) is None


# --------------------------------------------------------------------------
# statements
# --------------------------------------------------------------------------
def test_var_init_and_declarations():
    shape = parse_statement("int64_t rax_1 = __security_cookie ^ &var_88", "HLIL_VAR_INIT")
    assert shape.form == "var_init" and shape.dest == "rax_1" and shape.op == "="
    assert shape.expr == Binary("^", Name("__security_cookie"), Unary("&", Name("var_88")))
    assert shape.reads == frozenset({"__security_cookie", "var_88"})
    assert shape.writes == frozenset({"rax_1"})
    for text, name in [
        ("void var_88", "var_88"),
        ("void* fsbase", "fsbase"),
        ("uint128_t var_bc[0x8]", "var_bc"),
        ("char var_214[0x9c][2]", "var_214"),
        ("struct NP_CONTEXT::NP_CTX* rdx_1", "rdx_1"),
        ("unsigned long rsi", "rsi"),
        ("std::map<int, int> m", "m"),
        ("int32_t (* var_18)(int32_t arg1)", "var_18"),
        ("int32_t (* const fp)(void)", "fp"),
        ("bool cond:0_1", "cond:0_1"),
    ]:
        shape = parse_statement(text)
        assert shape.form == "declare" and shape.dest == name and shape.writes == {name}, text
    assert parse_statement("bool cond:0_1 = (rsi.b & 1) != 0").dest == "cond:0_1"
    assert parse_statement("int32_t (* var_18)(int32_t) = sub_401000").dest == "var_18"
    assert parse_statement("var_210", "HLIL_VAR_DECLARE").form == "declare"
    assert parse_statement("var_210").form == "expr"


def test_not_declarations():
    for text in ["a[1]", "x.y", "*p", "f(x)", "if x", "int (x)", "int32_t (* var_18)", "int32_t (*)(int)",
                 "T (* a b)(x)", "T (x) y", "T (*x)y", "return x", "a b ]", "]", "x ] [", "int (* x)(y) z"]:
        assert parse_statement(text).form != "declare", text


def test_assignments():
    shape = parse_statement("result = zx.q(*rdx)")
    assert shape.form == "assign" and shape.dest == "result" and shape.writes == {"result"}
    assert shape.reads == {"rdx"}
    compound = parse_statement("i_1 -= 1")
    assert compound.dest == "i_1" and compound.op == "-=" and "i_1" in compound.reads
    assert parse_statement("result.w s>>= 4").op == "s>>="
    partial = parse_statement("var_30.w = 0x1104")
    assert partial.form == "assign" and partial.dest is None and partial.reads == {"var_30"} and not partial.writes
    view = parse_statement("zmm0:2.w = DestinationString.MaximumLength")
    assert view.dest is None and {"zmm0", "zmm0:2", "DestinationString"} <= view.reads
    store = parse_statement("*(arg3 + 0x668) = *(gsbase + 0x188)")
    assert store.dest is None and store.reads == {"arg3", "gsbase"}
    cast_lhs = parse_statement("(uint16_t)var_30 = 0x1104;")
    assert cast_lhs.dest is None and cast_lhs.reads == {"var_30"}
    suffix_target = parse_statement("var_48:4 = x")
    assert suffix_target.dest is None and {"var_48", "x"} <= suffix_target.reads
    unpack = parse_statement("rax_6, rdx_3, r8_2 = RtlRaiseNoncontinuableException(&var_d8, r8_2)")
    assert unpack.form == "unpack" and unpack.writes == {"rax_6", "rdx_3", "r8_2"}
    assert unpack.reads == {"RtlRaiseNoncontinuableException", "var_d8", "r8_2"}
    mixed = parse_statement("*p, rax = f()")
    assert mixed.form == "unpack" and mixed.writes == {"rax"} and "p" in mixed.reads
    assert parse_statement("= x").form == "expr"
    struct_init = parse_statement("STRING DestinationString = struct STRING {\n    .Length = 0\n    .Buffer = 0\n}")
    assert struct_init.form == "var_init" and struct_init.expr == Init(frozenset())


def test_control_statements():
    shape = parse_statement("if (result s>= 0)")
    assert shape.form == "if" and shape.expr == Binary("s>=", Name("result"), Num("0", 0)) and shape.reads == {"result"}
    assert parse_statement("else").form == "else"
    assert parse_statement("else if (x)").form == "if"
    assert parse_statement("while (true)").form == "while"
    assert parse_statement("while (i != 4)", "do_while_end").form == "do_while_end"
    assert parse_statement("do").form == "do"
    assert parse_statement("for (; i_1 u< 2; i_1 += 1)").reads == {"i_1"}
    assert parse_statement("switch (x)").form == "switch"
    assert parse_statement("case 1, 2:").form == "case"
    assert parse_statement("default:").form == "default"
    assert parse_statement("break").form == "break"
    assert parse_statement("continue").form == "continue"
    goto = parse_statement("goto label_140050b44")
    assert goto.form == "goto" and goto.label == "label_140050b44" and goto.reads == frozenset()
    label = parse_statement("label_140050b44:")
    assert label.form == "label" and label.label == "label_140050b44"
    assert parse_statement("if x").form == "if"
    assert parse_statement("if (a) junk").reads == {"a", "junk"}
    assert parse_statement("if (a").form == "if"


def test_returns():
    plain = parse_statement("return result")
    assert plain.form == "return" and plain.expr == Name("result") and not plain.tail
    assert parse_statement("return ").expr is None
    tail = parse_statement("return sub_140054cc0(rax_1, arg11) __tailcall")
    assert tail.tail and tail.expr == Call(Name("sub_140054cc0"), (Name("rax_1"), Name("arg11")))
    multiple = parse_statement("return rax, rdx")
    assert multiple.expr is None and multiple.values == (Name("rax"), Name("rdx")) and multiple.reads == {"rax", "rdx"}
    noreturn_tail = parse_statement("noreturn __report_gsfailure() __tailcall")
    assert noreturn_tail.form == "return" and noreturn_tail.tail
    assert parse_statement("noreturn").form == "noret"


def test_kind_hints_and_empty_text():
    assert parse_statement("", "HLIL_NORET").form == "noret"
    assert parse_statement("/* no return */", "noret").form == "noret"
    assert parse_statement("/* no return */").form == "empty"
    assert parse_statement("", "else").form == "else"
    assert parse_statement("", "default").form == "default"
    assert parse_statement(";").form == "empty"
    assert parse_statement("__security_check_cookie(x);").form == "expr"
    with pytest.raises(ParseError):
        parse_statement("x", "Bad Kind!")
    with pytest.raises(ParseError):
        parse_statement(None)  # type: ignore[arg-type]


def test_expression_statements():
    call = parse_statement("__security_check_cookie(rax_1 ^ &var_88)")
    assert call.form == "expr" and call.expr == Call(Name("__security_check_cookie"), (Binary("^", Name("rax_1"), Unary("&", Name("var_88"))),))
    assert parse_statement("i++").writes == {"i"}
    assert parse_statement("--i").writes == {"i"}
    assert parse_statement("x.y++").writes == frozenset()
    assert parse_statement("f(x)").writes == frozenset()
    opaque = parse_statement("noreturn x y")
    assert opaque.form == "return"


def test_opaque_shape_and_repr():
    shape = syntax.OPAQUE_SHAPE
    assert shape.opaque and shape.reads is None
    assert "form='opaque'" in repr(shape)
    assert not parse_statement("x").opaque
