from __future__ import annotations

import pytest

from boilerplate_hider.core.errors import LimitExceeded, ParseError
from boilerplate_hider.core.lexer import (
    CHAR,
    IDENT,
    MAX_TEXT_CHARS,
    NUMBER,
    OP,
    OTHER,
    STRING,
    Token,
    split_suffix,
    tokenize,
)


def kinds_and_texts(text):
    return [(token.kind, token.text) for token in tokenize(text)]


def texts(text):
    return [token.text for token in tokenize(text)]


def test_real_var_init():
    assert kinds_and_texts("int64_t rax_1 = __security_cookie ^ &var_88") == [
        (IDENT, "int64_t"),
        (IDENT, "rax_1"),
        (OP, "="),
        (IDENT, "__security_cookie"),
        (OP, "^"),
        (OP, "&"),
        (IDENT, "var_88"),
    ]


def test_positions_and_spacing():
    tokens = tokenize("a  =b")
    assert [token.pos for token in tokens] == [0, 3, 4]
    assert [token.spaced for token in tokens] == [True, True, False]


def test_signed_and_unsigned_operators_are_single_tokens():
    assert texts("if (rax_6 u>= r12_1)") == ["if", "(", "rax_6", "u>=", "r12_1", ")"]
    assert texts("a s< b") == ["a", "s<", "b"]
    assert texts("x u>> 3") == ["x", "u>>", "3"]
    assert texts("result.w s>>= 4") == ["result", ".", "w", "s>>=", "4"]
    assert texts("y u>>= 0xc") == ["y", "u>>=", "0xc"]
    # a variable called s or u followed by a spaced operator is a variable
    assert texts("s > 0") == ["s", ">", "0"]
    assert texts("u <= v") == ["u", "<=", "v"]


def test_sub_variable_suffixes_belong_to_the_identifier():
    assert texts("var_48:4") == ["var_48:4"]
    assert texts("&var_48:4 + (rsi_1 << 2)") == ["&", "var_48:4", "+", "(", "rsi_1", "<<", "2", ")"]
    assert texts("bool cond:0_1 = x") == ["bool", "cond:0_1", "=", "x"]
    assert texts("var_48:0xf.b") == ["var_48:0xf", ".", "b"]
    assert texts("zmm0:2.w") == ["zmm0:2", ".", "w"]
    assert texts("fs:0x28") == ["fs:0x28"]


def test_colon_that_is_not_a_suffix():
    assert texts("label_140050b44:") == ["label_140050b44", ":"]
    assert texts("modu.dp.d(0:r14_3, r12_1)") == ["modu", ".", "dp", ".", "d", "(", "0", ":", "r14_3", ",", "r12_1", ")"]
    assert texts("rdx:rax") == ["rdx", ":", "rax"]
    assert texts("NP_CONTEXT::NP_CTX") == ["NP_CONTEXT", "::", "NP_CTX"]
    assert texts("fs:[0x28]") == ["fs", ":", "[", "0x28", "]"]
    assert texts("a ? b : c") == ["a", "?", "b", ":", "c"]


def test_decorated_and_mangled_names():
    assert texts("@__security_check_cookie@4(var_8)") == ["@__security_check_cookie@4", "(", "var_8", ")"]
    assert texts("_guard_dispatch_icall$thunk$10345483385596137414") == ["_guard_dispatch_icall$thunk$10345483385596137414"]
    mangled = "?BTreeIteratorCleanup@?$B_TREE@KU_ST_REGION_ENTRY@@SAXPEAUITERATOR@1@PEAU1@@Z"
    assert texts(mangled + "(x)") == [mangled, "(", "x", ")"]
    assert texts("??0Foo@@QEAA@XZ") == ["??0Foo@@QEAA@XZ"]
    assert texts(".refptr.__stack_chk_guard") == [".refptr.__stack_chk_guard"]
    assert texts("*.refptr.__stack_chk_guard") == ["*", ".refptr.__stack_chk_guard"]


def test_numbers():
    assert kinds_and_texts("0x1f 42 1.5 2e10 3.0e-2 10u 1.5f") == [
        (NUMBER, "0x1f"),
        (NUMBER, "42"),
        (NUMBER, "1.5"),
        (NUMBER, "2e10"),
        (NUMBER, "3.0e-2"),
        (NUMBER, "10u"),
        (NUMBER, "1.5f"),
    ]
    # a number followed by a member access is not a float
    assert texts("0.Buffer") == ["0", ".", "Buffer"]
    assert texts("0x") == ["0", "x"]
    assert texts("1e") == ["1", "e"]


def test_strings_and_chars():
    assert kinds_and_texts('f("a\\"b", \'c\', \'\\n\')') == [
        (IDENT, "f"),
        (OP, "("),
        (STRING, '"a\\"b"'),
        (OP, ","),
        (CHAR, "'c'"),
        (OP, ","),
        (CHAR, "'\\n'"),
        (OP, ")"),
    ]
    assert kinds_and_texts('u"wide" L"x" u8"y"') == [(STRING, 'u"wide"'), (STRING, 'L"x"'), (STRING, 'u8"y"')]
    assert kinds_and_texts('"unterminated') == [(STRING, '"unterminated')]
    assert kinds_and_texts('"trailing\\') == [(STRING, '"trailing\\')]
    # quotes that do not form a character literal
    assert kinds_and_texts("''") == [(OTHER, "'"), (OTHER, "'")]
    assert kinds_and_texts("'abcdefghijklmnopqrstuvwxyz'")[0] == (OTHER, "'")
    assert kinds_and_texts("'a\nb'")[0] == (OTHER, "'")


def test_comments_are_dropped():
    assert texts("x = 1 // comment") == ["x", "=", "1"]
    assert texts("/* no return */") == []
    assert texts("a /* b */ c") == ["a", "c"]
    assert texts("a /* unterminated") == ["a"]
    assert tokenize("a/*x*/b")[1].spaced is True


def test_multi_character_operators():
    assert texts("a->b ++ -- <<= >>= ... && || == != <= >= += -= *= /= %= &= |= ^=") == [
        "a", "->", "b", "++", "--", "<<=", ">>=", "...", "&&", "||", "==", "!=", "<=", ">=",
        "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    ]


def test_unknown_characters_become_other_tokens():
    assert kinds_and_texts("a ` b # \\ \x00") == [(IDENT, "a"), (OTHER, "`"), (IDENT, "b"), (OTHER, "#"), (OTHER, "\\"), (OTHER, "\x00")]


def test_unicode_identifiers():
    assert texts("café = naïve") == ["café", "=", "naïve"]
    assert kinds_and_texts("€") == [(OTHER, "€")]


def test_limits_and_types():
    with pytest.raises(ParseError):
        tokenize(b"bytes")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        tokenize(None)  # type: ignore[arg-type]
    with pytest.raises(LimitExceeded):
        tokenize("a" * (MAX_TEXT_CHARS + 1))
    assert len(tokenize("a" * MAX_TEXT_CHARS)) == 1
    with pytest.raises(LimitExceeded):
        tokenize("a " * 20, max_tokens=10)
    with pytest.raises(LimitExceeded):
        tokenize("abc", max_chars=2)
    assert tokenize("") == ()
    assert tokenize("   \n\t") == ()


def test_token_base_and_split_suffix():
    token = tokenize("var_48:4")[0]
    assert token.base == "var_48"
    assert Token(OP, ":", 0).base == ":"
    assert split_suffix("plain") == ("plain", "")
    assert split_suffix(":x") == (":x", "")
    assert split_suffix("cond:0_1") == ("cond", "0_1")


def test_tokenize_is_deterministic_and_lossless_for_non_space_text():
    text = "rcx_8, zmm0_1 = UdfChangeOrVerifyBitmapRun(arg4, 0, *r8_2, *(&var_48:4 + (rsi_1 << 2)))"
    first = tokenize(text)
    assert first == tokenize(text)
    assert "".join(token.text for token in first) == text.replace(" ", "")
