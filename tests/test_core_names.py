from __future__ import annotations

import pytest

from boilerplate_hider.core import names
from boilerplate_hider.core.names import (
    CFG_CHECK_SYMBOLS,
    CFG_DISPATCH_SYMBOLS,
    COOKIE_SYMBOLS,
    GS_CHECK_SYMBOLS,
    PROBE_SYMBOLS,
    STACK_FAIL_SYMBOLS,
    STACK_GUARD_SYMBOLS,
    canonical,
    frame_register,
    is_global_name,
    is_runtime_routine,
    is_tls_guard,
    normalize_symbol,
    tls_colon_reference,
    tls_segment,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("__security_check_cookie", ("security_check_cookie", True)),
        ("@__security_check_cookie@4", ("security_check_cookie", True)),
        ("___security_cookie", ("security_cookie", True)),
        ("__imp___stack_chk_fail", ("stack_chk_fail", True)),
        ("_imp__foo@8", ("foo", True)),
        (".refptr.__stack_chk_guard", ("stack_chk_guard", True)),
        ("j___chkstk", ("chkstk", True)),
        ("j_regular", ("j_regular", False)),
        ("__stack_chk_fail@GLIBC_2.4", ("stack_chk_fail", True)),
        ("__stack_chk_fail@@GLIBC_2.4", ("stack_chk_fail", True)),
        ("libc.so.6!__stack_chk_fail", ("stack_chk_fail", True)),
        ("KERNEL32!GetTickCount", ("GetTickCount", False)),
        ("  __chkstk  ", ("chkstk", True)),
        ("chkstk", ("chkstk", False)),
        ("?Foo@@YAXXZ", ("?Foo@@YAXXZ", False)),
        ("", ("", False)),
        (None, ("", False)),
        (42, ("", False)),
        ("x" * (names.MAX_NAME_CHARS + 1), ("", False)),
    ],
)
def test_normalize_symbol(raw, expected):
    assert normalize_symbol(raw) == expected


@pytest.mark.parametrize(
    "raw, family, expected",
    [
        ("__security_cookie", COOKIE_SYMBOLS, "security_cookie"),
        ("security_cookie", COOKIE_SYMBOLS, None),
        ("__security_cookie_copy", COOKIE_SYMBOLS, None),
        ("@__security_check_cookie@4", GS_CHECK_SYMBOLS, "security_check_cookie"),
        ("___stack_chk_guard", STACK_GUARD_SYMBOLS, "stack_chk_guard"),
        ("__guard_local", STACK_GUARD_SYMBOLS, "guard_local"),
        ("__stack_chk_fail_local", STACK_FAIL_SYMBOLS, "stack_chk_fail_local"),
        ("___stack_chk_fail", STACK_FAIL_SYMBOLS, "stack_chk_fail"),
        ("__stack_smash_handler", STACK_FAIL_SYMBOLS, "stack_smash_handler"),
        ("_guard_check_icall", CFG_CHECK_SYMBOLS, "guard_check_icall"),
        ("___guard_check_icall_fptr", CFG_CHECK_SYMBOLS, "guard_check_icall_fptr"),
        ("__guard_xfg_check_icall_fptr", CFG_CHECK_SYMBOLS, "guard_xfg_check_icall_fptr"),
        ("__guard_dispatch_icall_fptr", CFG_CHECK_SYMBOLS, None),
        ("__guard_dispatch_icall_fptr", CFG_DISPATCH_SYMBOLS, "guard_dispatch_icall_fptr"),
        ("_guard_dispatch_icall", CFG_DISPATCH_SYMBOLS, "guard_dispatch_icall"),
        ("__chkstk", PROBE_SYMBOLS, "chkstk"),
        ("___chkstk_ms", PROBE_SYMBOLS, "chkstk_ms"),
        ("___chkstk_darwin", PROBE_SYMBOLS, "chkstk_darwin"),
        ("__alloca_probe_16", PROBE_SYMBOLS, "alloca_probe_16"),
        ("_alloca_probe", PROBE_SYMBOLS, "alloca_probe"),
        ("__rust_probestack", PROBE_SYMBOLS, "rust_probestack"),
        ("__probestack", PROBE_SYMBOLS, "probestack"),
        ("_alloca", PROBE_SYMBOLS, None),
        (None, PROBE_SYMBOLS, None),
    ],
)
def test_canonical(raw, family, expected):
    assert canonical(raw, family) == expected


def test_runtime_routines():
    for name in ("__security_check_cookie", "__GSHandlerCheck", "__GSHandlerCheckCommon", "__GSHandlerCheck_EH4",
                 "__security_init_cookie", "__report_gsfailure", "__stack_chk_fail", "_guard_check_icall",
                 "_guard_dispatch_icall_nop", "__chkstk", "___chkstk_ms", "@__security_check_cookie@4"):
        assert is_runtime_routine(name), name
    for name in ("main", "UdfQuickGrowSession", "GSHandlerCheck", "sub_140054cc0", "", None):
        assert not is_runtime_routine(name), name


def test_global_names():
    assert is_global_name("data_140030000")
    assert is_global_name("sub_401000")
    assert is_global_name("qword_14000a000")
    assert not is_global_name("var_88")
    assert not is_global_name("rax_1")
    assert not is_global_name("data_")


def test_frame_registers():
    for name in ("rsp", "rbp", "esp", "ebp", "sp", "fp", "x29", "rbp_1"):
        assert frame_register(name), name
    for name in ("rax", "r11", "rbpx", "EBP", "", "rsp_x"):
        assert not frame_register(name), name


def test_tls_helpers():
    assert tls_segment("fsbase") == "fs"
    assert tls_segment("gsbase_2") == "gs"
    assert tls_segment("esbase") is None
    assert tls_segment("fsbase_x") is None
    assert tls_colon_reference("fs:0x28") == ("fs", 0x28)
    assert tls_colon_reference("gs:20") == ("gs", 20)
    assert tls_colon_reference("gs:0x" + "f" * 30) is None
    assert tls_colon_reference("ds:0x28") is None
    assert tls_colon_reference("fs:") is None
    assert is_tls_guard("fs", 0x28)
    assert is_tls_guard("gs", 0x28)
    assert is_tls_guard("gs", 0x14)
    assert not is_tls_guard("fs", 0x14)
    assert not is_tls_guard("gs", 0x188)
    assert not is_tls_guard("es", 0x28)


def test_symbol_families_are_disjoint_where_it_matters():
    assert not CFG_CHECK_SYMBOLS & CFG_DISPATCH_SYMBOLS
    assert not STACK_GUARD_SYMBOLS & STACK_FAIL_SYMBOLS
    assert "alloca" not in PROBE_SYMBOLS
