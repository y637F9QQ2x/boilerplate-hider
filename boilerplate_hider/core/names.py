"""Symbol-name normalisation and the runtime symbols each recognizer knows.

Compilers and loaders decorate the same runtime routine in many ways:
``__security_check_cookie`` (x64), ``@__security_check_cookie@4`` (x86
fastcall), ``___stack_chk_fail`` (Mach-O), ``__imp___stack_chk_fail``,
``.refptr.__stack_chk_guard`` (MinGW), ``__stack_chk_fail@GLIBC_2.4``,
``libc.so.6!__stack_chk_fail`` or ``_00000038.plt_call.__stack_chk_fail``
(PPC64 linker stubs).  :func:`normalize_symbol` strips those decorations and
the leading underscores.  :func:`canonical` only accepts a name that started
with an underscore, because every runtime routine listed here uses a name
reserved for the implementation; a user function called ``chkstk`` is
therefore never matched.  The comparison ignores case
(``__EH_epilog3_GS`` matches ``eh_epilog3_gs``).
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import FrozenSet, Optional, Tuple

__all__ = [
    "normalize_symbol",
    "canonical",
    "is_runtime_routine",
    "is_global_name",
    "is_default_name",
    "frame_register",
    "tls_segment",
    "tls_base",
    "tls_colon_reference",
    "is_tls_guard",
    "is_tls_base_read",
    "tls_canaries_used",
    "MAX_NAME_CHARS",
    "MAX_TARGET_CHARS",
    "COOKIE_SYMBOLS",
    "GS_CHECK_SYMBOLS",
    "GS_FAILURE_SYMBOLS",
    "GS_EPILOG_SYMBOLS",
    "GS_PROLOG_SYMBOLS",
    "FASTFAIL_SYMBOLS",
    "FAST_FAIL_STACK_COOKIE_CHECK_FAILURE",
    "STACK_GUARD_SYMBOLS",
    "STACK_FAIL_SYMBOLS",
    "CFG_CHECK_SYMBOLS",
    "CFG_DISPATCH_SYMBOLS",
    "PROBE_SYMBOLS",
    "RTC_CHECK_SYMBOLS",
    "UNCONDITIONAL_SYMBOLS",
    "is_unconditional_routine",
    "RUNTIME_ROUTINES",
    "EXACT_RUNTIME_ROUTINES",
    "TLS_GUARD_OFFSETS",
    "TLS_BASE_INTRINSICS",
    "FRAME_REGISTERS",
]

MAX_NAME_CHARS = 4096
MAX_TARGET_CHARS = 256

# MSVC /GS
COOKIE_SYMBOLS: FrozenSet[str] = frozenset({"security_cookie"})
GS_CHECK_SYMBOLS: FrozenSet[str] = frozenset({"security_check_cookie"})
GS_FAILURE_SYMBOLS: FrozenSet[str] = frozenset({"report_gsfailure"})
# 32-bit MSVC exception-handling helpers.  The *_GS epilogs are the cookie
# check plus the frame teardown; the *_GS prologs set up the cookie *and* the
# EH/SEH frame, so they belong to a separate, opt-in pattern.
GS_EPILOG_SYMBOLS: FrozenSet[str] = frozenset({"seh_epilog4_gs", "eh_epilog3_gs"})
GS_PROLOG_SYMBOLS: FrozenSet[str] = frozenset(
    {"seh_prolog4_gs", "eh_prolog3_gs", "eh_prolog3_catch_gs", "eh_prolog3_gs_align", "eh_prolog3_catch_gs_align"}
)
# ``__fastfail(FAST_FAIL_STACK_COOKIE_CHECK_FAILURE)``: the inline /GS failure.
FASTFAIL_SYMBOLS: FrozenSet[str] = frozenset({"fastfail"})
FAST_FAIL_STACK_COOKIE_CHECK_FAILURE = 2

# GCC / Clang -fstack-protector (glibc, musl, bionic, Darwin, MinGW, FreeBSD,
# OpenBSD, the x86-64 Linux kernel's per-CPU __ref_stack_chk_guard)
STACK_GUARD_SYMBOLS: FrozenSet[str] = frozenset({"stack_chk_guard", "guard_local", "ref_stack_chk_guard"})
STACK_FAIL_SYMBOLS: FrozenSet[str] = frozenset({"stack_chk_fail", "stack_chk_fail_local", "stack_smash_handler"})

# TLS canary slots, keyed by the thread-pointer base: x86-64 user space
# fs:0x28, i386 user space gs:0x14, the (older) x86-64 Linux kernel gs:0x28,
# AArch64 (bionic, glibc with -mstack-protector-guard=tls) tpidr_el0+0x28,
# PPC64 r13-0x7010, PPC32 r2-0x7008 and SPARC g7+0x28 (64-bit) / g7+0x14.
TLS_GUARD_OFFSETS = MappingProxyType(
    {
        "fs": frozenset({0x28}),
        "gs": frozenset({0x28, 0x14}),
        "tpidr_el0": frozenset({0x28}),
        "r13": frozenset({-0x7010}),
        "r2": frozenset({-0x7008}),
        "g7": frozenset({0x28, 0x14}),
    }
)
# Registers that Binary Ninja shows as plain variables holding the thread pointer.
_TLS_REGISTERS = frozenset({"tpidr_el0", "r13", "r2", "g7"})
# Intrinsics that read the AArch64 thread pointer: ``_ReadMSR(tpidr_el0)``
# (Binary Ninja's spelling) and ``_ReadStatusReg(tpidr_el0)`` (MSVC's).
TLS_BASE_INTRINSICS: FrozenSet[str] = frozenset({"_ReadMSR", "_ReadStatusReg"})

# MSVC Control Flow Guard.  Check routines only validate the target; the
# dispatch routines *perform* the indirect call and are never hidden.
CFG_CHECK_SYMBOLS: FrozenSet[str] = frozenset(
    {
        "guard_check_icall",
        "guard_check_icall_nop",
        "guard_check_icall_fptr",
        "guard_xfg_check_icall_fptr",
        "os_arm64x_check_icall",
        "os_arm64x_check_icall_cfg",
    }
)
CFG_DISPATCH_SYMBOLS: FrozenSet[str] = frozenset(
    {
        "guard_dispatch_icall",
        "guard_dispatch_icall_nop",
        "guard_dispatch_icall_fptr",
        "guard_xfg_dispatch_icall_fptr",
        "guard_xfg_dispatch_icall_nop",
        "guard_xfg_table_dispatch_icall_fptr",
        "os_arm64x_dispatch_icall",
        "os_arm64x_dispatch_icall_cfg",
    }
)

# Stack probes (MSVC, ARM64EC, MinGW, Darwin, LLVM / Rust, GCC split stacks).
# ``_alloca`` / ``__alloca`` are deliberately absent.  MinGW's ``__alloca``
# (i386 ``_alloca`` decorated) probes *and* moves the stack pointer by a
# run-time size: older GCC calls it both in the prologue of large frames and
# for ``alloca(n)``, whose result is the new stack pointer rather than a
# return value.  A stand-alone ``__alloca()`` may therefore be the program's
# own dynamic allocation, which must stay visible.  (MSVC's ``_alloca(n)``
# compiles to ``_alloca_probe_16``, whose result the program reads.)
PROBE_SYMBOLS: FrozenSet[str] = frozenset(
    {
        "chkstk",
        "chkstk_ms",
        "chkstk_darwin",
        "chkstk_arm64ec",
        "alloca_probe",
        "alloca_probe_8",
        "alloca_probe_16",
        "probestack",
        "rust_probestack",
        "morestack",
    }
)

# MSVC /RTC stack-frame checks (debug builds; an opt-in pattern).
RTC_CHECK_SYMBOLS: FrozenSet[str] = frozenset({"rtc_checkesp", "rtc_checkstackvars", "rtc_checkstackvars2"})

# Routines whose calls are hidden by name alone, without a canary or cookie
# comparison around them.  A host that can see a called routine's body may
# report names that do not look like the runtime routine (see
# FunctionContext.distrusted); calls to those then stay visible.
UNCONDITIONAL_SYMBOLS: FrozenSet[str] = (
    GS_CHECK_SYMBOLS | GS_EPILOG_SYMBOLS | GS_PROLOG_SYMBOLS | CFG_CHECK_SYMBOLS | PROBE_SYMBOLS | RTC_CHECK_SYMBOLS
)

# Functions that *implement* the mechanisms above.  Their bodies are left
# untouched so the implementation stays readable.
RUNTIME_ROUTINES: FrozenSet[str] = frozenset(
    {
        "security_check_cookie",
        "security_init_cookie",
        "security_init_cookie_ex",
        "report_gsfailure",
        "report_securityfailure",
        "report_rangecheckfailure",
        "raise_securityfailure",
        "gshandlercheck",
        "gshandlercheck_seh",
        "gshandlercheck_eh",
        "gshandlercheck_eh4",
        "gshandlercheck_seh_noexcept",
        "gshandlercheck_eh_noexcept",
        "gshandlercheck_eh4_noexcept",
        "gshandlercheckcommon",
        "except_handler4",
        "except_handler4_common",
        "seh_prolog4",
        "seh_epilog4",
        "eh_prolog3",
        "eh_prolog3_catch",
        "eh_epilog3",
        "eh_epilog3_catch",
        "eh_epilog3_catch_gs",
        "stack_chk_fail",
        "stack_chk_fail_local",
        "stack_smash_handler",
        "guard_check_icall",
        "guard_check_icall_nop",
        "guard_check_icall_fptr",
        "guard_xfg_check_icall_fptr",
        "guard_dispatch_icall",
        "guard_dispatch_icall_nop",
        "guard_dispatch_icall_fptr",
        "guard_xfg_dispatch_icall_fptr",
        "guard_xfg_dispatch_icall_nop",
        "guard_icall_bugcheck",
        "os_arm64x_check_icall",
        "os_arm64x_check_icall_cfg",
        "os_arm64x_dispatch_icall",
        "os_arm64x_dispatch_icall_cfg",
        "rtc_initialize",
        "rtc_terminate",
        "rtc_failure",
        "rtc_stackfailure",
        "rtc_uninituse",
        "rtc_checkstackvarsfailure",
        "fastfail",
    }
    | PROBE_SYMBOLS
    | GS_EPILOG_SYMBOLS
    | GS_PROLOG_SYMBOLS
    | RTC_CHECK_SYMBOLS
)
# CRT helpers whose names are not reserved (no leading underscore).  They are
# matched exactly, case-sensitively, after the decorations are stripped.
EXACT_RUNTIME_ROUTINES: FrozenSet[str] = frozenset({"ValidateLocalCookies"})

FRAME_REGISTERS: FrozenSet[str] = frozenset({"rsp", "rbp", "esp", "ebp", "sp", "fp", "x29"})

_ELF_VERSION_OR_DECORATION = re.compile(r"@{1,2}[A-Za-z0-9_.]*\Z")
_MODULE_QUALIFIER = re.compile(r"\A[^!\s]{1,256}!(?=.)")
_PLT_CALL_STUB = re.compile(r"\A_?[0-9A-Fa-f]{8}\.plt_call\.(?=.)")
_GLOBAL_NAME = re.compile(r"\A(?:data|sub|j_sub|unk|off|byte|word|dword|qword|jump_table)_[0-9a-fA-F]+\Z")
_DEFAULT_NAME = re.compile(r"\A(?:j_)?sub_[0-9a-fA-F]+\Z")
_TLS_COLON = re.compile(r"\A([fg]s):(0x[0-9a-fA-F]+|[0-9]+)\Z")
_SEGMENT_BASE = re.compile(r"\A([fg]s)base(?:_[0-9]+)?\Z")
_REGISTER_COPY = re.compile(r"\A([a-z0-9]+)(?:_[0-9]+)?\Z")
# Targets whose compilers never keep the stack-protector canary in a TLS slot
# (MSVC and clang-cl use __security_cookie, MinGW and Cygwin the global
# __stack_chk_guard).  There gs:0x28 / fs:0x28 are TEB / KPCR fields.
_NO_TLS_CANARY_FORMATS = frozenset({"pe", "coff", "te"})
_NO_TLS_CANARY_PLATFORM = re.compile(r"(?:\A|[-_ ])(?:windows|win32|win64|efi|uefi)(?:\Z|[-_ ])")


def normalize_symbol(name: object) -> Tuple[str, bool]:
    """Return ``(core_name, reserved)`` for a raw symbol name.

    ``core_name`` has module qualifiers (``mod!name``), PPC64 linker-stub
    prefixes (``00000038.plt_call.``), import / indirection prefixes
    (``__imp_``, ``_imp_``, ``.refptr.``, ``j_``), a leading ``@``, a
    trailing ``@N`` / ``@GLIBC_2.4`` / ``@@VERSION`` and all leading
    underscores removed.  ``reserved`` is true when the undecorated name
    started with an underscore.  Non-strings and over-long names give
    ``("", False)``; MSVC-mangled names (``?...``) are returned unchanged.
    """
    if not isinstance(name, str) or not name or len(name) > MAX_NAME_CHARS:
        return "", False
    text = name.strip()
    match = _MODULE_QUALIFIER.match(text)
    if match:
        text = text[match.end():]
    if text.startswith("?"):
        return text, False
    match = _PLT_CALL_STUB.match(text)
    if match:
        text = text[match.end():]
    changed = True
    while changed and text:
        changed = False
        for prefix in (".refptr.", "__imp_", "_imp_"):
            if text.startswith(prefix) and len(text) > len(prefix):
                text = text[len(prefix):]
                changed = True
        if text.startswith("j_") and text[2:3] == "_":
            text = text[2:]
            changed = True
    if text.startswith("@"):
        text = text[1:]
    text = _ELF_VERSION_OR_DECORATION.sub("", text)
    reserved = text.startswith("_")
    return text.lstrip("_"), reserved


def canonical(name: object, family: FrozenSet[str]) -> Optional[str]:
    """The member of ``family`` that ``name`` decorates, or ``None`` (case-insensitive)."""
    core, reserved = normalize_symbol(name)
    if reserved:
        lowered = core.lower()
        if lowered in family:
            return lowered
    return None


def is_unconditional_routine(name: object) -> bool:
    """True when ``name`` decorates a routine of :data:`UNCONDITIONAL_SYMBOLS`."""
    return canonical(name, UNCONDITIONAL_SYMBOLS) is not None


def is_runtime_routine(name: object) -> bool:
    """True when ``name`` is one of the runtime routines in :data:`RUNTIME_ROUTINES`
    (a reserved name, any case) or in :data:`EXACT_RUNTIME_ROUTINES` (exact spelling)."""
    core, reserved = normalize_symbol(name)
    if core in EXACT_RUNTIME_ROUTINES:
        return True
    return reserved and core.lower() in RUNTIME_ROUTINES


def is_global_name(name: str) -> bool:
    """True for Binary Ninja's default names of data and code (``data_140030000``)."""
    return bool(_GLOBAL_NAME.match(name))


def is_default_name(name: object) -> bool:
    """True for Binary Ninja's default function names (``sub_401230``, ``j_sub_401230``)."""
    return isinstance(name, str) and bool(_DEFAULT_NAME.match(name))


def frame_register(name: str) -> bool:
    """True for a stack or frame pointer register name (``rsp``, ``ebp``, ``x29`` ...)."""
    match = _REGISTER_COPY.match(name)
    return bool(match) and match.group(1) in FRAME_REGISTERS


def tls_segment(name: str) -> Optional[str]:
    """``"fs"`` / ``"gs"`` for the segment base variables BN creates (``fsbase``)."""
    match = _SEGMENT_BASE.match(name)
    return match.group(1) if match else None


def tls_base(name: str) -> Optional[str]:
    """Key into :data:`TLS_GUARD_OFFSETS` for a thread-pointer variable, or ``None``.

    ``fsbase`` / ``gsbase_1`` give ``"fs"`` / ``"gs"``; the registers
    ``tpidr_el0``, ``r13``, ``r2`` and ``g7`` give themselves.
    """
    segment = tls_segment(name)
    if segment is not None:
        return segment
    return name if name in _TLS_REGISTERS else None


def is_tls_base_read(callee: object, argument: object) -> bool:
    """Is ``callee(argument)`` an intrinsic that reads the AArch64 thread pointer?"""
    return callee in TLS_BASE_INTRINSICS and argument == "tpidr_el0"


def tls_canaries_used(platform: object = "", view_type: object = "") -> bool:
    """Can the target keep a stack-protector canary in a thread-local slot?

    ``platform`` is a platform name such as ``linux-x86_64`` or
    ``windows-kernel-x86_64``, ``view_type`` a file format such as ``ELF`` or
    ``PE``.  Windows and UEFI targets (a ``windows`` / ``efi`` platform, or a
    PE, COFF or TE file) give ``False``; unknown or empty values give ``True``.
    """
    fmt = view_type.strip().lower() if isinstance(view_type, str) and len(view_type) <= MAX_TARGET_CHARS else ""
    if fmt in _NO_TLS_CANARY_FORMATS:
        return False
    name = platform.strip().lower() if isinstance(platform, str) and len(platform) <= MAX_TARGET_CHARS else ""
    return not _NO_TLS_CANARY_PLATFORM.search(name)


def tls_colon_reference(name: str) -> Optional[Tuple[str, int]]:
    """Parse the disassembly spelling ``fs:0x28`` into ``("fs", 0x28)``."""
    match = _TLS_COLON.match(name)
    if not match:
        return None
    digits = match.group(2)
    if len(digits) > 18:
        return None
    return match.group(1), int(digits, 16) if digits.lower().startswith("0x") else int(digits)


def is_tls_guard(segment: str, offset: int) -> bool:
    """True when ``segment:offset`` is a known stack-protector canary slot.

    ``segment`` is a :func:`tls_base` key; offsets may be negative (PPC).
    """
    return offset in TLS_GUARD_OFFSETS.get(segment, frozenset())
