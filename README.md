# Boilerplate Hider

Boilerplate Hider hides compiler-inserted boilerplate in Binary Ninja's High Level
IL: MSVC `/GS` stack cookies, GCC/Clang stack-protector canaries, Control Flow Guard
check calls and stack probes. It works as a render layer that filters the displayed
lines and leaves the database and the analysis unchanged. The only exception is the
explicit "Apply Runtime Prototypes..." command, which changes the database after
asking for confirmation. Switch the layer off and everything is visible again.

```
before                                            after
void* fsbase                                      /* Boilerplate Hider: 6 statements hidden (GCC_STACK_PROTECTOR) */
int64_t rsi = *(fsbase + 0x28)                    char var_58
char var_58                                       char var_55
char var_55                                       uint64_t result = zx.q(__stpcpy_chk(...) ...)
uint64_t result = zx.q(__stpcpy_chk(...) ...)     return result
*(fsbase + 0x28)
if (rsi == *(fsbase + 0x28))
    return result
__stack_chk_fail()
noreturn
```

(`value_ret` from the repository's test source `tests/fixtures/src/stackprot.c`,
built with GCC 15 `-O2 -fstack-protector-strong`, as Binary Ninja 6.0 renders it.
The summary line is optional, see `boilerplate_hider.markers`.)

## What is hidden

| Pattern | Hidden statements | Recognised names (with `_`, `@N`, `__imp_`, `.refptr.`, `@GLIBC_x` and PPC64 `.plt_call.` decorations) |
|---|---|---|
| `MSVC_GS` | `x = __security_cookie ^ <frame address>` and copies of `x`; `__security_check_cookie(...)`; `__report_gsfailure(...)` (also as a tail call) or `__fastfail(2)` / `trap(0x29)` with its `noreturn` and the cookie comparison guarding it; declarations only those statements use (`void var_88`) | `__security_cookie`, `__security_check_cookie`, `__report_gsfailure`, `__fastfail`; the 32-bit EH epilogs `__SEH_epilog4_GS` and `__EH_epilog3_GS` |
| `GCC_STACK_PROTECTOR` | canary loads, copies and stand-alone re-reads (`*(fsbase + 0x28)`); the canary comparison; `__stack_chk_fail()` with its `noreturn` (or `breakpoint` / `undefined`), also as a guarded tail call; declarations only those statements use (`void* fsbase`, `int32_t r13`) | `__stack_chk_guard`, `__guard_local` (OpenBSD), `__ref_stack_chk_guard` (x86-64 Linux kernel, per CPU); the TLS slots `fs:0x28`, `gs:0x28`, `gs:0x14` (`*(fsbase + 0x28)`), `tpidr_el0+0x28` (AArch64 Android/bionic, also through `_ReadMSR(tpidr_el0)` / `_ReadStatusReg(tpidr_el0)`), `r13-0x7010` (PPC64), `r2-0x7008` (PPC32), `g7+0x28` / `g7+0x14` (SPARC); `__stack_chk_fail`, `__stack_chk_fail_local`, `__stack_smash_handler` |
| `CFG` | calls of the Control Flow Guard check routines | `_guard_check_icall`, `_guard_check_icall_nop`, `__guard_check_icall_fptr`, `__guard_xfg_check_icall_fptr`, `__os_arm64x_check_icall`, `__os_arm64x_check_icall_cfg` (ARM64EC) |
| `CHKSTK` | stand-alone stack-probe calls, and an `if` that only guards one; declarations only those statements use (`int64_t rax` for an unused `rax = __chkstk()` result) | `__chkstk`, `_chkstk`, `___chkstk_ms`, `___chkstk_darwin`, `__chkstk_arm64ec`, `_alloca_probe`, `_alloca_probe_8`, `_alloca_probe_16`, `__probestack`, `__rust_probestack`, `__morestack` (GCC split stacks) |
| `MSVC_EH_PROLOG` (off by default) | the 32-bit EH/SEH prolog helper calls. They set up the cookie *and* the exception-handling frame | `__SEH_prolog4_GS`, `__EH_prolog3_GS`, `__EH_prolog3_catch_GS`, `__EH_prolog3_GS_align`, `__EH_prolog3_catch_GS_align` |
| `MSVC_RTC` (off by default) | the `/RTC` stack-frame checks of debug builds | `_RTC_CheckEsp`, `_RTC_CheckStackVars`, `_RTC_CheckStackVars2` |

A statement is hidden only when it is entirely boilerplate: a call of one of the
routines above with side-effect-free arguments, or an assignment whose value is
built only from the cookie/canary, variables holding it, frame addresses and
constants. The frame XOR accepts `&var`, `&__saved_ebp`, `&__return_addr` and the
`rsp`/`rbp`/`esp`/`ebp`/`sp`/`fp`/`x29` registers. Names must start with an
underscore after the decorations are stripped, so a user function called `chkstk` is
never touched.

MinGW's `__alloca` (and `_alloca`) is not treated as a stack probe. It is libgcc's
alias of `___chkstk` that probes the pages *and* moves the stack pointer by a
run-time size, and older GCC calls it both for large frames and for the program's
own `alloca(n)`, where its result is the new stack pointer itself.
A stand-alone `__alloca()` may therefore be a real dynamic allocation, so it stays.
(MSVC's `_alloca(n)` becomes `_alloca_probe_16`, whose result the program reads,
so that call stays visible anyway.)

Calls through the CFG dispatch routines (`_guard_dispatch_icall`,
`_guard_dispatch_icall_nop`, `__guard_dispatch_icall_fptr`,
`__guard_xfg_dispatch_icall_fptr`, `_guard_xfg_dispatch_icall_nop`,
`__guard_xfg_table_dispatch_icall_fptr`, `__os_arm64x_dispatch_icall`,
`__os_arm64x_dispatch_icall_cfg`) perform the program's real indirect call. The
commands below report them, but the layer never hides them.

### TLS canary slots

The TLS slots count as canaries only on targets that use them and in functions that
have a stack-protector failure path (a named failure routine or an unnamed one
inferred as described below, either way one that a canary comparison leads to).
Windows and UEFI targets never use them (MSVC and clang-cl use `__security_cookie`,
MinGW and Cygwin the global `__stack_chk_guard`), so in a PE, COFF or TE file, or
under a `windows` or `efi` platform, `*(gsbase + 0x28)`, which reads the TEB/KPCR,
is always left alone.

### Folded canary checks

In the most common shape the comparison guards the real return:

```
if (rsi == *(fsbase + 0x28))
    return result
__stack_chk_fail()
noreturn
```

The `if` cannot be hidden whole, because it contains real code. When its condition
only compares canary or cookie values and the other path is only the failure, the
`if` (and its `else`) is hidden and the code it guarded moves one indentation level
up. `if (ok) { ... } else { fail }` and `if (bad) { fail } else { ... }` are folded
the same way. A branch that could fall through into the failure is never folded.

### Failure calls

A failure call (named or not) is hidden only where a comparison of canary or cookie
values (a saved copy with the live value) leads to it: inside an `if` with such a
condition, on the failure side of a folded check, or after a label that such an `if`
jumps to. An `if` around a failure call is hidden only under such a condition.
`if (r == 0) { __stack_chk_fail(); noreturn }` is an ordinary abort path of the
program, so the `if` stays, and with it the call (an `if` body never becomes empty).
The inverted form `if (r != 0) return r; __stack_chk_fail(); noreturn`, a failure
call at the top level after real code, and a second failure call next to a real
canary check stay visible as well. These rules cover `__report_gsfailure(r)`,
`__fastfail(2)` and the unnamed routines below too.

### Stripped binaries

In a stripped binary `__stack_chk_fail` appears as a plain `sub_41b740`. A call of a
`sub_...` routine that takes no arguments and is followed by `noreturn` counts as the
failure call when a canary comparison guards it. `__stack_chk_fail` has an empty
parameter list, so a call with arguments such as `sub_140001000(0x1234)` does not
count. Likewise `sub_140001010(rax_1 ^ &var_88)`, a call whose only argument is the
cookie value XOR the frame address, counts as `__security_check_cookie`. The reports
list such routines in their Hints section so you can rename them.

### Labels

`if (bad) goto label; ... label: __stack_chk_fail(); noreturn` is one failure block:
the `if`, the `goto`, the label and the failure call are hidden together. A `goto`
from real code to such a label stays (also when it is the whole body of an `if`
whose condition is not a canary check), and so do the label and the failure after
it.

## What stays visible

A recognised statement stays visible when:

- real code may read its value (see below);
- it is control flow: `return __security_check_cookie(...)`, loops, every `if`
  that contains real code and cannot be folded, and tail calls stay, together with the
  definitions they read, while a failure tail call
  (`return __stack_chk_fail() __tailcall`) is hidden only together with the check
  guarding it;
- hiding it would empty a block: an `if`, `else` or loop body never becomes empty,
  and neither does the function body;
- it belongs to lines that render together, which cannot be split: an `if` and its
  `else`, a `do` and its closing `while`, and a call and the `noreturn`, `breakpoint`,
  `trap` or `undefined` after it are shown or hidden together;
- a visible `goto` jumps to it, or it is the failure after a label that stays
  visible;
- its function is itself a runtime routine: the bodies of `__security_check_cookie`,
  `__GSHandlerCheck*`, `__stack_chk_fail`, `_guard_check_icall`, `__chkstk`,
  `_except_handler4`, `ValidateLocalCookies`, `__SEH_prolog4_GS`, `_RTC_*` and similar
  are left alone;
- its function has more statements than `boilerplate_hider.maxStatements`;
- the routine it calls is a large function of the binary (more than 1 KiB) that
  only carries a runtime routine's name; see the Limitations below.

To decide whether real code may read a value, the plugin follows the function's
structure (`if`/`else`, loops and their back edges, `switch`, `goto` and labels) and
works out which definitions of a variable can reach a visible read. When the cookie
lands in a variable such as `result` that the function later returns on one path,
`uint64_t result = __security_cookie ^ &var_68` stays, while the copy
`result_1 = result` and the check disappear. A definition that is overwritten on
every path before the read (`rax = *(fsbase + 0x28); rbx = rax; rax = foo();
bar(rax)`) does not count, so that canary load is hidden with its check. That
includes an overwrite in both branches of an `if`/`else`. When an overwrite
happens on one path only, inside a loop the read precedes, or a `goto` can jump
past it (from outside, out of a branch, or through an indirect `jump(...)`), the
definition stays. When Binary Ninja gives a `void` function the canary difference
as its return value (`return rsi - *(fsbase + 0x28)`), the canary load stays for
the same reason.

The function report gives the reason for each recognised statement that stayed
(column "Why kept"). A statement the parser cannot analyse (nested deeper than
the parser's limits) is assumed to read every variable and to overwrite none. For a
statement longer than 2 KiB the plugin asks Binary Ninja which variables it reads,
and only definitions of those variables are kept visible for it.

## Where it applies

The render layer `Boilerplate Hider` is enabled by default. To switch it off for a
view, open the view's options menu (the menu button at the right end of the view
header) and untick **Render Layers > Boilerplate Hider**. It filters:

- HLIL and pseudo-language (for example Pseudo C) bodies in linear view. The code of
  a folded check moves one indentation level up; its braces disappear with the `if`.
  By default one summary line at the top says how many statements were hidden and
  which patterns hid them (`/* Boilerplate Hider: 6 statements hidden
  (GCC_STACK_PROTECTOR) */`). The setting `boilerplate_hider.markers` can instead put
  one comment line such as `/* 2 boilerplate statements hidden (MSVC_GS) */` in
  place of each run of hidden lines (`per run`), or leave no trace at all (`off`).
  With a marker mode other than `off`, a skipped function starts with a note saying
  why.
- HLIL and pseudo-language graphs. Hidden lines are dropped (or marked per run)
  within each block; with the per-function summary the entry block starts with it.
  A block whose lines would all disappear is removed from the graph when that keeps
  the graph connected: a leaf such as the `__stack_chk_fail(); noreturn` block goes
  with the edge leading to it, and a block with a single successor is bypassed (its
  incoming edges lead to that successor). A predecessor left with one edge gets an
  unconditional edge, because its condition was hidden. The flow-graph API cannot
  delete a single node or edge, so the plugin rebuilds the node list
  (`FlowGraph.clear` and `append`) with copies of the kept blocks. The entry block,
  a block without predecessors and a block whose removal would leave a predecessor
  without any edge keep one `/* boilerplate hidden */` line instead. With markers
  `per run` no block is removed: each keeps its marker line. Graphs of an outdated
  HLIL are left unchanged.

SSA forms, MLIL, LLIL and disassembly are never changed, so they are the quickest
way to see the raw statements (or switch the layer off). The layer only uses HLIL
that already exists and never triggers analysis.

Results are cached per function (bounded by the size of the cached results) and
recomputed when the function's HLIL or the settings change. The parsed statements
of recently shown functions are cached separately, so a changed setting only re-runs
the recognizers. In the UI, a function with more than 1500 HLIL instructions is
analysed on a background thread: its lines are shown unchanged (with
`Boilerplate Hider: analysing this function...` when markers are on) until the
result is ready, and then the view is repainted. When the UI closes a file, its cached
results and queued work are dropped, and an analysis still running for it discards
its result. Without the UI (headless scripts) the analysis
runs in place. The layer reads the settings at most once per second per view, so a
changed setting shows up at the next repaint after that; scroll or click into the
view if it does not refresh by itself. If the running Binary Ninja has no
render-layer API, the plugin logs a warning and the commands below still work.

## Installation

Install via the Extension Manager (Plugins > Manage Extensions), or clone this
repository into the Binary Ninja user plugins folder.

## Commands

All of them are under **Plugins > Boilerplate Hider** and run as background tasks.
Errors (for example a function without HLIL, or a file that cannot be written) are
shown in a message box.

| Command | Effect |
|---|---|
| Plugins > Boilerplate Hider > Report Current Function | Markdown report of the current function: the enabled patterns, every hidden statement with a clickable address, pattern and role, what was recognised but kept visible and why, folded checks and hints. Says why nothing was found or why the function was skipped |
| Plugins > Boilerplate Hider > Show Cleaned HLIL | Plain-text listing of the current function's HLIL statements with the boilerplate removed (useful without the render layer). For a skipped function the header says why and what to do (for example which setting raises the statement limit); its statements are listed unchanged and in full |
| Plugins > Boilerplate Hider > Scan All Functions | Summary over every function: hidden statements per pattern, the affected functions (clickable), skipped functions with the reason, failed ones and hints. Generates HLIL where needed and can be cancelled |
| Plugins > Boilerplate Hider > Scan All Functions and Export JSON... | Runs the same scan and saves it as JSON (format `boilerplate-hider-scan`, version 2). A message box shows the file and the totals, and says if the scan was cancelled (the file is then marked `truncated`) |
| Plugins > Boilerplate Hider > Apply Runtime Prototypes... | Changes the database: gives the runtime routines `void` return types and marks the failure routines as not returning, after asking (details below) |

The JSON can be read back and validated from Python with
`boilerplate_hider.core.report.scan_from_json` (version 1 files are accepted too).

### Apply Runtime Prototypes...

Apply Runtime Prototypes... lists the functions and imports named
`__security_check_cookie`, `__report_gsfailure`, `__stack_chk_fail`,
`__stack_chk_fail_local`, `__stack_smash_handler`, `_guard_check_icall` or
`_guard_check_icall_nop` whose type keeps the boilerplate visible (a return value, or
"can return" for a failure routine). After you confirm, it sets their return type to
`void` and marks the failure routines as not returning, as one undo step.

An import or external symbol without a function object (a call through
`__imp___stack_chk_fail`, an ELF extern) is corrected through the function type of
its data variable (a pointer stays a pointer). One without a function type is not
offered, because its parameters are unknown. Changes Binary Ninja rejects are
listed. Binary Ninja then re-analyses the callers; for example MinGW's
`return void_fn(__stack_chk_fail()) __tailcall` becomes
`__stack_chk_fail(); noreturn`, which can be hidden.

## Settings

Settings live under **Boilerplate Hider** and can be set globally or per binary
(resource scope). Release 1.0.0 stored the same settings under `boilerplateHider.*`
(for example `boilerplateHider.cfg`). Each key names its old key as an alias, so
Binary Ninja applies values saved with 1.0.0 to the new keys and saves them under the
new names; the plugin also reads an old key that is still registered on its own.

| Key | Default | Meaning |
|---|---|---|
| `boilerplate_hider.msvcGs` | true | Hide MSVC `/GS` stack cookies (`MSVC_GS`) |
| `boilerplate_hider.gccStackProtector` | true | Hide the GCC/Clang stack protector (`GCC_STACK_PROTECTOR`) |
| `boilerplate_hider.cfg` | true | Hide CFG check calls (`CFG`) |
| `boilerplate_hider.chkstk` | true | Hide stack probes (`CHKSTK`) |
| `boilerplate_hider.msvcEhProlog` | false | Hide the 32-bit EH/SEH prolog helpers with `/GS` (`MSVC_EH_PROLOG`) |
| `boilerplate_hider.msvcRtc` | false | Hide the `/RTC` stack-frame checks (`MSVC_RTC`) |
| `boilerplate_hider.markers` | "per function" | How hidden lines are marked: `off`, `per run` (one comment line per run of hidden lines) or `per function` (one summary line per function) |
| `boilerplate_hider.maxStatements` | 20000 | Functions with more HLIL statements are shown unchanged and reported as skipped (100 to 200000) |

## Limitations

- Recognition relies on symbol names, or on the exact place of an unnamed routine
  next to a canary check. Binary Ninja names `__security_cookie`,
  `__security_check_cookie` and the CFG pointers from PDBs, the PE load-config
  directory, imports or signatures. A binary without any of them hides nothing.
- Names are largely taken at face value: a binary can give its own code a runtime
  name (for example a small local function called `__chkstk` or
  `_guard_check_icall`), and calls to it are then hidden. Only a function of the
  binary that is larger than 1 KiB and carries the name of a routine hidden by name
  alone (`__security_check_cookie`, the CFG checks, the stack probes, the EH/SEH
  prolog helpers and the `/RTC` checks) is not trusted: calls to it stay visible and
  the reports list it under Hints. Imports are trusted by name. When analysing
  hostile code, keep `boilerplate_hider.markers` on, check the hidden lines with
  Plugins > Boilerplate Hider > Report Current Function, or switch the layer off.
- A function whose structure is too complex to analyse within the plugin's work limit
  (for example thousands of labels in a row), or whose HLIL is nested more than 10000
  levels deep, is shown unchanged and reported as skipped.
- Only the statement shapes described above are recognised. A canary or cookie that
  the compiler mixes into other computations stays visible.
- When Binary Ninja does not know that a failure routine never returns, it merges the
  failure into the following code (`return void_fn(__stack_chk_fail()) __tailcall`).
  Nothing is hidden there until **Apply Runtime Prototypes...** fixes the type.
- The tests check the patterns against HLIL that Binary Ninja 6.0 produced for
  binaries built from the repository's own test sources with GCC 15 (Linux x86-64
  `-O2`/`-O0`/static stripped, i386, AArch64, PPC64), MinGW-w64 13 and Clang 21
  (Android AArch64, `x86_64`/`i686-pc-windows-msvc`; see `tests/fixtures/README.md`).
  The MSVC shapes (`/GS` with `__chkstk`, `__alloca_probe` and the fastcall
  `@__security_check_cookie@4`, `/guard:cf`), the macOS shape, the 32-bit EH/SEH
  helper calls (`__SEH_epilog4_GS()`, `__EH_prolog3_GS(...)`), ARM64 and ARM64EC
  MSVC code (`__os_arm64x_check_icall`, `__chkstk_arm64ec`), XFG check calls and the
  OpenBSD, PPC32, SPARC and kernel per-CPU guard shapes are covered only by
  constructed functions written in the same notation from the compilers' public
  documentation. The repository contains no HLIL of third-party binaries.
- In Binary Ninja 6.0's HLIL of 32-bit MSVC code the `___guard_check_icall_fptr`
  calls can be missing altogether, so `CFG` has nothing to hide there; the indirect
  call itself stays.
- Binary Ninja 6.0 can inline the 32-bit `__SEH_prolog4_GS` / `__SEH_epilog4_GS`
  helpers into their callers, so such a view has no helper call to hide; the inlined
  cookie computation follows the `MSVC_GS` rules (it stays where the program takes
  the address of the slot it is stored in), and the exception-handling frame setup
  stays.
- The fold, the markers and the indentation change work on the lines Binary Ninja
  hands to the render layer. The indentation step is measured from the folded `if`
  and its first line; when it cannot be measured the lines keep their indentation.

## Prior art

Boilerplate Hider is a small, independent helper, and removing stack-protector checks
from decompiled code is not a new idea. With sincere thanks, it acknowledges the
projects that took up this task before it:

- [angr](https://github.com/angr/angr) (BSD-2-Clause), from the Computer Security Lab
  at UC Santa Barbara, SEFCOM at Arizona State University and the open-source
  community. Its decompiler's optimization passes `StackCanarySimplifier` and
  `WinStackCanarySimplifier` remove stack-canary checks and MSVC `__security_cookie`
  checks from the decompiled code.
- [dewolf](https://github.com/fkie-cad/dewolf) (LGPL-2.1), a research decompiler by
  Fraunhofer FKIE that runs as a Binary Ninja plugin. Its preprocessing stage
  `remove_stack_canary` removes stack-canary checks before decompilation.

This plugin covers only a narrow part of that work: it hides lines in Binary Ninja's
HLIL views and leaves the analysis unchanged. No code from these projects is used;
this implementation follows the public documentation of MSVC `/GS`, `/guard:cf` and
stack probes, of the GCC and Clang `-fstack-protector` options, and of Binary Ninja's
render-layer API. Boilerplate Hider is not affiliated with or endorsed by the angr
project, Fraunhofer FKIE, Microsoft or Vector 35.

## Development

The plugin needs only the Python standard library (3.10 or later). The analysis lives
in `boilerplate_hider/core` and has no Binary Ninja imports. `bn_adapter.py` converts
HLIL into core statements and rewrites the lines and graphs, `plugin.py` registers
everything (and, only inside the UI, the background analysis and the file-close
notification).

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report   # core line+branch coverage, fails below 90%
```

The tests run against a stand-in `binaryninja` package in `tests/fake_binaryninja`.
`tests/test_bn_api_conformance.py` parses a local Binary Ninja installation, if one
is found, to check that the API the plugin uses exists and that the stand-in's
signatures and enum values match. It never imports that installation.

| Variable | Effect |
|---|---|
| `BN_PYTHON_DIR` | the `python` directory of a Binary Ninja installation for `tests/test_bn_api_conformance.py` (otherwise the usual install locations are tried; skipped when none is found) |
| `BOILERPLATE_HIDER_PERF` | `1` runs the wall-clock benchmarks of `tests/test_core_scale.py` on 20000-statement functions (skipped by default) |

`tests/vectors.py` and `tests/captured_vectors.py` hold the known-answer cases;
`tools/capture_vectors.py` prints new ones from a binary open in Binary Ninja (run it
from the scripting console). Capture only binaries built from sources you may
publish, such as `tests/fixtures/src`; `tests/PROVENANCE.md` records where every
vector comes from.

## License

The test data contains no third-party material: the vectors were written for this
repository or captured from binaries built from its own test sources (see
`tests/PROVENANCE.md`).

MIT, see [LICENSE](LICENSE).
