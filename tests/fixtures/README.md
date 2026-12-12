# Captured fixtures

`CAPTURED_VECTORS` in `tests/captured_vectors.py` hold the HLIL that Binary Ninja
6.0 (build 10905) produced for the functions of the binaries below, which were
compiled from this repository's own sources in `src/` (MIT, like the rest of the
repository). Only those functions are captured, never library code. The binaries
themselves are not checked in; build them again from `src/` to re-check the vectors
(for example with `tools/capture_vectors.py`). `tests/PROVENANCE.md` covers every
test data file.

| Binary | Source | Command |
|---|---|---|
| `lin64_O2` | `stackprot.c` | `gcc -O2 -fstack-protector-strong -o lin64_O2 stackprot.c` (GCC 15.2, Ubuntu) |
| `lin64_O0` | `stackprot.c` | `gcc -O0 -fstack-protector-strong -o lin64_O0 stackprot.c` |
| `lin32_O2` | `stackprot.c` | `gcc -m32 -O2 -fstack-protector-strong -o lin32_O2 stackprot.c` |
| `lin64_static_stripped` | `stackprot.c` | `gcc -O2 -fstack-protector-strong -static -s -o lin64_static_stripped stackprot.c` |
| `a64_O2` | `stackprot.c` | `aarch64-linux-gnu-gcc -O2 -fstack-protector-strong -o a64_O2 stackprot.c` (GCC 15.2) |
| `ppc64_O2` | `stackprot.c` | `powerpc64-linux-gnu-gcc -O2 -fstack-protector-strong -o ppc64_O2 stackprot.c` (GCC 15.2) |
| `mingw64.exe` | `stackprot.c` | `x86_64-w64-mingw32-gcc -O2 -fstack-protector-strong -o mingw64.exe stackprot.c` (MinGW-w64 GCC 13) |
| `android_a64.o` | `stackprot_nolibc.c` | `clang --target=aarch64-linux-android29 -O2 -fstack-protector-strong -c stackprot_nolibc.c` (Clang 21.1) |
| `msvc_x86_64.obj` | `stackprot_nolibc.c` | `clang --target=x86_64-pc-windows-msvc -O2 -fstack-protector-strong -c stackprot_nolibc.c` |
| `msvc_i686.obj` | `stackprot_nolibc.c` | `clang --target=i686-pc-windows-msvc -O2 -fstack-protector-strong -c stackprot_nolibc.c` |
| `msvc_cfg64.obj` | `cfg.c` | `clang --target=x86_64-pc-windows-msvc -O2 -Xclang -cfguard -c cfg.c` |

Notes on what the capture showed:

- GCC re-reads the canary as a stand-alone statement (`*(fsbase + 0x28)`, from
  `sub rax, fs:[0x28]`) right before the comparison, and the comparison guards the
  real `return`: the shape the guard fold handles.
- Android/bionic reads the thread pointer with `_ReadMSR(tpidr_el0)` into a variable
  and loads the canary from `*(x19 + 0x28)`.
- PPC64 calls `_00000038.plt_call.__stack_chk_fail@@GLIBC_2.4()` followed by
  `undefined`, and declares `int32_t r13`.
- MinGW's `__stack_chk_fail` has no "does not return" type, so Binary Ninja merges it
  into a tail call of the next function.
- In the stripped static binary `__stack_chk_fail` is `sub_41b740`.
- Clang's MSVC targets call `__security_check_cookie` on the failure side of an inline
  comparison and follow it with a `breakpoint`.
- With `-cfguard` the indirect call became `(*__guard_dispatch_icall_fptr)(...)`
  inside the return value: a dispatch call, reported but never hidden.
