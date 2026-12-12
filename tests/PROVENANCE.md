# Test data provenance

Every test data file in this directory was written for this repository or produced
from its own sources. All of it is covered by the repository's MIT license
(`LICENSE`). No third-party binary, no decompiled third-party code and no text from
third-party documentation is included.

| File | Origin | Notice |
|---|---|---|
| `vectors.py`, `vectors_base.py` | Constructed by hand in Binary Ninja's HLIL notation. The MSVC, macOS and other compiler shapes follow the compilers' public documentation (MSVC `/GS`, `/guard:cf`, stack probes; GCC and Clang `-fstack-protector`); the surrounding code and all names other than the runtime symbols are invented. | MIT (this repository) |
| `captured_vectors.py` | HLIL that Binary Ninja 6.0 (build 10905) showed for the functions of binaries compiled from `fixtures/src` (commands in `fixtures/README.md`). Only those functions are captured, never library code; the binaries are not checked in. | MIT (this repository) |
| `fixtures/src/*.c` | Small C sources written for this repository. | MIT (this repository) |
| `hlil_builder.py`, `fake_binaryninja/` | Test helpers and a stand-in for the `binaryninja` API, written for this repository from the public API documentation. | MIT (this repository) |
| Other test modules | Inputs are built in the tests themselves (seeded random data, synthetic statements). | MIT (this repository) |

Runtime symbol names such as `__security_check_cookie` or `__stack_chk_fail` appear
because the plugin has to recognise them; they are names only.

Release 1.0.0 also carried HLIL that Binary Ninja showed for functions of Windows 11
system files, and the stack-protector example of Binary Ninja's documentation. That
material was removed because its licensing could not be confirmed; the constructed
vectors above replace it.

Adding vectors: capture only binaries built from sources that may be published under
the MIT license (for example `fixtures/src`), record the source and the compiler
command in `fixtures/README.md`, and keep each file under 64 KiB.
