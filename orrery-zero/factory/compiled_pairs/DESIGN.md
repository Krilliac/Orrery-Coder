# Compiled pairs: source to assembly, and compiler error to fix

Status: **prototype, not executed at scale.** Nothing here has run on Google Cloud and no money was spent on it. Numbers marked
*measured* come from the local prototype in this directory (39 units, one machine); *assumed* means arithmetic from stated
inputs; *UNVERIFIED* means nobody has checked it. The prototype never executes a compiled output, never links, and never touches
the network.

Contents: [1 Goal](#1-goal) - [2 Document format](#2-document-format) - [3 Unit selection](#3-unit-selection) -
[4 Compile matrix and noise stripping](#4-compile-matrix-and-noise-stripping) - [5 Mutation catalogue](#5-mutation-catalogue-error-fix-pairs) -
[6 Sandboxing](#6-sandboxing-compile-only-never-execute) - [7 Decontamination](#7-decontamination) - [8 Dedup](#8-dedup) -
[9 Licence and provenance](#9-licence-and-provenance) - [10 Target mix](#10-target-mix-size) - [11 Compute plan and cost](#11-compute-plan-and-cost) -
[12 Prototype results](#12-prototype-results-measured) - [13 Risks](#13-risks) - [14 Not done / unverified](#14-not-done-and-unverified)

## 1. Goal

Two families from one compile farm, for the Stage 2 mix (`docs/STAGE2_PLAN.md` section 3):

* **pair**: a source file next to the assembly gcc, clang and rustc produce for it at `-O0`, `-O2` and `-Os`, for x86-64 and AArch64.
  The model learns what code compiles to (and, in the reverse direction, what assembly was probably written as).
* **fix**: a source file that compiles, a small realistic mutation that makes it fail, the compiler's exact diagnostic, and the
  original. The model learns to read diagnostics and repair code.

Owner decision 2026-12-11 ("yes on both") added the pair family and an assembly language to Stage 2; the fix family was proposed
in the same message as "later, from the same farm".

## 2. Document format

The format is the `repo_4k` family's record layout, written by `import_external/repo_docs.py`; `docbuilder.py` imports that
module's constants and `_seg` helper, and a test (`test_layout_matches_repo_docs_record_for_record`) compares the two builders
segment for segment. The layout is **not** the pretraining file format (`<|file_sep|>{path}\n{code}`).

Why: token id 15 `<|file_sep|>` is the document start. `build_midtrain_shards.encode_documents` writes `[15] + segments + [EOS]`
and `--doc-shuffle` splits on 15. A document that carried its own 15 per part would be cut into pieces and the intra-document
attention mask would restart inside it. So each document has **one** opener: the id-14 `<|repo_name|>` segment (as every repo_4k
document does), never a second 15, and the encoder adds the single 15. Parts are `--- FILE: <path> ---` headers inside one
document. A test runs a pair document through `encode_documents` and asserts one 15, one 14, one EOS, and a loss mask that is zero
on the framing. `docbuilder.build_doc` refuses any part that contains `<|file_sep|>`, `<|repo_name|>` or a line that looks like a
`--- FILE:` header, so a source file cannot forge a boundary.

Record: `{"segments": [...], "meta": {...}}`.

```
<|file_sep|>(added by the encoder)  <|repo_name|>(id 14, unsupervised)
owner/repo                                              (unsupervised)
--- FILE: src/a.c ---                                   (pair: unsupervised; asm_to_source: supervised)
<source, CRLF to LF, outer whitespace stripped>
--- FILE: src/a.c.x86_64.gcc.O2.s ---                   (supervised in source_to_asm)
<cleaned assembly>
--- FILE: src/a.c.aarch64.clang.O2.s ---
...
```

* **pair, `source_to_asm`**: the source (unsupervised, it is already in the corpus; training on it again would only memorise
  it), then up to 4 assembly variants chosen in a fixed priority until the 4,096-token budget (repo_4k's) is reached. A variant
  that does not fit is dropped, a part is never truncated, and a document in which not even the first variant fits is not emitted.
* **pair, `asm_to_source`**: one assembly variant first (unsupervised), the source last (supervised). This is the
  decompilation direction. It is a separate, shorter document, about one in three of the pair documents.
* **fix**: `<path>.broken` (unsupervised), `<path>.<compiler>.diag.txt` (supervised), then `<path>` (the original, supervised).
* Path scheme for variants: `<src path>.<arch>.<compiler>.<opt>.s`, arch in `x86_64|aarch64`, compiler in `gcc|clang|rustc`.
* Tokens: `doc_tokens` = 3 framing tokens (15, 14, EOS) plus the tokenizer's count of every segment, as repo_docs counts.
  The prototype counts with `tok32k_ml_v2` (`D:/OrreryData/tok32k_ml_v2`), literal encoding, no special-token matching.
* `meta` carries `kind`, `direction`, `lang`, `variants` or `mutation`/`compiler`/`mutation_line`, `tokens`, and the provenance
  fields in section 9. `meta` is not tokenised.

## 3. Unit selection

A unit is one source file that has to compile alone. Selection is static and runs **before** any compiler starts
(`units.py`):

* Size 150 B to 32 KiB (the prototype used 400 B to 9,000 B so that source plus assembly fits one 4K document), at most 1,200 lines,
  at least one function.
* **C and C++**: the checks run on the text **after translation phases 1-3** (backslash-newline joined, comments replaced by a space, the `%:` digraph
  read as `#`), so `#/**/include` and `%:include` are seen as `#include`. Trigraphs are **not** mapped (gcc and clang in gnu modes
  ignore them, so mapping would make the filter read a different file than the compiler); any `??` followed by one of `=/'()!<>-` rejects the
  unit, and **any backslash-newline anywhere rejects the unit** (a multi-line `#define` included; accepted yield cost). Include targets are
  also checked on the raw and the splice-joined text with comments NOT stripped: only `<name>` with a stubbed name passes, no quoted or
  path target anywhere. Every `#include` must be a literal `<name>` that is a header we stub (`stubs/`: stddef, stdint, stdbool, stdarg,
  limits, float, errno, assert, ctype, string, stdlib, stdio, math, time, inttypes, setjmp, signal, plus `cstdio`-style wrappers).
  Rejected: `"local.h"`, computed includes, any path in an `<...>` include (`/`, `\`, `..`), any directive other than the
  plain preprocessing ones (`#include_next`, `#import`, `#embed`, ...), `__has_include`, `__has_include_next`, `__has_embed`,
  `_Pragma`, `#pragma GCC dependency` / `include_alias`, inline `asm`, `.incbin`. Strictest-simple rules on top, accepting the yield
  cost: any C++ raw-string prefix (`R"`, `u8R"`, `uR"`, `UR"`, `LR"`), any backslash-newline inside a directive line (so multi-line
  `#define` is rejected), and the directive allowlist is also run on the splice-joined unstripped text and on the unstripped text.
* **Rust**: std/core/alloc only. The identifiers `include_str`, `include_bytes`, `include`, `env`, `option_env`, `asm`,
  `global_asm`, `concat_idents`, `compile_error`, `proc_macro` and `cfg_attr` are banned **anywhere in the text** (so a rename such as
  `use std::include_str as s`, a `macro_rules!` that passes the name through, and `std::env!` all fail; so does `std::env::args`,
  accepted as a yield cost). Attributes containing `feature`, `path`, `link`, `link_name`, `global_allocator` or `panic_handler`,
  every `mod name;` form (`pub`, `pub(crate)`, after an attribute), `extern crate`, `use` of any other crate, non-std `derive`
  and `crate::` / `super::` paths are rejected. Attributes are an **allowlist** (`derive inline cfg allow warn deny must_use repr test doc ...`;
  crate-level `#![...]` only `allow warn deny forbid doc`), with `#` + comment before `[`, any `$` inside an attribute and the `:meta` macro
  fragment rejected.
  The whole filter is applied again to **every mutant** before it is compiled.
* **Header stubbing.** The prototype compiles with `-nostdinc -isystem stubs/`: declaration-only headers with LP64 types taken
  from the compiler's predefined macros (`__SIZE_TYPE__`, `__INT32_TYPE__`...). It makes the AArch64 cross target work with no
  sysroot and keeps host paths unreachable. It is a deliberately small tier: a call to a function the stub does not declare is a
  compile error and the unit is counted `compile_fail`. **Production should use the container image's real sysroots instead**
  (glibc headers for x86-64, `libc6-dev-arm64-cross` for AArch64, libstdc++ headers for C++), read-only inside the image; that is
  the main lever on yield (section 12). Stubs remain the fallback tier.
* **Timeouts**: C 20 s, C++ 30 s, Rust 60 s wall per compiler process, CPU limit wall+5 s, so a hung compile costs one slot for
  one minute at most.
* **Not selected on purpose**: files with a path in a compiler's own test suite (`src/test/`, `tests/ui`, `test/CodeGen`): they
  hold `CHECK:` lines and deliberately odd code, and the prototype did pick one (`autovectorize-f32x4.rs`). A path blocklist for
  them belongs in the production selector (not built).

## 4. Compile matrix and noise stripping

| language | compilers | targets | opt levels | emitted |
|---|---|---|---|---|
| C | gcc, clang | x86_64 (both), aarch64 (clang here; gcc via `gcc-aarch64-linux-gnu` in production) | O0, O2, Os | `-S` |
| C++ | g++, clang++ | same, `-fno-exceptions -fno-rtti` (no libstdc++ in the prototype) | same | `-S` |
| Rust | rustc | x86_64 now; aarch64 needs the target's std (`rustup target add`, not done) | opt-level 0, 2, s | `--emit asm` |

Common flags: `-fno-asynchronous-unwind-tables -fno-stack-protector -fno-ident -fcf-protection=none` (x86 only);
`-Werror=implicit-function-declaration -Werror=implicit-int -Werror=int-conversion -Werror=incompatible-pointer-types
-Werror=return-type` for C so that gcc 13 and gcc 14 agree on what "compiles" means. Rust: `--cap-lints allow`, `debuginfo=0`,
`codegen-units=1`, edition 2021, `bin` crate type when the file has `fn main`, else `lib`; on nightly, legacy symbol mangling
(`-Z unstable-options -C symbol-mangling-version=legacy`) because this nightly defaults to v0.

`noise.py` (pure, tested) turns raw compiler output into the training text:

* removed: `.cfi_*`, `.file`, `.loc`, `.ident`, `.section`, `.text`, `.globl`, `.type`, `.size`, `.p2align`, `.addrsig*`, `.seh_*`
  and similar plumbing; whole-line comments (`#APP`, `# %bb.0:`, `// %bb.0:`); trailing compiler comments on instruction lines;
  local labels nothing refers to (`.LFB0`, `.LFE0`, `.Lfunc_end0`, `.Ltmp3`); the `.Lanon.<32-hex>.` run hash; blank runs.
* kept: instructions, function labels, **jump-target labels**, and the data directives that carry bytes (`.string`, `.asciz`,
  `.quad`, `.zero` ...) together with their `.LC0` style labels, so string literals stay visible. An unknown directive is kept.
* demangled: Rust legacy (`_ZN...17h<hash>E`, hash dropped) and Rust v0 simple paths (`_RNvNtCs..._4core9panicking5panic`) in
  pure Python; Itanium C++ names through `c++filt` run inside the sandbox (the farm records a map; unknown names stay mangled).
  Demangling is the last step because decoded Rust names contain `:` and would otherwise be read as labels.
* Dropped as `empty`: a variant with fewer than 3 instructions after cleaning (dead code removed at `-O2`); identical assembly
  from two variants is kept once.
* Measured on the prototype: 66,814 raw lines became 48,431 (-27.5 %). The rest is real code.

## 5. Mutation catalogue (error-fix pairs)

`mutations.py`: pure, seeded, one edit per mutant, never inside a comment, string or char literal, never in a preprocessor line
(except the two include/use removals). A mutant is a candidate; **it is kept only if the farm confirms the original compiles with
that compiler and the mutant fails with at least one `error` and at most 3** (a mutation that "compiles anyway" is dropped and
counted: 4 of 17 missing-semicolon and 3 of 6 missing-include candidates in the prototype).

| kind | C | Rust |
|---|---|---|
| `missing_semicolon` | remove the `;` of a single-statement line (not `for(;;)`, not a struct end) | same (a trailing `expr;` often still compiles; the farm drops those) |
| `undeclared_ident` / `undeclared_var` | rename one later use of a local to a transposed-letter name that is not an identifier in the file | same, `let` bindings |
| `pointer_int_mismatch` | `int n = e;` becomes `char *n = e;` | |
| `wrong_type` | | `let x: u32 = e;` becomes `let x: &str = e;`, or `-> u32` becomes `-> String` |
| `missing_include` / `missing_use` | delete one `#include <...>` | delete one `use std::...;` |
| `index_type` | `a[i]` becomes `a[i * 1.5]` (float subscript) | `v[i]` becomes `v[i as i32]` (E0277, cannot index by `i32`) |
| `too_few_args` | drop the last argument of a call to a function defined in the same file | |
| `unbalanced_paren` | drop the `)` of an `if`/`while` condition | |
| `misspelled_keyword` | `return`->`retrun`, `while`->`whlie`, `struct`->`strcut`, ... | |
| `use_after_move` | | insert `let _moved_x = x;` after the owning `let x = String/Vec...;` when `x` is used later (E0382) |
| `drop_mut` | | `let mut x` becomes `let x`, or `&mut T` becomes `&T` in a signature (E0596, E0384) |
| `shared_then_mut_borrow` | | wrap a `x.push(..)`-style statement in `let _held = &x; ... let _ = _held;` (E0502) |

**Off-by-one is deliberately not here.** `a[i]` to `a[i + 1]` compiles; it has no diagnostic, and showing it would need
execution or a sanitizer, which this family never does. The index-type kinds are its compile-time relatives.

The diagnostic is the compiler's stderr, unchanged except: ANSI colour removed, every absolute path to a source file reduced to
its basename (no host or sandbox path reaches a document), capped at 40 lines / 4,000 characters with a visible truncation line.
Warnings that precede the error are kept; they are part of what a developer sees. Which compiler's diagnostic goes into a
document is chosen by a hash of (unit, mutation, compiler), among the compilers that failed; a mutant that only one compiler
rejects gets that compiler's text.

## 6. Sandboxing: compile only, NEVER execute

Compilers run on untrusted code. `unshare -r` alone is not a boundary (the mapped root bypasses file modes), so the farm uses
**bubblewrap** and fails closed. Rules (`farm.py`; `sandbox_prefix` is tested without bwrap, `check_isolation` is tested with a
faked bwrap):

1. **Never run a build output.** Products are `.s` text and `.rmeta`. No link step, no `a.out`, no sanitizer run, no
   `cargo`/`build.rs`/proc macro (rejected statically). The farm has no code path that executes anything it produced.
2. **Static filter first** (section 3), applied to every original **and every mutant**: nothing that can read a file we did not
   choose gets to a compiler.
3. **Every process that touches a unit runs in bwrap, including `c++filt`**: `--unshare-all` (user, pid, ipc, uts, cgroup and
   network namespaces), `--die-with-parent --new-session --cap-drop ALL --clearenv`. The filesystem it sees is exactly: `/usr`
   read-only (the toolchain; `/bin /lib /lib64 /sbin` are symlinks into it), `/stubs` read-only, `/in` (the one source file)
   read-only, `/out` (a fresh empty host directory, the only writable place that outlives the process; a tmpfs would vanish with the
   process), a private `/tmp` tmpfs, `/dev`, and for Rust the rustc sysroot read-only at `/opt/rust`. **No `/home`, `/mnt`,
   `/run` (so no WSL interop socket and no Windows drive), `/root`, `/etc`, `/var`, and no `/proc`** (its `mountinfo` listed the host
   path of the rustup sysroot and the repository). The hostname is `sandbox` (`--hostname`). Without `/proc`, ld.so cannot resolve rustc's
   `$ORIGIN` rpath, so Rust gets `LD_LIBRARY_PATH=/opt/rust/lib` and `--sysroot /opt/rust`, and `--remap-path-prefix /opt/rust=/rustc`. Inside: `prlimit` (CPU, address space,
   64 MiB files, 256 open files, 512 processes, no core) and `timeout -k 2`.
4. **`check_isolation` fails closed**: bwrap missing is an error ("refusing to compile untrusted sources without a filesystem
   sandbox"); it then runs a probe inside the sandbox that asserts `/home /mnt /run /root /etc/passwd /var /media /srv` do not exist
   and that only `lo` is present, and refuses to start otherwise. WSL's binfmt `WSLInterop` entry is a kernel-wide setting that
   stays visible under `/proc`; it is inert here because executing a Windows binary needs a Windows file (no `/mnt`) and the
   `/run/WSL` socket (no `/run`), neither of which exists inside. That reasoning is the design, not a measurement (section 14).
5. **No host path can reach an output.** Compilers see `/in/<name>` and write `/out/...`; `-ffile-prefix-map=/in=.` (gcc, clang)
   and `--remap-path-prefix /in=.` (rustc) remove even that; diagnostics are scrubbed of absolute paths of any extension, with
   spaces allowed (`noise.clean_diagnostic`); and every document, part, repo name and path is scanned by
   `docbuilder.host_leak`, which **drops the whole document** on `/home/ /Users/ /mnt/ /tmp/ /root/ /run/WSL ~/.rustup ~/.cargo`,
   a Windows drive path, a path segment equal to a runtime account name (read from `USER`/`USERNAME`/`LOGNAME` and the
   password database when the process starts, never hardcoded) or a secret pattern (private-key header, AWS/GitHub/OpenAI/Slack/
   Google/Hugging Face token shapes). A source that merely mentions `/tmp/` is dropped too; that is the price of a zero-tolerance
   rule, and the drop count is reported.
6. **Memory**: per-process address-space caps (C 2 GiB, C++ 3 GiB, Rust 4 GiB); the worker count is capped so that
   workers x the largest cap is at most 12 GiB (`max_workers`: 3 workers). If rustc cannot start under a 4 GiB address-space cap
   the remedy is fewer workers, not a bigger cap (not yet observed either way).
7. **One unit never aborts the farm**: every unit, including its `c++filt` call, runs inside `try/except`; a failure becomes a
   `farm_error:<Type>` rejection for that unit.
8. **Production sandbox** (not built as an image): the SAME bubblewrap sandbox on the Debian VM, not docker (docker would put
   `/etc` and `/proc` back). `farm.py` is run on the VM as an unprivileged user with `bwrap`, `python3`, the compilers and
   `systemd` installed from the base image; the `check_isolation` gate (no host dirs, empty `/usr/lib/wsl`, no `/proc`, hostname
   `sandbox`, loopback only, seccomp active) must pass at start or the run aborts. The VM has no service-account scopes beyond
   reading the input prefix and writing the output prefix, plus an egress deny rule. Credentials never enter the sandbox; the
   input is a JSONL of source text only. The VM needs unprivileged user namespaces enabled (Debian 12 default: `kernel.unprivileged_userns_clone=1`; verify at
   start-up, the gate reports it).
9. **Seccomp** (`bpf_filter.py`, pure Python classic BPF handed to `bwrap --seccomp`): denies `bpf`, `userfaultfd`, `keyctl`,
   `add_key`, `request_key`, `perf_event_open`, `io_uring_*`, `ptrace`, `mount`, `umount2`, `pivot_root`, `unshare`, `setns`,
   `chroot`, `kexec_*`, `reboot`, `swapon/off`, the new mount API, `clone` with any `CLONE_NEW*` flag, and `clone3` (ENOSYS, libc
   falls back to `clone`); a foreign architecture is killed. No libseccomp dependency. `check_isolation` proves it is live:
   `unshare -U true` fails inside the filtered sandbox and succeeds in a control sandbox without it.
10. **Bounded output and memory**: compiler stdout/stderr are read through bounded buffers (256 KiB kept, a process printing more
   than 64 MiB is killed), `-fmax-errors=20` / `-ferror-limit=20`, assembly over 4 MB is skipped, at most `2 x workers` units are in
   flight and each result is written as it completes, `SOURCE_DATE_EPOCH=0`, and `__DATE__`/`__TIME__`/`__TIMESTAMP__` are rejected.
   `-w` is deliberately NOT passed: it would also silence the `-Werror=` diagnostics that `C_STRICT` relies on. Optional
   `--memory-max 8G` re-executes under `systemd-run --user --scope -p MemoryMax=` and warns when that is unavailable.

What is still missing: a measurement that the sandbox and seccomp filter work on the target host (Ubuntu 24.04 can restrict
unprivileged user namespaces through AppArmor; bwrap then needs a profile or a sysctl change).

## 7. Decontamination

The same `blocked_hits = 0` proof as every other family. Two layers:

1. **Unit gate, before compiling** (saves compile time): the source is checked by the import gate's `DeconSuite` (15-gram, strict
   AST families, blocked function names, 13-gram index over every language, token-AST hash) against the **eval freeze**
   (`import_state_*/eval_freeze.json`, 24 suites). The prototype reuses only `decon.ngram_hashes` (13-gram) against humaneval,
   mbpp, cruxeval and multipl_e (721,831 n-grams): 0 of 534+278+150 scanned files blocked. That is a stand-in, not the proof.
2. **Document audit, after building**: the built shards go through `audit_pretrain_decontam.py` (decodes every document and
   checks it against the eval fingerprint index), which writes `blocked_hits == 0` only if no document hits; the proof file
   records the eval sources checked. This covers what the unit gate cannot: generated assembly and the mutated source. Assembly
   cannot contain an eval problem's text (it has no comments or identifiers beyond symbols and strings), but **string literals
   and symbol names are in the assembly**, and the mutated source is a near-copy of a gated unit, so the audit runs on the final
   documents rather than assuming.
3. The fix family's mutated source is derived from a gated unit; a mutant is dropped if the audit hits it even when the original
   did not (a mutation can in principle create a hit; not seen).
4. The prototype blocklist gap noted in section 3 (compiler test suites) also helps here: those files are the most likely to
   resemble evaluation snippets.
5. **Held-out repositories are excluded.** `select_units` reads the **train** side of the repo split
   (`split_ml_v4/gen-*/train/{c,cpp,rust}.jsonl`) and drops every row whose canonical repository (`dedup.canon_repo`, the v4
   split's own function) is in `v4idx/heldout_repos.json`; the list is required, and an absent or empty list stops the run.
   The earlier prototype run read `heldout_*.jsonl` instead (rows that are by definition held out); that was wrong for anything
   but a throwaway and its results are superseded (section 12). Documents are tagged `meta.split`: the prototype writes
   `"prototype_train"`, and `docbuilder.to_shard_segments` raises `ShardRefused` for anything but `"train"`, so prototype output
   cannot reach `build_midtrain_shards`. The gate is enforced on the real paths too: `build_midtrain_shards._read_jsonl` and
   `prepare_stage2_annealing.row_to_segments` refuse any row with `meta.source == "compiled_pairs"` and `meta.split != "train"` (tests in
   `test_compiled_pairs_farm.py`).

## 8. Dedup

* **Source**: K2-style key (`docbuilder.source_key`: sha1 of the whitespace-collapsed text) inside the run, and the gate's
  existing v4 index (`dedup.py`, `dedup_sha1.bin`) against the corpus, in order to drop near-duplicates of sources already in the mix
  (a unit here is by construction already in the corpus, so exact K1/K2 matches against v4 are *expected*, not a reason to drop;
  they are only used to avoid two copies of the same file *inside this family*). MinHash (`minhash.py`, the gate's LSH index) at
  the gate's near-dup threshold collapses forks and vendored copies, which are the main duplicate source for C.
* **Assembly**: identical cleaned assembly between two variants of one unit is kept once (`asm_dups_dropped`: 1 in the prototype).
  `-O2` and `-Os` are frequently identical for small functions.
* **Caps**: at most 2 fix documents per kind per unit, at most 6 per unit, at most 500 documents per repo (the gate's repo cap
  logic, `caps.py`), so one library with 3,000 near-identical files cannot dominate.
* **Fix**: key = (source key, mutation kind, line). Prototype: 0 duplicates.
* **Common-boilerplate collapse**: leaf functions such as `main` stubs repeat across thousands of repositories; the
  per-function assembly body hash (`docbuilder.body_key`) is counted and a body that already appears in 20 documents is not
  allowed into more (planned, not built).

## 9. Licence and provenance

Licence inherits from the source file, and the document keeps it. The training corpus rows carry only a **class**
(`license: "permissive"`), not an SPDX id (measured on the heldout rows; `license_spdx` is absent). So:

* `meta` keeps `src_repo`, `src_path`, `src_sha1` (the blob hash of the source, from the corpus row), `src_license` (class),
  `src_license_spdx` (null when unknown), `src_dataset`. The `<|repo_name|>` line of the document text is the repository, and the
  source part keeps the file's own comments, including its copyright and licence header, byte for byte after normalisation. The
  assembly and diagnostics are mechanical transformations of that source and are published under the same terms.
* Only `permissive` rows are used (non-permissive rows were counted and skipped: 0 in the prototype input). For attribution
  licences (MIT, BSD, Apache-2.0) the documents feed the existing notices step (`import_external/notices.py`: per-source notice,
  CREDITS.json, per-file attribution); the family must register as a source there. A SPDX id is **not recoverable** from the
  current rows; the production selector should read it from the Stack v3 fresh output, which has per-file licences
  (`stage2_fresh_data.md`), instead of the v4 shards.
* A stub header is ours (written for this work), not a copy of glibc; the compiler's own runtime strings are not in the output.
  The rustc/gcc/clang diagnostics are tool output, not source; GPL-licensed compilers do not impart their licence on their output.
  UNVERIFIED against counsel; flagged in the risks.

## 10. Target mix size

Per-document numbers are measured (prototype, `tok32k_ml_v2`); the rest is arithmetic.

| quantity | value | basis |
|---|---|---|
| pair `source_to_asm` | 3,058 tokens average, max 4,090 | measured, 13 docs |
| pair `asm_to_source` | 1,360 average | measured, 13 docs |
| fix | 1,542 average, max 3,661 | measured, 75 docs |
| pair documents per compiled unit | 1.4 (26 docs from 19 units; 17 candidate documents did not fit the budget) | measured |
| fix documents per compiled unit | 3.9 uncapped (75 from 19) | measured; cap 2 per kind and 6 per unit in production |

Target: **about 200 M tokens** for the family, **about 3.5 % of the 5.5 B-token anneal** (weight 0.03 to 0.04; about 1.3 % of the
15 B-token shape in `stage2-fresh-data`), read at most about once. Split: pair 100 M (about 45,000 documents), fix 100 M (about
65,000 documents at the 6-per-unit cap). A family this small is the point: it teaches a format and a skill, it is not bulk code, and
the other families already hold 3.9 B tokens. Weight and size are **not final**: like the fresh family, they are fixed only after
the farm reports real counts (STAGE2_PLAN 3.3 rule 2).

Units needed (assumed): 45,000 pair documents / 1.4 = 32,000 compiled units. At the measured unit-to-compiled rate (C 7/11, Rust
12/20, about 0.6) that is 55,000 units *selected* (40,000 C-family, 15,000 Rust), a small fraction of what exists (below).

Supply check, all **assumed / UNVERIFIED**: the prefilter kept 65.5 M files (measured, `gcp_full_gate.md`); the C/C++/Rust share
is not in the docs; a typical GitHub-derived mix is 8 % C+C++ and under 1 % Rust, which gives about 5 M C-family and 0.5 M Rust files.
Static selection kept 4 % of `.c` files (11 of 278) and 13 % of Rust files (20 of 150) with the stub tier (measured); with real
sysroots and local-include handling expect several times more. Even at the stub tier that is about 200,000 C and 65,000 Rust
units before dedup, so supply is not the limit; the farm is sampled, not exhaustive. The per-language counts are in the prefilter's
`stats.jsonl` in the bucket and should be read before sizing (one `gcloud storage cat`).

## 11. Compute plan and cost

**No VM has been launched.** Nothing below is a quote.

*Budget used so far*: not recorded anywhere in the repository. The memory notes give only the promo budget ($300, project
`project-62cc8508-...`, budget alerts at $50, $150, $280 of actual spend, credits expire about 2027-03-10) and what has run: the
prefilter VM (8,192 shards, finished 2026-12-10 16:51Z, cost not written down) and a 16-vCPU benchmark VM. The planned, not yet
spent, items in the docs are the full data gate (about $25 to $40, `gcp_full_gate.md` section 4) and the quality-benchmark VM
(about $5.5 to $22, `ops/gcp/README.md`). **Actual spend to date is UNVERIFIED: read the billing console or the budget alert mail before
launching.** For planning, treat $100 as consumed or committed (prefilter + planned gate + benchmark, rounded up), leaving about $200.

*Quota*: `CPUS_ALL_REGIONS` is 32 and Google denied an increase; the gate takes 16 and the benchmark VM 16. The farm therefore
**cannot run at the same time as both**: schedule it after the Phase A gate VM is deleted (16 vCPU free). `PREEMPTIBLE_CPUS` is 0, so
spot may draw on regular quota (`gcp_full_gate.md` says unverified); plan on-demand and treat spot as upside.

*Machine*: one `n2-standard-16` (16 vCPU, 64 GB) at about $0.78/h on-demand (the figure `ops/gcp/README.md` uses, itself marked
UNVERIFIED), a 200 GB `pd-balanced` disk, the farm image (gcc, clang, `gcc-aarch64-linux-gnu`, `libc6-dev-arm64-cross`, rustc with
both targets, binutils) pulled from Artifact Registry or built on the VM. Each compiler process is address-space capped (C 2, C++ 3, Rust 4 GiB), and `farm.py` limits workers x 4 GiB to
`--max-total-as-gib` (default 12, so 3 workers). On the 64 GB VM pass `--max-total-as-gib 56 --workers 14`; the default local run uses 1 worker.

*Compile time*: measured on this machine, small files: C 0.06 s per compile (99 compiles, 5.9 s summed), Rust 0.07 s (60 compiles,
4.0 s summed). Planning values with a 2.5x margin for 4x larger files and hyperthreads: C 0.15 s, Rust 0.5 s.

| item | arithmetic | result |
|---|---|---|
| C-family units | 40,000 x (9 emit + 16 syntax checks = 25 compiles) x 0.15 s | 150,000 s |
| Rust units | 15,000 x (3 emit + 8 checks = 11) x 0.5 s | 82,500 s |
| total CPU | 232,500 s | 65 core-hours, 129 vCPU-hours (hyperthreads count as half) |
| wall on 16 vCPU at 90 % use | 129 / 16 / 0.9 | about 9 h |
| VM | 9 h x $0.78 | about $7 |
| with a 2x contingency for slower compiles, retries, re-runs | | **about $15** |
| disk (200 GB x 2 days), GCS reads/writes of about 30 GB, same region | | about $1 to $3 |
| image build / pull, a dry run of 500 units first | 1 h | about $1 |
| **Total** | | **about $15 to $25; hard stop at $40** |

That is 5 to 8 % of the $300 and about 10 % of the roughly $200 left under the planning assumption. Hard stops: `max-run-duration`
of 14 h on the VM, a fixed VM count of 1, `poweroff` on completion, the three budget alerts, and a farm that writes its results in
batches so a stop loses at most one batch. Nothing here needs a GPU. Input: the C/C++/Rust rows only (read from the prefilter
output or from the gate's family, then sampled), not the 56 GB prefilter.

## 12. Prototype results (measured)

Scratch only (`prototype.py --scratch <dir>`), never committed. Run under the bwrap sandbox (section 6), 2 workers, **train-side** rows
(`split_ml_v4/gen-*/train/{c,rust}.jsonl`) with 5,966 held-out repositories excluded, permissive only, 13-gram decon against four
suites (stand-in for the 24-suite freeze), exact dedup. No C++ unit was run (`--n-cpp 0`); the first, weaker run had C++ at 0 of 8
because the stub tier has no libstdc++. Tooling: gcc 13.3, clang 18.1, rustc 1.94 nightly, all in WSL2 Ubuntu 24.04 with bubblewrap
0.9.0 (installed by the owner). Only clang compiled for AArch64; no cross gcc or AArch64 Rust std is installed.

* Scanned 76,366 `.c` and 132,329 `.rs` rows; selected **40 C and 20 Rust** (the targets). Biggest rejections for Rust: size, sibling-module
  paths, banned constructs, external crates; for C: local includes, size, unstubbed headers.
* Units with at least one compiled variant: **C 26 of 40, Rust 16 of 20**.
* Variant compile success: **276 of 420 (65.7 %)**: C 228 of 360 (gcc x86-64 78/120, clang x86-64 75/120, clang AArch64 75/120), Rust 48 of 60.
  rustc started and compiled under the 4 GiB address-space cap.
* Documents: **218** (43 `source_to_asm`, 30 `asm_to_source`, 145 fix). Average **1,548 tokens** per document (`tok32k_ml_v2`, literal
  special-token counting): `source_to_asm` 2,500, `asm_to_source` 1,629, fix 1,248; none over 4,096 tokens.
* Drops: 0 documents for a host path or secret, 1 for a 13-gram decon hit (a run of `.zero` assembly lines matched an eval n-gram), 12
  identical-assembly variants, 14 fix documents over the token budget, 14 mutants with more than 3 errors, 10 mutants that
  compiled anyway.
* `blocked_hits` on the final documents: 0 (stand-in index). Case-insensitive counts of the host temp-dir prefix of the farm, the home and mount roots, and the
  runtime account name across `documents.jsonl` and `results.jsonl`: 0 in all eight.
* Noise stripping: 128,988 raw assembly lines became 97,580 (-24 %).
* Sandbox probes inside bwrap: `/etc/hostname`, `/mnt/c`, `/run/WSL`, `/home` absent; `cmd.exe` by absolute path and by name fail
  with "No such file"; `/proc/sys/fs/binfmt_misc/WSLInterop` is not visible; writes to `/usr` and `/in` fail read-only; a unit
  with `include_str!("/etc/hostname")` pushed straight to rustc inside the sandbox cannot read the file.
* Not re-run since the third filter pass or since `/proc` was removed from the sandbox (section 6); both only reject more units or hide more of
  the host. After that change a compile smoke test inside the sandbox succeeded for gcc, clang AArch64, g++ and rustc (lib, asm and metadata),
  `hostname` printed `sandbox`, and `/proc` does not exist.

## 13. Risks

| risk | effect | mitigation |
|---|---|---|
| Compiler exploit or resource bomb in a source file | host compromise, VM stall | static filter, namespaces, rlimits, no network, container, no execution; the VM holds no credentials beyond the bucket |
| Compile-time file read (`#embed`, `include_str!`, `.incbin`) leaking host files into assembly | secret in a document | rejected statically; documents scanned for host paths and secrets before shards |
| Stub or sysroot mismatch (glibc type widths, `time_t`) | asm that does not match what a developer sees | LP64 from compiler macros; production uses real sysroots |
| `-nostdinc` hides real-world headers, bias toward tiny self-contained files | the pair family over-represents leaf functions and exercises, under-represents systems code | real sysroots, measure the selected set's size and domain distribution against the C corpus |
| The model learns compiler idiosyncrasy of old versions | stale idioms | pin and record compiler versions in `meta`; add a newer gcc/clang in production; do not claim recency |
| Diagnostics leak the answer (rustc `help:` suggestions) | fix task is easier than real use | accepted for v1; a variant with `help:` blocks removed is a cheap option |
| Mutants are not what people actually write | skill transfers poorly | mutations are small, local, and drawn from common mistakes; error kinds are logged for rebalance; real commit-fix pairs are the later complement |
| Single-error assumption | real builds show cascades | cap at 3 errors; keep the cascade as the diagnostic, which is what a compiler prints |
| Assembly is long and low in entropy | 4K context spent on `mov` runs | the `-O0` variant is capped per document, `-O2`/`-Os` preferred when the budget is tight, `asm_to_source` shortens the doc |
| Eval contamination via strings in assembly | benchmark answer in a `.string` | unit gate plus the post-build audit (section 7) |
| Licence of derived text | attribution and share-alike obligations | permissive rows only; notices step; SPDX id is missing from the v4 rows, so counsel review is recommended before release (UNVERIFIED) |
| Quota: `CPUS_ALL_REGIONS` 32 | cannot overlap the gate | schedule after the gate VM is deleted |
| Spend unknown | could exceed credit | check the console first; hard stop at $40; three alerts |
| The 1B model is small (968,973,331 parameters) | assembly is a new language and may displace capacity | keep the weight small (3 to 4 %), measure val bpb on the held-out slice of the family and on the Stage 1 held-out slice (the STAGE2_PLAN section 8 forgetting gate) before raising it |

## 14. Not done and unverified

* bwrap 0.9.0 works as the unprivileged WSL user on this machine (probes in section 12). On a different host (Ubuntu 24.04 can
  restrict unprivileged user namespaces through AppArmor) it must be checked again; `check_isolation` fails closed if it does not work.
* No seccomp profile; the production container is not built.

* No GCP VM was launched; every cost is arithmetic from the docs' $0.78/h price, which the docs mark UNVERIFIED.
* Actual credit spent so far: not recorded in the repository (section 11).
* AArch64 with **gcc** and AArch64 with **rustc** did not run (no cross gcc, no AArch64 Rust std locally); the farm supports them by
  flags and the design includes them, untested.
* The Windows-native compilers were not used for the matrix (no Linux headers, no AArch64 sysroot); WSL was.
* The Itanium demangling path (`c++filt` map) is covered by unit tests but no C++ file compiled in the prototype, so it has not been
  exercised on real C++ assembly.
* The container design is not built or tested.
* The full decontamination proof (24 suites, AST tiers, `audit_pretrain_decontam.py` on built shards) was not run; the prototype used a
  13-gram stand-in over 4 suites.
* Shards were not built from the prototype documents (`build_midtrain_shards.encode_documents` is only exercised by a unit test).
* SPDX licence ids are absent from the corpus rows used.
* The per-language share of C/C++/Rust in the prefilter output is assumed.
* Whether a 3 to 4 % assembly share helps or hurts the 1B model is untested; the ladder runs are the way to find out.
