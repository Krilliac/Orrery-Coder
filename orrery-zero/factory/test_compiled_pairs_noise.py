"""Noise stripping, demangling and diagnostic cleaning of the compiled-pairs family (pure functions, no compiler)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compiled_pairs import noise  # noqa: E402

GCC_X86 = """\t.file\t"a.c"
\t.text
\t.globl\tadd
\t.type\tadd, @function
add:
.LFB0:
\t.cfi_startproc
\tpushq\t%rbp
\tmovl\t%edi, %eax
\tjmp\t.L2
.L3:
\taddl\t$1, %eax
.L2:
\tcmpl\t%esi, %eax
\tjl\t.L3
\tpopq\t%rbp
\tret
\t.cfi_endproc
.LFE0:
\t.size\tadd, .-add
\t.section\t.rodata
.LC0:
\t.string\t"a # b // c"
\t.ident\t"GCC: (x) 13"
\t.section\t.note.GNU-stack,"",@progbits
"""


def test_gcc_x86_noise_removed_and_semantics_kept():
    out = noise.clean_asm(GCC_X86)
    assert ".cfi" not in out and ".file" not in out and ".ident" not in out and ".size" not in out and ".section" not in out
    assert ".LFB0" not in out and ".LFE0" not in out  # never referenced
    assert "add:\n" in out
    assert ".L3:" in out and ".L2:" in out and "jl\t.L3" in out  # jump targets survive
    assert '.string\t"a # b // c"' in out  # data bytes survive, and the '#' inside them is not taken for a comment
    assert noise.instruction_count(out) == 8


def test_clang_aarch64_comments_and_block_labels():
    asm = ("\t.text\n\t.globl\tf\nf:\t\t\t\t\t// @f\n\t.cfi_startproc\n// %bb.0:\n\tcmp\tw0, #0\t\t// set flags\n\tb.eq\t.LBB0_2\n"
           "// %bb.1:\n\tmov\tw0, #1\n.LBB0_2:\n\tret\n.Lfunc_end0:\n\t.size\tf, .Lfunc_end0-f\n\t.cfi_endproc\n")
    out = noise.clean_asm(asm, arch="aarch64")
    assert out == "f:\n\tcmp\tw0, #0\n\tb.eq\t.LBB0_2\n\tmov\tw0, #1\n.LBB0_2:\n\tret\n"


def test_x86_hash_comment_stripped_on_instruction_lines_and_app_markers_dropped():
    out = noise.clean_asm("f:\n#APP\n\tnop\n#NO_APP\n\tmovl\t$1, %eax\t# %bb.0\n\tretq\n")
    assert out == "f:\n\tnop\n\tmovl\t$1, %eax\n\tretq\n"


def test_label_with_instruction_on_same_line_is_split_and_blank_runs_collapse():
    out = noise.clean_asm("\n\nf: ret\n\n\n\ng:\n\tret\n")
    assert out == "f:\n\tret\n\ng:\n\tret\n"


def test_keep_local_labels_flag_and_unknown_directive_kept():
    out = noise.clean_asm("f:\n.L9:\n\t.weirdthing 4\n\tret\n", keep_local_labels=True)
    assert ".L9:" in out and ".weirdthing 4" in out
    assert ".L9:" not in noise.clean_asm("f:\n.L9:\n\tret\n")


def test_anon_hash_normalised():
    out = noise.clean_asm("f:\n\tleaq\t.Lanon.821ebbed37024be276402ee5bd8b93d7.0(%rip), %rdi\n.Lanon.821ebbed37024be276402ee5bd8b93d7.0:\n\t.zero 4\n")
    assert ".Lanon.0(%rip)" in out and "821ebbed" not in out


def test_rust_legacy_demangle_drops_hash_and_decodes_escapes():
    assert noise.demangle_rust_legacy("_ZN4core3fmt9Arguments6new_v117h0123456789abcdefE") == "core::fmt::Arguments::new_v1"
    seg = "_$LT$alloc..vec..Vec$LT$T$GT$$u20$as$u20$Drop$GT$"
    sym = f"_ZN{len(seg)}{seg}4drop17h0123456789abcdefE"
    assert noise.demangle_rust_legacy(sym) == "<alloc::vec::Vec<T> as Drop>::drop"
    assert noise.demangle_rust_legacy("_ZN3foo3barE") is None  # no hash segment: C++, not legacy Rust
    assert noise.demangle_rust_legacy("_ZN99xE") is None  # length runs past the end


def test_rust_v0_simple_paths_only():
    assert noise.demangle_rust_v0("_RNvNtCs3lROu5dvw9l_4core9panicking18panic_nounwind_fmt") == "core::panicking::panic_nounwind_fmt"
    assert noise.demangle_rust_v0("_RINvCs1_4core3fooIjEE") is None  # generics are left alone
    assert noise.demangle_symbols("callq _RNvCs1_4core3foo@PLT") == "callq core::foo@PLT"


def test_itanium_uses_supplied_map_and_leaves_unknown():
    m = {"_Z3fooi": "foo(int)"}
    assert noise.demangle_symbols("call _Z3fooi\ncall _Z3barv", m) == "call foo(int)\ncall _Z3barv"
    assert noise.mangled_symbols("call _Z3fooi\ncall _Z3fooi\ncall _ZN4core3fmt3foo17h0123456789abcdefE") == ["_Z3fooi"]


def test_demangled_rust_label_is_not_mistaken_for_label_split():
    out = noise.clean_asm("_ZN4core3fmt3foo17h0123456789abcdefE:\n\tret\n")
    assert out == "core::fmt::foo:\n\tret\n"


def test_clean_diagnostic_strips_paths_colour_and_caps_length():
    raw = "\x1b[1m/tmp/farm_ab12/in/main.c\x1b[0m:3:5: error: expected ';'\n    3 |     x\n      |      ^\n\n\n"
    out = noise.clean_diagnostic(raw)
    assert out.startswith("main.c:3:5: error: expected ';'") and "/tmp" not in out and "\x1b" not in out and not out.endswith("\n")
    long = "\n".join(f"line {i}" for i in range(100))
    capped = noise.clean_diagnostic(long, max_lines=5)
    assert capped.split("\n")[:5] == [f"line {i}" for i in range(5)] and capped.endswith("[... diagnostic truncated ...]")
    users_root = "/".join(("C:", "Users"))
    assert users_root not in noise.clean_diagnostic(users_root + "/x/proj/src/lib.rs:1:1: error: boom")


def test_error_count_gcc_clang_rustc():
    assert noise.error_count("a.c:1:1: error: x\na.c:2:2: warning: y\na.c:3:3: error: z") == 2
    assert noise.error_count("error[E0382]: borrow of moved value\n --> a.rs:1:1\nerror: aborting due to 1 previous error") == 2
    assert noise.error_count("a.c:1:1: warning: only a warning") == 0


def test_diagnostic_paths_of_every_shape_are_scrubbed():
    cases = {
        "/tmp/farm_ab/in/main.c:3:5: error: x": "main.c:3:5: error: x",
        " --> /in/a.rs:3:5": " --> a.rs:3:5",
        "/home/u/my dir/proj/src.cc:1:1: err": "src.cc:1:1: err",
        "\\".join(("C:", "Users", "Bob Smith", "p", "a.c:1:1: error")): "a.c:1:1: error",
        "note: in /opt/rust/lib/rustlib/src/core/mod.rs:1": "note: in mod.rs:1",
        "bad /tmp/x/out.rmeta here": "bad out.rmeta here",
        "cannot find '/mnt/c/Users/x/f.h'": "cannot find 'f.h'",
        "see ~/.cargo/registry/x.rs": "see",
        "x = a / b / c;": "x = a / b / c;",
    }
    for raw, want in cases.items():
        got = noise.clean_diagnostic(raw)
        assert got == want, (raw, got)
        for bad in ("/tmp/", "/home/", "/mnt/", "/Users/", ".cargo", "\\Users"):
            assert bad not in got


def test_cleaned_assembly_keeps_no_sandbox_path_after_scrubbed_file_directive():
    asm = '\t.file\t"/in/a.c"\nf:\n\tret\n\t.ident\t"x"\n'
    assert "/in/" not in noise.clean_asm(asm) and "/tmp/farm_" not in noise.clean_asm(asm)


def test_backtick_before_a_path_is_scrubbed():
    assert noise.clean_diagnostic("note: see `/home/u/proj/src/lib.rs` for details") == "note: see `lib.rs` for details"


def test_clean_diagnostic_scrubs_relative_parent_paths():
    out = noise.clean_diagnostic("x.c:1:1: error: in file included from ../stubs/stdio.h:3:4 and ./../../etc/passwd:1: note")
    assert "../" not in out and "./" not in out
    assert "stdio.h:3:4" in out
