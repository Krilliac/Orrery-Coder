"""Document builder: repo_4k layout, one opener, supervision, budget, provenance, dedup, unit selection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_midtrain_shards as BM  # noqa: E402
from compiled_pairs import docbuilder as D  # noqa: E402
from compiled_pairs import units as U  # noqa: E402
from import_external import repo_docs  # noqa: E402

ROW = {"repo": "owner/proj", "path": "src/a.c", "sha1": "ab" * 20, "license": "permissive", "source": "starcoderdata"}
SRC = "int add(int a, int b) { return a + b; }\n"
V1 = {"arch": "x86_64", "compiler": "gcc", "opt": "O2", "asm": "add:\n\tleal\t(%rdi,%rsi), %eax\n\tret\n"}
V2 = {"arch": "aarch64", "compiler": "clang", "opt": "O2", "asm": "add:\n\tadd\tw0, w0, w1\n\tret\n"}


def test_layout_matches_repo_docs_record_for_record():
    mine = D.build_doc("owner/proj", [("a.c", "x", True), ("b.c", "y", True)], {})
    theirs = repo_docs.build_continuation_doc("owner/proj", [("a.c", "x"), ("b.c", "y")])
    assert mine["segments"] == theirs["segments"]


def test_pair_doc_structure_one_opener_no_file_sep_and_supervision():
    d = D.build_pair_doc(ROW, SRC, [V1, V2], lang="c")
    assert d is not None
    segs = d["segments"]
    assert segs[0] == {"text": "", "supervised": False, "special_id": 14}
    assert sum(1 for s in segs if "special_id" in s) == 1
    assert all("<|file_sep|>" not in s["text"] for s in segs)
    assert segs[1]["text"] == "owner/proj\n" and segs[1]["supervised"] is False
    heads = [s["text"].lstrip().split("\n")[0] for s in segs[2:]]
    assert heads == ["--- FILE: src/a.c ---", "--- FILE: src/a.c.x86_64.gcc.O2.s ---", "--- FILE: src/a.c.aarch64.clang.O2.s ---"]
    assert [s["supervised"] for s in segs[2:]] == [False, True, True]
    assert segs[3]["text"].startswith("\n--- FILE:")


def test_asm_to_source_direction_puts_source_last_and_supervised():
    d = D.build_pair_doc(ROW, SRC, [V1], lang="c", direction="asm_to_source")
    assert d is not None
    sup = [s["supervised"] for s in d["segments"][2:]]
    assert sup == [False, True]
    assert d["segments"][2]["text"].startswith("--- FILE: src/a.c.x86_64.gcc.O2.s ---")
    assert d["meta"]["direction"] == "asm_to_source"


def test_provenance_survives_in_meta():
    d = D.build_pair_doc({**ROW, "license_spdx": "MIT"}, SRC, [V1], lang="c")
    assert d is not None
    m = d["meta"]
    assert (m["src_repo"], m["src_path"], m["src_sha1"], m["src_license"], m["src_license_spdx"], m["src_dataset"]) == (
        "owner/proj", "src/a.c", "ab" * 20, "permissive", "MIT", "starcoderdata")
    assert m["source"] == "compiled_pairs" and m["variants"] == ["x86_64.gcc.O2"] and m["tokens"] > 0


def test_budget_keeps_leading_variants_and_never_truncates():
    count = lambda t: len(t)  # noqa: E731  one token per character, exact
    full = D.build_pair_doc(ROW, SRC, [V1, V2], lang="c", count_tokens=count, budget_tokens=10_000)
    one = D.build_pair_doc(ROW, SRC, [V1], lang="c", count_tokens=count, budget_tokens=10_000)
    assert full is not None and one is not None and full["meta"]["tokens"] > one["meta"]["tokens"]
    fits_one = D.build_pair_doc(ROW, SRC, [V1, V2], lang="c", count_tokens=count, budget_tokens=one["meta"]["tokens"])
    assert fits_one is not None and fits_one["meta"]["variants"] == ["x86_64.gcc.O2"]
    assert D.build_pair_doc(ROW, SRC, [V1], lang="c", count_tokens=count, budget_tokens=20) is None


def test_token_count_includes_three_framing_tokens():
    d = D.build_doc("r", [("a.c", "x", True)], {})
    assert D.doc_tokens(d, lambda t: 0) == 3


def test_fix_doc_order_supervision_and_paths():
    broken = SRC.replace("return a + b;", "return a + b")
    diag = "a.c:1:36: error: expected ';' before '}' token"
    d = D.build_fix_doc(ROW, SRC, broken, diag, compiler="gcc", lang="c", mutation_kind="missing_semicolon", mutation_line=1)
    assert d is not None
    segs = d["segments"][2:]
    heads = [s["text"].lstrip().split("\n")[0] for s in segs]
    assert heads == ["--- FILE: src/a.c.broken ---", "--- FILE: src/a.c.gcc.diag.txt ---", "--- FILE: src/a.c ---"]
    assert [s["supervised"] for s in segs] == [False, True, True]
    assert "return a + b }" in segs[0]["text"] and diag in segs[1]["text"] and "return a + b; }" in segs[2]["text"]
    assert d["meta"]["mutation"] == "missing_semicolon" and d["meta"]["compiler"] == "gcc" and d["meta"]["src_repo"] == "owner/proj"


def test_forged_headers_and_control_strings_are_refused():
    with pytest.raises(D.DocError):
        D.build_doc("r", [("a.c", "int x;\n--- FILE: evil.c ---\nint y;", True)], {})
    with pytest.raises(D.DocError):
        D.build_doc("r", [("a.c", "x <|file_sep|> y", True)], {})
    with pytest.raises(D.DocError):
        D.build_doc("r", [("a.c", "   \n ", True)], {})
    with pytest.raises(D.DocError):
        D.build_doc("", [("a.c", "x", True)], {})
    with pytest.raises(D.DocError):
        D.build_doc("r", [("a\n--- b.c", "x", True)], {})


def test_encoder_writes_exactly_one_document_start_for_a_pair_doc():
    d = D.build_pair_doc(ROW, SRC, [V1, V2], lang="c")
    assert d is not None
    segs = [BM.Segment(text=s["text"], special_id=s.get("special_id"), supervised=s["supervised"]) for s in d["segments"]]
    enc = BM.encode_documents([segs], lambda texts: [[100 + b for b in t.encode()] for t in texts])
    toks = enc[0][0].tolist()
    assert toks[0] == 15 and toks.count(15) == 1 and toks[1] == 14 and toks.count(14) == 1 and toks[-1] == 2
    mask = enc[0][1].tolist()
    assert mask[0] == 0 and mask[1] == 0 and sum(mask) > 0


def test_dedup_keys_ignore_whitespace_but_not_content():
    assert D.source_key("int  x;\n") == D.source_key(" int x; ")
    assert D.source_key("int x;") != D.source_key("int y;")
    dd = D.Deduper()
    assert dd.add("k") and not dd.add("k") and len(dd) == 1


def test_variant_path():
    assert D.variant_path("src/a.c", "aarch64", "clang", "Os") == "src/a.c.aarch64.clang.Os.s"


# ----------------------------------------------------------------------------- unit selection


def _c(body: str) -> str:
    return body + "\nint f(int a) {\n    return a * 2;\n}\n" + "/* pad */\n" * 20


def test_c_selection_accepts_stub_headers_and_rejects_everything_that_reads_other_files():
    assert U.c_reject_reason(_c("#include <stdio.h>\n#include <stdint.h>\n")) is None
    assert U.c_reject_reason(_c('#include "local.h"\n')) == "local_or_computed_include"
    assert U.c_reject_reason(_c("#include MACRO_HEADER\n")) == "local_or_computed_include"
    assert U.c_reject_reason(_c("#include </etc/passwd>\n")) == "path_include"
    assert U.c_reject_reason(_c("#include <../secret.h>\n")) == "path_include"
    assert U.c_reject_reason(_c("#include <sys/types.h>\n")) == "path_include"
    assert U.c_reject_reason(_c("#include <unistd.h>\n")) == "unstubbed_header"
    assert U.c_reject_reason(_c('#embed "/etc/passwd"\n')) == "directive_embed"
    assert U.c_reject_reason(_c("#include_next <stdio.h>\n")) == "directive_include_next"
    assert U.c_reject_reason(_c('__asm__(".incbin \\"x\\"");\n')) == "asm_or_embed"
    assert U.c_reject_reason("int f(void){return 1;}") == "too_small"
    assert U.c_reject_reason("x" * 40_000) == "too_large"
    assert U.c_reject_reason("int x;\n" * 60) == "no_function"
    assert U.c_reject_reason(_c("#include <vector>\n"), "cpp") == "unstubbed_header"
    assert U.c_reject_reason(_c("#include <cstdio>\n"), "cpp") is None


def _rs(body: str) -> str:
    return body + "\npub fn f(a: u32) -> u32 {\n    a * 2\n}\n" + "// pad\n" * 25


def test_rust_selection_rejects_external_crates_embeds_and_sibling_modules():
    assert U.rust_reject_reason(_rs("use std::collections::HashMap;\n#[derive(Debug, Clone)]\nstruct S;\n")) is None
    assert U.rust_reject_reason(_rs("use serde::Serialize;\n")) == "external_crate"
    assert U.rust_reject_reason(_rs("#[derive(Serialize)]\nstruct S;\n")) == "external_derive"
    assert U.rust_reject_reason(_rs('const X: &str = include_str!("/etc/passwd");\n')) == "banned_construct"
    assert U.rust_reject_reason(_rs('const X: &str = env!("HOME");\n')) == "banned_construct"
    assert U.rust_reject_reason(_rs("mod other;\n")) == "banned_construct"
    assert U.rust_reject_reason(_rs("#![feature(test)]\n")) == "banned_construct"
    assert U.rust_reject_reason(_rs("extern crate libc;\n")) == "banned_construct"
    assert U.rust_reject_reason(_rs("use crate::util::x;\n")) == "sibling_module_path"
    assert U.rust_reject_reason(_rs("fn g() { super::h(); }\n")) == "sibling_module_path"


def test_language_and_crate_type():
    assert [U.language_of(p) for p in ("a.c", "b.CPP", "c.rs", "d.h", "e.py")] == ["c", "cpp", "rust", None, None]
    assert U.rust_crate_type("fn main() {}") == "bin" and U.rust_crate_type("pub fn f() {}") == "lib"


# ----------------------------------------------------------------------------- host-path and secret scan, selection bypasses


@pytest.mark.parametrize("text,reason", [
    ("open(" + "/".join(("", "home", "alice", "x")) + ")", "host_path:/home/"), ("\\".join(("C:", "Users", "bob", "a.c")), "host_path:drive"), ("see /mnt/c/data", "host_path:/mnt/"),
    ("fopen(\"/tmp/x\")", "host_path:/tmp/"), ("~/.rustup/toolchains", "host_path:~/.rustup"), ("~/.cargo/bin", "host_path:~/.cargo"),
    ("D:\\proj\\a.c", "host_path:drive"), ("x D:/proj/a.c", "host_path:drive"),
    ("-----BEGIN RSA PRIVATE KEY-----", "secret"), ("key AKIAABCDEFGHIJKLMNOP", "secret"),
])
def test_host_leak_detects_paths_and_secrets(text, reason):
    assert D.host_leak(text, usernames=()) == reason


def test_host_leak_username_comes_from_the_runtime_not_the_source_and_matches_segments_only():
    assert D.host_leak("/data/zed42/x", usernames=["zed42"]) == "host_path:username_segment"
    assert D.host_leak("D:\\zed42\\x", usernames=["zed42"]) is not None
    assert D.host_leak("author zed42 wrote this", usernames=["zed42"]) is None
    assert D.host_leak("/data/zed42extra/x", usernames=["zed42"]) is None
    assert isinstance(D.runtime_usernames(), frozenset)
    import os
    old = os.environ.get("USER")
    os.environ["USER"] = "Qwxyz9"
    try:
        assert "qwxyz9" in D.runtime_usernames()
        assert D.host_leak("/srv/qwxyz9/a") == "host_path:username_segment"
    finally:
        if old is None:
            os.environ.pop("USER")
        else:
            os.environ["USER"] = old


def test_build_doc_refuses_a_part_with_a_host_path_or_a_leaky_repo_name():
    with pytest.raises(D.DocError):
        D.build_doc("r", [("a.s", '.string "/tmp/farm_x/in/a.c"', True)], {})
    with pytest.raises(D.DocError):
        D.build_doc("r", [("/home/x/a.c", "int x;", True)], {})


@pytest.mark.parametrize("snippet", [
    '#include "/etc/passwd"', "%:include <stdio.h>\n%:include \"x.h\"", "#\\\ninclude \"x.h\"", "#/**/include \"x.h\"",
    "# /* c */ include </etc/hosts>", '#if __has_include("/abs/x.h")\n#endif', "??=include \"x.h\"", '_Pragma("GCC dependency \\"/etc/passwd\\"")',
    "#   include   MACRO", "#include <stdio.h> \\\n<../x.h>",
])
def test_c_bypass_forms_are_all_rejected(snippet):
    assert U.c_reject_reason(_c(snippet + "\n")) is not None


def test_c_phase_1_to_3_does_not_reject_innocent_text():
    ok = "// #include \"x.h\" in a comment\n/* #include <nope.h> */\n#include <stdio.h>\nconst char *s = \"#include <nope.h>\";\n"
    assert U.c_reject_reason(_c(ok)) is None
    assert U.c_translation_phases_1_to_3("#\\\ninclude <a.h>") == "#include <a.h>"
    assert U.c_translation_phases_1_to_3("%:include <a.h>") == "#include <a.h>"
    assert U.c_translation_phases_1_to_3("#/**/include <a.h>").replace(" ", "") == "#include<a.h>"


@pytest.mark.parametrize("snippet", [
    'use std::include_str as s;\nconst X: &str = s!("/etc/passwd");',
    "use core::env as e;\nconst X: &str = e!(\"HOME\");",
    "macro_rules! m { ($i:ident) => { $i!(\"/etc/passwd\") } }\nconst X: &str = m!(include_str);",
    '#[cfg_attr(all(), path = "/etc/passwd")]\npub(crate) mod x;',
    "pub(crate) mod x;", "pub(super) mod y ;", "#[path = \"../q.rs\"] mod z { }",
    'const X: &[u8] = std::include_bytes!("a");', 'const X: Option<&str> = option_env!("A");', 'const X: &str = std::env!("A");',
    "fn g() { let _ = std::env::args(); }",
])
def test_rust_bypass_forms_are_all_rejected(snippet):
    assert U.rust_reject_reason(_rs(snippet + "\n")) is not None


# ----------------------------------------------------------------------------- second security pass (defence in depth)


@pytest.mark.parametrize("snippet", [
    '#include <stdio.h>\r#include "/etc/passwd"\r',           # lone CR line endings
    '\f#\v include "x.h"', '#\fdefine X 1\n#\f\v include "x.h"',  # form feed / vertical tab around the '#'
    '#!shebang-like', '#"x.h"', '# 12 "file.c"', '#\\\ninclude "x.h"', '%:\tinclude "x.h"', '#unknowndir x',
    "int x = 1'000; char *s = R\"x(\n#include \"/etc/passwd\"\n)x\";\n#include \"/etc/hosts\"",
])
def test_c_directive_parsing_edge_cases_are_rejected(snippet):
    assert U.c_reject_reason(_c(snippet + "\n")) is not None


def test_c_directive_allowlist_accepts_ordinary_preprocessing():
    ok = "#ifndef A_H\n#define A_H 1\n#  if defined(A_H) && 1\n#    pragma once\n#  endif\n#undef A_H\n#pragma GCC diagnostic ignored \"-Wunused\"\n#pragma pack(1)\n#\n#include <stdio.h>\n#endif\n"
    assert U.c_reject_reason(_c(ok)) is None


def test_cpp_digit_separator_and_raw_string_cannot_hide_a_directive():
    src = "int big = 1'000'000;\nconst char *r = R\"x(\n#embed \"/etc/passwd\"\n)x\";\n#include <cstdio>\n"
    assert U.c_reject_reason(_c(src), "cpp") is not None  # the unstripped-text allowlist sees the #embed line
    assert U.c_reject_reason(_c("int big = 1'000'000;\n#include <cstdio>\n"), "cpp") is None


def test_newlines_are_normalised():
    assert U.normalize_newlines("a\r\nb\rc\n") == "a\nb\nc\n"


@pytest.mark.parametrize("snippet", [
    '#![debugger_visualizer(natvis_file = "/etc/passwd")]', '#[debugger_visualizer(gdb_script_file = "x")]\nstruct S;',
    "#![no_std]", '#![crate_type = "lib"]', "#[link(name = \"c\")] extern \"C\" {}", "#[unknown_attr]\nstruct S;",
    "#[cfg_attr(all(), inline)]\nfn g() {}", "#![feature(test)]", "#[global_allocator]\nstatic A: u8 = 0;",
])
def test_rust_attribute_allowlist_rejects_everything_else(snippet):
    assert U.rust_reject_reason(_rs(snippet + "\n")) is not None


def test_rust_attribute_allowlist_accepts_common_attributes():
    ok = "#![allow(dead_code)]\n#[derive(Debug, Clone, PartialEq)]\n#[repr(C)]\nstruct S { a: u8 }\n#[inline]\n#[must_use]\nfn g() -> u8 { 1 }\n#[cfg(test)]\nmod t { #[test] fn x() {} }\n"
    assert U.rust_reject_reason(_rs(ok)) is None


# ----------------------------------------------------------------------------- third pass: strictest simple rules


@pytest.mark.parametrize("prefix", ["R", "u8R", "uR", "UR", "LR"])
def test_c_raw_string_prefixes_are_rejected(prefix):
    assert U.c_reject_reason(_c(f'const char *s = {prefix}"x(hello)x";\n'), "cpp") == "raw_string_literal"
    assert U.c_reject_reason(_c('const char *s = "R is fine in text, as is FOOR";\n')) is None


@pytest.mark.parametrize("snippet", [
    '#\\\\\ninclude "x.h"', '%:\\\\  \ninclude "x.h"', '#define BIG(a) \\\\\n    ((a) + 1)', '#  \\\\\t\ninclude <stdio.h>',
    '#if 1 && \\\\\n 1\n#endif',
])
def test_c_backslash_newline_in_a_directive_is_rejected(snippet):
    assert U.c_reject_reason(_c(snippet + "\n")) is not None


def test_c_backslash_newline_anywhere_is_rejected():
    assert U.c_reject_reason(_c('const char *s = "ab\\\\\ncd";\n')) == "line_continuation"
    assert U.c_reject_reason(_c('int x = 1 + \\\\ \t\n 2;\n')) == "line_continuation"
    assert U.c_reject_reason(_c('int x = 1 + ??/\n 2;\n')) == "trigraph"  # trigraph for the backslash is rejected, never mapped


def test_c_raw_string_hidden_by_a_splice_is_rejected():
    assert U.c_reject_reason(_c('const char *s = u8\\\nR"x(a)x";\n'), "cpp") is not None
    assert U.c_reject_reason(_c('const char *s = L??/\nR"x(a)x";\n'), "cpp") is not None


def test_rust_macro_rules_is_banned_outright_including_hash_dollar_indirection():
    assert U.rust_reject_reason(_rs("macro_rules! m { ($d:tt) => { #$d[derive(Debug)] struct S; } }\n")) == "banned_construct"
    assert U.rust_reject_reason(_rs("macro_rules! m { () => {} }\n")) == "banned_construct"


def test_c_allowlist_also_runs_on_the_splice_joined_text():
    assert U.c_reject_reason(_c('int x;\n/* \\\\\n*/ # embed "/etc/passwd"\n')) is not None


@pytest.mark.parametrize("snippet", [
    "#/* c */[derive(Debug)]\nstruct S;", "#// c\n[derive(Debug)]\nstruct S;", "#![/* x */allow(dead_code)]", "#!/* x */[allow(dead_code)]",
    "macro_rules! m { ($a:meta) => { #[$a] struct S; } }", "macro_rules! m { ($a:ident) => { #[$a] struct S; } }",
    "#[derive(Debug)] #[doc = $x]\nstruct S;",
])
def test_rust_attribute_obfuscation_and_macro_indirection_rejected(snippet):
    assert U.rust_reject_reason(_rs(snippet + "\n")) is not None


# ----------------------------------------------------------------------------- fourth pass: trigraph mismatch, include targets


def test_reviewer_trigraph_input_is_rejected_not_mapped():
    src = '// x ??/\n#include "/proc/sys/kernel/hostname"\n#define S(...) #__VA_ARGS__\nconst char *h = S(\n#include "/proc/sys/kernel/hostname"\n);\n'
    assert U.c_reject_reason(_c(src)) == "trigraph"
    # and even with the trigraph removed, the quoted include target is caught on the raw text
    assert U.c_reject_reason(_c(src.replace("??/", ""))) in {"local_or_computed_include", "path_include"}


@pytest.mark.parametrize("tri", ["??=", "??/", "??'", "??(", "??)", "??!", "??<", "??>", "??-"])
def test_every_trigraph_form_rejects(tri):
    assert U.c_reject_reason(_c(f'const char *s = "a{tri}b";\n')) == "trigraph"


def test_include_targets_are_checked_on_raw_text_even_inside_what_looks_like_a_comment():
    assert U.c_reject_reason(_c('/*\n#include "/etc/passwd"\n*/\n')) is not None
    assert U.c_reject_reason(_c('#include <stdio.h> // "x.h" in a trailing comment\n')) is None
    assert U.c_reject_reason(_c('#include <sys/../etc/passwd>\n')) == "path_include"
    assert U.c_reject_reason(_c('#include "stdio.h"\n')) == "local_or_computed_include"


def test_rust_mod_dollar_and_dollar_ident_bracket_are_rejected_through_macro_rules():
    assert U.rust_reject_reason(_rs("macro_rules! m { ($n:ident) => { mod $n; } }\n")) == "banned_construct"
    assert U.rust_reject_reason(_rs("macro_rules! m { ($n:ident) => { $n [1] } }\n")) == "banned_construct"


def test_host_leak_hostname_and_tool_homes_come_from_the_runtime(monkeypatch):
    assert D.host_leak("built on box-7f3a today", usernames=(), hostnames=["box-7f3a"]) == "host_name"
    assert D.host_leak("box-7f3ax is different", usernames=(), hostnames=["box-7f3a"]) is None
    monkeypatch.setenv("RUSTUP_HOME", "/opt/ru-home/.rustup")
    assert D.host_leak("see /OPT/ru-home/.rustup/toolchains", usernames=(), hostnames=()) is not None
    monkeypatch.setenv("COMPUTERNAME", "WS-ALPHA1")
    assert "ws-alpha1" in D.runtime_hostnames()


def test_shard_builder_refuses_non_train_compiled_pairs_rows(tmp_path):
    good = {"segments": [{"text": "x", "supervised": True}], "meta": {"source": "compiled_pairs", "split": "train"}}
    bad = {"segments": [{"text": "x", "supervised": True}], "meta": {"source": "compiled_pairs", "split": "prototype_train"}}
    other = {"segments": [{"text": "x", "supervised": True}], "meta": {"source": "something_else"}}
    ok = tmp_path / "ok.jsonl"
    ok.write_text("".join(json.dumps(r) + "\n" for r in (good, other)), encoding="utf-8")
    assert len(BM._read_jsonl(ok)) == 2
    no = tmp_path / "no.jsonl"
    no.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="refused"):
        BM._read_jsonl(no)


def test_annealing_row_to_segments_refuses_non_train_compiled_pairs_rows():
    import prepare_stage2_annealing as S2
    bad = {"segments": [{"text": "x", "supervised": True}], "meta": {"source": "compiled_pairs", "split": "prototype_train"}}
    with pytest.raises(ValueError, match="refused"):
        S2.row_to_segments(bad)
    absent = {"segments": [{"text": "x", "supervised": True}], "meta": {"source": "compiled_pairs"}}
    with pytest.raises(ValueError, match="refused"):
        S2.row_to_segments(absent)


@pytest.mark.parametrize("snippet", [
    '#line 1 "../stubs/stdio.h"\nint x = ;\n',
    '# line 5\nint a;\n',
    '#pragma GCC dependency "../stubs/stdio.h"\n',
    '#pragma GCC poison printf\n',
    '#pragma clang __debug dump x\n',
    '#pragma GCC  \t dependency "x"\n',
    '#pragma comment(lib, "x")\n',
    '#pragma weak foo\n',
    '#pragma include_alias("a", "b")\n',
])
def test_c_rejects_line_directive_and_pragmas_outside_the_allowlist(snippet):
    assert U.c_reject_reason(_c(snippet)) is not None


@pytest.mark.parametrize("snippet", ["#pragma once\n", "#pragma pack(push, 1)\n", "#pragma GCC diagnostic push\n",
                                     "#pragma clang diagnostic ignored \"-Wx\"\n", "#pragma STDC FP_CONTRACT ON\n"])
def test_c_allows_the_pragma_allowlist(snippet):
    assert U.c_reject_reason(_c(snippet + "int f(void) { return 1; }\n")) is None


@pytest.mark.parametrize("macro", ["__DATE__", "__TIME__", "__TIMESTAMP__"])
def test_c_rejects_build_time_macros(macro):
    assert U.c_reject_reason(_c(f"const char *t = {macro};\n")) is not None
