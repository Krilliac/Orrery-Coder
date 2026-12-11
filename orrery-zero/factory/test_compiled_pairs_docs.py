"""Document builder: repo_4k layout, one opener, supervision, budget, provenance, dedup, unit selection."""
from __future__ import annotations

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
