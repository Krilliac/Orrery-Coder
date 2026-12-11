"""Mutation catalogue: each kind changes exactly what it says, never touches comments or strings, and is deterministic."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compiled_pairs import mutations as M  # noqa: E402

C_SRC = """#include <stdio.h>
#include <string.h>

// total; x = 1;
static int sum(int a, int b) {
    int total = a + b;
    return total;
}

int main(void) {
    int arr[4] = {1, 2, 3, 4};
    int i = 2;
    const char *msg = "x = 1; arr[i]";
    if (i < 3) {
        printf("%s %d\\n", msg, sum(arr[i], i));
    }
    return 0;
}
"""

RS_SRC = """use std::collections::HashMap;

fn count(words: &[&str]) -> usize {
    let mut seen = HashMap::new();
    let label = String::from("w");
    for w in words {
        seen.insert(*w, 1);
    }
    let n = seen.len();
    println!("{}", label);
    n
}

fn pick(v: &Vec<u32>, idx: usize) -> u32 {
    let first: u32 = 0;
    v[idx] + first
}
"""


def _diff_lines(a: str, b: str) -> list[int]:
    la, lb = a.split("\n"), b.split("\n")
    return [i + 1 for i in range(min(len(la), len(lb))) if la[i] != lb[i]]


def test_code_mask_blanks_comments_strings_and_preprocessor_lines():
    mask = M.code_mask(C_SRC, "c")
    assert not mask[C_SRC.index("#include")]
    assert not mask[C_SRC.index("total; x")]          # line comment
    assert not mask[C_SRC.index("x = 1; arr[i]")]     # string literal
    assert mask[C_SRC.index("int total")]
    rs = M.code_mask("let a = 'x'; /* a /* nested */ still */ let b = r#\"q\"x\"#; fn f<'a>() {}", "rust")
    text = "let a = 'x'; /* a /* nested */ still */ let b = r#\"q\"x\"#; fn f<'a>() {}"
    assert not rs[text.index("nested")] and not rs[text.index("still")] and not rs[text.index('q"x')]
    assert rs[text.index("let b")] and rs[text.index("fn f")]


def test_c_missing_semicolon_removes_one_real_statement_semicolon_only():
    for seed in range(8):
        m = M.mutate(C_SRC, "c", "missing_semicolon", seed)
        assert m is not None and m.kind == "missing_semicolon"
        assert len(_diff_lines(C_SRC, m.text)) == 1
        line = C_SRC.split("\n")[m.line - 1]
        assert line.rstrip().endswith(";") and m.text.split("\n")[m.line - 1] == line.rstrip()[:-1]
        assert not m.before.startswith("//")  # the comment line is never chosen
        assert m.text.count("// total; x = 1;") == 1 and C_SRC.count(";") - 1 == m.text.count(";")


def test_c_missing_semicolon_never_picks_for_headers_or_struct_ends():
    src = "struct s { int a; };\nvoid f(void) {\n    for (int i = 0; i < 3; i++) { }\n    int k = 1;\n}\n"
    for seed in range(10):
        m = M.mutate(src, "c", "missing_semicolon", seed)
        assert m is not None and m.before == "int k = 1;"


def test_c_undeclared_ident_renames_one_later_use_to_an_unused_name():
    m = M.mutate(C_SRC, "c", "undeclared_ident", 0)
    assert m is not None
    assert m.line > 6 and m.text != C_SRC
    old = set(__import__("re").findall(r"[A-Za-z_]\w*", C_SRC))
    new = set(__import__("re").findall(r"[A-Za-z_]\w*", m.text)) - old
    assert len(new) == 1  # exactly one new identifier, the typo


def test_c_pointer_int_mismatch_retypes_an_int_initialiser():
    m = M.mutate("void f(void) {\n    int n = 5;\n}\n", "c", "pointer_int_mismatch", 0)
    assert m is not None and m.after == "char *n = 5;"


def test_c_missing_include_removes_exactly_one_include_line():
    m = M.mutate(C_SRC, "c", "missing_include", 0)
    assert m is not None and m.before.startswith("#include") and m.after == ""
    assert m.text.count("#include") == 1 and len(m.text.split("\n")) == len(C_SRC.split("\n")) - 1


def test_c_index_type_makes_a_float_index_and_skips_strings():
    m = M.mutate(C_SRC, "c", "index_type", 0)
    assert m is not None and "arr[i * 1.5]" in m.text and m.line == 15


def test_c_too_few_args_drops_last_argument_of_a_local_function_call():
    m = M.mutate(C_SRC, "c", "too_few_args", 0)
    assert m is not None and "sum(arr[i])" in m.text
    assert M.mutate("int main(void) {\n    return 0;\n}\n", "c", "too_few_args", 0) is None


def test_c_unbalanced_paren_and_misspelled_keyword():
    m = M.mutate(C_SRC, "c", "unbalanced_paren", 0)
    assert m is not None and m.after == "if (i < 3 {"
    k = M.mutate(C_SRC, "c", "misspelled_keyword", 3)
    assert k is not None and any(bad in k.after for _g, bad in M._C_KEYWORDS)


def test_rust_kinds_edit_what_they_name():
    ms = {k: M.mutate(RS_SRC, "rust", k, 0) for k in M.RUST_KINDS}
    assert ms["missing_use"] is not None and ms["missing_use"].before == "use std::collections::HashMap;"
    assert ms["index_type"] is not None and "v[idx as i32]" in ms["index_type"].text
    assert ms["wrong_type"] is not None and ("let first: &str = 0;" in ms["wrong_type"].text or "-> String" in ms["wrong_type"].text)
    assert ms["drop_mut"] is not None and "let seen = HashMap::new();" in ms["drop_mut"].text
    assert ms["use_after_move"] is not None and "let _moved_label = label;" in ms["use_after_move"].text
    assert ms["shared_then_mut_borrow"] is not None
    t = ms["shared_then_mut_borrow"].text
    assert "let _held = &seen;" in t and t.index("let _held") < t.index("seen.insert") < t.index("let _ = _held;")
    assert ms["undeclared_var"] is not None and ms["missing_semicolon"] is not None


def test_rust_use_after_move_needs_a_later_use():
    src = "fn f() {\n    let s = String::from(\"a\");\n}\n"
    assert M.mutate(src, "rust", "use_after_move", 0) is None


def test_deterministic_and_seed_changes_choice_among_sites():
    a = M.mutate(C_SRC, "c", "index_type", 5)
    b = M.mutate(C_SRC, "c", "index_type", 5)
    assert a == b
    picks = {M.mutate(C_SRC, "c", "missing_semicolon", s).line for s in range(30)}  # type: ignore[union-attr]
    assert len(picks) > 1


def test_crlf_input_is_normalised_and_unknown_inputs_rejected():
    m = M.mutate(C_SRC.replace("\n", "\r\n"), "c", "missing_semicolon", 0)
    assert m is not None and "\r" not in m.text
    with pytest.raises(ValueError):
        M.mutate(C_SRC, "c", "no_such_kind")
    with pytest.raises(ValueError):
        M.mutate(C_SRC, "go", "missing_semicolon")


def test_candidates_one_per_kind_with_sites_and_none_change_comments():
    cands = M.candidates(C_SRC, "c", 0)
    assert [c.kind for c in cands] == [k for k in M.C_KINDS if M.mutate(C_SRC, "c", k, 0) is not None]
    assert len(cands) >= 6
    for c in cands:
        assert "// total; x = 1;" in c.text and '"x = 1; arr[i]"' in c.text
    assert M.candidates("", "c") == [] and M.candidates("fn", "rust") == []


def test_typo_is_always_a_valid_fresh_identifier():
    assert M._typo("s2_value", set()) == "s_2value" or M._typo("s2_value", set()).isidentifier()
    assert M._typo("s2", set()) is not None and M._typo("s2", set()).isidentifier()
    assert M._typo("ab", {"ba", "ab_"}) == "abs"
    assert M._typo("aa", {"aa_", "aas", "_aa"}) is None
