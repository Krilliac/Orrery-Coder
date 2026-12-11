"""Assembly (26th language) and the provisional HLSL/GLSL/CUDA/WGSL/XML/TOML: mapping, comment gate, the new-languages
prefilter pass, and proof that the existing 25-language behaviour did not move."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from import_external import extra_langs, langscope, licence, reuse
from import_external.adapters.stack_v3_train import StackV3TrainAdapter
from import_external.framework import Verdict
from import_external.langscope import (EnglishScopeGate, LanguageScopeGate, canonical_from_label, canonical_from_path,
                                       comment_spans)
from import_external.spec import SpecError, load_source

from .helpers import REV, ctx_for, make_spec, mk_row

FACTORY = Path(__file__).resolve().parents[2]
GCP = FACTORY.parent / "ops" / "gcp"
CONFIG_DIR = FACTORY / "import_external" / "config"
NEW = extra_langs.NEW_LANGS
ALL_NEW_SPEC = list(NEW)

# --------------------------------------------------------------------------- frozen reference: the code on origin/main

TWENTY_FIVE = (
    "python", "c", "cpp", "csharp", "java", "javascript", "typescript", "go", "rust", "sql", "html", "css", "shell",
    "powershell", "batch", "makefile", "dockerfile", "cmake", "markdown", "php", "ruby", "lua", "yaml", "json", "kotlin")
# sha256 of repr(sorted((key, repr(cfg)))) over the 23 comment-syntax entries the 25 languages had before this change
# (computed from origin/main's langscope.py; json and markdown have no entry).
FAMILY_25_DIGEST = "aab3f2be8d406167ec448574ff6a8112dbef059dc47d5deb21a30a85af761e7f"

_OLD_ALIASES = {
    "c++": "cpp", "c#": "csharp", "c-sharp": "csharp", "csharp": "csharp", "cpp": "cpp", "bash": "shell", "sh": "shell",
    "shellscript": "shell", "zsh": "shell", "batchfile": "batch", "bat": "batch", "docker": "dockerfile",
    "js": "javascript", "ts": "typescript", "py": "python", "golang": "go", "kt": "kotlin", "rb": "ruby",
    "ps1": "powershell", "md": "markdown", "yml": "yaml",
}


def old_label(label):
    """origin/main ``canonical_from_label``, verbatim."""
    if not isinstance(label, str) or not label.strip():
        return None
    key = label.strip().lower()
    if key in reuse.CANONICAL_LANGS:
        return key
    if key in _OLD_ALIASES:
        return _OLD_ALIASES[key]
    mapped = reuse.fm.GITHUB_LANG_MAP.get(label.strip())
    if mapped:
        return mapped
    return reuse.fm.STARCODER_FOLDER_MAP.get(key)


def old_path(path):
    """origin/main ``canonical_from_path``, verbatim."""
    gh = reuse.fm.github_lang_from_path(path)
    if gh:
        return reuse.fm.GITHUB_LANG_MAP.get(gh) or reuse.fm.GITHUB_LANG_MAP.get(gh.title())
    low = (path or "").lower()
    for ext, lang in ((".json", "json"), (".yaml", "yaml"), (".yml", "yaml"), (".kt", "kotlin"), (".kts", "kotlin"),
                      (".mk", "makefile"), (".cmake", "cmake")):
        if low.endswith(ext):
            return lang
    return None


def _label_corpus():
    labels = set(reuse.fm.GITHUB_LANG_MAP) | set(reuse.fm.STARCODER_FOLDER_MAP) | set(_OLD_ALIASES) | set(TWENTY_FIVE)
    labels |= {x.upper() for x in list(labels)} | {x.title() for x in list(labels)} | {f"  {x} " for x in list(labels)}
    labels |= set(extra_langs.EXTRA_LABEL_MAP) | set(extra_langs.EXTRA_ALIASES)
    labels |= {"Swift", "R", "Scala", "Perl", "Haskell", "Visual Basic", "TeX", "FORTRAN", "Julia", "ShaderLab", "LLVM",
               "XSLT", "WebAssembly", "Metal", "HXML", "", " ", None, 5, "TSX", "JSX", "Jupyter Notebook", "reStructuredText"}
    return sorted(labels, key=repr)


def _path_corpus():
    exts = list(reuse.fm.GITHUB_EXT_TO_LANG) + [".json", ".yaml", ".yml", ".kt", ".kts", ".mk", ".cmake", ".S", ".s", ".inc",
                                                   ".cu", ".cuh", ".hlsl", ".glsl", ".vert", ".wgsl", ".xml", ".toml", ".swift",
                                                   ".txt", ".rs", ".nasm", ".fx", ".hlsli", ""]
    paths = [f"src/dir/file{e}" for e in exts] + ["Dockerfile", "prod.Dockerfile", "Makefile", "GNUmakefile", "a/b/CMakeLists.txt",
                                                 "boot/start.S", "x.cs", "x.css", "x.ts", "", None]
    return paths


# --------------------------------------------------------------------------- the existing 25 did not move

def test_canonical_langs_still_exactly_the_25():
    assert tuple(reuse.CANONICAL_LANGS) == TWENTY_FIVE
    assert set(reuse.fm.GITHUB_LANG_MAP.values()) == set(TWENTY_FIVE)
    assert set(reuse.fm.STARCODER_FOLDER_MAP.values()) == set(TWENTY_FIVE)
    assert not set(NEW) & set(TWENTY_FIVE)
    assert len(NEW) == 7 and NEW[0] == "assembly" and set(extra_langs.PROVISIONAL_LANGS) == set(NEW[1:])


def test_comment_syntax_of_the_25_is_unchanged():
    items = sorted((k, repr(v)) for k, v in langscope._FAMILY.items() if k not in NEW)
    assert hashlib.sha256(repr(items).encode()).hexdigest() == FAMILY_25_DIGEST
    assert set(langscope._FAMILY) - set(NEW) <= set(TWENTY_FIVE)


@pytest.mark.parametrize("label", _label_corpus(), ids=repr)
def test_label_mapping_matches_origin_main(label):
    assert canonical_from_label(label) == old_label(label)  # default: byte-identical, new languages stay unmapped
    if old_label(label) is not None:
        assert canonical_from_label(label, True) == old_label(label)  # opting in never re-maps a label the 25 know


@pytest.mark.parametrize("path", _path_corpus(), ids=repr)
def test_path_mapping_matches_origin_main(path):
    assert canonical_from_path(path) == old_path(path)
    if old_path(path) is not None:
        assert canonical_from_path(path, True) == old_path(path)


def _drop_signature(spec, rows):
    out = []
    for r in rows:
        res = LanguageScopeGate().check(r, ctx_for(spec))
        out.append((res.verdict, res.reason, r.lang))
    return out


def test_gate_results_for_a_25_language_source_do_not_change_for_any_label():
    """Rows labelled with a new language are dropped by an existing source exactly as before: same verdict, same reason."""
    spec = make_spec(languages="canonical_minus_markdown")
    assert spec.languages == frozenset(TWENTY_FIVE) - {"markdown"}
    labels = ["Assembly", "Unix Assembly", "XML", "TOML", "GLSL", "HLSL", "Cuda", "WGSL", "Python", "Swift"]
    got = _drop_signature(spec, [mk_row("x = 1\n" * 20, lang=lb, path="a/b.asm") for lb in labels])
    assert got[:8] == [(Verdict.DROP, "lang_outside_25", lb) for lb in labels[:8]]
    assert got[8][0] is Verdict.KEEP and got[8][2] == "python"
    assert got[9] == (Verdict.DROP, "lang_outside_25", "Swift")
    unlabeled = LanguageScopeGate().check(mk_row("x\n" * 40, lang="", path="boot/start.asm"), ctx_for(spec))
    assert (unlabeled.verdict, unlabeled.reason) == (Verdict.DROP, "lang_unmapped")


def test_existing_source_configs_keep_their_language_sets():
    spec = load_source(CONFIG_DIR / "sources" / "stack_v3_train_fresh.json", revision=REV)
    assert spec.languages == frozenset(TWENTY_FIVE)
    for p in sorted((CONFIG_DIR / "sources").glob("*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        langs = raw.get("languages")
        if isinstance(langs, list):
            assert not set(langs) & set(NEW), p.name


def test_a_source_listing_a_new_language_validates_and_unknown_still_refused():
    assert make_spec(languages=["python", "assembly"]).languages == frozenset({"python", "assembly"})
    assert make_spec(languages=ALL_NEW_SPEC).languages == frozenset(NEW)
    with pytest.raises(SpecError, match="outside the 25 canonical languages and the added ones"):
        make_spec(languages=["python", "swift"])


# --------------------------------------------------------------------------- the new keys, aliases and paths

@pytest.mark.parametrize("label, key", [
    ("Assembly", "assembly"), ("Unix Assembly", "assembly"), ("Motorola 68K Assembly", "assembly"),
    ("Game Boy Assembly", "assembly"), ("asm", "assembly"), ("NASM", "assembly"), ("gas", "assembly"), ("assembly", "assembly"),
    ("HLSL", "hlsl"), ("hlsl", "hlsl"), ("GLSL", "glsl"), ("Cuda", "cuda"), ("CUDA", "cuda"), ("cu", "cuda"),
    ("WGSL", "wgsl"), ("XML", "xml"), ("xml", "xml"), ("TOML", "toml"), (" toml ", "toml")])
def test_new_labels_resolve_only_when_extended(label, key):
    assert canonical_from_label(label) is None
    assert canonical_from_label(label, True) == key


@pytest.mark.parametrize("label", ["XSLT", "ShaderLab", "LLVM", "WebAssembly", "Metal", "HXML", "Swift", "", None])
def test_neighbouring_labels_are_not_swept_in(label):
    assert canonical_from_label(label, True) is None


@pytest.mark.parametrize("path, key", [
    ("boot/start.asm", "assembly"), ("arch/x86/entry.S", "assembly"), ("arch/arm/head.s", "assembly"), ("a/b.nasm", "assembly"),
    ("shaders/lit.hlsl", "hlsl"), ("shaders/common.hlsli", "hlsl"), ("shaders/a.glsl", "glsl"), ("a/b.vert", "glsl"),
    ("a/b.frag", "glsl"), ("k/gemm.cu", "cuda"), ("k/gemm.cuh", "cuda"), ("s/a.wgsl", "wgsl"), ("res/layout.xml", "xml"),
    ("pyproject.toml", "toml")])
def test_new_paths_resolve_only_when_extended(path, key):
    assert canonical_from_path(path) is None
    assert canonical_from_path(path, True) == key


def test_inc_is_assembly_by_label_only():
    assert canonical_from_path("lib/defs.inc", True) is None  # PHP/Pascal/C include files share the extension
    assert canonical_from_label("Assembly", True) == "assembly"


def test_scope_gate_keeps_new_languages_for_a_source_that_asks_for_them():
    spec = make_spec(languages=["python", "assembly", "xml"])
    kept = LanguageScopeGate().check(mk_row("mov eax, 1\n" * 30, lang="Unix Assembly", path="a.s"), ctx_for(spec))
    assert kept.verdict is Verdict.KEEP
    kept = LanguageScopeGate().check(mk_row("<a/>\n" * 30, lang="", path="a/b.xml"), ctx_for(spec))
    assert kept.verdict is Verdict.KEEP
    out_of_source = LanguageScopeGate().check(mk_row("x" * 100, lang="GLSL", path="a.glsl"), ctx_for(spec))
    assert (out_of_source.verdict, out_of_source.reason) == (Verdict.DROP, "lang_not_in_source_scope")
    # the 25-language mapping still works inside an extended source
    assert LanguageScopeGate().check(mk_row("x = 1\n" * 30, lang="Python"), ctx_for(spec)).verdict is Verdict.KEEP


def test_adapter_prefilter_resolves_new_languages_only_for_sources_that_list_them(tmp_path):
    ft = pa.struct([("file_path", pa.string()), ("content", pa.string()), ("language", pa.string()),
                    ("license_type", pa.string()), ("detected_licenses", pa.list_(pa.string())),
                    ("file_timestamp", pa.int64()), ("content_id", pa.string()), ("is_vendor", pa.bool_())])
    def f(path, lang):
        return {"file_path": path, "content": "x\n" * 50, "language": lang, "license_type": "permissive",
                "detected_licenses": ["MIT"], "file_timestamp": 1717200000, "content_id": path, "is_vendor": False}
    tbl = pa.Table.from_pylist([{"repo_path": "o/r", "files": [f("a.py", "Python"), f("b.asm", "Assembly"), f("c.xml", "XML")]}],
                               schema=pa.schema([("repo_path", pa.string()), ("files", pa.list_(ft))]))
    d = tmp_path / "v3"
    d.mkdir()
    pq.write_table(tbl, d / "part-0.parquet")
    for langs, expect in ((["python"], ["a.py"]), (["python", "assembly", "xml"], ["a.py", "b.asm", "c.xml"])):
        ad = StackV3TrainAdapter(d, name="x", config={"prefilter_languages": True},
                                 languages=make_spec(languages=langs).languages)
        got = [r.path for u in ad.units() for r in ad.rows(u)]
        assert got == expect


# --------------------------------------------------------------------------- comment forms and the English gate

COMMENT_CASES = {
    "assembly": [("mov eax, 1 ; load the counter\n", "; load the counter"),
                 ("addi t0, t0, 1 # increment the counter\n", "# increment the counter"),
                 ("add x0, x0, x1 // bump the counter\n", "// bump the counter"),
                 ("mov r0, r1 @ copy the value\n", "@ copy the value"),
                 ("start:\n/* entry point\n   spans lines */\nnop\n", "/* entry point\n   spans lines */")],
    "hlsl": [("float4 c; // the colour\n", "// the colour"), ("/* sample\n the texture */\nfloat4 x;\n", "/* sample\n the texture */")],
    "glsl": [("void main() {} // entry\n", "// entry"), ("/* shared uniforms */\nuniform mat4 m;\n", "/* shared uniforms */")],
    "cuda": [("__global__ void k() {} // kernel\n", "// kernel"), ("/* launch\n config */\nint x;\n", "/* launch\n config */")],
    "wgsl": [("var<private> x: f32; // state\n", "// state"), ("/* compute\n entry */\nfn f() {}\n", "/* compute\n entry */")],
    "xml": [("<a>1</a><!-- inline note -->\n", "<!-- inline note -->"), ("<!--\n multi line\n note -->\n<b/>\n", "<!--\n multi line\n note -->")],
    "toml": [("name = \"x\" # the package name\n", "# the package name"), ("# top comment\n[tool]\n", "# top comment")],
}


@pytest.mark.parametrize("lang, text, expected", [(lg, t, e) for lg, cases in COMMENT_CASES.items() for t, e in cases])
def test_comment_spans_find_each_comment_form(lang, text, expected):
    spans = comment_spans(lang, text)
    assert [text[a:b] for a, b in spans] == [expected]


@pytest.mark.parametrize("lang, text", [
    ("assembly", 'msg: .ascii "a ; b # c // d @ e"\n'),
    ("toml", 'title = "a # not a comment"\nurl = \'http://x#y\'\n'),
    ("hlsl", 'string s = "// not a comment";\n'),
    ("glsl", 'const string s = "/* nor this */";\n'),
])
def test_markers_inside_strings_are_not_comments(lang, text):
    assert comment_spans(lang, text) == []


def test_arm_immediate_hash_swallows_the_rest_of_the_line_but_only_as_comment_text():
    """Known imprecision: ``#`` is a comment marker for GAS on x86/RISC-V/MIPS, so an ARM ``#imm`` opens a span. The span is
    comment text for the English gate only; it never removes code from a kept file."""
    text = "add x0, x0, #1 // bump the counter\n"
    assert [text[a:b] for a, b in comment_spans("assembly", text)] == ["#1 // bump the counter"]


def test_xml_has_no_line_comment_and_cuda_has_no_hash_comment():
    assert comment_spans("xml", "<a href='x'>text // not a comment # nor this</a>\n") == []
    assert comment_spans("cuda", "#include <cuda.h>\n#define N 4\n") == []


_EN_ASM = ("; This routine copies the buffer from the source to the destination and returns the number of bytes that were "
           "copied. It should not be used with overlapping regions because the result is undefined when they overlap. "
           "The caller must set the counter before the loop starts and then check the value that is returned.\n")
_ZH = "; 这个函数用于计算输入列表中所有元素的加权总和并返回结果处理边界条件时需要特别注意空列表和负数的情况\n" * 6


@pytest.mark.parametrize("lang, label, path, line_prefix", [
    ("assembly", "Assembly", "a.asm", ";"), ("toml", "TOML", "a.toml", "#"), ("hlsl", "HLSL", "a.hlsl", "//"),
    ("xml", "XML", "a.xml", "<!--")])
def test_english_gate_judges_the_new_languages(lang, label, path, line_prefix):
    spec = make_spec(languages=ALL_NEW_SPEC + ["python"])
    en = _EN_ASM.replace(";", line_prefix, 1)
    zh = _ZH.replace(";", line_prefix)
    if line_prefix == "<!--":
        en = "<!-- " + " ".join(_EN_ASM.split()[1:]) + " -->\n"
        zh = "<!-- " + _ZH.replace("; ", "").replace("\n", "") + " -->\n"
    code = {"assembly": "mov eax, 1\nret\n", "toml": "[a]\nb = 1\n", "hlsl": "float4 f;\n", "xml": "<a/>\n"}[lang]
    gate = EnglishScopeGate()
    kept = mk_row(en + code, lang=label, path=path)
    assert LanguageScopeGate().check(kept, ctx_for(spec)).verdict is Verdict.KEEP and kept.lang == lang
    res = gate.check(kept, ctx_for(spec))
    assert res.verdict is Verdict.KEEP and kept.upstream["english"]["comment_letters"] >= 200
    dropped = mk_row(zh + code, lang=label, path=path)
    LanguageScopeGate().check(dropped, ctx_for(spec))
    res = gate.check(dropped, ctx_for(spec))
    assert (res.verdict, res.reason) == (Verdict.DROP, "non_english_comments")


# --------------------------------------------------------------------------- the new-languages prefilter pass

def _load(name):
    spec = importlib.util.spec_from_file_location(name, GCP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pf_new():
    return _load("stackv3_prefilter_newlangs")


@pytest.fixture(scope="module")
def pf_old():
    return _load("stackv3_prefilter")


def test_prefilter_label_table_matches_extra_langs(pf_new, pf_old):
    assert pf_new.LABELS == extra_langs.EXTRA_LABEL_MAP
    assert set(pf_new.LABELS.values()) == set(NEW)
    assert not set(pf_new.LABELS) & set(pf_old.LABELS)  # disjoint from the 25-language pass
    assert not set(pf_new.LABELS.values()) & set(pf_old.LABELS.values())
    assert pf_new.MAX_FILE_BYTES == reuse.MAX_FILE_BYTES


def _shard(path: Path, repos):
    ft = pa.struct([("content_id", pa.string()), ("content", pa.string()), ("size_bytes", pa.int64()),
                    ("file_path", pa.string()), ("file_timestamp", pa.int64()), ("language", pa.string()),
                    ("license_type", pa.string()), ("detected_licenses", pa.list_(pa.string())), ("is_vendor", pa.bool_())])
    md = pa.struct([("stars", pa.int64()), ("forks", pa.int64()), ("repo_created_at", pa.string()), ("is_fork", pa.bool_()),
                    ("commit_count", pa.int64())])
    schema = pa.schema([("repo_path", pa.string()), ("repo_id", pa.string()), ("commit_id", pa.string()),
                        ("github_metadata", md), ("files", pa.list_(ft))])
    rows = [{"repo_path": n, "repo_id": n + "#", "commit_id": "c", "github_metadata": {"stars": 1, "forks": 0,
             "repo_created_at": "2020-01-01", "is_fork": False, "commit_count": 3}, "files": fs} for n, fs in repos]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, row_group_size=2)


def _f(path, lang, size=100, lic="permissive", vendor=False):
    return {"content_id": path, "content": "x" * min(size, 10), "size_bytes": size, "file_path": path, "file_timestamp": 1,
            "language": lang, "license_type": lic, "detected_licenses": ["MIT"], "is_vendor": vendor}


def test_prefilter_newlangs_keeps_only_the_new_languages(tmp_path, pf_new, pf_old):
    old_labels = sorted(pf_old.LABELS)
    repos = [("o/a", [_f("k.s", "Unix Assembly", 10), _f("m.asm", "Assembly", 20), _f("s.hlsl", "HLSL", 30),
                      _f("s.glsl", "GLSL", 40), _f("g.cu", "Cuda", 50), _f("w.wgsl", "WGSL", 60), _f("l.xml", "XML", 70),
                      _f("p.toml", "TOML", 80)]),
             ("o/b", [_f("x.py", "Python"), _f("y.md", "Markdown"), _f("z.json", "JSON"), _f("t.tsx", "TSX")]
              + [_f(f"f{i}", lb) for i, lb in enumerate(old_labels)]),
             ("o/c", [_f("n.asm", "Assembly", 11, lic="no_license"), _f("v.xml", "XML", 12, vendor=True),
                      _f("big.xml", "XML", pf_new.MAX_FILE_BYTES + 1), _f("edge.xml", "XML", pf_new.MAX_FILE_BYTES),
                      _f("o.swift", "Swift"), _f("l.ll", "LLVM"), _f("sl.shader", "ShaderLab"), _f("x.xsl", "XSLT"),
                      _f("m68.asm", "Motorola 68K Assembly", 13)]),
             ("o/d", [_f("only_old.rs", "Rust")])]
    src, dst = tmp_path / "in.parquet", tmp_path / "out.parquet"
    _shard(src, repos)
    stats = pf_new.run(str(src), str(dst))
    out = pq.read_table(dst).to_pylist()
    assert sorted(r["file_path"] for r in out) == sorted(
        ["k.s", "m.asm", "s.hlsl", "s.glsl", "g.cu", "w.wgsl", "l.xml", "p.toml", "edge.xml", "m68.asm"])
    assert {r["lang"] for r in out} == set(NEW)
    assert {r["language"] for r in out} <= set(pf_new.LABELS)
    assert all(r["license_type"] == "permissive" for r in out)
    assert stats["kept_files"] == 10 and stats["oversize_files"] == 1 and stats["oversize_bytes"] == pf_new.MAX_FILE_BYTES + 1
    assert stats["by_lang"]["xml"] == {"files": 2, "bytes": 70 + pf_new.MAX_FILE_BYTES}
    assert stats["by_lang"]["assembly"] == {"files": 3, "bytes": 10 + 20 + 13}
    assert sum(v["files"] for v in stats["by_lang"].values()) == stats["kept_files"]
    assert {"repo_path", "repo_id", "commit_id", "stars", "content", "file_path", "lang"} <= set(out[0])
    # the 25-language pass over the same shard keeps none of them: the two outputs are disjoint
    old_dst = tmp_path / "old.parquet"
    pf_old.run(str(src), str(old_dst))
    assert not {r["file_path"] for r in pq.read_table(old_dst).to_pylist()} & {r["file_path"] for r in out}


def test_prefilter_newlangs_writes_a_valid_empty_file_when_nothing_matches(tmp_path, pf_new):
    src, dst = tmp_path / "in.parquet", tmp_path / "out.parquet"
    _shard(src, [("o/a", [_f("x.py", "Python")])])
    stats = pf_new.run(str(src), str(dst))
    assert stats["kept_files"] == 0 and pq.read_table(dst).num_rows == 0


def test_original_prefilter_is_untouched_by_the_new_languages(pf_old):
    assert not set(pf_old.LABELS.values()) & set(NEW)
    assert len(set(pf_old.LABELS.values())) == 25 and not hasattr(pf_old, "MAX_FILE_BYTES")


def test_newlangs_startup_script_only_touches_its_own_prefix():
    new = (GCP / "stackv3_prefilter_newlangs_startup.sh").read_text(encoding="utf-8")
    old = (GCP / "stackv3_prefilter_startup.sh").read_text(encoding="utf-8")
    assert "stackv3_prefilter/" not in new
    gs = re.findall(r"gs://\$BUCKET/(\S+?)[\"\s]", new)
    assert gs and all(p.startswith("stackv3_prefilter_newlangs/") for p in gs)
    same = new.replace("stackv3_prefilter_newlangs/", "stackv3_prefilter/").replace("curl -sf -H", "curl -s -H")
    assert same.splitlines()[2:] == old.splitlines()[2:]  # line 2 is the header comment; the only other change is curl -f
    assert 'curl -sf -H "Metadata-Flavor: Google" $MD/parallel || echo 16' in new


# --------------------------------------------------------------------------- licence scanning in the new languages' own comment syntax

from import_external.licence import FileLicenceScanner, LicencePolicy  # noqa: E402

_SCAN = FileLicenceScanner(LicencePolicy(), texts={})
_NOTICE = "Released under GPL v3 and later, see the licence file"
_CODE = {"assembly": "start:\n    mov eax, 1\n    ret\n", "hlsl": "float4 f;\n", "glsl": "void main() {}\n",
         "cuda": "__global__ void k() {}\n", "wgsl": "fn f() {}\n", "xml": "<a/>\n", "toml": "[a]\nb = 1\n"}
_FORMS = {  # language -> comment openers/closers carrying a notice
    "assembly": [("; ", ""), ("@ ", ""), ("# ", ""), ("// ", ""), ("/* ", " */")],
    "hlsl": [("// ", ""), ("/* ", " */")], "glsl": [("// ", ""), ("/* ", " */")], "cuda": [("// ", ""), ("/* ", " */")],
    "wgsl": [("// ", ""), ("/* ", " */")], "xml": [("<!-- ", " -->")], "toml": [("# ", "")],
}
_ASM_FILLER = {"assembly": "mov eax, 1\n" * 3}


def _licence_cases():
    for lang, forms in _FORMS.items():
        for op, cl in forms:
            yield lang, op, cl, "header"
            yield lang, op, cl, "body"


@pytest.mark.parametrize("lang, op, cl, where", list(_licence_cases()))
def test_copyleft_notice_in_each_new_languages_comment_is_dropped(lang, op, cl, where):
    note = f"{op}{_NOTICE}{cl}\n"
    code = _CODE[lang]
    text = note + code if where == "header" else code + (code * 6) + note + code
    for label in (lang, {"assembly": "Assembly", "xml": "XML", "toml": "TOML", "cuda": "Cuda"}.get(lang, lang.upper())):
        res = _SCAN.scan(text, label, None)
        assert res.drop_reason == "copyleft_header", (label, where, res.drop_reason)
    clean = code + (code * 6) + f"{op}A plain note about the loop counter{cl}\n"
    assert _SCAN.scan(clean, lang, None).drop_reason is None


def test_the_same_notice_after_a_semicolon_is_not_a_comment_for_the_shared_fallback():
    """The 25 are untouched: ``;`` is not a body-comment start for an unknown language, and JSON/Markdown stay as before."""
    text = _CODE["assembly"] * 7 + "; " + _NOTICE + "\n"
    assert _SCAN.scan(text, "somethingelse", None).drop_reason is None
    assert licence._BODY_COMMENT_START == ("//", "#", "/*", "--", "<!--", "rem ")


# --------------------------------------------------------------------------- the string scanner is linear

def _old_skip(text, i, q, n):
    j = i + 1
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == q:
            return j + 1
        if c == "\n":
            return -1
        j += 1
    return -1


def test_skip_string_with_memo_equals_the_original_everywhere():
    import random
    rng = random.Random(7)
    for _ in range(300):
        text = "".join(rng.choice("\\\"'\nab ") for _ in range(rng.randint(0, 60)))
        dead = {"\"": set(), "'": set()}
        for i, ch in enumerate(text):
            if ch in dead:
                assert langscope._skip_string(text, i, ch, len(text), dead[ch]) == _old_skip(text, i, ch, len(text))


@pytest.mark.parametrize("lang", ["python", "c", "javascript", "assembly", "toml", "shell", "html"])
def test_pathological_unclosed_quote_line_is_linear(lang):
    import time
    line = '\\"' * (500_000)  # 1 MB: escaped quotes that never close
    t0 = time.perf_counter()
    comment_spans(lang, line + "\n")
    comment_spans(lang, ("'" + "\\'") * 300_000 + "\n")
    assert time.perf_counter() - t0 < 3.0  # linear is ~0.25 s per call; generous for a loaded machine (quadratic would take hours)


def test_scan_comments_results_unchanged_by_the_memo():
    import random
    rng = random.Random(11)
    cfgs = [langscope._FAMILY[k] for k in ("c", "python", "shell", "toml", "assembly", "javascript")]
    saved = langscope._skip_string
    for _ in range(300):
        text = "".join(rng.choice("\\\"'`\n#/;*ab ") for _ in range(rng.randint(0, 80)))
        for cfg in cfgs:
            new = langscope._scan_comments(text, cfg)
            langscope._skip_string = lambda t, i, q, n, dead=None: _old_skip(t, i, q, n)
            try:
                old = langscope._scan_comments(text, cfg)
            finally:
                langscope._skip_string = saved
            assert new == old
