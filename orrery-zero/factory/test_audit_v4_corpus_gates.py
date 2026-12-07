"""Offline tests for audit_v4_corpus_gates (C2-1): planted near-dup, exact pair, Python-2 file, C-macro file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audit_v4_corpus_gates as A  # noqa: E402
from import_external.minhash import MinHasher  # noqa: E402
from import_external.parsing import ParserRegistry, PythonAstParser  # noqa: E402


def _py(i: int, n: int = 40) -> str:
    return "\n".join(f"def func_{i}_{j}(arg_{j}, other_{i}):\n    return arg_{j} * {i + j} + other_{i}" for j in range(n)) + "\n"


def _near(text: str) -> str:
    return text.replace("func_1_3(", "renamed_func(", 1) + "# trailing note\n"


@pytest.fixture(scope="module")
def hasher() -> MinHasher:
    return MinHasher()


def _docs(*texts: str, sha_prefix: str = "") -> list[A.Doc]:
    return [A.Doc(t, f"{sha_prefix}{i:08x}", 0) for i, t in enumerate(texts)]


def test_planted_near_dup_is_found_and_unique_docs_are_not(hasher):
    base = _py(1)
    r = A.analyse_docs("python", _docs(base, _near(base), _py(2), _py(3)), None, hasher)
    nd = r["near_dup"]
    assert nd["clusters"] == 1 and nd["remaining_docs"] == 1 and nd["largest_cluster"] == 2
    # sha1 order keeps the first (base); the removed document is the near copy
    assert nd["remaining_bytes"] == len(_near(base).encode())
    assert 0 < nd["bytes_share"] < 0.5


def test_exact_pair_counts_as_near_dup_and_as_exact_by_sha1(hasher):
    t = _py(7)
    docs = [A.Doc(t, "aaaa0001"), A.Doc(t, "aaaa0001"), A.Doc(_py(8), "bbbb0002")]
    nd = A.analyse_docs("python", docs, None, hasher)["near_dup"]
    assert nd["remaining_docs"] == 1 and nd["exact_dup_docs_by_sha1"] == 1


def test_keeper_is_most_stars_then_lowest_sha1(hasher):
    base = _py(5)
    # sha1 order would keep "0000"; stars override it, and the removed bytes are those of the non-keeper
    docs = [A.Doc(base, "0000aaaa", 0), A.Doc(base + "# longer copy with more bytes\n", "ffff0000", 9)]
    nd = A.analyse_docs("python", docs, None, hasher)["near_dup"]
    assert nd["remaining_bytes"] == len(base.encode())
    docs = [A.Doc(base, "0000aaaa", 0), A.Doc(base + "# longer copy with more bytes\n", "ffff0000", 0)]
    nd = A.analyse_docs("python", docs, None, hasher)["near_dup"]
    assert nd["remaining_bytes"] == len((base + "# longer copy with more bytes\n").encode())


def test_python2_file_is_a_parse_failure_by_docs_and_tokens(hasher):
    py2 = 'import os\nprint "hello %s" % os.name\nexec "x = 1"\n' + "\n".join(f"y{i} = {i}" for i in range(20)) + "\n"
    ok = [_py(i, 5) for i in range(1, 4)]
    r = A.analyse_docs("python", _docs(py2, *ok), PythonAstParser(), hasher)
    p = r["parse"]
    assert p["checked"] == 4 and p["failed"] == 1 and p["parsed_ok"] == 3
    assert p["fail_rate_docs"] == pytest.approx(0.25)
    assert 0 < p["fail_rate_tokens"] < 1 and p["errors"]


def test_c_macro_file_fails_tree_sitter_c_and_plain_c_passes(hasher):
    reg = ParserRegistry().with_tree_sitter(["c"])
    if reg.get("c") is None:
        pytest.skip("tree-sitter-c not installed (see requirements-data.txt)")
    macro = ("#define FOREACH(x, l) for ((x) = (l); (x); (x) = (x)->next)\nint main(void) {\n  struct node *p;\n"
             "  FOREACH(p, list) { use(p); }\n  return 0;\n}\n")
    plain = "int add(int a, int b) { return a + b; }\nint main(void) { return add(1, 2); }\n"
    r = A.analyse_docs("c", _docs(macro, plain), reg.get("c"), hasher)
    assert r["parse"]["failed"] == 1 and r["parse"]["parsed_ok"] == 1
    assert r["parse"]["fail_rate_docs"] == pytest.approx(0.5)


def test_zero_parsed_docs_with_a_parser_is_an_error(hasher):
    class Broken:
        name = "broken"

        def check(self, text):
            return "syntax_error"

    with pytest.raises(A.AuditError, match="0 parsed docs"):
        A.analyse_docs("python", _docs(_py(1, 3), _py(2, 3)), Broken(), hasher)
    with pytest.raises(A.AuditError, match="0 parsed docs"):
        A.analyse_docs("python", [], PythonAstParser(), hasher)
    # a language without a parser is never an error
    assert A.analyse_docs("makefile", _docs("all:\n\techo hi\n"), None, hasher)["parse"] is None


def test_partner_stats_counts_partnered_and_unpartnered_removals(hasher):
    base = _py(11)
    kept = np.vstack([hasher.signature(base), hasher.signature(_py(12))])
    removed = [(_near(base), 10), (_py(99), 30)]
    s = A.partner_stats(removed, kept, hasher)
    assert s["removed_docs"] == 2 and s["with_partner_docs"] == 1 and s["no_partner_docs"] == 1
    assert s["no_partner_share"] == pytest.approx(0.5) and s["no_partner_bytes_share"] == pytest.approx(0.75)


def test_line_rule_replay_removes_the_line_duplicate_only(tmp_path):
    a = "\n".join(f"statement_number_{i} = compute({i})" for i in range(12)) + "\n"
    b = "\n".join(f"other_statement_{i} = different({i})" for i in range(12)) + "\n"
    raw = tmp_path / "python.jsonl"
    rows = [{"text": a}, {"text": b}, {"text": a + "extra_trailing_line = 1\n"}, {"text": "<gh_stars>1-10\n" + a}]
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    removed = list(A.iter_line_rule_removals(raw))
    assert [t for t, _ in removed] == [a + "extra_trailing_line = 1\n", a]
    assert removed[1][1] == len(a.encode())


def _result(lang, docs, nbytes, dup_bytes, removals=None, parse=None):
    return {"lang": lang, "docs": docs, "bytes": nbytes, "sampled": False,
            "near_dup": {"remaining_bytes": dup_bytes, "bytes_share": dup_bytes / nbytes}, "removals": removals, "parse": parse}


def test_decision_rules_fire_and_stay_quiet():
    quiet = [_result("python", 10, 1000, 5), _result("c", 10, 1000, 5)]
    d = A.decide(quiet, {"python": 0.61, "c": 2.0}, sampled=False)
    assert d["rule1_rebuild"]["status"] == "does not fire"
    over_all = [_result("python", 10, 1000, 20)]
    assert A.decide(over_all, {"python": 0.5}, sampled=False)["rule1_rebuild"]["status"] == "FIRES"
    # 2% overall (no fire) but 4% in a language with repeat > 1 -> fires; same 4% with repeat <= 1 -> quiet
    mixed = [_result("lua", 10, 1000, 40), _result("python", 10, 100000, 0)]
    dm = A.decide(mixed, {"lua": 1.5, "python": 0.6}, False)["rule1_rebuild"]
    assert dm["languages_over_3pct_with_repeat_gt_1"] == ["lua"] and dm["status"] == "FIRES"
    big = [_result("lua", 10, 1000, 40), _result("python", 10, 1000000, 0)]
    assert A.decide(big, {"lua": 0.9}, False)["rule1_rebuild"]["status"] == "does not fire"
    sampled = [dict(_result("python", 10, 1000, 0), sampled=True)]
    assert A.decide(sampled, {}, True)["rule1_rebuild"]["status"].startswith("undecided")
    rem = {"removed_docs": 10, "no_partner_share": 0.4}
    r2 = A.decide([_result("css", 10, 1000, 0, removals=rem)], {}, False)["rule2_minhash_only"]
    assert r2["status"] == "FIRES" and r2["fires_for"][0]["lang"] == "css"
    rem["no_partner_share"] = 0.1
    assert A.decide([_result("css", 10, 1000, 0, removals=rem)], {}, False)["rule2_minhash_only"]["fires_for"] == []
    par = {"parser": "x", "fail_rate_tokens": 0.30, "fail_rate_docs": 0.3}
    r3 = A.decide([_result("python", 10, 1000, 0, parse=par)], {"python": 0.61}, False)["rule3_parse_headroom"]
    assert r3["enforceable"] == ["python"]
    par["fail_rate_tokens"] = 0.5
    assert A.decide([_result("python", 10, 1000, 0, parse=par)], {"python": 0.61}, False)["rule3_parse_headroom"]["not_enforceable"] == ["python"]


def test_sampling_is_deterministic_and_rate_bounded():
    docs = [A.Doc("x", f"{i * 2654435761 % (1 << 32):08x}") for i in range(4000)]
    picked = [d for d in docs if A.in_sample(d, 0.1)]
    assert 250 < len(picked) < 550 and picked == [d for d in docs if A.in_sample(d, 0.1)]
    assert all(A.in_sample(d, 1.0) for d in docs)


def _tiny(tmp_path):
    split = tmp_path / "split"
    gen = split / "gen-x"
    (gen / "train").mkdir(parents=True)
    base = _py(21)
    rows = [{"text": base, "sha1": "00000001"}, {"text": _near(base), "sha1": "00000002"}, {"text": _py(22), "sha1": "00000003"}]
    (gen / "train" / "python.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    other = [{"text": "all:\n\techo hi\n" + "\n".join(f"t{i}:\n\techo {i}" for i in range(15)) + "\n", "sha1": "00000009"}]
    (gen / "train" / "makefile.jsonl").write_text("".join(json.dumps(r) + "\n" for r in other), encoding="utf-8")
    raw = tmp_path / "raw"
    raw.mkdir()
    a = "\n".join(f"statement_number_{i} = compute({i})" for i in range(12)) + "\n"
    raw_rows = [{"text": base}, {"text": _py(22)}, {"text": base + "# extra\n"}, {"text": a}]
    (raw / "python.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw_rows), encoding="utf-8")
    return split, raw


def _common(split, raw, tmp_path, out):
    return ["--split-dir", str(split), "--raw-dir", str(raw), "--out", str(out),
            "--shard-manifest", str(tmp_path / "none.json")]


def _stable(out):
    rep = json.loads((out / "report-full.json").read_text(encoding="utf-8"))
    for k in ("wall_seconds", "peak_rss_bytes", "timing", "workers"):
        rep.pop(k)
    md = "\n".join(l for l in (out / "report-full.md").read_text(encoding="utf-8").splitlines() if not l.startswith("- wall:"))
    return json.dumps(rep, sort_keys=True), md


def test_end_to_end_on_a_tiny_split_with_the_b_branch(tmp_path):
    split, raw = _tiny(tmp_path)
    out = tmp_path / "out"
    rc = A.main(_common(split, raw, tmp_path, out) + ["--langs", "python", "--removal-langs", "python"])
    assert rc == 0
    rep = json.loads((out / "report-full.json").read_text(encoding="utf-8"))
    py = rep["languages"][0]
    assert py["near_dup"]["remaining_docs"] == 1 and rep["peak_rss_bytes"] >= 0
    rm = py["removals"]
    assert rm["removed_docs"] == 1 and rm["index"] == "line-rule replay kept set" and rm["index_docs"] == 3
    assert rm["with_partner_docs"] == 1 and rm["no_partner_docs"] == 0
    assert (out / "report-full.md").read_text(encoding="utf-8").startswith("# C2-1")


def test_full_mode_defaults_removal_langs_to_every_language_with_a_raw_file(tmp_path):
    split, raw = _tiny(tmp_path)
    out = tmp_path / "out"
    assert A.main(_common(split, raw, tmp_path, out)) == 0
    rep = json.loads((out / "report-full.json").read_text(encoding="utf-8"))
    by = {r["lang"]: r for r in rep["languages"]}
    assert rep["removal_langs"] == ["python"] and by["python"]["removals"]["removed_docs"] == 1
    assert "removals" not in by["makefile"] and rep["langs_without_removal_data"] == ["makefile"]
    assert rep["decisions"]["rule2_minhash_only"]["not_evaluated_for"] == ["makefile"]
    assert "not evaluated" in (out / "report-full.md").read_text(encoding="utf-8")


def test_paths_are_required(tmp_path, monkeypatch):
    for k in ("ORRERY_SPLIT_DIR", "ORRERY_RAW_DIR", "ORRERY_SHARD_MANIFEST", "ORRERY_AUDIT_OUT"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit):
        A.main(["--out", str(tmp_path)])


def test_workers_output_matches_single_worker(tmp_path):
    split, raw = _tiny(tmp_path)
    o1, o2 = tmp_path / "o1", tmp_path / "o2"
    assert A.main(_common(split, raw, tmp_path, o1) + ["--workers", "1"]) == 0
    assert A.main(_common(split, raw, tmp_path, o2) + ["--workers", "2"]) == 0
    assert _stable(o1) == _stable(o2)


def test_audit_registry_defaults_to_tree_sitter_powershell_and_never_builds_the_pwsh_worker(monkeypatch):
    from import_external import parsing
    from import_external.parsing import ParserUnavailable
    built = []

    class Forbidden:
        def __init__(self, *_a, **_k):
            built.append(1)
            raise AssertionError("pwsh started")

    monkeypatch.setattr(parsing, "PowerShellParser", Forbidden)
    monkeypatch.setattr(A, "_REGISTRIES", {})
    reg = A._registry()
    assert built == []
    ps = reg.get("powershell")
    assert ps is None or ps.name == "tree-sitter-powershell"
    if ps is None:  # no grammar wheel: auditing PowerShell is an error naming the package, not a skipped check
        with pytest.raises(ParserUnavailable, match="tree-sitter-pwsh"):
            A._registry(True)


def test_audit_has_no_pwsh_option(tmp_path):
    with pytest.raises(SystemExit):
        A.main(["--split-dir", str(tmp_path), "--raw-dir", str(tmp_path), "--shard-manifest", str(tmp_path / "m.json"),
                "--out", str(tmp_path / "o"), "--pwsh-second-opinion"])
    assert "pwsh" not in A.__dict__.get("_registry").__code__.co_names
