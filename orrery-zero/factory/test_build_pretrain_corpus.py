"""Unit tests for the pretrain corpus builder (split, near-dup, subsets, budget)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_pretrain_corpus as B  # noqa: E402

# ORRERY_TOK32K_DIR lets a lane worktree (which has no sibling tokenizer checkout) run the tok32k tests.
TOKENIZER_DIR = next(
    (
        c
        for c in (
            Path(os.environ["ORRERY_TOK32K_DIR"]) if os.environ.get("ORRERY_TOK32K_DIR") else None,
            REPO_ROOT.parent.parent / "orrery-zero" / "tokenizer" / "tok32k_code_v2",
        )
        if c is not None and (c / "tokenizer.json").is_file()
    ),
    None,
)


@pytest.fixture(autouse=True)
def _synthetic_licenses(monkeypatch):
    for repo in ("alpha", "beta", "gamma", "p", "q"):
        monkeypatch.setitem(B._LICENSE_BY_REPO, repo, "permissive-retained")


def _doc(doc_id: str, source: str, text: str) -> dict:
    return {"id": doc_id, "source": source, "repo": B.canon_repo_name(source), "text": text}


def _body(tag: str, n: int = 12) -> str:
    return "\n".join(f"value_{tag}_{i} = compute_something({i}, '{tag}')" for i in range(n)) + "\n"


def test_canon_repo_name_case_and_version():
    assert B.canon_repo_name("SymPy-1.14.0") == B.canon_repo_name("sympy-1.14.0") == "sympy"
    assert B.canon_repo_name("networkx-3.5") == B.canon_repo_name("networkx-3.7") == "networkx"
    assert B.canon_repo_name("boost-math-boost-1.89.0") == "boost-math"
    assert B.canon_repo_name("torch-2.14.1+cu130") == "torch"
    assert B.canon_repo_name("scikit-image-0.25.2") == "scikit-image"


def test_substantive_lines():
    text = "short\n    }\n    ------------\n  return value_a + value_b  \n\n#include <vector>\n"
    assert B.substantive_lines(text) == ["return value_a + value_b", "#include <vector>"]


def test_split_rows_by_repo_groups_case_and_versions():
    rows = [
        _doc("a", "SymPy-1.14.0", "x"),
        _doc("b", "sympy-1.14.0", "x"),
        _doc("c", "networkx-3.5", "x"),
        _doc("d", "networkx-3.7", "x"),
        _doc("e", "numpy-2.3.5", "x"),
    ]
    val, train = B.split_rows_by_repo(rows, ["sympy", "NetworkX-9.9"])
    assert sorted(r["id"] for r in val) == ["a", "b", "c", "d"]
    assert [r["id"] for r in train] == ["e"]
    assert not ({r["repo"] for r in val} & {r["repo"] for r in train})
    with pytest.raises(ValueError):
        B.split_rows_by_repo(rows, ["nope"])


def test_parse_version_and_newest_first_order():
    assert B.parse_source_version("numpy-2.5.5") == (2, 5, 5)
    assert B.parse_source_version("boost-math-boost-1.89.0") == (1, 89, 0)
    assert B.parse_source_version("bigcode-code-blocks") == ()
    docs = [_doc("x/1", "numpy-2.3.5", ""), _doc("x/1", "numpy-2.5.5", ""), _doc("x/1", "numpy-2.10.0", "")]
    ordered = [d["source"] for d in sorted(docs, key=B.newest_first_key)]
    assert ordered == ["numpy-2.10.0", "numpy-2.5.5", "numpy-2.3.5"]


def test_near_dup_keeps_newest_and_drops_old_copy():
    base = _body("same", 20)
    old = _doc("pkg/mod.py", "pkg-1.0.0", base)
    new = _doc("pkg/mod.py", "pkg-2.0.0", base + "extra_line_added = 1234567\n")
    other = _doc("pkg/other.py", "pkg-1.0.0", _body("other", 20))
    kept, stats = B.near_dup_filter([old, other, new])
    assert new in kept and other in kept and old not in kept
    assert stats["docs_dropped"] == 1 and stats["docs_kept"] == 2
    assert stats["docs_dropped_by_repo"] == {"pkg": 1}
    # deterministic regardless of input order
    kept2, _ = B.near_dup_filter([new, old, other])
    assert [d["source"] + d["id"] for d in kept] == [d["source"] + d["id"] for d in kept2]


def test_near_dup_threshold_boundary_and_seed_lines():
    a = _doc("a", "r-1.0", "\n".join(f"unique line number {i:03d}" for i in range(10)))
    # 8 of 10 lines shared -> exactly 0.8 -> dropped; 7 of 10 -> kept
    b8 = _doc("b", "r-0.9", "\n".join([f"unique line number {i:03d}" for i in range(8)] + ["fresh line aaaaa", "fresh line bbbbb"]))
    b7 = _doc("c", "r-0.8", "\n".join([f"unique line number {i:03d}" for i in range(7)] + [f"fresh line {k}{k}{k}{k}" for k in "abc"]))
    kept, _ = B.near_dup_filter([a, b8, b7])
    assert [d["id"] for d in kept] == ["a", "c"]
    # seeds count as seen but are not returned
    kept_seed, stats = B.near_dup_filter([a], seed_lines=B.substantive_lines(a["text"]))
    assert kept_seed == [] and stats["docs_dropped"] == 1
    # docs without substantive lines are kept
    tiny = _doc("t", "r-1.0", "x\n}\n")
    assert B.near_dup_filter([tiny])[0] == [tiny]


def test_subsets_are_nested_and_roughly_proportional():
    ids = [f"doc/{i}" for i in range(4000)]
    s25 = set(B.select_subset(ids, 0.25, id_of=lambda x: x))
    s50 = set(B.select_subset(ids, 0.5, id_of=lambda x: x))
    assert s25 < s50
    assert 0.2 < len(s25) / len(ids) < 0.3 and 0.45 < len(s50) / len(ids) < 0.55
    assert B.doc_subset_key("doc/1") == B.doc_subset_key("doc/1")


def test_budget_ok():
    m = {"unique_train_tokens": 100, "true_unique_train_tokens": 100}
    assert B.budget_ok(400, m) is True
    assert B.budget_ok(401, m) is False
    assert B.budget_ok(1, {"unique_train_tokens": 10}) is True
    assert B.budget_ok(41, {"unique_train_tokens": 10}) is False
    with pytest.raises(KeyError):
        B.budget_ok(1, {})


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.mark.skipif(TOKENIZER_DIR is None, reason="tok32k_code_v2 not available")
def test_end_to_end_repo_split_with_subsets(tmp_path):
    found = tmp_path / "found"
    cpt = tmp_path / "cpt"
    found.mkdir()
    cpt.mkdir()
    train_rows, dev_rows = [], []
    for i in range(40):
        train_rows.append({"id": f"alpha/m{i}.py", "source": "Alpha-1.0.0", "group": f"alpha/m{i}", "text": _body(f"a{i}", 15)})
    for i in range(10):
        train_rows.append({"id": f"beta/m{i}.py", "source": "beta-2.0.0", "group": f"beta/m{i}", "text": _body(f"b{i}", 15)})
    # older alpha copy of m0 (near dup) in the cpt corpus under a different case/version
    cpt_rows = [{"id": "alpha/m0.py", "source": "alpha-0.9.0", "group": "alpha/m0", "text": _body("a0", 15) + "tail_line_extra = 5\n"}]
    dev_rows.append({"id": "gamma/g0.py", "source": "gamma-1.0.0", "group": "gamma/g0", "text": _body("g0", 15)})
    _write_jsonl(found / "train_documents.jsonl", train_rows)
    _write_jsonl(found / "dev_documents.jsonl", dev_rows)
    _write_jsonl(cpt / "train_documents.jsonl", cpt_rows)
    _write_jsonl(cpt / "dev_documents.jsonl", [])
    out = tmp_path / "out"
    m = B.build_pretrain_corpus(
        foundation_dir=found,
        cpt_dir=cpt,
        tokenizer_dir=TOKENIZER_DIR,
        out_dir=out,
        manifest_out=out / "PRETRAIN-CORPUS-MANIFEST.json",
        min_val_tokens=1,
        decontaminate=False,
        split_by="repo",
        heldout_repos=["gamma"],
        near_dup=True,
        subset_fractions=(0.25, 0.5),
        shard_tokens=500,
    )
    assert m["split_policy"] == "disjoint_whole_repo"
    assert m["repos_by_split"] == {"train": ["alpha", "beta"], "val": ["gamma"]}
    assert m["near_dup"]["docs_dropped"] >= 1
    assert m["true_unique_train_tokens"] == m["unique_train_tokens"]
    assert B.budget_ok(m["max_recommended_budget_tokens"], m)
    assert not B.budget_ok(m["max_recommended_budget_tokens"] + 1, m)
    assert set(m["subsets"]) == {"0.25", "0.5"}
    assert m["subsets"]["0.25"]["docs"] <= m["subsets"]["0.5"]["docs"] <= m["unique_train_docs"]
    assert m["subsets"]["0.5"]["train_tokens"] <= m["unique_train_tokens"]
    # a second run into the same dir must refuse (never overwrite)
    with pytest.raises(FileExistsError):
        B.build_pretrain_corpus(
            foundation_dir=found, cpt_dir=cpt, tokenizer_dir=TOKENIZER_DIR, out_dir=out,
            manifest_out=out / "x.json", min_val_tokens=1, decontaminate=False, split_by="repo", heldout_repos=["gamma"],
        )


def test_v2_flags_default_off_signature(tmp_path, monkeypatch):
    import inspect

    # Default paths derive from the work root; pin it so the test does not depend on the checkout layout.
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(tmp_path))

    sig = inspect.signature(B.build_pretrain_corpus).parameters
    assert sig["split_by"].default == "module_family"
    assert sig["near_dup"].default is False
    assert tuple(sig["subset_fractions"].default) == ()
    args = B._parse_args(["--no-cpt"])
    assert args.split_by == "module_family" and not args.near_dup_filter and args.subset_fractions == ""
    assert args.manifest_out is None


@pytest.mark.skipif(TOKENIZER_DIR is None, reason="tok32k_code_v2 not available")
def test_default_path_has_no_v2_keys_and_is_deterministic(tmp_path):
    found = tmp_path / "found"
    found.mkdir()
    rows = [{"id": f"p/m{i}.py", "source": "p-1.0.0", "group": f"p/m{i}", "text": _body(f"x{i}", 15)} for i in range(12)]
    _write_jsonl(found / "train_documents.jsonl", rows)
    _write_jsonl(found / "dev_documents.jsonl", [{"id": "q/z.py", "source": "q-1.0.0", "group": "q/z", "text": _body("z", 15)}])
    shas = []
    for name in ("o1", "o2"):
        out = tmp_path / name
        m = B.build_pretrain_corpus(
            foundation_dir=found, cpt_dir=None, tokenizer_dir=TOKENIZER_DIR, out_dir=out,
            manifest_out=out / "m.json", min_val_tokens=1, decontaminate=False, shard_tokens=500,
        )
        assert not ({"split_by", "near_dup", "subsets", "true_unique_train_tokens", "repos_by_split"} & set(m))
        assert m["split_policy"] == "disjoint_normalized_repo_module_family"
        shas.append([json.loads((out / "manifest.json").read_text())["shards"]])
    assert shas[0] == shas[1]


GOLDEN_BASE_SHA256 = {
    "heldout_repo_split.jsonl": "a8162f229325f56e67c0f3df86f83a8e36523ba1db0cc8388f252ea103c266a2",
    "val.bin": "993c98f670e324a4c653dbc2354dfcac51a803a39ab18772595c21710067feeb",
    "train_000.bin": "417871340063269a547432afcb28dd640d1dc1e2e7f82f6ea8eb2f4ad4a0632f",
    "train_001.bin": "b72e816f9453367adcbd079425a3f65f331ce700aaf96ea278972dfe0bce0cf8",
    "train_002.bin": "b6e0aa4dc0bf28d6b96c8038c24c3af80f11a524dc7048ec2c7317fdeb905e9f",
    "train_003.bin": "3d28217c1453fb357f10532a28649d59aa0b1b5a8cde71a12ef1d17eb4753b16",
    "train_004.bin": "cfb82d27dee7a5c201cf8c295d1ba5141601ed813620884a11b41fd165a2bd34",
    "train_005.bin": "a8cad01a39b8f2f55df97da74e82ed8d1bb1154f5fe1fde720cad365595c7520",
}


@pytest.mark.skipif(TOKENIZER_DIR is None, reason="tok32k_code_v2 not available")
def test_default_args_match_base_commit_golden(tmp_path):
    """Default-args output must be byte-identical to the base commit 242403e builder (hashes pinned from it)."""
    import hashlib

    found = tmp_path / "found"
    found.mkdir()
    rows = [{"id": f"p/m{i}.py", "source": "p-1.0.0", "group": f"p/m{i}", "text": _body(f"x{i}", 15)} for i in range(12)]
    _write_jsonl(found / "train_documents.jsonl", rows)
    _write_jsonl(found / "dev_documents.jsonl", [{"id": "q/z.py", "source": "q-1.0.0", "group": "q/z", "text": _body("z", 15)}])
    out = tmp_path / "out"
    B.build_pretrain_corpus(
        foundation_dir=found, cpt_dir=None, tokenizer_dir=TOKENIZER_DIR, out_dir=out,
        manifest_out=out / "m.json", min_val_tokens=1, decontaminate=False, shard_tokens=500,
    )
    got = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir()
        if p.name.endswith(".bin") or p.name == "heldout_repo_split.jsonl"
    }
    assert got == GOLDEN_BASE_SHA256


def test_split_heldout_by_overlap(tmp_path):
    import split_heldout_by_overlap as S

    train_doc = "\n".join(f"shared_statement_number_{i} = {i}" for i in range(10))
    train_lines = S.build_train_line_set([train_doc])
    held = tmp_path / "held.jsonl"
    rows = [
        {"id": "dup", "repo": "r", "num_tokens": 10, "text": train_doc},
        {"id": "half", "repo": "r", "num_tokens": 20, "text": "\n".join([f"shared_statement_number_{i} = {i}" for i in range(2)] + [f"brand new line {i:03d}" for i in range(8)])},
        {"id": "fresh", "repo": "s", "num_tokens": 30, "text": "\n".join(f"completely different {i:03d}" for i in range(10))},
        {"id": "edge", "repo": "s", "num_tokens": 5, "text": "\n".join([f"shared_statement_number_{i} = {i}" for i in range(2)] + [f"other line {i:03d}" for i in range(8)])},
    ]
    _write_jsonl(held, rows)
    out = tmp_path / "split"
    summary = S.split_heldout(held, train_lines, out)
    clean = [json.loads(l)["id"] for l in (out / "heldout_clean.jsonl").read_text().splitlines()]
    overlap = [json.loads(l)["id"] for l in (out / "heldout_overlap.jsonl").read_text().splitlines()]
    # 2/10 shared lines is exactly the 20% threshold and counts as overlap
    assert overlap == ["dup", "half", "edge"] and clean == ["fresh"]
    assert summary["docs_total"] == 4 and summary["clean"]["docs"] + summary["overlap"]["docs"] == 4
    assert (out / "heldout_overlap_summary.json").is_file()
