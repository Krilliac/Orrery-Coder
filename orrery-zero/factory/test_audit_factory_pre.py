"""Regression tests for the 2026-12-06 API-audit findings in the two corpus builders (lane factory-pre).

Each test names the audit finding it pins. Nothing here runs a WASI runtime or a model: seeds and rows are
hand-written fixtures or fakes, and the only executed code is the repository's own hand-authored domain templates.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_pretrain_corpus as B  # noqa: E402


# --------------------------------------------------------------------------------------
# build_pretrain_corpus.py
# --------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _synthetic_licenses(monkeypatch):
    for repo in ("alpha", "beta", "gamma", "p", "q"):
        monkeypatch.setitem(B._LICENSE_BY_REPO, repo, "permissive-retained")


def _body(tag: str, n: int = 12) -> str:
    return "\n".join(f"value_{tag}_{i} = compute_something({i}, '{tag}')" for i in range(n)) + "\n"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def tiny_tokenizer(tmp_path_factory) -> Path:
    """A real (small) tok32k-style ByteLevel BPE with <bos>/<eos>, so end-to-end builds run without the 32k files."""
    from orrery import train_lm

    tok_dir = tmp_path_factory.mktemp("tok_root") / "tok"
    docs = [{"text": _body(f"t{i}", 20)} for i in range(40)]
    train_lm.build_or_load_tokenizer(
        tok_dir, "synthetic/unit-test", "v1", vocab_size=600, sample_bytes=20_000, dataset_iter=docs
    )
    return tok_dir


def _inputs(tmp_path: Path, n_train: int = 12) -> tuple[Path, Path]:
    found = tmp_path / "found"
    found.mkdir()
    rows = [{"id": f"p/m{i}.py", "source": "p-1.0.0", "group": f"p/m{i}", "text": _body(f"x{i}", 15)} for i in range(n_train)]
    _write_jsonl(found / "train_documents.jsonl", rows)
    _write_jsonl(found / "dev_documents.jsonl", [{"id": "q/z.py", "source": "q-1.0.0", "group": "q/z", "text": _body("z", 15)}])
    return found, tmp_path / "out"


def _build(found: Path, out: Path, tok: Path, **kw):
    args = dict(
        foundation_dir=found, cpt_dir=None, tokenizer_dir=tok, out_dir=out,
        manifest_out=out.parent / "pretrain-manifest.json", min_val_tokens=1, decontaminate=False, shard_tokens=500,
    )
    args.update(kw)
    return B.build_pretrain_corpus(**args)


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_audit_11_failed_rebuild_keeps_previous_generation(tmp_path, tiny_tokenizer):
    found, out = _inputs(tmp_path)
    _build(found, out, tiny_tokenizer)
    before = _tree_digest(out)
    assert "manifest.json" in before and any(k.endswith(".bin") for k in before)

    with pytest.raises(RuntimeError, match="min_val_tokens"):
        _build(found, out, tiny_tokenizer, min_val_tokens=10**9)

    assert _tree_digest(out) == before, "a failed rebuild must leave the previous shard set byte-identical"
    assert not B._staging_dir(out).exists() and not B._backup_dir(out).exists()


def test_audit_11_successful_rebuild_swaps_and_keeps_unrelated_files(tmp_path, tiny_tokenizer):
    found, out = _inputs(tmp_path)
    _build(found, out, tiny_tokenizer)
    (out / "NOTES.txt").write_text("keep me", encoding="utf-8")
    (out / "train_099.bin").write_bytes(b"stale shard from an older, longer corpus")

    m = _build(found, out, tiny_tokenizer, seed=7)

    assert (out / "NOTES.txt").read_text(encoding="utf-8") == "keep me"
    assert not (out / "train_099.bin").exists(), "stale shard binaries must not survive a rebuild"
    assert m["num_train_shards"] == len(list(out.glob("train_*.bin")))
    assert not B._staging_dir(out).exists() and not B._backup_dir(out).exists()


def _marked(path: Path) -> Path:
    path.mkdir()
    (path / B._SWAP_MARKER).write_text("x", encoding="utf-8")
    return path


def test_audit_11_interrupted_swap_is_recovered(tmp_path):
    out = tmp_path / "shards"
    backup, stage = _marked(B._backup_dir(out)), _marked(B._staging_dir(out))
    (backup / "manifest.json").write_text("old", encoding="utf-8")
    (stage / "half.bin").write_bytes(b"x")
    # killed between the two renames: out_dir is gone, the old generation sits in the backup
    B._recover_interrupted_swap(out)
    assert (out / "manifest.json").read_text(encoding="utf-8") == "old"
    assert not backup.exists() and not stage.exists() and not (out / B._SWAP_MARKER).exists()
    # killed after the swap but before the backup was deleted: the new generation stays, the backup goes
    _marked(backup)
    (backup / "manifest.json").write_text("older", encoding="utf-8")
    B._recover_interrupted_swap(out)
    assert (out / "manifest.json").read_text(encoding="utf-8") == "old" and not backup.exists()


def test_audit_11_recovery_carries_unrelated_files_before_deleting_the_backup(tmp_path):
    out = tmp_path / "shards"
    out.mkdir()
    (out / "manifest.json").write_text("new", encoding="utf-8")
    backup = _marked(B._backup_dir(out))
    (backup / "manifest.json").write_text("old", encoding="utf-8")
    (backup / "NOTES.txt").write_text("keep me", encoding="utf-8")  # run was killed before this was moved
    (backup / "train_000.bin").write_bytes(b"old shard")
    B._recover_interrupted_swap(out)
    assert (out / "NOTES.txt").read_text(encoding="utf-8") == "keep me"
    assert (out / "manifest.json").read_text(encoding="utf-8") == "new"
    assert not (out / "train_000.bin").exists() and not backup.exists()


def test_audit_11_foreign_staging_or_backup_dirs_are_never_deleted(tmp_path):
    out = tmp_path / "shards"
    for foreign in (B._backup_dir(out), B._staging_dir(out)):
        foreign.mkdir()
        (foreign / "precious.txt").write_text("manual backup", encoding="utf-8")
        with pytest.raises(RuntimeError, match="not created by build_pretrain_corpus"):
            B._recover_interrupted_swap(out)
        assert (foreign / "precious.txt").read_text(encoding="utf-8") == "manual backup"
        (foreign / "precious.txt").unlink()
        foreign.rmdir()


def test_audit_11_out_dir_without_a_name_is_refused(tmp_path, tiny_tokenizer):
    found, _ = _inputs(tmp_path)
    with pytest.raises(ValueError, match="no directory name"):
        _build(found, Path(Path.cwd().anchor), tiny_tokenizer)


def test_audit_11_cleanup_failure_after_the_swap_still_publishes(tmp_path, tiny_tokenizer, monkeypatch):
    found, out = _inputs(tmp_path)
    _build(found, out, tiny_tokenizer)
    real_rmtree = B.shutil.rmtree

    def flaky(path, *a, **k):
        if Path(path) == B._backup_dir(out):
            raise PermissionError("held by an indexer")
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(B.shutil, "rmtree", flaky)
    manifest_out = tmp_path / "pretrain-manifest.json"
    manifest_out.write_text("old", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="previous generation left"):
        m = _build(found, out, tiny_tokenizer, seed=7)
    assert json.loads(manifest_out.read_text(encoding="utf-8"))["num_train_shards"] == m["num_train_shards"]
    assert B._backup_dir(out).exists() and (out / "manifest.json").is_file()
    monkeypatch.setattr(B.shutil, "rmtree", real_rmtree)
    B._recover_interrupted_swap(out)  # the next build finishes the cleanup
    assert not B._backup_dir(out).exists() and not (out / B._SWAP_MARKER).exists()


def test_audit_11_tokenizer_inside_out_dir_is_refused(tmp_path, tiny_tokenizer):
    found, out = _inputs(tmp_path)
    inside = out / "tok"
    inside.mkdir(parents=True)
    with pytest.raises(ValueError, match="must not live inside out_dir"):
        _build(found, out, inside)


def test_audit_29_train_ids_are_compact_uint16_and_text_is_released(tmp_path, tiny_tokenizer, monkeypatch):
    found, out = _inputs(tmp_path)
    seen: list[tuple[type, str, str]] = []
    real = B._write_train_shards

    def spy(out_dir, pairs, shard_tokens, doc_start):
        for doc, ids in pairs:
            seen.append((type(ids), str(getattr(ids, "dtype", "")), doc["text"]))
        return real(out_dir, pairs, shard_tokens, doc_start)

    monkeypatch.setattr(B, "_write_train_shards", spy)
    m = _build(found, out, tiny_tokenizer)
    assert seen and all(t is np.ndarray and dt == "uint16" for t, dt, _ in seen)
    assert all(text == "" for _, _, text in seen), "train doc text must be freed once encoded"
    assert m["unique_train_chars"] > 0, "char totals must survive the text being freed"


def test_audit_29_to_u16_array_checks_range_and_dtype():
    assert B._to_u16_array([0, 65535]).dtype == np.dtype("<u2")
    assert B._pack_u16(np.array([1, 2], dtype="<u2")) == np.array([1, 2], dtype="<u2").tobytes()
    assert B._pack_u16([]) == b""
    for bad in ([-1], [65536]):
        with pytest.raises(ValueError, match="uint16"):
            B._to_u16_array(bad)


def _pairs(lengths):
    return [({"id": str(i)}, np.arange(n, dtype="<u2")) for i, n in enumerate(lengths)]


def test_audit_65_tiny_tail_is_absorbed_into_the_previous_shard(tmp_path):
    # shard_tokens=100: docs 60+60 fill shard 0; the 3-token remainder is < 10% of a shard and must join it.
    records, total = B._write_train_shards(tmp_path, _pairs([60, 60, 3]), 100, doc_start=0)
    assert [r["num_tokens"] for r in records] == [123]
    assert total == 123 and records[0]["doc_range"] == [0, 3]


def test_audit_65_a_real_tail_still_gets_its_own_shard(tmp_path):
    records, total = B._write_train_shards(tmp_path, _pairs([60, 60, 30]), 100, doc_start=5)
    assert [r["num_tokens"] for r in records] == [120, 30]
    assert total == 150 and records[1]["doc_range"] == [7, 8]


def test_audit_66_68_budget_fit_is_only_recorded_against_a_planned_budget(tmp_path, tiny_tokenizer):
    found, out = _inputs(tmp_path)
    m = _build(found, out, tiny_tokenizer, near_dup=True)
    assert "budget_ok_at_max_recommended" not in m
    assert "budget_ok_for_planned_tokens" not in m and "planned_train_tokens" not in m
    assert m["unique_by"] == ["exact_sha256", "python_docstring_stripped_ast_sha256", "near_dup_substantive_lines"]
    unique = m["true_unique_train_tokens"]

    over = _build(found, tmp_path / "out_over", tiny_tokenizer, near_dup=True, planned_train_tokens=4 * unique + 1)
    assert over["budget_ok_for_planned_tokens"] is False
    within = _build(found, tmp_path / "out_in", tiny_tokenizer, near_dup=True, planned_train_tokens=4 * unique)
    assert within["budget_ok_for_planned_tokens"] is True
    with pytest.raises(ValueError, match="planned_train_tokens"):
        _build(found, tmp_path / "out_bad", tiny_tokenizer, near_dup=True, planned_train_tokens=0)


def test_audit_66_68_budget_fit_is_recorded_in_default_split_mode_too(tmp_path, tiny_tokenizer):
    found, out = _inputs(tmp_path)
    m = _build(found, out, tiny_tokenizer)
    assert "planned_train_tokens" not in m and "budget_ok_for_planned_tokens" not in m
    unique = m["unique_train_tokens"]
    over = _build(found, tmp_path / "out_over", tiny_tokenizer, planned_train_tokens=4 * unique + 1)
    assert over["planned_train_tokens"] == 4 * unique + 1 and over["budget_ok_for_planned_tokens"] is False
    within = _build(found, tmp_path / "out_in", tiny_tokenizer, planned_train_tokens=4 * unique)
    assert within["budget_ok_for_planned_tokens"] is True
    assert "true_unique_train_tokens" not in within, "default mode must stay free of v2 keys"


def test_audit_66_cli_flag_and_default():
    args = B._parse_args(["--no-cpt", "--planned-train-tokens", "123", "--tokenizer-dir", "t", "--out-dir", "o"])
    assert args.planned_train_tokens == 123
    assert B._parse_args(["--no-cpt", "--tokenizer-dir", "t", "--out-dir", "o"]).planned_train_tokens is None


# --------------------------------------------------------------------------------------
# build_orrery_zero_corpus.py
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def Z():
    import build_orrery_zero_corpus as module

    return module


class _FakeDecon:
    """Stands in for OrreryZeroDecontaminator: blocks nothing, so seed generators can be exercised offline."""

    blocked_entry_points: set = set()

    def is_blocked_entry_point(self, name):
        return False

    def check_coding_item(self, **_kw):
        return None


def test_audit_123_repo_precedes_the_scratch_site_packages(Z):
    saved = list(sys.path)
    try:
        sys.path[:] = [p for p in sys.path if p not in (str(Z.REPO), str(Z.WASM_SITE))]
        spec = importlib.util.spec_from_file_location("_z_syspath_probe", Z.__file__)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert sys.path[0] == str(Z.REPO)
        assert sys.path.index(str(Z.WASM_SITE)) > sys.path.index(str(Z.REPO))
    finally:
        sys.path[:] = saved


_DOCTEST_MODULE = '''
def total_len(items):
    """Sum of item lengths.

    >>> total_len(['a', 'bb'])
    3
    >>> total_len([])
    0
    """
    return sum(len(x) for x in items)
'''


def test_audit_28_doctest_streams_keep_builtin_calls_when_imported(Z):
    # This module is imported, not run as __main__, so `__builtins__` here is a dict; len/sum must still be builtins.
    closures = Z._extract_closure_from_module(_DOCTEST_MODULE)
    assert [c[0] for c in closures] == ["total_len"]


def test_audit_23_domain_packs_are_train_only_by_default(Z):
    seeds = Z._generate_domain_package_seeds(_FakeDecon())
    assert {s["fixed_split"] for s in seeds} == {"train"}
    both = Z._generate_domain_package_seeds(_FakeDecon(), variants_per_dev_domain=2, variants_per_rl_domain=3)
    assert Counter(s["fixed_split"] for s in both)["dev"] == 2 * 4 and Counter(s["fixed_split"] for s in both)["rl_pool"] == 3 * 4


def test_audit_62_every_domain_seed_reference_passes_its_own_tests(Z):
    seeds = Z._generate_domain_package_seeds(_FakeDecon(), variants_per_dev_domain=12, variants_per_rl_domain=12)
    window = [s for s in seeds if "_window_summary_" in s["fn_name"]]
    assert {s["fn_name"].rsplit("_", 1)[1] for s in window if s["fixed_split"] == "train"} >= {"0", "1", "2", "3"}
    failed = []
    for seed in seeds:
        ns: dict = {}
        try:
            exec(compile(seed["code"], seed["seed_id"], "exec"), ns)  # repo-authored template, not model output
            for t in seed["tests"]:
                exec(compile(t, seed["seed_id"], "exec"), ns)
        except AssertionError:
            failed.append(seed["fn_name"])
    assert failed == []


def test_audit_23_dev_and_rl_near_copies_of_train_seeds_are_dropped(Z):
    seeds = Z._generate_domain_package_seeds(_FakeDecon(), variants_per_dev_domain=12, variants_per_rl_domain=12)
    by_split = {"train": [], "dev": [], "rl_pool": []}
    for s in seeds:
        by_split[s["fixed_split"]].append(s)
    distinct_dev = {
        "origin": "authored-domain-dev",
        "seed_id": "dev_distinct",
        "family": "dom:dev_distinct",
        "fixed_split": "dev",
        "fn_name": "dev_distinct_fn",
        "prompt": "x",
        "code": (
            "def dev_distinct_fn(rows, lo, hi):\n"
            "    out = []\n"
            "    for r in rows:\n"
            "        if lo <= r['k'] < hi and r.get('on'):\n"
            "            out.append((r['k'], sorted(r.get('tags', []))[:2]))\n"
            "    out.sort(key=lambda t: -t[0])\n"
            "    return out\n"
        ),
        "helper_code": None,
        "caller_code": None,
        "tests": [],
        "ast_hash": "distinct",
    }
    by_split["dev"].append(distinct_dev)
    n_dev_before, n_rl_before = len(by_split["dev"]), len(by_split["rl_pool"])

    dropped = Z._drop_cross_split_ast_overlap(by_split)

    assert dropped["dev"] > 0 and dropped["rl_pool"] > 0
    assert len(by_split["dev"]) == n_dev_before - dropped["dev"]
    assert len(by_split["rl_pool"]) == n_rl_before - dropped["rl_pool"]
    assert distinct_dev in by_split["dev"], "a structurally different dev seed must survive"
    train_hashes = set().union(*(Z.strict_ast_family_hashes(s["code"])[1] for s in by_split["train"]))
    for split in ("dev", "rl_pool"):
        for s in by_split[split]:
            assert not (Z.strict_ast_family_hashes(s["code"])[1] & train_hashes)


def test_audit_67_unsupported_llm_seed_dirs_are_refused_before_any_work(Z, tmp_path, monkeypatch):
    def _reached(*_a, **_k):
        raise RuntimeError("build started although an unsupported seed dir was given")

    monkeypatch.setattr(Z, "OrreryZeroDecontaminator", _reached)
    with pytest.raises(ValueError, match="opencodeinstruct_dir, verified_funcs_dir are not supported"):
        Z.build_corpus(
            out_dir=tmp_path / "o", manifest_path=tmp_path / "m.json", proof_path=tmp_path / "p.json",
            verified_funcs_dir=tmp_path, opencodeinstruct_dir=tmp_path,
        )


def test_audit_67_optin_tools03_dir_must_exist_and_yield_seeds(Z, tmp_path):
    decon = _FakeDecon()
    with pytest.raises(FileNotFoundError, match="tools-03"):
        Z._load_optin_tools03_seeds(tmp_path / "missing", decon)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="yielded no usable"):
        Z._load_optin_tools03_seeds(empty, decon)
    good = tmp_path / "good"
    good.mkdir()
    (good / "debug-1.json").write_text(
        json.dumps({
            "id": "t1",
            "reference": "def combine_pairs(a, b):\n    total = a + b\n    if total > 10:\n        return total - 10\n    return total\n",
            "upstream_tests": ["assert combine_pairs(1, 2) == 3", "assert combine_pairs(9, 9) == 8"],
        }),
        encoding="utf-8",
    )
    seeds = Z._load_optin_tools03_seeds(good, decon)
    assert [s["origin"] for s in seeds] == ["optin-tools-03"] and seeds[0]["fn_name"] == "combine_pairs"


def _item(mode, category, prompt, mt_id):
    rows = [{"id": mt_id, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": prompt}]}]
    return {"spec": SimpleNamespace(mode=mode, defect_category=category), "ep": {"mt_rows": rows}}


def test_audit_69_dev_prompt_overlap_is_removed_from_every_count(Z):
    accepted = {
        "train": [_item("direct_repair", "off_by_one", "Fix   the bug in alpha", "t0")],
        "dev": [
            _item("direct_repair", "off_by_one", "fix the BUG in  alpha", "d0"),  # equal to the train prompt after norm_ws
            _item("already_working", "none", "Look at beta", "d1"),
        ],
        "rl_pool": [],
    }
    modes = Counter({"direct_repair": 2, "already_working": 1})
    cats = Counter({"off_by_one": 2})

    dropped = Z._drop_dev_prompt_overlap(accepted, modes, cats)

    assert dropped == 1
    assert [i["ep"]["mt_rows"][0]["id"] for i in accepted["dev"]] == ["d1"]
    assert modes == Counter({"direct_repair": 1, "already_working": 1}), "the dropped dev episode must leave the counts"
    assert cats == Counter({"off_by_one": 1})


def test_audit_69_no_overlap_changes_nothing(Z):
    accepted = {"train": [_item("direct_repair", "x", "A", "t")], "dev": [_item("direct_repair", "x", "B", "d")], "rl_pool": []}
    modes, cats = Counter({"direct_repair": 2}), Counter({"x": 2})
    assert Z._drop_dev_prompt_overlap(accepted, modes, cats) == 0
    assert len(accepted["dev"]) == 1 and modes == Counter({"direct_repair": 2}) and cats == Counter({"x": 2})


class _ProofDecon:
    def __init__(self, fail: bool):
        self.fail = fail
        self.seen: list[Path] = []

    def verify_zero_leakage(self, targets, *, strict_stems=True):
        self.seen = [Path(t) for t in targets]
        if self.fail:
            raise ValueError("Decontamination leak detected: blocked_hits=1")
        return {"blocked_hits": 0, "files": {str(t): {"rows": 1, "sha256": "x", "blocked_hits": 0} for t in targets}}


def _paths(out_dir: Path, rows):
    return {"sft/mt_train.jsonl": (out_dir / "sft" / "mt_train.jsonl", rows), "rl_pools/mt_pool.jsonl": (out_dir / "rl_pools" / "mt_pool.jsonl", rows)}


def test_audit_122_failed_proof_keeps_previous_data_proof_and_manifest(Z, tmp_path):
    out = tmp_path / "data"
    (out / "sft").mkdir(parents=True)
    (out / "sft" / "mt_train.jsonl").write_text('{"old": 1}\n', encoding="utf-8")
    proof_path, manifest_path = tmp_path / "proof.json", tmp_path / "manifest.json"
    proof_path.write_text('{"blocked_hits": 0}', encoding="utf-8")
    manifest_path.write_text('{"old": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="Decontamination leak"):
        Z._stage_prove_publish(
            out_dir=out, paths_written=_paths(out, [{"id": "new"}]), receipts=[{"r": 1}],
            decon=_ProofDecon(fail=True), proof_path=proof_path, manifest_path=manifest_path,
        )

    assert (out / "sft" / "mt_train.jsonl").read_text(encoding="utf-8") == '{"old": 1}\n'
    assert proof_path.read_text(encoding="utf-8") == '{"blocked_hits": 0}'
    assert manifest_path.read_text(encoding="utf-8") == '{"old": true}'
    assert not (out / ".staging").exists() and not (out / "workspace_summary_receipts.jsonl").exists()


def test_audit_122_passing_proof_publishes_and_relabels_to_final_paths(Z, tmp_path):
    out = tmp_path / "data"
    proof_path, manifest_path = tmp_path / "proof.json", tmp_path / "manifest.json"
    proof_path.write_text("stale", encoding="utf-8")
    manifest_path.write_text("stale", encoding="utf-8")
    decon = _ProofDecon(fail=False)
    paths = _paths(out, [{"id": "new"}])

    stats, proof = Z._stage_prove_publish(
        out_dir=out, paths_written=paths, receipts=[{"r": 1}], decon=decon, proof_path=proof_path, manifest_path=manifest_path
    )

    assert all(".staging" in str(p) for p in decon.seen), "the proof must be computed on the staged copies"
    assert not proof_path.exists() and not manifest_path.exists(), "stale proof/manifest are invalidated before publish"
    assert json.loads((out / "sft" / "mt_train.jsonl").read_text(encoding="utf-8")) == {"id": "new"}
    assert (out / "workspace_summary_receipts.jsonl").is_file() and not (out / ".staging").exists()
    assert set(proof["files"]) == {Z.portable_value(str(fp), Z.WORK) for fp, _ in paths.values()}
    assert all(".staging" not in label for label in proof["files"])
    assert stats["sft/mt_train.jsonl"]["rows"] == 1 and stats["sft/mt_train.jsonl"]["path"] == str(out / "sft" / "mt_train.jsonl")


def _rows(*responses):
    return [{"response": r} for r in responses]


_LONG_A = "tool final args answer alpha beta gamma delta epsilon confidence high status complete"
_LONG_B = "tool final args answer zeta eta theta iota kappa confidence high status complete"


def test_audit_2_gate_measures_rows_and_reports_counts(Z):
    stats: dict = {}
    # _LONG_A and _LONG_B share the 4-word prefix and the 4-word suffix but no 8-gram.
    rate = Z._assert_zero_ngram_overlap(_rows(_LONG_A), _rows(_LONG_B), n=8, stats=stats)
    assert rate == 0.0
    assert stats == {"train_rows": 1, "train_rows_measured": 1, "dev_rows": 1, "dev_rows_measured": 1}


def test_audit_2_gate_still_raises_on_real_overlap(Z):
    with pytest.raises(ValueError, match="overlap: 1/1"):
        Z._assert_zero_ngram_overlap(_rows(_LONG_A), _rows(_LONG_A), n=8)


@pytest.mark.parametrize("train,dev", [(_rows(_LONG_A), _rows("Fixed.")), (_rows("Done"), _rows(_LONG_B)), (_rows(_LONG_A), [{"messages": []}])])
def test_audit_2_gate_refuses_to_pass_without_measuring(Z, train, dev):
    with pytest.raises(ValueError, match="too few rows"):
        Z._assert_zero_ngram_overlap(train, dev, n=8)


def test_audit_2_empty_dev_is_not_an_error(Z):
    assert Z._assert_zero_ngram_overlap(_rows(_LONG_A), [], n=8) == 0.0


def test_audit_2_gate_fails_when_too_few_rows_were_measured(Z):
    train = _rows(_LONG_A, "Done.", "Fixed.", "ok")  # 1 of 4 rows has a gram-able response
    with pytest.raises(ValueError, match="too few rows"):
        Z._assert_zero_ngram_overlap(train, _rows(_LONG_B), n=8)
    stats: dict = {}
    mostly = _rows(_LONG_A, _LONG_A + " extra words here", "Done.")  # 2 of 3 measured, above the 50% floor
    assert Z._assert_zero_ngram_overlap(mostly, _rows(_LONG_B), n=8, stats=stats) == 0.0
    assert stats["train_rows_measured"] == 2 and stats["train_rows"] == 3


def test_audit_2_gate_is_self_contained_and_default_matches_constant(Z):
    # The security suite compiles the gate with only `re` and `Any` in scope, so its default must not read module globals.
    import ast
    import re as _re
    from typing import Any

    src = Path(Z.__file__).read_text(encoding="utf-8")
    gate = next(f for f in ast.parse(src).body if getattr(f, "name", "") == "_assert_zero_ngram_overlap")
    scope: dict = {"Any": Any, "re": _re}
    exec(compile(ast.Module(body=[gate], type_ignores=[]), "gate", "exec", optimize=2), scope)
    train = _rows(_LONG_A, "Done.", "Fixed.", "ok")
    with pytest.raises(ValueError, match="too few rows"):
        scope[gate.name](train, _rows(_LONG_B), n=8)
    # 0.5 default in the standalone body is the module constant.
    assert Z.MIN_GRAM_MEASURED_FRACTION == 0.5


def test_audit_29_tail_absorption_matches_reference_with_running_total(tmp_path):
    # Reference: tail test over a precomputed suffix-sum list must equal the running-total implementation.
    pairs = [({"id": f"d{i}"}, list(range(n))) for i, n in enumerate([30, 30, 30, 30, 5, 5])]
    records, total = B._write_train_shards(tmp_path, pairs, 60, 0)
    assert total == sum(len(p[1]) for p in pairs) == 130
    # shard 0 = 60 tokens; remaining 70 >= 6 so shard 1 closes at 60; remaining 10 > 6 -> third shard of 10 tokens
    assert [r["num_tokens"] for r in records] == [60, 60, 10]
