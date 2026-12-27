"""Wave-15M verification suite for Krilliac/Orrery-Coder.

Covers:
- Part A: All 5 Wave-25 lane01 Daybreak fixes
  (O-PREP-DECOY-GUARD, O-PREP-DENYLIST-DISCONNECT, O-PREP-INVENTORY-UNBOUNDED,
   O-SHIO-EVAL-OUTPUT-COLLISION, O-PARITY-STRING-STATUS)
- Part B: Wave-25 lane04 Two-Stage Lazy TREE2 pre-gate (cplm_tree2_lazy_pregate_v1),
  versioned repo_topopack manifest (orrery_repo_topopack_manifest_v1), and
  3-repo golden 12f_decl fixture parity
- Part C: All 4 Wave-25 lane07 Wave-9 AST orphans (Ranks #1, #5, #9, #13)
  (FlexOlmoMoEFFN.update_router_bias_, check_shio_train_configs, exact_jaccard, select_docs)

CPU-only, zero-mmap enforced via fixture-scoped sys.addaudithook("mmap.__new__").
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

_MMAP_ATTEMPTS = 0
_AUDIT_ACTIVE = False


def _block_mmap(event: str, _args: tuple[Any, ...]) -> None:
    global _MMAP_ATTEMPTS
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_ATTEMPTS += 1
        raise RuntimeError("mmap is strictly forbidden in test_wave15m")


sys.addaudithook(_block_mmap)


@pytest.fixture(autouse=True)
def _scoped_mmap_guard() -> Any:
    global _AUDIT_ACTIVE
    before = _MMAP_ATTEMPTS
    prev = _AUDIT_ACTIVE
    _AUDIT_ACTIVE = True
    try:
        yield
        assert _MMAP_ATTEMPTS == before, f"mmap attempted during test: {_MMAP_ATTEMPTS - before}"
    finally:
        _AUDIT_ACTIVE = prev


REPO_ROOT = Path(__file__).resolve().parents[1]
FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

from orrery import (  # noqa: E402
    cplm_lexical,
    cplm_turnkey,
    eval_stage3f_pentest,
    export_gguf,
    provenance_guard,
    repo_topopack,
)
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryConfig, OrreryForCausalLM  # noqa: E402


def _load_sft_reserve() -> Any:
    name = "wave15m_sft_reserve"
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    full = FACTORY_DIR / "v5" / "sft_reserve.py"
    spec = importlib.util.spec_from_file_location(name, str(full))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_shio_rows(sr: Any) -> list[dict[str, str]]:
    selected: dict[bool, str] = {}
    for number in range(200):
        repo = f"owner/r{number}"
        reserved = sr.sft_reserve_bucket("gh:" + repo) < 50
        selected.setdefault(reserved, repo)
        if len(selected) == 2:
            break
    assert len(selected) == 2
    return [
        {
            "source_id": "github",
            "dataset_id": "jragsdale1/ShIO-bash-26.1",
            "repo": repo,
            "config": "GCS",
            "input": "echo train " + repo,
            "output": "ok",
        }
        for repo in selected.values()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_bytes(
        b"".join(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            for row in rows
        )
    )


# ---------------------------------------------------------------------------
# Part A — Wave-25 lane01 Daybreak fixes (all 5 Orrery items)
# ---------------------------------------------------------------------------


def test_o_prep_decoy_guard_and_dead_branch_fail_closed(tmp_path: Path) -> None:
    scripts = tmp_path / "orrery"
    scripts.mkdir(parents=True)
    denylist = tmp_path / "denylist.json"
    denylist.write_text(
        json.dumps({"entries": [{"pattern": "magicoder", "reason": "synthetic"}]}),
        encoding="utf-8",
    )
    script = scripts / "prep.py"

    # Case 1: unrelated check_source_provenance("safe") decoy must FAIL.
    script.write_text(
        "def decoy():\n"
        "    check_source_provenance('safe')\n"
        "def load():\n"
        "    return load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n",
        encoding="utf-8",
    )
    decoy_res = provenance_guard.run_prep_scripts_preflight(
        tmp_path, denylist_path=denylist, allowed_root=tmp_path
    )
    assert decoy_res["outcome"] == "fail"
    assert decoy_res["total_findings"] == 1
    assert decoy_res["findings"][0]["targets"] == ["magicoder"]

    # Case 2: matching guard in a separate unrelated function must NOT excuse load().
    script.write_text(
        "def decoy():\n"
        "    check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        "def load():\n"
        "    return load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n",
        encoding="utf-8",
    )
    split_fn = provenance_guard.run_prep_scripts_preflight(
        tmp_path, denylist_path=denylist, allowed_root=tmp_path
    )
    assert split_fn["outcome"] == "fail"
    assert split_fn["total_findings"] == 1

    # Case 3: dead branch `if False:` guard must NOT excuse load().
    script.write_text(
        "def load():\n"
        "    if False:\n"
        "        check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        "    return load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n",
        encoding="utf-8",
    )
    dead_res = provenance_guard.run_prep_scripts_preflight(
        tmp_path, denylist_path=denylist, allowed_root=tmp_path
    )
    assert dead_res["outcome"] == "fail"
    assert dead_res["total_findings"] == 1

    # Case 4: clean reachable guard bound to the same denied target constant passes.
    script.write_text(
        "REPO = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
        "def main():\n"
        "    refuse_model_generated_script('prep.py', REPO)\n",
        encoding="utf-8",
    )
    clean_res = provenance_guard.run_prep_scripts_preflight(
        tmp_path, denylist_path=denylist, allowed_root=tmp_path
    )
    assert clean_res["outcome"] == "pass"
    assert clean_res["total_findings"] == 0

    # Case 5: clean positive control — check_source_provenance(REPO) immediately before load_dataset(REPO).
    script.write_text(
        "REPO = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
        "def main():\n"
        "    check_source_provenance(REPO)\n"
        "    return load_dataset(REPO)\n",
        encoding="utf-8",
    )
    pos_res = provenance_guard.run_prep_scripts_preflight(
        tmp_path, denylist_path=denylist, allowed_root=tmp_path
    )
    assert pos_res["outcome"] == "pass"
    assert pos_res["total_findings"] == 0

    # Regression matrix for all 5 R1 decoy/dominance bypass shapes.
    bypass_cases = {
        "modconst_decoy": (
            "REPO = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
            "def decoy():\n"
            "    check_source_provenance(REPO)\n"
            "def load():\n"
            "    return load_dataset(REPO)\n"
        ),
        "toplevel_decoy": (
            "def decoy():\n"
            "    check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "ds = load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        ),
        "after_return": (
            "def load():\n"
            "    ds = load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "    return ds\n"
            "    check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        ),
        "conditional_if_flag": (
            "def load(flag):\n"
            "    if flag:\n"
            "        check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "    return load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        ),
        "guard_after_load": (
            "def load():\n"
            "    ds = load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "    check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "    return ds\n"
        ),
        "non_loader_fn_conditional_guard": (
            "def load(flag, datasets):\n"
            "    fn = getattr(datasets, 'load_dataset')\n"
            "    if flag:\n"
            "        check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "    return fn('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        ),
        "non_loader_fn_guard_after_use": (
            "def load(datasets):\n"
            "    fn = getattr(datasets, 'load_dataset')\n"
            "    ds = fn('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "    check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "    return ds\n"
        ),
        "alias_reassign_after_def": (
            "REPO = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
            "def load():\n"
            "    return load_dataset(REPO)\n"
            "load()\n"
            "REPO = 'safe/repo'\n"
        ),
        "branch_local_assign": (
            "def load(flag):\n"
            "    x = 'safe/repo'\n"
            "    if flag:\n"
            "        x = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
            "    return load_dataset(x)\n"
        ),
        "module_compound_assign": (
            "if flag:\n"
            "    REPO = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
            "def load():\n"
            "    return load_dataset(REPO)\n"
        ),
        "nested_fn_enclosing_capture": (
            "def outer():\n"
            "    x = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
            "    def inner():\n"
            "        return load_dataset(x)\n"
            "    return inner()\n"
        ),
        "merged_env_false_guard": (
            "def load(flag):\n"
            "    x = 'safe/repo'\n"
            "    if flag:\n"
            "        x = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
            "    check_source_provenance(x)\n"
            "    return load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        ),
        "for_else_assign": (
            "def load(items):\n"
            "    x = 'safe/repo'\n"
            "    for _ in items:\n"
            "        x = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
            "    else:\n"
            "        return load_dataset(x)\n"
        ),
        "mod_guard_after_fn_call": (
            "def load():\n"
            "    return load_dataset('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
            "load()\n"
            "check_source_provenance('ise-uiuc/Magicoder-OSS-Instruct-75K')\n"
        ),
    }
    for case_name, body in bypass_cases.items():
        script.write_text(body, encoding="utf-8")
        r_bypass = provenance_guard.run_prep_scripts_preflight(
            tmp_path, denylist_path=denylist, allowed_root=tmp_path
        )
        assert r_bypass["outcome"] == "fail", f"bypass shape {case_name!r} unexpectedly passed"
        assert r_bypass["total_findings"] == 1, case_name
        assert r_bypass["findings"][0]["targets"] == ["magicoder"], case_name

    # Clean sequential positive control: must-alias guard dominates load before later reassignment.
    script.write_text(
        "def main():\n"
        "    x = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n"
        "    check_source_provenance(x)\n"
        "    ds = load_dataset(x)\n"
        "    x = 'safe/repo'\n"
        "    return ds\n",
        encoding="utf-8",
    )
    seq_ok = provenance_guard.run_prep_scripts_preflight(
        tmp_path, denylist_path=denylist, allowed_root=tmp_path
    )
    assert seq_ok["outcome"] == "pass"
    assert seq_ok["total_findings"] == 0


def test_o_prep_denylist_disconnect_drives_scan(tmp_path: Path) -> None:
    scripts = tmp_path / "orrery"
    scripts.mkdir(parents=True)
    script = scripts / "prep.py"
    script.write_text(
        "def load():\n"
        "    return load_dataset('modelmadeexample')\n",
        encoding="utf-8",
    )
    deny_raw = json.dumps(
        {"entries": [{"pattern": "modelmadeexample", "reason": "synthetic"}]}
    ).encode("utf-8")
    denylist = tmp_path / "denylist.json"
    denylist.write_bytes(deny_raw)

    res = provenance_guard.run_prep_scripts_preflight(
        tmp_path, denylist_path=denylist, allowed_root=tmp_path
    )
    assert res["outcome"] == "fail"
    assert res["total_findings"] == 1
    assert res["findings"][0]["targets"] == ["modelmadeexample"]
    assert res["denylist_sha256"] == hashlib.sha256(deny_raw).hexdigest()
    assert res["denylist_target_count"] == 1


def test_o_prep_inventory_bounded_streaming(tmp_path: Path) -> None:
    scripts = tmp_path / "orrery"
    scripts.mkdir(parents=True)
    for idx in range(257):
        (scripts / f"p{idx:03}.py").write_text("pass\n", encoding="utf-8")
    denylist = tmp_path / "denylist.json"
    denylist.write_text(
        json.dumps({"entries": [{"pattern": "magicoder", "reason": "synthetic"}]}),
        encoding="utf-8",
    )

    res = provenance_guard.run_prep_scripts_preflight(
        tmp_path,
        max_candidates=256,
        denylist_path=denylist,
        allowed_root=tmp_path,
    )
    assert res["outcome"] == "fail"
    assert res["inventory_limit_exceeded"] is True
    assert res["total_findings"] == 1
    assert res["findings"][0]["error"] == "CandidateLimitExceeded"

    with pytest.raises(provenance_guard.PrepInventoryLimitError):
        provenance_guard.audit_repo_prep_scripts(tmp_path, max_candidates=256)

    # Depth ceiling also fails closed.
    deep = scripts / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "nested.py").write_text("pass\n", encoding="utf-8")
    res_depth = provenance_guard.run_prep_scripts_preflight(
        tmp_path,
        max_candidates=512,
        max_depth=1,
        denylist_path=denylist,
        allowed_root=tmp_path,
    )
    assert res_depth["outcome"] == "fail"
    assert res_depth["inventory_limit_exceeded"] is True
    assert res_depth["findings"][0]["error"] == "MaxDepthExceeded"


def test_o_shio_eval_output_collision_and_hardlink_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sr = _load_sft_reserve()
    input_path = tmp_path / "input.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    manifest_path = tmp_path / "manifest.json"
    holdout_path = tmp_path / "holdout.jsonl"
    receipt_path = tmp_path / "receipt.json"
    clean_train = tmp_path / "clean_train.jsonl"
    _write_jsonl(input_path, _make_shio_rows(sr))
    eval_bytes = b'{"input":"echo eval","output":"eval"}\n'
    eval_path.write_bytes(eval_bytes)
    expected_sha = hashlib.sha256(eval_bytes).hexdigest()
    manifest = {"sets": {"shio": {"sha256": expected_sha, "sources": [{"file": "eval.jsonl"}]}}}
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    common = dict(
        allowed_root=tmp_path,
        reserve_pct=50,
        verify_shio_disjoint=True,
        shio_eval_manifest=manifest_path,
        shio_eval_path=eval_path,
    )

    # train_out == shio_eval_file must fail before any bytes change.
    with pytest.raises(ValueError, match="collision|distinct"):
        sr.partition_sft_jsonl(
            input_path, train_out=eval_path, holdout_out=holdout_path, receipt_out=receipt_path, **common
        )
    assert eval_path.read_bytes() == eval_bytes
    assert not holdout_path.exists()
    assert not receipt_path.exists()

    # holdout_out == shio_eval_file must fail.
    with pytest.raises(ValueError, match="collision|distinct"):
        sr.partition_sft_jsonl(
            input_path, train_out=clean_train, holdout_out=eval_path, receipt_out=receipt_path, **common
        )
    assert eval_path.read_bytes() == eval_bytes
    assert not clean_train.exists()

    # receipt_out == shio_manifest must fail.
    with pytest.raises(ValueError, match="collision|distinct"):
        sr.partition_sft_jsonl(
            input_path, train_out=clean_train, holdout_out=holdout_path, receipt_out=manifest_path, **common
        )
    assert manifest_path.read_bytes() == manifest_bytes

    # Hardlink alias to eval_path must fail via os.path.samefile identity check.
    alias_path = tmp_path / "eval_hardlink.jsonl"
    os.link(eval_path, alias_path)
    with pytest.raises(ValueError, match="hardlink|alias|collision"):
        sr.partition_sft_jsonl(
            input_path, train_out=alias_path, holdout_out=holdout_path, receipt_out=receipt_path, **common
        )
    assert eval_path.read_bytes() == eval_bytes
    alias_path.unlink()

    # Re-verify pinned ShIO eval SHA-256 right before issuing pass receipt.
    real_write = sr._write_bytes_atomic

    def tamper_after_write(*args: Any, **kwargs: Any) -> str:
        digest = real_write(*args, **kwargs)
        eval_path.write_bytes(b'{"input":"tampered","output":"bad"}\n')
        return digest

    monkeypatch.setattr(sr, "_write_bytes_atomic", tamper_after_write)
    with pytest.raises(sr.ShioDisjointError, match="changed before issuing"):
        sr.partition_sft_jsonl(
            input_path, train_out=clean_train, holdout_out=holdout_path, receipt_out=receipt_path, **common
        )
    assert not receipt_path.exists()
    monkeypatch.setattr(sr, "_write_bytes_atomic", real_write)

    # Restore pinned eval bytes -> distinct outputs pass cleanly with shio_eval_sha256 stamped.
    eval_path.write_bytes(eval_bytes)
    control = sr.partition_sft_jsonl(
        input_path, train_out=clean_train, holdout_out=holdout_path, receipt_out=receipt_path, **common
    )
    assert control["outcome"] == "pass"
    assert control["shio_disjoint_verified"] is True
    assert control["shio_eval_sha256"] == expected_sha
    assert eval_path.read_bytes() == eval_bytes


@pytest.mark.parametrize("bad_passed", ["false", "true", 0, 1, None, []])
def test_o_parity_string_and_non_bool_status_rejected(bad_passed: Any) -> None:
    digest = hashlib.sha256(b"x").hexdigest()
    row = {"probe_id": "p", "response_preview": "x", "response_sha256": digest}
    res = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"results": [dict(row, passed=bad_passed)]},
        {"results": [dict(row, passed=True)]},
    )
    assert res["parity_pass"] is False
    assert res["status_parity_pass"] is False
    assert res["malformed_rows_uncached"]
    assert res["malformed_rows_uncached"][0]["reason"] == "uncached_invalid_passed_type"
    assert "malformed_uncached_rows" in res["failure_reasons"]

    # Control: real boolean flip & duplicate ID still fail closed.
    flip = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"results": [dict(row, passed=False)]},
        {"results": [dict(row, passed=True)]},
    )
    assert flip["parity_pass"] is False
    assert flip["pass_fail_flips"] == ["p"]

    dup = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"results": [dict(row, passed=True), dict(row, passed=True)]},
        {"results": [dict(row, passed=True)]},
    )
    assert dup["parity_pass"] is False
    assert dup["duplicate_probe_ids_uncached"] == ["p"]


# ---------------------------------------------------------------------------
# Part B — Wave-25 lane04: Lazy TREE2 pre-gate, repo_topopack manifest, golden 12f_decl
# ---------------------------------------------------------------------------


def _sample_lazy_pregate() -> dict[str, Any]:
    rng = np.random.default_rng(20261227)
    labels = np.arange(264, dtype=np.int64) % cplm_lexical.TREE2_LAZY_PREGATE_SLOTS
    g_primary = (rng.random(264) < 0.7).astype(np.float64)
    g_joint = (g_primary * (rng.random(264) < 0.4)).astype(np.float64)
    s_primary = (rng.random(264) < 0.45).astype(np.float64)
    s_joint = (s_primary * (rng.random(264) < 0.25)).astype(np.float64)
    return cplm_lexical.fit_tree2_lazy_pregate(
        labels,
        np.column_stack((g_primary, g_joint)),
        np.column_stack((s_primary, s_joint)),
        price_profile=cplm_lexical.DEFAULT_TREE2_BUDGET_PRICE_Q4,
        root_us=4.5,
        preview_us=25.0,
    )


def test_lazy_tree2_pregate_roundtrip_lookup_and_envelope() -> None:
    doc = _sample_lazy_pregate()
    assert doc["schema_version"] == cplm_lexical.CPLM_TREE2_LAZY_PREGATE_SCHEMA == "cplm_tree2_lazy_pregate_v1"
    assert doc["param_bytes"] == 1056
    raw = base64.b64decode(doc["payload_b64"].encode("ascii"), validate=True)
    assert len(raw) == 1056
    assert hashlib.sha256(raw).hexdigest() == doc["payload_sha256"]
    est = np.frombuffer(raw, dtype="<f4").reshape(2, 66, 2)
    assert np.all(np.isfinite(est))
    assert np.all((est[:, :, 1] >= 0.0) & (est[:, :, 1] <= est[:, :, 0]) & (est[:, :, 0] <= 1.0))

    # Reject non-monotone joint > primary.
    bad_est = est.copy()
    bad_est[0, 0, 0] = 0.2
    bad_est[0, 0, 1] = 0.5
    bad_blob = bad_est.tobytes()
    bad_doc = dict(
        doc,
        payload_b64=base64.b64encode(bad_blob).decode("ascii"),
        payload_sha256=hashlib.sha256(bad_blob).hexdigest(),
    )
    with pytest.raises(ValueError, match="monotone"):
        cplm_lexical.validate_tree2_lazy_pregate_receipt(bad_doc)

    # Reject tampered action row.
    bad_act = dict(doc, actions=[list(doc["actions"][0]), list(doc["actions"][1])])
    bad_act["actions"][0][0] = (bad_act["actions"][0][0] + 1) % 3
    with pytest.raises(ValueError, match="actions"):
        cplm_lexical.validate_tree2_lazy_pregate_receipt(bad_act)

    # O(1) cached byte-action lookup: fixed B=2 greedy fast-path vs lazy D2 T>0 pre-gate.
    uni_bins = [0] * 32768
    uni_bins[7] = 5
    bi_bins = {(3 << 15) | 7: 8}
    fixed_g = cplm_lexical.compile_tree2_lazy_pregate_lookup(doc, uni_bins, bi_bins, temperature=0.0)
    assert fixed_g.fixed_fast_path is True
    assert fixed_g([3, 7]) == cplm_lexical.TREE2_LAZY_ACTION_ROOT_ONLY_B2

    dyn_s = cplm_lexical.compile_tree2_lazy_pregate_lookup(doc, uni_bins, bi_bins, temperature=0.8)
    assert dyn_s.fixed_fast_path is False
    assert isinstance(dyn_s.actions, bytes) and len(dyn_s.actions) == 66
    bucket = cplm_lexical.tree2_lazy_pregate_bucket([3, 7], uni_bins, bi_bins)
    assert dyn_s([3, 7]) == dyn_s.actions[bucket]

    # Declaration boost can lift an abstain slot into ROOT_ONLY_B2 without constructing a child.
    sig = types.SimpleNamespace(hit=True, matched=True, top=1.0)
    boosted_action = dyn_s([3, 7], sig)
    assert boosted_action in (0, 1, 2)
    assert boosted_action >= dyn_s([3, 7])

    # Non-finite / negative signal.top and OOB bucket tokens handled safely without raising.
    assert dyn_s([3, 7], types.SimpleNamespace(hit=True, matched=True, top=float("nan"))) == dyn_s([3, 7])
    assert dyn_s([3, 7], types.SimpleNamespace(hit=True, matched=True, top=-5.0)) == dyn_s([3, 7])
    assert cplm_lexical.tree2_lazy_pregate_bucket([-1, 40000], uni_bins, bi_bins) in range(66)

    # Activation envelope attaches tree2_lazy_pregate + canonical SHA-256 and stays <= 8192 B.
    env_str = cplm_lexical.build_cplm_lex_activation_envelope(
        "0" * 64,
        tree2_lazy_pregate_doc=doc,
    )
    assert len(env_str.encode("utf-8")) <= cplm_lexical.MAX_ACTIVATION_ENVELOPE_BYTES
    env_obj = json.loads(env_str)
    canon = json.dumps(env_obj["tree2_lazy_pregate"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert env_obj["tree2_lazy_pregate_sha256"] == hashlib.sha256(canon).hexdigest()

    # Backward compatibility: omitting tree2_lazy_pregate_doc leaves old envelope keys unchanged.
    old_env = json.loads(cplm_lexical.build_cplm_lex_activation_envelope("0" * 64))
    assert "tree2_lazy_pregate" not in old_env
    assert "tree2_lazy_pregate_sha256" not in old_env

    # Exports wired cleanly via cplm_turnkey and export_gguf.
    assert cplm_turnkey.CPLM_TREE2_LAZY_PREGATE_SCHEMA == cplm_lexical.CPLM_TREE2_LAZY_PREGATE_SCHEMA
    assert hasattr(cplm_turnkey, "compile_tree2_lazy_pregate_lookup")
    assert hasattr(cplm_turnkey, "validate_tree2_lazy_pregate_receipt")
    assert "tree2_lazy_pregate_receipt" in export_gguf.export_orrery_to_gguf.__kwdefaults__


def test_repo_topopack_manifest_v1_roundtrip_and_tamper_rejection() -> None:
    files = [
        ("pkg/defs.py", "def rare_widget_builder(x):\n    return x + 1\n"),
        ("pkg/user.py", "from pkg.defs import rare_widget_builder\nval = rare_widget_builder(3)\n"),
        ("pkg/extra.py", "def helper_extra():\n    return rare_widget_builder(9)\n"),
    ]
    toks, manifest = repo_topopack.build_repo_topopack_manifest(
        files, repo_name="demo", file_sep_id=15, capacity=4096
    )
    assert manifest["schema"] == "orrery_repo_topopack_manifest_v1"
    assert manifest["file_sep_id"] == 15
    assert manifest["boundary_count"] == 2
    assert manifest["split_count"] == 0
    assert manifest["ordered_paths"].index("pkg/defs.py") < manifest["ordered_paths"].index("pkg/user.py")
    assert manifest["arc_summary"]["forward_arc_count"] > 0
    assert manifest["arc_summary"]["backward_arc_count"] == 0
    assert manifest["arc_summary"]["forward_import_weight"] > 0.0
    assert toks.count(15) == manifest["boundary_count"]

    check = repo_topopack.verify_repo_topopack_manifest(manifest, toks)
    assert check["valid"] is True
    assert check["packed_stream_sha256"] == manifest["packed_stream_sha256"]

    # Tampered token stream must fail verification.
    bad_toks = list(toks)
    bad_toks[0] = (bad_toks[0] + 1) % 256
    with pytest.raises(ValueError, match="packed_stream_sha256"):
        repo_topopack.verify_repo_topopack_manifest(manifest, bad_toks)

    # Tampered manifest SHA must fail verification.
    bad_manifest = dict(manifest, boundary_count=99)
    with pytest.raises(ValueError, match="manifest_sha256"):
        repo_topopack.verify_repo_topopack_manifest(bad_manifest, toks)

    # Deleting manifest_sha256 after tampering ordered_paths must also fail verification.
    stripped = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    stripped["ordered_paths"] = list(reversed(stripped["ordered_paths"]))
    with pytest.raises(ValueError, match="manifest_sha256"):
        repo_topopack.verify_repo_topopack_manifest(stripped, toks)


# Canonical Wave-15M 3-repo golden fixture for contextual_richgate_12f_decl_v1.
_GOLDEN_12F_FIXTURE: dict[str, Any] = {
    "receipt": {
        "schema_version": "contextual_richgate_12f_decl_v1",
        "feature_names": [
            "intercept",
            "base_novel_entropy",
            "log1p_lex_max_prob",
            "has_bigram_hit",
            "has_skip_hit",
            "pointer_seen_mass",
            "log1p_bigram_mass",
            "log1p_skip_mass",
            "bigram_skip_agreement",
            "base_top1_prob",
            "decl_cue_hit",
            "decl_top_prob",
        ],
        "l6_weights": [0.125, -0.0625, 0.25, 0.03125, -0.125, 0.1875, 0.0625, -0.03125, 0.09375, -0.1875],
        "feature_mean": [0.125, 0.25, 0.375, 0.15625, 0.28125, 0.34375, 0.0625, 0.40625, 0.5],
        "feature_std": [0.5, 0.375, 0.625, 0.4375, 0.5625, 0.6875, 0.3125, 0.75, 0.8125],
        "residual_weights": [
            0.03125, -0.03125, 0.0625, 0.015625, -0.015625, 0.03125,
            0.015625, -0.015625, 0.03125, 0.4375, 0.3125, -0.125,
        ],
        "param_bytes": 160,
        "payload_b64": "AAAAPgAAgL0AAIA+AAAAPQAAAL4AAEA+AACAPQAAAL0AAMA9AABAvgAAAD4AAIA+AADAPgAAID4AAJA+AACwPgAAgD0AANA+AAAAPwAAAD8AAMA+AAAgPwAA4D4AABA/AAAwPwAAoD4AAEA/AABQPwAAAD0AAAC9AACAPQAAgDwAAIC8AAAAPQAAgDwAAIC8AAAAPQAA4D4AAKA+AAAAvg==",
        "payload_sha256": "28158fb64ebb87f709df950f200c1dd904165ffc17f540fccb5124f4127a2111",
        "l2": 0.01,
        "prior_backoff": 0.002,
        "prior_cue": 0.25,
        "stem_mode": "uniform",
        "ring_config": {
            "max_entries": 64,
            "max_chain": 12,
            "file_sep_id": 15,
            "clear_ids": [1, 2, 14],
            "keywords": ["def", "class", "fn", "function", "interface", "type", "struct", "import", "from", "#include"],
        },
        "train_samples": 512,
        "converged": True,
        "iterations": 7,
        "train_nll": 0.421875,
    },
    "lex_receipt_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "richgate_12f_decl_sha256": "5cabec8c10ab9726e4ea765480f6b05351de0d3b1f2adf044c6d9830bd0b52df",
    "eval_features_12f": [
        [1.0, 0.2, 0.3, 0.4, 0.1, 0.25, 0.35, 0.05, 0.45, 0.55, 0.0, 0.0],
        [1.0, 0.2, 0.3, 0.4, 0.1, 0.25, 0.35, 0.05, 0.45, 0.55, 1.0, 0.85],
        [1.0, -0.1, 0.5, 0.15, 0.4, 0.05, 0.6, 0.2, 0.1, 0.8, 1.0, 0.35],
        [1.0, -0.1, 0.5, 0.15, 0.4, 0.05, 0.6, 0.2, 0.1, 0.8, 0.0, 0.4],
    ],
    "expected_alpha_scores": [
        0.0,
        0.5674750300637773,
        0.6168687115133389,
        0.5393008858452472,
    ],
}


def test_golden_12f_decl_cross_repo_fixture() -> None:
    fixture = _GOLDEN_12F_FIXTURE
    rec = fixture["receipt"]
    gate = cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(rec)
    emitted = gate.to_receipt_dict()
    assert emitted == rec
    assert emitted["param_bytes"] == 160
    assert emitted["payload_b64"] == rec["payload_b64"]
    assert emitted["payload_sha256"] == rec["payload_sha256"]
    assert set(emitted["ring_config"]) == {"max_entries", "max_chain", "file_sep_id", "clear_ids", "keywords"}

    env = json.loads(
        cplm_lexical.build_cplm_lex_activation_envelope(
            fixture["lex_receipt_sha256"],
            richgate_12f_decl_doc=emitted,
        )
    )
    assert env["schema_version"] == "orrery_cplm_lex_activation_v1"
    assert env["contextual_richgate_6f"] is None
    assert env["contextual_richgate_12f_decl"] == emitted
    assert env["richgate_12f_decl_sha256"] == fixture["richgate_12f_decl_sha256"]

    # Outer activation envelope unwraps cleanly & rejects mismatched/missing SHA or conflicting schemas.
    assert cplm_lexical.validate_richgate_12f_decl_receipt(env) == emitted
    with pytest.raises(ValueError, match="richgate_12f_decl_sha256"):
        cplm_lexical.validate_richgate_12f_decl_receipt(dict(env, richgate_12f_decl_sha256="0" * 64))
    with pytest.raises(ValueError, match="richgate_12f_decl_sha256"):
        cplm_lexical.validate_richgate_12f_decl_receipt(
            {k: v for k, v in env.items() if k != "richgate_12f_decl_sha256"}
        )
    with pytest.raises(ValueError, match="Conflicting"):
        cplm_lexical.validate_richgate_12f_decl_receipt(dict(env, contextual_richgate_6f={"schema_version": "x"}))
    with pytest.raises(ValueError, match="nested"):
        cplm_lexical.validate_richgate_12f_decl_receipt(dict(emitted, contextual_richgate_12f_decl=emitted))

    feats = np.asarray(fixture["eval_features_12f"], dtype=np.float64)
    alphas = cplm_lexical.eval_contextual_richgate_12f_decl(gate, feats)
    assert alphas[0] == 0.0
    for idx, expected in enumerate(fixture["expected_alpha_scores"]):
        assert math.isclose(float(alphas[idx]), expected, rel_tol=0.0, abs_tol=1e-12), (idx, alphas[idx], expected)


# ---------------------------------------------------------------------------
# Part C — Wave-25 lane07: all 4 Wave-9 Orrery AST orphans (Ranks #1, #5, #9, #13)
# ---------------------------------------------------------------------------


def test_rank01_update_router_bias_wired_into_post_optimizer_maintenance(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        num_experts=4,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_bias_update_speed=0.05,
        router_bias_mode="sign",
    )
    model = OrreryForCausalLM(cfg).cpu()
    ffns = [m for m in model.modules() if isinstance(m, FlexOlmoMoEFFN)]
    n_ffns = len(ffns)
    assert n_ffns >= 2

    calls: list[tuple[FlexOlmoMoEFFN, bool]] = []
    orig_update = FlexOlmoMoEFFN.update_router_bias_

    def spy_update(
        self: FlexOlmoMoEFFN,
        load_sum: torch.Tensor | None = None,
        load_tokens: torch.Tensor | None = None,
        *,
        sync_host: bool = True,
    ) -> bool | torch.Tensor:
        calls.append((self, sync_host))
        return orig_update(self, load_sum=load_sum, load_tokens=load_tokens, sync_host=sync_host)

    monkeypatch.setattr(FlexOlmoMoEFFN, "update_router_bias_", spy_update)

    # Skipped/zero-load step: must not move bias, reports updated_layers=0, and uses sync_host=False.
    d_zero = model.apply_post_optimizer_moe_router_maintenance()
    assert d_zero == {"updated_layers": 0, "min_bias": None, "max_bias": None}
    assert len(calls) == n_ffns
    assert all(flag is False for _, flag in calls)

    # Microbatch accumulation of uneven expert load -> update once at accepted-step boundary & reset.
    calls.clear()
    for ffn in ffns:
        ffn._accumulate_expert_load_(torch.tensor([10.0, 0.0, 0.0, 0.0, 10.0]))
        ffn._accumulate_expert_load_(torch.tensor([6.0, 4.0, 0.0, 0.0, 10.0]))
    diag = model.apply_post_optimizer_moe_router_maintenance()
    assert diag["updated_layers"] == n_ffns
    assert isinstance(diag["min_bias"], float) and math.isfinite(diag["min_bias"])
    assert isinstance(diag["max_bias"], float) and math.isfinite(diag["max_bias"])
    assert diag["min_bias"] < 0.0 < diag["max_bias"]
    assert len(calls) == n_ffns
    assert all(flag is False for _, flag in calls)
    for ffn in ffns:
        assert float(ffn._expert_load_tokens.item()) == 0.0
        assert float(ffn.exp_probs_b[0].item()) < 0.0  # overloaded expert pushed down
        assert float(ffn.exp_probs_b[3].item()) > 0.0  # starved expert boosted up

    # Disabled/frozen layer is excluded; wrapper update_aux_loss_free_router_biases delegates cleanly.
    calls.clear()
    ffns[-1].router.weight.requires_grad_(False)
    for ffn in ffns:
        ffn._accumulate_expert_load_(torch.tensor([8.0, 0.0, 0.0, 0.0, 8.0]))
    cnt = model.update_aux_loss_free_router_biases()
    assert cnt == n_ffns - 1
    assert [m for m, _ in calls] == ffns[:-1]
    assert all(flag is False for _, flag in calls)
    assert float(ffns[-1]._expert_load_tokens.item()) == 0.0

    # State round-trip preserves exp_probs_b.
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    reloaded = OrreryForCausalLM(cfg).cpu()
    reloaded.load_state_dict(saved)
    for m_a, m_b in zip(
        [m for m in model.modules() if isinstance(m, FlexOlmoMoEFFN)],
        [m for m in reloaded.modules() if isinstance(m, FlexOlmoMoEFFN)],
    ):
        assert torch.equal(m_a.exp_probs_b, m_b.exp_probs_b)


def test_rank05_check_shio_train_configs_wired_into_admission(tmp_path: Path) -> None:
    sr = _load_sft_reserve()
    manifest_path = tmp_path / "public_eval_manifest.json"
    eval_file = tmp_path / "single.ndjson"
    eval_file.write_bytes(b'{"input":"ls","output":"ok"}\n')
    manifest_path.write_text(
        json.dumps(
            {
                "sets": {
                    "shio": {
                        "sha256": hashlib.sha256(eval_file.read_bytes()).hexdigest(),
                        "sources": [{"file": "data/eval/single.ndjson"}],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    good_spec = types.SimpleNamespace(
        name="shio_bash",
        dataset_id="jragsdale1/ShIO-bash-26.1",
        file_globs=("data/gcs/*.ndjson", "data/ucs/*.ndjson"),
    )
    ok = sr.admit_shio_source_plan(
        good_spec,
        configs=["GCS", "UCS"],
        planned_files=("data/gcs/part0.ndjson",),
        manifest_path=manifest_path,
        allowed_root=tmp_path,
    )
    assert ok["admitted"] is True
    assert ok["configs"] == ["gcs", "ucs"]
    assert ok["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    # Empty / unknown / eval / NL2CMD / broad glob / planned-file overlap / missing allowed_root all fail closed.
    no_root = sr.admit_shio_source_plan(good_spec, configs=["gcs"], manifest_path=manifest_path)
    assert no_root["admitted"] is False and no_root["error_kind"] == "ShioDisjointError"
    for bad_cfg in ([], ["unknown"], ["eval"], ["NL2CMD"]):
        rej = sr.admit_shio_source_plan(good_spec, configs=bad_cfg, manifest_path=manifest_path, allowed_root=tmp_path)
        assert rej["admitted"] is False and rej["error_kind"] == "ShioDisjointError"
    broad = types.SimpleNamespace(
        name="shio_bash",
        dataset_id="jragsdale1/ShIO-bash-26.1",
        file_globs=("data/*/*.ndjson",),
    )
    assert sr.admit_shio_source_plan(broad, configs=["gcs"], manifest_path=manifest_path, allowed_root=tmp_path)["admitted"] is False
    assert sr.admit_shio_source_plan(
        good_spec, configs=["gcs"], planned_files=("data/eval/single.ndjson",), manifest_path=manifest_path, allowed_root=tmp_path
    )["admitted"] is False


def test_rank09_exact_jaccard_wired_into_minhash_calibration() -> None:
    from import_external.dedup import calibrate_near_dup_pairs
    from import_external.minhash import MinHasher, exact_jaccard

    hasher = MinHasher()
    identical = "alpha beta gamma delta epsilon zeta eta theta"
    disjoint = "one two three four five six seven eight"
    partial_a = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    partial_b = "alpha beta gamma delta epsilon zeta eta theta lambda mu"
    assert exact_jaccard("", "", hasher) == 1.0
    assert exact_jaccard(identical, identical, hasher) == 1.0
    assert exact_jaccard(identical, disjoint, hasher) == 0.0
    assert 0.0 < exact_jaccard(partial_a, partial_b, hasher) < 1.0

    stats = calibrate_near_dup_pairs(
        [
            (identical, identical),
            (identical, disjoint),
            ("", ""),
            (partial_a, partial_b),
        ],
        hasher,
        threshold=0.75,
        max_pairs=3,
    )
    assert stats["checked_pairs"] == 3
    assert stats["threshold"] == 0.75
    assert stats["false_positives"] == 0
    assert stats["false_negatives"] == 0
    assert stats["normalization_version"] == "minhash_shingle5_v1"


def test_rank13_select_docs_wired_into_mixcap_and_tokens() -> None:
    from import_external.mixcap import MixCapError, plan_budgets, select_docs, select_source_docs_for_budget
    from import_external.tokens import plan_source_manifest_selection

    docs = [
        ("a" * 40, 200),
        ("b" * 40, 350),
        ("c" * 40, 150),
        ("d" * 40, 400),
    ]
    # Permutation independence & nested-subset property across increasing budgets.
    r1 = select_source_docs_for_budget(docs, 400, source="demo")
    r2 = select_source_docs_for_budget(list(reversed(docs)), 400, source="demo")
    assert r1 == r2
    assert r1["selected_tokens"] <= 400
    assert r1["selected_docs"] == len(r1["selected_doc_ids"])

    zero_sel = select_source_docs_for_budget(docs, 0, source="demo")
    assert zero_sel["selected_doc_ids"] == []
    assert zero_sel["selected_tokens"] == 0

    exact_sel = select_source_docs_for_budget(docs, 1100, source="demo")
    assert exact_sel["selected_tokens"] == 1100
    assert exact_sel["selected_docs"] == 4

    small = select_docs(docs, 300)
    large = select_docs(docs, 900)
    assert large[: len(small)] == small

    # Oversized document stops prefix without skipping ahead (preserving nesting).
    oversized = [("a" * 40, 5000), ("b" * 40, 100)]
    assert select_source_docs_for_budget(oversized, 1000, source="ov")["selected_doc_ids"] == select_docs(oversized, 1000)

    # Duplicate identical identity dedupes; conflicting token count raises MixCapError.
    dup_ok = select_source_docs_for_budget(docs + [docs[0]], 1100, source="dup")
    assert dup_ok["selected_docs"] == 4
    with pytest.raises(MixCapError, match="conflicting"):
        select_source_docs_for_budget(docs + [(docs[0][0], 999)], 1100, source="dup")

    # Wired into tokens.plan_source_manifest_selection and mixcap.plan_budgets.
    tok_sel = plan_source_manifest_selection(docs, 700, source="tok_demo")
    assert tok_sel["selector_version"] == "mixcap_unit_key_prefix_v1"
    caps = {"families": {}, "sources": {"demo": {"max_tokens": 500}}}
    plan = plan_budgets(
        [
            {
                "source": "demo",
                "family": "human_curated",
                "measured": True,
                "tokenizer_json_sha256": "f" * 64,
                "per_language": {"python": {"kept": {"tokens": 1100}}},
                "doc_items": docs,
            }
        ],
        caps,
        {"python": 1000},
        {"demo": 1},
    )
    assert plan["selected_docs"]["demo"]["token_budget"] == 500
    assert plan["selected_docs"]["demo"]["selected_tokens"] <= 500

    # Reject bool token counts in plan_budgets doc_items.
    with pytest.raises(MixCapError, match="bool"):
        plan_budgets(
            [
                {
                    "source": "demo",
                    "family": "human_curated",
                    "measured": True,
                    "tokenizer_json_sha256": "f" * 64,
                    "per_language": {"python": {"kept": {"tokens": 10}}},
                    "doc_items": [("a" * 40, True)],
                }
            ],
            caps,
            {"python": 1000},
            {"demo": 1},
        )
