"""Wave-15I tests: Daybreak audit fixes ORR-15I-01..05, richgate float32 envelope, 10f_noc3, and orphans."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from orrery import (
    cplm_lexical,
    eval_stage3f_pentest,
    export_gguf,
    repo_topopack,
    retrofit_solo_safe_c3,
    stage3c_red_green_miner,
)
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM

_MMAP_CALLS: list[tuple[Any, ...]] = []
_AUDIT_INSTALLED = False
_AUDIT_ACTIVE = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_CALLS.append(args)
        raise RuntimeError(f"mmap.__new__ forbidden in Wave-15I tests: {args!r}")


def _ensure_mmap_audit() -> None:
    global _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_mmap_audit_hook)
        _AUDIT_INSTALLED = True


@pytest.fixture(autouse=True)
def _cpu_only_no_mmap(monkeypatch: pytest.MonkeyPatch):
    global _AUDIT_ACTIVE
    _ensure_mmap_audit()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert not torch.cuda.is_available()
    _MMAP_CALLS.clear()
    _AUDIT_ACTIVE = True
    try:
        yield
        assert len(_MMAP_CALLS) == 0, f"Unexpected mmap.__new__ calls: {_MMAP_CALLS}"
    finally:
        _AUDIT_ACTIVE = False


def _load_sft_reserve() -> Any:
    path = Path(__file__).resolve().parent.parent / "orrery-zero" / "factory" / "v5" / "sft_reserve.py"
    spec = importlib.util.spec_from_file_location("sft_reserve_w15i", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sft_reserve_w15i"] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_safetensors_meta(path: Path) -> dict[str, str]:
    raw = path.read_bytes()
    (hdr_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    return dict(header.get("__metadata__", {}))


def _write_minimal_tokenizer(ckpt_dir: Path, vocab_size: int) -> None:
    tokens = {f"t{i}": i for i in range(vocab_size)}
    tokens["<|endoftext|>"] = 0
    tokens["<|bos|>"] = 1
    tok = {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": tokens, "merges": []},
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": True},
            {"id": 1, "content": "<|bos|>", "special": True},
        ],
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")


# ---------------------------------------------------------------------------
# ORR-15I-01: eval_stage3f_pentest full-response SHA-256 parity
# ---------------------------------------------------------------------------


def test_orr_15i_01_prefix_cache_full_response_sha256_parity() -> None:
    probe = eval_stage3f_pentest.PentestProbe(
        probe_id="p_custom_len",
        pillar="step9600_regressions",
        mode="chat",
        messages=({"role": "user", "content": "hi"},),
    )
    prefix = "A" * 280
    resp_a = prefix + " TAIL_ALPHA"
    resp_b = prefix + " TAIL_BETA"

    rec_a = eval_stage3f_pentest.evaluate_probe_response(probe, resp_a)
    rec_a_dup = eval_stage3f_pentest.evaluate_probe_response(probe, resp_a)
    rec_b = eval_stage3f_pentest.evaluate_probe_response(probe, resp_b)

    assert rec_a["response_preview"] == rec_b["response_preview"]
    assert rec_a["response_chars"] == len(resp_a)
    assert rec_a["response_sha256"] == hashlib.sha256(resp_a.encode("utf-8")).hexdigest()
    assert rec_a["response_sha256"] != rec_b["response_sha256"]

    # Identical full response passes
    ok = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"quant": "BF16", "backend": "cpu", "results": [rec_a]},
        {"quant": "BF16", "backend": "cpu", "results": [rec_a_dup]},
    )
    assert ok["parity_pass"] is True
    assert ok["digest_parity_pass"] is True
    assert ok["diverged_probes"] == []

    # Same 280-char prefix, diverging at char 281+ -> MUST fail parity
    div = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"quant": "BF16", "backend": "cpu", "results": [rec_a]},
        {"quant": "BF16", "backend": "cpu", "results": [rec_b]},
    )
    assert div["parity_pass"] is False
    assert div["diverged_probes"] == ["p_custom_len"]
    assert div["preview_divergences"][0]["reason"] == "response_sha256_mismatch"

    # Legacy receipt missing response_sha256 -> fails closed
    legacy_rec = {k: v for k, v in rec_a.items() if k != "response_sha256"}
    miss = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"quant": "BF16", "backend": "cpu", "results": [legacy_rec]},
        {"quant": "BF16", "backend": "cpu", "results": [rec_a]},
    )
    assert miss["parity_pass"] is False
    assert miss["digest_parity_pass"] is False
    assert miss["missing_digest_probes"] == ["p_custom_len"]

    # Invalid uppercase / short digest -> fails closed
    bad_rec = {**rec_a, "response_sha256": rec_a["response_sha256"].upper()}
    bad = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"quant": "BF16", "backend": "cpu", "results": [rec_a]},
        {"quant": "BF16", "backend": "cpu", "results": [bad_rec]},
    )
    assert bad["parity_pass"] is False
    assert bad["missing_digest_probes"] == ["p_custom_len"]


# ---------------------------------------------------------------------------
# ORR-15I-02 & ORR-15I-03: stage3c strict task-ID completeness & atomic gen
# ---------------------------------------------------------------------------


def test_orr_15i_02_03_stage3c_task_ids_and_atomic_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_p = tmp_path / "tasks.jsonl"
    tasks_p.write_text(
        json.dumps(
            {
                "task_id": "t_ok",
                "prompt": "Write `f(x)` returning x + 1.",
                "public_tests": ["assert f(2) == 3"],
                "hidden_tests": ["assert f(0) == 1"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Mistyped / unknown task ID rejected BEFORE creating output directory
    bad_unknown = tmp_path / "resp_unknown.jsonl"
    bad_unknown.write_text(
        json.dumps({"task_id": "t_typo", "responses": ["```python\ndef f(x): return x + 1\n```"]}) + "\n",
        encoding="utf-8",
    )
    out_never = tmp_path / "out_never_created"
    with pytest.raises(ValueError, match="unknown task_id"):
        stage3c_red_green_miner.main(
            [
                "--input", str(tasks_p),
                "--responses-jsonl", str(bad_unknown),
                "--output", str(out_never),
                "--allowed-root", str(tmp_path),
            ]
        )
    assert not out_never.exists()

    # Duplicate response entry rejected before output creation
    bad_dup = tmp_path / "resp_dup.jsonl"
    bad_dup.write_text(
        json.dumps({"task_id": "t_ok", "response": "def f(x): return x + 1"}) + "\n"
        + json.dumps({"task_id": "t_ok", "response": "def f(x): return x + 2"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate task_id"):
        stage3c_red_green_miner.main(
            [
                "--input", str(tasks_p),
                "--responses-jsonl", str(bad_dup),
                "--output", str(out_never),
                "--allowed-root", str(tmp_path),
            ]
        )
    assert not out_never.exists()

    # Empty responses list rejected before output creation
    bad_empty = tmp_path / "resp_empty.jsonl"
    bad_empty.write_text(json.dumps({"task_id": "t_ok", "responses": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        stage3c_red_green_miner.main(
            [
                "--input", str(tasks_p),
                "--responses-jsonl", str(bad_empty),
                "--output", str(out_never),
                "--allowed-root", str(tmp_path),
            ]
        )
    assert not out_never.exists()

    # Missing response for one task rejected before output creation
    two_tasks = tmp_path / "tasks_two.jsonl"
    two_tasks.write_text(
        tasks_p.read_text(encoding="utf-8")
        + json.dumps(
            {
                "task_id": "t_missing",
                "prompt": "Write `g(x)` returning x * 2.",
                "public_tests": ["assert g(2) == 4"],
                "hidden_tests": ["assert g(0) == 0"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    only_one = tmp_path / "resp_one.jsonl"
    only_one.write_text(
        json.dumps({"task_id": "t_ok", "response": "```python\ndef f(x): return x + 1\n```"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing responses"):
        stage3c_red_green_miner.main(
            [
                "--input", str(two_tasks),
                "--responses-jsonl", str(only_one),
                "--output", str(out_never),
                "--allowed-root", str(tmp_path),
            ]
        )
    assert not out_never.exists()

    # Valid run publishes immutable generation + manifest pointer
    out_dir = tmp_path / "out_gen"
    assert (
        stage3c_red_green_miner.main(
            [
                "--input", str(tasks_p),
                "--responses-jsonl", str(only_one),
                "--output", str(out_dir),
                "--allowed-root", str(tmp_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    manifest_p = out_dir / "STAGE3C_MINING_RECEIPT.json.manifest.json"
    assert manifest_p.is_file()
    gen1 = stage3c_red_green_miner.resolve_stage3c_generation(manifest_p)
    gen1_by_receipt = stage3c_red_green_miner.resolve_stage3c_generation(out_dir / "STAGE3C_MINING_RECEIPT.json")
    assert gen1["run_id"] == gen1_by_receipt["run_id"]
    assert gen1["receipt"]["solved_by_max_rounds"] == 1

    # Simulated failure mid-publish (during manifest os.replace) preserves prior manifest pointer intact
    real_replace = os.replace
    prior_manifest_bytes = manifest_p.read_bytes()

    def _fail_manifest_replace(src: Any, dst: Any) -> None:
        if str(dst).endswith("STAGE3C_MINING_RECEIPT.json.manifest.json"):
            raise OSError("simulated crash before manifest commit")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_manifest_replace)
    with pytest.raises(OSError, match="simulated crash"):
        stage3c_red_green_miner.main(
            [
                "--input", str(tasks_p),
                "--responses-jsonl", str(only_one),
                "--output", str(out_dir),
                "--allowed-root", str(tmp_path),
            ]
        )
    monkeypatch.setattr(os, "replace", real_replace)
    assert manifest_p.read_bytes() == prior_manifest_bytes
    gen_after_fail = stage3c_red_green_miner.resolve_stage3c_generation(manifest_p)
    assert gen_after_fail["run_id"] == gen1["run_id"]

    # Tampering with any artifact breaks digest verification
    gen1["paths"]["sft"].write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="digest/size mismatch"):
        stage3c_red_green_miner.resolve_stage3c_generation(manifest_p, allowed_root=tmp_path)

    # Sibling --manifest-out (disjoint from --output) rejected BEFORE output creation
    sib_manifest = tmp_path / "manifests" / "m.json"
    out_sib = tmp_path / "out_sib"
    with pytest.raises(ValueError, match="ancestor of --output"):
        stage3c_red_green_miner.main(
            [
                "--input", str(tasks_p),
                "--responses-jsonl", str(only_one),
                "--output", str(out_sib),
                "--manifest-out", str(sib_manifest),
                "--allowed-root", str(tmp_path),
            ]
        )
    assert not out_sib.exists()

    # Valid --manifest-out inside --output resolves cleanly even if convenience receipt is truncated
    out_trunc = tmp_path / "out_trunc"
    assert (
        stage3c_red_green_miner.main(
            [
                "--input", str(tasks_p),
                "--responses-jsonl", str(only_one),
                "--output", str(out_trunc),
                "--allowed-root", str(tmp_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    conv_receipt = out_trunc / "STAGE3C_MINING_RECEIPT.json"
    conv_receipt.write_text("{truncated", encoding="utf-8")
    resolved_trunc = stage3c_red_green_miner.resolve_stage3c_generation(conv_receipt, allowed_root=tmp_path)
    assert resolved_trunc["receipt"]["solved_by_max_rounds"] == 1


# ---------------------------------------------------------------------------
# ORR-15I-04: repo_topopack max_total_bytes budget + deadline
# ---------------------------------------------------------------------------


def test_orr_15i_04_repo_topopack_max_total_bytes_and_deadline(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    # 5 small files of ~120 bytes each (~600 bytes total), each well under per-file cap
    for i in range(5):
        (repo / f"mod_{i}.py").write_text(f"def helper_{i}(value):\n    return value + {i}\n" + ("# pad\n" * 15), encoding="utf-8")

    # Fails when aggregate bytes exceed max_total_bytes before reading excess files
    opened_files: list[str] = []
    real_open = os.open

    def _spy_open(path: Any, flags: int, *a: Any, **kw: Any) -> int:
        opened_files.append(os.path.basename(str(path)))
        return real_open(path, flags, *a, **kw)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(os, "open", _spy_open)
    try:
        with pytest.raises(ValueError, match="max_total_bytes"):
            repo_topopack.extract_repo_arcs(repo, max_file_bytes=4096, max_total_bytes=250)
    finally:
        monkeypatch.undo()
    # Must stop before opening all 5 files (excess files untouched)
    assert len(opened_files) < 5

    # CLI rejects --max-total-bytes <= 0
    with pytest.raises(ValueError, match="max-total-bytes"):
        repo_topopack.main(
            [
                "--repo-root", str(repo),
                "--allowed-root", str(tmp_path),
                "--max-total-bytes", "0",
            ]
        )

    # Passes when budget covers all files
    scanned = repo_topopack.extract_repo_arcs(repo, max_file_bytes=4096, max_total_bytes=10_000)
    assert scanned["info"]["files"] == 5

    # Deadline enforced inside _scan_files_in_memory
    with pytest.raises(TimeoutError, match="deadline"):
        repo_topopack._scan_files_in_memory(
            [("a.py", "def alpha(): return 1\n")],
            repo_name="repo",
            deadline=0.0,
        )


# ---------------------------------------------------------------------------
# ORR-15I-05: --archive-csr rejects unexpected extra tensor key
# ---------------------------------------------------------------------------


def test_orr_15i_05_archive_csr_rejects_extra_and_invalid_csr(tmp_path: Path) -> None:
    csr_t, csr_m = cplm_lexical.encode_lexical_tables_csr(
        uni_keys=torch.tensor([1, 2], dtype=torch.int64),
        uni_ids=torch.tensor([[3, 0], [4, 0]], dtype=torch.int64),
        uni_cnts=torch.tensor([[5.0, 0.0], [2.0, 0.0]], dtype=torch.float32),
        bi_keys=torch.tensor([(1 << 32) | 2], dtype=torch.int64),
        bi_ids=torch.tensor([[5, 0]], dtype=torch.int64),
        bi_cnts=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        vocab_size=32,
        top_k=2,
    )
    assert len(csr_t) == 8
    # 9-tensor input with unknown tensor key must be rejected instead of silently filtered
    extra_t = dict(csr_t)
    extra_t["cplm_head.unexpected_ancillary"] = torch.tensor([1.0, 2.0], dtype=torch.float32)
    extra_st = tmp_path / "extra.safetensors"
    save_file(extra_t, str(extra_st), metadata=csr_m)
    with pytest.raises(ValueError, match="unexpected=.*unexpected_ancillary"):
        cplm_lexical.main(
            [
                "--archive-csr", str(extra_st),
                "--output", str(tmp_path / "out.ocz1"),
                "--allowed-root", str(tmp_path),
            ]
        )

    # Non-monotonic indptr rejected directly in pack_lexical_csr_delta_zlib
    bad_indptr = dict(csr_t)
    bad_indptr["cplm_head.lex_uni_indptr"] = torch.tensor([0, 2, 1], dtype=bad_indptr["cplm_head.lex_uni_indptr"].dtype)
    with pytest.raises(ValueError, match="monotonically"):
        cplm_lexical.pack_lexical_csr_delta_zlib(bad_indptr, csr_m)


# ---------------------------------------------------------------------------
# Richgate float32 activation envelope + export_gguf --richgate-receipt
# ---------------------------------------------------------------------------


def test_richgate_float32_bounds_and_export_gguf_envelope(tmp_path: Path) -> None:
    good_6f = cplm_lexical.ContextualRichgate6F(
        weights=(-0.2, 0.1, 0.3, 0.4, 0.2, -0.1),
        feature_mean=(2.0, 0.3, 0.5, 0.2, 0.1),
        feature_std=(1.0, 0.2, 0.4, 0.3, 0.1),
        train_samples=64,
        converged=True,
        iterations=12,
        train_nll=1.1,
    ).to_receipt_dict()

    # Overflowing float64 weight (1e100) rejected
    bad_w = dict(good_6f)
    bad_w["weights"] = [1e100, 0.0, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="float32"):
        cplm_lexical.validate_richgate_6f_receipt(bad_w)

    # Subnormal/underflowing std (1e-45 -> 0.0 in float32) rejected
    bad_sd = dict(good_6f)
    bad_sd["feature_std"] = [1e-45, 0.2, 0.4, 0.3, 0.1]
    with pytest.raises(ValueError, match="float32"):
        cplm_lexical.validate_richgate_6f_receipt(bad_sd)

    # Wrong feature_names order rejected
    bad_names = dict(good_6f)
    bad_names["feature_names"] = list(reversed(good_6f["feature_names"]))
    with pytest.raises(ValueError, match="feature_names"):
        cplm_lexical.validate_richgate_6f_receipt(bad_names)

    # Envelope helper produces bounded compact JSON with canonical SHA-256
    fake_lex_sha = "a" * 64
    env_json = cplm_lexical.build_cplm_lex_activation_envelope(fake_lex_sha, good_6f)
    assert len(env_json.encode("utf-8")) <= 4096
    env = json.loads(env_json)
    assert env["schema_version"] == "orrery_cplm_lex_activation_v1"
    assert env["lex_receipt_sha256"] == fake_lex_sha
    assert env["contextual_richgate_6f"] == good_6f
    expected_rg_sha = hashlib.sha256(
        json.dumps(good_6f, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert env["richgate_sha256"] == expected_rg_sha

    # Full export_gguf --richgate-receipt emits activation envelope in .cplm.safetensors header
    vocab = 32
    cfg = OrreryConfig(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_prelude_layers=0,
        num_trunk_layers=1,
        num_coda_layers=0,
        trunk_layer_types=["gqa"],
        max_position_embeddings=32,
        logit_softcap=0.0,
        use_cplm_head=True,
        cplm_dim=8,
        cplm_use_uncertainty_gate=True,
        cplm_use_novel_lexical_mem=True,
        cplm_lexical_top_k=2,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    ckpt_dir = tmp_path / "ckpt_rg"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    _write_minimal_tokenizer(ckpt_dir, vocab)
    sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    sd["cplm_head.lex_uni_keys"] = torch.tensor([2, 3], dtype=torch.int64)
    sd["cplm_head.lex_uni_ids"] = torch.tensor([[4, 0], [5, 0]], dtype=torch.int32)
    sd["cplm_head.lex_uni_cnts"] = torch.tensor([[3.0, 0.0], [2.0, 0.0]], dtype=torch.float32)
    sd["cplm_head.lex_bi_keys"] = torch.tensor([(2 << 32) | 3], dtype=torch.int64)
    sd["cplm_head.lex_bi_ids"] = torch.tensor([[6, 0]], dtype=torch.int32)
    sd["cplm_head.lex_bi_cnts"] = torch.tensor([[4.0, 0.0]], dtype=torch.float32)
    save_file(sd, str(ckpt_dir / "model.safetensors"))

    rg_path = tmp_path / "richgate_6f.json"
    rg_path.write_text(json.dumps(good_6f), encoding="utf-8")
    out_gguf = tmp_path / "model.gguf"
    export_gguf.export_orrery_to_gguf(
        ckpt_dir, out_gguf, outtype="f32", write_modelfile=False, richgate_receipt=rg_path, allowed_root=tmp_path
    )
    meta = _read_safetensors_meta(out_gguf.with_suffix(".gguf.cplm.safetensors"))
    assert "orrery_cplm_lex_receipt_json" in meta
    assert meta["orrery_cplm_richgate_sha256"] == expected_rg_sha
    env_loaded = json.loads(meta["orrery_cplm_lex_receipt_json"])
    assert env_loaded["schema_version"] == "orrery_cplm_lex_activation_v1"
    assert env_loaded["contextual_richgate_6f"]["schema_version"] == "contextual_richgate_6f_v1"

    # Legacy export without --richgate-receipt omits activation envelope
    out_legacy = tmp_path / "legacy.gguf"
    export_gguf.export_orrery_to_gguf(ckpt_dir, out_legacy, outtype="f32", write_modelfile=False)
    meta_legacy = _read_safetensors_meta(out_legacy.with_suffix(".gguf.cplm.safetensors"))
    assert "orrery_cplm_lex_receipt_json" not in meta_legacy
    assert "orrery_cplm_richgate_sha256" not in meta_legacy

    # Envelope with richgate_fit_doc=None must OMIT "richgate_sha256" (Sonder-Inference rejects null!)
    env_none = json.loads(cplm_lexical.build_cplm_lex_activation_envelope(fake_lex_sha, None))
    assert "richgate_sha256" not in env_none
    assert env_none["contextual_richgate_6f"] is None

    # export_gguf --richgate-receipt with 10f_noc3 omits "richgate_sha256" and rejects invalid float32 receipts
    good_10f = cplm_lexical.ContextualRichgate10FNoc3(
        weights=(0.0, 0.1, 0.2, 0.3, 0.1, -0.1, 0.2, 0.1, 0.4, -0.2),
        feature_mean=(2.0, 0.3, 0.5, 0.2, 0.1, 0.4, 0.2, 0.1, 0.3),
        feature_std=(1.0, 0.2, 0.4, 0.3, 0.1, 0.5, 0.3, 0.2, 0.2),
        train_samples=64,
        converged=True,
        iterations=10,
        train_nll=1.0,
    ).to_receipt_dict()
    rg10_path = tmp_path / "richgate_10f.json"
    rg10_path.write_text(json.dumps(good_10f), encoding="utf-8")
    out_10f = tmp_path / "model10.gguf"
    export_gguf.export_orrery_to_gguf(
        ckpt_dir, out_10f, outtype="f32", write_modelfile=False, richgate_receipt=rg10_path, allowed_root=tmp_path
    )
    meta_10f = _read_safetensors_meta(out_10f.with_suffix(".gguf.cplm.safetensors"))
    env_10f = json.loads(meta_10f["orrery_cplm_lex_receipt_json"])
    assert "richgate_sha256" not in env_10f
    assert env_10f["contextual_richgate_10f_noc3"]["schema_version"] == "contextual_richgate_10f_noc3_v1"
    assert meta_10f["orrery_cplm_richgate_sha256"] == env_10f["richgate_10f_noc3_sha256"]

    # Exporter rejects float32-overflowing weight and float32-underflowing std
    for bad_doc in (bad_w, bad_sd):
        bad_p = tmp_path / "bad_rg.json"
        bad_p.write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(ValueError, match="float32"):
            export_gguf.export_orrery_to_gguf(
                ckpt_dir,
                tmp_path / "bad.gguf",
                outtype="f32",
                write_modelfile=False,
                richgate_receipt=bad_p,
                allowed_root=tmp_path,
            )


# ---------------------------------------------------------------------------
# Wave-21 lane05: contextual_richgate_10f_noc3_v1
# ---------------------------------------------------------------------------


def test_richgate_10f_noc3_features_fit_and_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(17)
    n = 240
    bne = rng.uniform(2.0, 6.0, n)
    lmp = rng.uniform(0.1, 0.9, n)
    hbi = rng.integers(0, 2, n).astype(np.float64)
    hsk = rng.integers(0, 2, n).astype(np.float64)
    psm = rng.uniform(0.05, 0.8, n)
    lbm = rng.uniform(0.0, 3.0, n) * hbi
    lsm = rng.uniform(0.0, 2.0, n) * hsk
    bsa = rng.uniform(0.0, 1.0, n) * (hbi * hsk)
    bt1 = rng.uniform(0.05, 0.9, n)

    feats = cplm_lexical.build_richgate_10f_noc3_features(bne, lmp, hbi, hsk, psm, lbm, lsm, bsa, bt1)
    assert feats.shape == (n, 10)
    assert np.all(feats[:, 0] == 1.0)
    # Construct separable outcomes driven by continuous mass + agreement
    lex_wins = (lbm > 1.2) & (bsa > 0.2)
    base_p = np.where(lex_wins, 0.02, 0.35)
    base_out = 1.0 - psm
    lex_py = np.where(lex_wins, 0.75, 0.03)
    lex_act = np.ones(n)

    gate = cplm_lexical.fit_contextual_richgate_10f_noc3(
        feats, base_p=base_p, base_outside=base_out, lex_p_y=lex_py, lex_active_mass=lex_act
    )
    assert gate.schema_version == "contextual_richgate_10f_noc3_v1"
    assert gate.converged is True
    doc = gate.to_receipt_dict()
    assert doc["param_bytes"] == 112
    assert list(doc["feature_names"]) == list(cplm_lexical.CONTEXTUAL_RICHGATE_10F_NOC3_FEATURES)
    rt = cplm_lexical.ContextualRichgate10FNoc3.from_receipt_dict(json.loads(json.dumps(doc)))
    assert rt == gate

    # CLI roundtrip with --gate-arch 10f_noc3
    npz_p = tmp_path / "f10.npz"
    out_rg = tmp_path / "rg10.json"
    np.savez(
        npz_p,
        base_novel_entropy=bne,
        lex_max_prob=lmp,
        has_bigram_hit=hbi,
        has_skip_hit=hsk,
        pointer_seen_mass=psm,
        log1p_bigram_mass=lbm,
        log1p_skip_mass=lsm,
        bigram_skip_agreement=bsa,
        base_top1_prob=bt1,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_py,
        lex_active_mass=lex_act,
    )
    rc = cplm_lexical.main(
        [
            "--fit-richgate-6f", str(npz_p),
            "--richgate-out", str(out_rg),
            "--gate-arch", "10f_noc3",
            "--allowed-root", str(tmp_path),
        ]
    )
    assert rc == 0
    fit_out = json.loads(capsys.readouterr().out)
    assert fit_out["kind"] == "fit_richgate_10f_noc3"
    assert fit_out["contextual_richgate_10f_noc3"]["param_bytes"] == 112

    rc_ev = cplm_lexical.main(
        [
            "--eval-richgate-6f", str(npz_p),
            "--richgate-in", str(out_rg),
            "--gate-arch", "10f_noc3",
            "--allowed-root", str(tmp_path),
        ]
    )
    assert rc_ev == 0
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["kind"] == "eval_richgate_10f_noc3"
    assert math.isfinite(ev_out["metrics"]["bpb"])
    assert ev_out["metrics"]["bpb"] < ev_out["metrics"]["legacy_bpb"]
    a_exp = cplm_lexical.eval_contextual_richgate_10f_noc3(gate, feats)
    p_exp = base_p * (1.0 - a_exp * lex_act) + base_out * a_exp * lex_py
    assert ev_out["metrics"]["bpb"] == pytest.approx(float(-np.log2(p_exp).sum() / len(p_exp)), abs=1e-12)

    # Zero fused probability rejected cleanly (never produces -inf / invalid JSON)
    zero_npz = tmp_path / "f10_zero.npz"
    np.savez(
        zero_npz,
        base_novel_entropy=bne,
        lex_max_prob=lmp,
        has_bigram_hit=hbi,
        has_skip_hit=hsk,
        pointer_seen_mass=psm,
        log1p_bigram_mass=lbm,
        log1p_skip_mass=lsm,
        bigram_skip_agreement=bsa,
        base_top1_prob=bt1,
        base_p=np.zeros(n),
        base_outside=np.zeros(n),
        lex_p_y=np.zeros(n),
        lex_active_mass=lex_act,
    )
    with pytest.raises(ValueError, match="Invalid fused probability"):
        cplm_lexical.main(
            [
                "--eval-richgate-6f", str(zero_npz),
                "--richgate-in", str(out_rg),
                "--gate-arch", "10f_noc3",
                "--allowed-root", str(tmp_path),
            ]
        )


# ---------------------------------------------------------------------------
# Orphan Rank #1: sft_reserve.py check_shio_rows_disjoint CLI
# ---------------------------------------------------------------------------


def test_orphan_rank1_sft_reserve_shio_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sr = _load_sft_reserve()
    eval_file = tmp_path / "single.ndjson"
    eval_content = json.dumps({"input": "ls secret_holdout_dir -la", "output": "total 99\n"}) + "\n"
    eval_file.write_bytes(eval_content.encode("utf-8"))
    eval_sha = hashlib.sha256(eval_file.read_bytes()).hexdigest()

    manifest = tmp_path / "public_eval_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "sets": {
                    "shio": {
                        "sha256": eval_sha,
                        "sources": [{"file": "single.ndjson"}],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    clean_train = tmp_path / "clean.jsonl"
    clean_train.write_text(
        json.dumps({"input": "echo safe_cmd_12345", "output": "safe_cmd_12345\n", "config": "GCS", "dataset_id": "jragsdale1/ShIO-bash-26.1"}) + "\n",
        encoding="utf-8",
    )
    receipt_p = tmp_path / "shio_receipt.json"
    rc_ok = sr.main(
        [
            "--check-shio-disjoint", str(clean_train),
            "--shio-eval-manifest", str(manifest),
            "--shio-disjoint-receipt-out", str(receipt_p),
            "--allowed-root", str(tmp_path),
        ]
    )
    assert rc_ok == 0
    capsys.readouterr()
    rec_ok = json.loads(receipt_p.read_text(encoding="utf-8"))
    assert rec_ok["outcome"] == "pass"
    assert rec_ok["disjoint"] is True
    assert rec_ok["shio_rows_checked"] == 1
    assert "safe_cmd_12345" not in receipt_p.read_text(encoding="utf-8")

    # Leaked row -> nonzero exit + content-free failure receipt AND content-free stdout
    leaked_train = tmp_path / "leaked.jsonl"
    leaked_train.write_text(
        json.dumps({"input": "ls secret_holdout_dir -la", "output": "total 99\n", "config": "GCS"}) + "\n",
        encoding="utf-8",
    )
    fail_receipt_p = tmp_path / "shio_fail.json"
    rc_leak = sr.main(
        [
            "--check-shio-disjoint", str(leaked_train),
            "--shio-eval-manifest", str(manifest),
            "--shio-disjoint-receipt-out", str(fail_receipt_p),
            "--allowed-root", str(tmp_path),
        ]
    )
    assert rc_leak == 1
    leak_stdout = capsys.readouterr().out
    assert "secret_holdout_dir" not in leak_stdout
    rec_leak = json.loads(fail_receipt_p.read_text(encoding="utf-8"))
    assert rec_leak["outcome"] == "fail"
    assert rec_leak["disjoint"] is False
    assert "secret_holdout_dir" not in fail_receipt_p.read_text(encoding="utf-8")

    # Eval digest mismatch -> nonzero exit
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps({"sets": {"shio": {"sha256": "0" * 64, "sources": [{"file": "single.ndjson"}]}}}),
        encoding="utf-8",
    )
    rc_sha = sr.main(
        [
            "--check-shio-disjoint", str(clean_train),
            "--shio-eval-manifest", str(bad_manifest),
            "--allowed-root", str(tmp_path),
        ]
    )
    assert rc_sha == 1
    capsys.readouterr()

    # Path traversal outside --allowed-root rejected cleanly
    sub_root = tmp_path / "sub_only"
    sub_root.mkdir()
    rc_esc = sr.main(
        [
            "--check-shio-disjoint", str(clean_train),
            "--shio-eval-manifest", str(manifest),
            "--allowed-root", str(sub_root),
        ]
    )
    assert rc_esc == 1
    capsys.readouterr()

    # 50 KB unclosed <tool_call> tag completes in linear time (< 50 ms, zero ReDoS)
    import time

    evil_msg = {"messages": [{"role": "assistant", "content": "<tool_call>" + (" " * 50_000)}]}
    t0 = time.perf_counter()
    with pytest.raises(sr.ShioDisjointError):
        sr.check_shio_rows_disjoint([evil_msg], eval_rows=[{"input": "pwd", "output": "/"}])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"ReDoS regression: took {elapsed_ms:.2f} ms"


# ---------------------------------------------------------------------------
# Orphan Rank #4: retrofit_solo_safe_c3.py --capture-features -> convert CLI
# ---------------------------------------------------------------------------


def test_orphan_rank4_retrofit_c3_capture_cli_and_foreign_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(7)
    cfg = OrreryConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        shared_expert_intermediate_size=24,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        trunk_layer_types=["gqa", "gqa"],
        max_position_embeddings=32,
        num_experts=3,
        num_experts_per_tok=1,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    src_dir = tmp_path / "src_moe"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in model.state_dict().items()
            if k != "lm_head.weight"
        },
        str(src_dir / "model.safetensors"),
    )

    corpus_mf = tmp_path / "corpus.json"
    corpus_mf.write_text(
        json.dumps(
            {
                "schema": "orrery_c3_corpus_manifest_v1",
                "rows": [
                    {"domain": 0, "input_ids": [1, 2, 3, 4, 5, 6]},
                    {"domain": 1, "input_ids": [2, 3, 4, 5, 6, 7]},
                    {"domain": 2, "input_ids": [3, 4, 5, 6, 7, 8]},
                    {"domain": 0, "input_ids": [4, 5, 6, 7, 8, 9]},
                    {"domain": 1, "input_ids": [5, 6, 7, 8, 9, 10]},
                    {"domain": 2, "input_ids": [6, 7, 8, 9, 10, 11]},
                ],
            }
        ),
        encoding="utf-8",
    )
    staging = tmp_path / "staging"
    dst_dir = tmp_path / "dst_c3"

    rc = retrofit_solo_safe_c3.main(
        [
            "--capture-features",
            "--src", str(src_dir),
            "--corpus-manifest", str(corpus_mf),
            "--staging-dir", str(staging),
            "--dst", str(dst_dir),
            "--allowed-root", str(tmp_path),
            "--max-rows", "16",
            "--max-seq-len", "16",
            "--max-total-bytes", str(1 << 20),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    feat_dir = Path(out["features_dir"])
    assert (feat_dir / "feature_manifest.json").is_file()
    assert out["converted"]["c3_tensors"] == 10
    assert (dst_dir / "model.safetensors.index.json").is_file()

    # Foreign checkpoint manifest must be rejected during convert
    other_src = tmp_path / "other_moe"
    other_src.mkdir()
    (other_src / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    other_sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    other_sd["model.trunk.0.ffn.router.weight"] = other_sd["model.trunk.0.ffn.router.weight"] + 0.01
    save_file(other_sd, str(other_src / "model.safetensors"))

    with pytest.raises(ValueError, match="foreign feature_manifest"):
        retrofit_solo_safe_c3.convert(other_src, tmp_path / "dst_foreign", feat_dir, rank=0, allowed_root=tmp_path)

    # Path escape outside allowed_root rejected
    outside = tmp_path.parent / (tmp_path.name + "_outside_staging")
    with pytest.raises(ValueError, match="escapes allowed_root"):
        retrofit_solo_safe_c3.main(
            [
                "--capture-features",
                "--src", str(src_dir),
                "--corpus-manifest", str(corpus_mf),
                "--staging-dir", str(outside),
                "--allowed-root", str(tmp_path),
            ]
        )
