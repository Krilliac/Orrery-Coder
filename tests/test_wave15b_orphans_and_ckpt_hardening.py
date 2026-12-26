"""Wave-15B Orrery-Coder tests: orphaned seams (Ranks 1, 10, 18), partial seams, and checkpoint hardening."""
from __future__ import annotations

import json
import os
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import cplm_lexical as lex
from orrery import low_precision as lp
from orrery import posttrain_code
from orrery import posttrain_preferences
from orrery import train_lm
from orrery.delta_core import ProductKeyMicroMemory
from orrery.export_gguf import export_orrery_to_gguf
from orrery.modeling_orrery import _checkpoint_dir_has_fused_keys


class _OrigModWrapper(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self._orig_mod = inner


# ---------------------------------------------------------------------------
# Part 1.1 — Rank 1: OCP FP8 weight/scale cache periodic telemetry
# ---------------------------------------------------------------------------

def test_rank1_fp8_cache_telemetry_intervals_reset_and_disabled() -> None:
    inner = nn.Linear(4, 4)
    wrapped = _OrigModWrapper(inner)
    state: dict[str, Any] = {}
    calls: list[nn.Module] = []
    snapshots = [
        {"modules": 3, "hits": 10, "misses": 4, "invalidations": 1},
        {"modules": 3, "hits": 28, "misses": 6, "invalidations": 2},
        # Precision-mode transition: cumulative values kept on module, delta must reset to 0.
        {"modules": 3, "hits": 30, "misses": 7, "invalidations": 3},
        {"modules": 3, "hits": 45, "misses": 9, "invalidations": 3},
        # Counter regression (e.g. module rebuild): reset delta baseline cleanly.
        {"modules": 3, "hits": 5, "misses": 1, "invalidations": 0},
    ]
    idx = {"i": 0}

    def fake_get_stats(mod: nn.Module) -> dict[str, int]:
        calls.append(mod)
        snap = snapshots[idx["i"]]
        idx["i"] += 1
        return dict(snap)

    # Disabled: zero calls, None returned.
    assert (
        train_lm._collect_ocp_fp8_cache_telemetry(
            wrapped, active=False, precision_mode="rowwise", state=state, get_stats_fn=fake_get_stats
        )
        is None
    )
    assert calls == []

    # Interval 1 (fresh run baseline = 0).
    s1 = train_lm._collect_ocp_fp8_cache_telemetry(
        wrapped, active=True, precision_mode="rowwise", state=state, get_stats_fn=fake_get_stats
    )
    assert calls[-1] is inner
    assert s1 == {
        "scope": "rank_local",
        "precision_mode": "rowwise",
        "modules": 3,
        "hits": 10,
        "misses": 4,
        "invalidations": 1,
        "delta_hits": 10,
        "delta_misses": 4,
        "delta_invalidations": 1,
    }

    # Interval 2 (deltas from interval 1).
    s2 = train_lm._collect_ocp_fp8_cache_telemetry(
        wrapped, active=True, precision_mode="rowwise", state=state, get_stats_fn=fake_get_stats
    )
    assert s2 is not None
    assert s2["delta_hits"] == 18
    assert s2["delta_misses"] == 2
    assert s2["delta_invalidations"] == 1
    assert "baseline_reset" not in s2

    # Precision-mode transition resets baseline cleanly.
    s3 = train_lm._collect_ocp_fp8_cache_telemetry(
        wrapped, active=True, precision_mode="tensorwise", state=state, get_stats_fn=fake_get_stats
    )
    assert s3 is not None
    assert s3["precision_mode"] == "tensorwise"
    assert s3["delta_hits"] == 0
    assert s3["delta_misses"] == 0
    assert s3["delta_invalidations"] == 0
    assert s3["baseline_reset"] is True

    # Next interval under new precision mode computes delta from transition point.
    s4 = train_lm._collect_ocp_fp8_cache_telemetry(
        wrapped, active=True, precision_mode="tensorwise", state=state, get_stats_fn=fake_get_stats
    )
    assert s4 is not None
    assert s4["delta_hits"] == 15
    assert s4["delta_misses"] == 2
    assert s4["delta_invalidations"] == 0

    # Counter regression resets baseline cleanly.
    s5 = train_lm._collect_ocp_fp8_cache_telemetry(
        wrapped, active=True, precision_mode="tensorwise", state=state, get_stats_fn=fake_get_stats
    )
    assert s5 is not None
    assert s5["delta_hits"] == 5
    assert s5["delta_misses"] == 1
    assert s5["delta_invalidations"] == 0
    assert s5["baseline_reset"] is True

    # Disabling after active resets state and does zero calls.
    prev_calls = len(calls)
    assert (
        train_lm._collect_ocp_fp8_cache_telemetry(
            wrapped, active=False, precision_mode="bf16", state=state, get_stats_fn=fake_get_stats
        )
        is None
    )
    assert len(calls) == prev_calls
    assert state["baseline"] is None
    assert state["active"] is False

    # Confirm train_lm.py references get_ocp_fp8_weight_scale_cache_stats in production code.
    src = (ROOT / "orrery" / "train_lm.py").read_text(encoding="utf-8")
    assert "get_ocp_fp8_weight_scale_cache_stats" in src
    assert "ocp_fp8_weight_scale_cache" in src


# ---------------------------------------------------------------------------
# Part 1.2 — Rank 10: ROCm TunableOp replay CSV loader & startup wiring
# ---------------------------------------------------------------------------

class _FakeTunable:
    def __init__(self, *, read_status: bool = True, fail_exc: Exception | None = None) -> None:
        self.enabled: bool | None = None
        self.tuning: bool | None = None
        self.read_paths: list[str] = []
        self.read_text_seen: list[str] = []
        self.read_status = read_status
        self.fail_exc = fail_exc
        self.results: list[str] = []

    def enable(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def tuning_enable(self, flag: bool) -> None:
        self.tuning = bool(flag)

    def read_file(self, path: str) -> bool:
        self.read_paths.append(str(path))
        if self.fail_exc is not None:
            raise self.fail_exc
        txt = Path(path).read_text(encoding="utf-8")
        self.read_text_seen.append(txt)
        if not self.read_status:
            return False
        self.results = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("Validator,")]
        return True

    def get_results(self) -> list[str]:
        return list(self.results)


def test_rank10_load_rocm_tunableop_csv_and_startup_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_ok = tmp_path / "tuned.csv"
    csv_ok.write_text(
        "Validator,GCN_ARCH_NAME,gfx1200\n"
        "GemmTunableOp_BFloat16_TN,tn_128_128_128,HipBlasLt,0.05\n"
        "ScaledGemmTunableOp_Float8_e5m2_Float8_e4m3fn_BFloat16_TN,tn_256_16_256,Default,0.10\n",
        encoding="utf-8",
    )
    csv_empty = tmp_path / "empty.csv"
    csv_empty.write_text("Validator,GCN_ARCH_NAME,gfx1200\n", encoding="utf-8")

    fake = _FakeTunable(read_status=True)
    monkeypatch.setattr(lp, "_is_rocm", lambda: True)
    monkeypatch.setattr(torch.cuda, "tunable", fake, raising=False)

    # Direct loader filters mixed e5m2/e4m3fn, disables live tuning, returns entry count.
    n = lp.load_rocm_tunableop_csv(csv_ok)
    assert n == 1
    assert fake.enabled is True
    assert fake.tuning is False
    assert "e5m2" not in fake.read_text_seen[-1]

    # Empty valid CSV returns 0 without error.
    assert lp.load_rocm_tunableop_csv(csv_empty) == 0

    # read_file returning False fails closed.
    fake_fail = _FakeTunable(read_status=False)
    monkeypatch.setattr(torch.cuda, "tunable", fake_fail, raising=False)
    with pytest.raises(RuntimeError, match="read_file failed"):
        lp.load_rocm_tunableop_csv(csv_ok)

    # Startup helper: replay-only calls explicit loader and records receipt status.
    env_replay: dict[str, str] = {}
    calls: list[str] = []

    def fake_configure(path: Any, *, tuning: bool = False, environ: dict[str, str] | None = None) -> dict[str, str]:
        calls.append(f"configure:{tuning}")
        updates = {"PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "1" if tuning else "0"}
        if environ is not None:
            environ.update(updates)
        return updates

    def fake_loader(path: Any) -> int:
        calls.append(f"load:{Path(path).name}")
        return 7

    rec_replay = train_lm._startup_rocm_tunableop(
        csv_ok,
        tuning=False,
        is_rocm_fn=lambda: True,
        configure_fn=fake_configure,
        load_csv_fn=fake_loader,
        environ=env_replay,
    )
    assert calls == ["configure:False", "load:tuned.csv"]
    assert rec_replay["TUNABLEOP_MODE"] == "replay"
    assert rec_replay["TUNABLEOP_REPLAY_LOADER"] == "load_rocm_tunableop_csv"
    assert rec_replay["TUNABLEOP_LOADED_ENTRIES"] == "7"
    assert rec_replay["TUNABLEOP_READ_STATUS"] == "ok"

    # Empty table distinguished from failed load.
    rec_empty = train_lm._startup_rocm_tunableop(
        csv_empty,
        tuning=False,
        is_rocm_fn=lambda: True,
        configure_fn=fake_configure,
        load_csv_fn=lambda _p: 0,
        environ={},
    )
    assert rec_empty["TUNABLEOP_READ_STATUS"] == "empty"
    assert rec_empty["TUNABLEOP_LOADED_ENTRIES"] == "0"

    # Failed replay load propagates (fails closed).
    def failing_loader(_p: Any) -> int:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        train_lm._startup_rocm_tunableop(
            csv_ok,
            tuning=False,
            is_rocm_fn=lambda: True,
            configure_fn=fake_configure,
            load_csv_fn=failing_loader,
            environ={},
        )

    # Live tuning mode MUST NOT invoke replay-only loader (preserves tuning=True).
    calls.clear()
    rec_tune = train_lm._startup_rocm_tunableop(
        csv_ok,
        tuning=True,
        is_rocm_fn=lambda: True,
        configure_fn=fake_configure,
        load_csv_fn=fake_loader,
        environ={},
    )
    assert calls == ["configure:True"]
    assert rec_tune["TUNABLEOP_MODE"] == "tuning"
    assert rec_tune["TUNABLEOP_REPLAY_LOADER"] == "skipped"
    assert rec_tune["PYTORCH_TUNABLEOP_TUNING"] == "1"


def test_rank10_load_rocm_tunableop_csv_rejects_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_csv = tmp_path / "real.csv"
    real_csv.write_text("Validator,GCN_ARCH_NAME,gfx1200\n", encoding="utf-8")
    link_csv = tmp_path / "link.csv"
    try:
        os.symlink(real_csv, link_csv)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks unavailable on this host: {exc}")
    monkeypatch.setattr(lp, "_is_rocm", lambda: True)
    monkeypatch.setattr(torch.cuda, "tunable", _FakeTunable(), raising=False)
    with pytest.raises(ValueError, match="symlink|reparse"):
        lp.load_rocm_tunableop_csv(link_csv)


# ---------------------------------------------------------------------------
# Part 1.3 — Rank 18: PKM dead_slot_stats periodic report
# ---------------------------------------------------------------------------

def test_rank18_pkm_dead_slot_stats_zero_single_meta_and_disabled() -> None:
    # No PKM modules -> None.
    assert train_lm._collect_pkm_dead_slot_stats(nn.Linear(4, 4)) is None

    # Zero hits across real ProductKeyMicroMemory (4x4 = 16 slots).
    pkm = ProductKeyMicroMemory(hidden_size=8, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu", sparse=False)
    wrapped = _OrigModWrapper(pkm)
    st0 = train_lm._collect_pkm_dead_slot_stats(wrapped)
    assert st0 == {
        "window": "since_load",
        "scope": "rank_local",
        "modules": 1,
        "skipped_meta_modules": 0,
        "active_slots": 0,
        "total_slots": 16,
        "dead_slots": 16,
        "dead_slot_pct": 100.0,
    }

    # Repeated hits on a single slot -> active_slots == 1.
    pkm.slot_hit_counts[5] = 42
    st1 = train_lm._collect_pkm_dead_slot_stats(wrapped)
    assert st1 is not None
    assert st1["active_slots"] == 1
    assert st1["total_slots"] == 16
    assert st1["dead_slots"] == 15
    assert st1["dead_slot_pct"] == round(100.0 * 15 / 16, 2)

    # Disabled PKM module skipped.
    pkm.enabled = False
    assert train_lm._collect_pkm_dead_slot_stats(wrapped) is None
    pkm.enabled = True

    # Meta-tensor PKM module safely skipped without calling .item().
    meta_pkm = ProductKeyMicroMemory(hidden_size=8, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu", sparse=False)
    meta_pkm.slot_hit_counts = torch.empty(16, dtype=torch.int64, device="meta")

    class _TwoPkm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.live = pkm
            self.meta = meta_pkm

    st_mixed = train_lm._collect_pkm_dead_slot_stats(_TwoPkm())
    assert st_mixed is not None
    assert st_mixed["modules"] == 1
    assert st_mixed["skipped_meta_modules"] == 1
    assert st_mixed["active_slots"] == 1
    assert st_mixed["total_slots"] == 16

    # Only meta PKM -> None (nothing active to report).
    assert train_lm._collect_pkm_dead_slot_stats(meta_pkm) is None


# ---------------------------------------------------------------------------
# Part 2.1 — export_gguf.py dense lexical top_k 1..256 boundary guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_top_k", [0, -1, 257, True, False, "32", 32.0, None])
def test_export_gguf_dense_lexical_top_k_rejects_invalid(tmp_path: Path, bad_top_k: Any) -> None:
    from tests.test_wave14a_rans_codec_lazy_expert_and_export_seams import _make_cplm_full_ckpt

    tok_dir = tmp_path / "tok"
    ckpt_dir = tmp_path / "ckpt"
    _make_cplm_full_ckpt(ckpt_dir, tok_dir, top_k=8)
    cfg_path = ckpt_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["cplm_lexical_top_k"] = bad_top_k
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="cplm_lexical_top_k must be an int in \\[1, 256\\]"):
        export_orrery_to_gguf(
            ckpt_dir,
            tmp_path / "out.gguf",
            outtype="f32",
            write_modelfile=False,
            cplm_lex_format="dense_v1",
        )


@pytest.mark.parametrize("valid_top_k", [1, 256])
def test_export_gguf_dense_lexical_top_k_accepts_bounds(tmp_path: Path, valid_top_k: int) -> None:
    from tests.test_wave14a_rans_codec_lazy_expert_and_export_seams import _make_cplm_full_ckpt

    tok_dir = tmp_path / f"tok_{valid_top_k}"
    ckpt_dir = tmp_path / f"ckpt_{valid_top_k}"
    _make_cplm_full_ckpt(
        ckpt_dir,
        tok_dir,
        top_k=valid_top_k,
        use_mkn=False,
        use_skip=False,
        use_rich=False,
        use_morph=False,
    )
    out_gguf = tmp_path / f"out_{valid_top_k}.gguf"
    out_sc = out_gguf.with_suffix(".gguf.cplm.safetensors")
    summary = export_orrery_to_gguf(
        ckpt_dir,
        out_gguf,
        outtype="f32",
        write_modelfile=False,
        cplm_lex_format="dense_v1",
    )
    assert out_gguf.is_file()
    assert out_sc.is_file()
    assert summary["cplm_sidecar_tensors"] > 0


# ---------------------------------------------------------------------------
# Part 2.2 — posttrain_preferences.py DPO best/last lexical receipt carry-forward
# ---------------------------------------------------------------------------

def _make_fake_lex_model(scale: int = 1) -> nn.Module:
    class _FakeLexHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("lex_uni_keys", torch.tensor([1, 2], dtype=torch.int64))
            self.register_buffer("lex_uni_ids", torch.tensor([[3, 4], [5, 6]], dtype=torch.int32) * scale)
            self.register_buffer("lex_uni_cnts", torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32))
            self.register_buffer("lex_bi_keys", torch.tensor([10], dtype=torch.int64))
            self.register_buffer("lex_bi_ids", torch.tensor([[7, 8]], dtype=torch.int32))
            self.register_buffer("lex_bi_cnts", torch.tensor([[2.0, 1.0]], dtype=torch.float32))

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cplm_head = _FakeLexHead()

    return _FakeModel()


def test_dpo_wires_lexical_receipt_sources_and_verifies_live_digest(tmp_path: Path) -> None:
    dpo_src = (ROOT / "orrery" / "posttrain_preferences.py").read_text(encoding="utf-8")
    assert 'export_model(policy, tokenizer, args.out / "last", metadata, lexical_receipt_sources=(args.out, args.model))' in dpo_src
    assert 'export_model(policy, tokenizer, args.out / "best", metadata, lexical_receipt_sources=(args.out, args.model))' in dpo_src

    model = _make_fake_lex_model(scale=1)
    tbl_sha = lex.compute_lexical_table_sha256(model.state_dict())

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()
    receipt = {
        "schema": "orrery_cplm_lexical_receipt_v1",
        "disjointness": {"overlap_detected": False},
        "total_tokens_read": 256,
        "lexical_table_sha256": tbl_sha,
        "untrusted_extra": "drop-me",
    }
    receipt["receipt_sha256"] = lex.compute_lexical_receipt_body_sha256(receipt)
    (src_dir / "cplm_lexical_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    # Happy path: matching live tensor digest succeeds and writes atomically (no leftover .tmp).
    posttrain_code._copy_cplm_lexical_receipt_if_present(out_dir, preferred_sources=(src_dir,), model=model)
    copied = json.loads((out_dir / "cplm_lexical_receipt.json").read_text(encoding="utf-8"))
    assert copied["lexical_table_sha256"] == tbl_sha
    assert "untrusted_extra" not in copied
    assert copied["receipt_sha256"] == lex.compute_lexical_receipt_body_sha256(copied)
    assert list(out_dir.glob("*.tmp")) == []

    # Tampered live tensor digest rejected!
    tampered_model = _make_fake_lex_model(scale=2)
    with pytest.raises(ValueError, match="table digest mismatch"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(out_dir, preferred_sources=(src_dir,), model=tampered_model)

    # Overlap rejected!
    bad_overlap = dict(receipt, disjointness={"overlap_detected": True})
    bad_overlap["receipt_sha256"] = lex.compute_lexical_receipt_body_sha256(bad_overlap)
    (src_dir / "cplm_lexical_receipt.json").write_text(json.dumps(bad_overlap), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap_detected=False"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(out_dir, preferred_sources=(src_dir,), model=model)

    # Tampered receipt body SHA rejected!
    bad_sha = dict(receipt)
    bad_sha["total_tokens_read"] = 999
    (src_dir / "cplm_lexical_receipt.json").write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(out_dir, preferred_sources=(src_dir,), model=model)

    # Symlink receipt rejected!
    sym_src = tmp_path / "sym_src"
    sym_src.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(receipt), encoding="utf-8")
    try:
        os.symlink(outside, sym_src / "cplm_lexical_receipt.json")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks unavailable on this host: {exc}")
    with pytest.raises(ValueError, match="symlink|reparse|outside"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(out_dir, preferred_sources=(sym_src,), model=model)


# ---------------------------------------------------------------------------
# Part 2.3 — _checkpoint_dir_has_fused_keys header-only zero-mmap hardening
# ---------------------------------------------------------------------------

def _write_safetensors_header_only(path: Path, header_obj: dict[str, Any], payload: bytes = b"") -> None:
    hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload)


def _write_minimal_cfg(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "num_prelude_layers": 0,
        "num_trunk_layers": 1,
        "num_coda_layers": 0,
        "prelude_layer_types": [],
        "trunk_layer_types": ["gqa"],
        "coda_layer_types": [],
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


def test_checkpoint_dir_has_fused_keys_header_only_zero_mmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ensure safe_open (mmap) is NEVER invoked.
    fake_st = types.ModuleType("safetensors")

    def _forbid_safe_open(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("safe_open must not be called by _checkpoint_dir_has_fused_keys")

    fake_st.safe_open = _forbid_safe_open  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)

    # Fused gate_up_proj detected from header alone (no real tensor payload needed).
    d_fused = tmp_path / "fused"
    _write_minimal_cfg(d_fused)
    _write_safetensors_header_only(
        d_fused / "model.safetensors",
        {
            "__metadata__": {"format": "pt"},
            "model.trunk.0.ffn.gate_up_proj.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
        },
        payload=b"\x00" * 16,
    )
    assert _checkpoint_dir_has_fused_keys(d_fused) is True

    # Unfused returns False.
    d_plain = tmp_path / "plain"
    _write_minimal_cfg(d_plain)
    _write_safetensors_header_only(
        d_plain / "model.safetensors",
        {"model.trunk.0.ffn.gate_proj.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}},
        payload=b"\x00" * 16,
    )
    assert _checkpoint_dir_has_fused_keys(d_plain) is False

    # Truncated file (<8 bytes) fails closed.
    d_trunc = tmp_path / "trunc"
    _write_minimal_cfg(d_trunc)
    (d_trunc / "model.safetensors").write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        _checkpoint_dir_has_fused_keys(d_trunc)

    # Zero-length header fails closed.
    d_zero = tmp_path / "zero_hdr"
    _write_minimal_cfg(d_zero)
    (d_zero / "model.safetensors").write_bytes(struct.pack("<Q", 0))
    with pytest.raises(ValueError, match="out of bounds"):
        _checkpoint_dir_has_fused_keys(d_zero)

    # Oversized header (>16 MiB) fails closed before allocation.
    d_big_hdr = tmp_path / "big_hdr"
    _write_minimal_cfg(d_big_hdr)
    (d_big_hdr / "model.safetensors").write_bytes(struct.pack("<Q", 16 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="out of bounds"):
        _checkpoint_dir_has_fused_keys(d_big_hdr)

    # Header claiming more bytes than file holds fails closed.
    d_span = tmp_path / "span"
    _write_minimal_cfg(d_span)
    (d_span / "model.safetensors").write_bytes(struct.pack("<Q", 1024) + b"{}")
    with pytest.raises(ValueError, match="exceeds file size"):
        _checkpoint_dir_has_fused_keys(d_span)

    # Malformed JSON header fails closed.
    d_bad_json = tmp_path / "bad_json"
    _write_minimal_cfg(d_bad_json)
    bad = b"{not-json"
    (d_bad_json / "model.safetensors").write_bytes(struct.pack("<Q", len(bad)) + bad)
    with pytest.raises(ValueError, match="Malformed safetensors JSON header"):
        _checkpoint_dir_has_fused_keys(d_bad_json)

    # Oversized config.json (>16 MiB) fails closed.
    d_big_cfg = tmp_path / "big_cfg"
    d_big_cfg.mkdir()
    with (d_big_cfg / "config.json").open("wb") as fh:
        fh.seek(16 * 1024 * 1024)
        fh.write(b" ")
    with pytest.raises(ValueError, match="16 MiB cap"):
        _checkpoint_dir_has_fused_keys(d_big_cfg)


def test_checkpoint_dir_has_fused_keys_rejects_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _write_minimal_cfg(outside)
    _write_safetensors_header_only(
        outside / "model.safetensors",
        {"model.trunk.0.ffn.gate_up_proj.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        payload=b"\x00" * 4,
    )

    d_sym_cfg = tmp_path / "sym_cfg"
    d_sym_cfg.mkdir()
    d_sym_st = tmp_path / "sym_st"
    _write_minimal_cfg(d_sym_st)
    try:
        os.symlink(outside / "config.json", d_sym_cfg / "config.json")
        os.symlink(outside / "model.safetensors", d_sym_st / "model.safetensors")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks unavailable on this host: {exc}")

    with pytest.raises(ValueError, match="symlink|reparse|outside"):
        _checkpoint_dir_has_fused_keys(d_sym_cfg)
    with pytest.raises(ValueError, match="symlink|reparse|outside"):
        _checkpoint_dir_has_fused_keys(d_sym_st)


# ---------------------------------------------------------------------------
# R2 regression tests (reviewer 2c33146f + codeql_preflight cc21cf30)
# ---------------------------------------------------------------------------

def test_r2_receipt_partial_buffers_state_dict_err_stale_nonlex_and_tmp_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()
    base_model = _make_fake_lex_model(scale=1)
    tbl_sha = lex.compute_lexical_table_sha256(base_model.state_dict())
    receipt = {
        "schema": "orrery_cplm_lexical_receipt_v1",
        "disjointness": {"overlap_detected": False},
        "total_tokens_read": 128,
        "lexical_table_sha256": tbl_sha,
    }
    receipt["receipt_sha256"] = lex.compute_lexical_receipt_body_sha256(receipt)
    (src_dir / "cplm_lexical_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    # 1. Partial lexical buffers fail closed.
    class _PartialLex(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("lex_uni_keys", torch.tensor([1, 2], dtype=torch.int64))

    class _PartialWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cplm_head = _PartialLex()

    with pytest.raises(ValueError, match="Partial CPLM lexical buffers"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(
            out_dir, preferred_sources=(src_dir,), model=_PartialWrap()
        )

    # 2. model.state_dict() exception must propagate (not degrade silently to {}).
    class _ExplodingModel:
        def state_dict(self) -> dict[str, torch.Tensor]:
            raise RuntimeError("state_dict boom")

    with pytest.raises(RuntimeError, match="state_dict boom"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(
            out_dir, preferred_sources=(src_dir,), model=_ExplodingModel()
        )

    # 3. Non-lexical model with stale receipt -> NOT copied.
    nonlex_out = tmp_path / "nonlex_out"
    nonlex_out.mkdir()
    nonlex_model = nn.Linear(2, 2)
    nonlex_model.config = types.SimpleNamespace(cplm_use_novel_lexical_mem=False, use_cplm_novel_lexical_mem=False)
    posttrain_code._copy_cplm_lexical_receipt_if_present(
        nonlex_out, preferred_sources=(src_dir,), model=nonlex_model
    )
    assert not (nonlex_out / "cplm_lexical_receipt.json").exists()

    # 4. Lexical model missing all lexical buffers -> fail closed.
    lex_missing = nn.Linear(2, 2)
    lex_missing.config = types.SimpleNamespace(cplm_use_novel_lexical_mem=True)
    with pytest.raises(ValueError, match="Missing expected CPLM lexical buffers"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(
            nonlex_out, preferred_sources=(src_dir,), model=lex_missing
        )

    # 5. Write/replace failure cleans up temp file (no orphaned .tmp).
    fail_out = tmp_path / "fail_out"
    fail_out.mkdir()

    def _boom_replace(_src: str, _dst: str) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(posttrain_code.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="replace failed"):
        posttrain_code._copy_cplm_lexical_receipt_if_present(
            fail_out, preferred_sources=(src_dir,), model=base_model
        )
    assert list(fail_out.glob("*.tmp")) == []


def test_r2_checkpoint_index_and_pytorch_bin_header_only_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    # 1. index.json oversized (>16 MiB) and malformed JSON fail closed.
    d_idx_big = tmp_path / "idx_big"
    _write_minimal_cfg(d_idx_big)
    with (d_idx_big / "model.safetensors.index.json").open("wb") as fh:
        fh.seek(16 * 1024 * 1024)
        fh.write(b" ")
    with pytest.raises(ValueError, match="16 MiB cap"):
        _checkpoint_dir_has_fused_keys(d_idx_big)

    d_idx_bad = tmp_path / "idx_bad"
    _write_minimal_cfg(d_idx_bad)
    (d_idx_bad / "model.safetensors.index.json").write_text("{bad-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed checkpoint index JSON"):
        _checkpoint_dir_has_fused_keys(d_idx_bad)

    # 2. ZIP pytorch_model.bin header-only key detection (torch.load NEVER called!).
    d_bin_fused = tmp_path / "bin_fused"
    _write_minimal_cfg(d_bin_fused)
    torch.save({"model.trunk.0.ffn.gate_up_proj.weight": torch.zeros(2, 2)}, d_bin_fused / "pytorch_model.bin")
    d_bin_plain = tmp_path / "bin_plain"
    _write_minimal_cfg(d_bin_plain)
    torch.save({"model.trunk.0.ffn.gate_proj.weight": torch.zeros(2, 2)}, d_bin_plain / "pytorch_model.bin")

    def _forbid_torch_load(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("torch.load must not be called for ZIP pytorch_model.bin")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    assert _checkpoint_dir_has_fused_keys(d_bin_fused) is True
    assert _checkpoint_dir_has_fused_keys(d_bin_plain) is False

    # 3. Malformed ZIP (missing data.pkl) fails closed.
    d_bin_nopkl = tmp_path / "bin_nopkl"
    _write_minimal_cfg(d_bin_nopkl)
    with zipfile.ZipFile(d_bin_nopkl / "pytorch_model.bin", "w") as zf:
        zf.writestr("archive/other.txt", b"hello")
    with pytest.raises(ValueError, match="missing data.pkl"):
        _checkpoint_dir_has_fused_keys(d_bin_nopkl)

    # 4. Oversized data.pkl inside ZIP fails closed.
    d_bin_bigpkl = tmp_path / "bin_bigpkl"
    _write_minimal_cfg(d_bin_bigpkl)
    with zipfile.ZipFile(d_bin_bigpkl / "pytorch_model.bin", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data.pkl", b"\x00" * (16 * 1024 * 1024 + 16))
    with pytest.raises(ValueError, match="16 MiB cap"):
        _checkpoint_dir_has_fused_keys(d_bin_bigpkl)


def test_r2_load_rocm_tunableop_missing_api_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_ok = tmp_path / "tuned.csv"
    csv_ok.write_text("Validator,GCN_ARCH_NAME,gfx1200\n", encoding="utf-8")
    monkeypatch.setattr(lp, "_is_rocm", lambda: True)
    monkeypatch.delattr(torch.cuda, "tunable", raising=False)
    with pytest.raises(RuntimeError, match="TunableOp API unavailable"):
        lp.load_rocm_tunableop_csv(csv_ok)

