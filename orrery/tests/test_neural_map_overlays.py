"""Neural Cathedral overlays (orrery-zero/ops/neural_map/overlays.py and overlays.mjs).

Synthetic tensors, fake training states and a schema-accurate receipt fixture only: nothing here reads a real
checkpoint, a real run directory or the live viewer. CPU only.

* RoPE spectrum, the WSD schedule (against ``train_lm.LRSchedule``), the FP8 switch point and precision regime.
* The under-trained token scan wrapper (against ``orrery-zero/eval/undertrained_tokens.py``).
* The optimizer overlay: parameter mapping and per-row NorMuon multipliers against a real ``HybridMuonAdamW``
  stepped on a tiny module, the multiplier formula against ``muon.normuon_normalize_``, and the fail-closed paths.
* Receipts: summary, matching by SHA-256 then label, and the "no receipts" state.
* ``sync_overlays`` end to end on a tiny run directory, and the GET routes.
* ``node --test`` on ``orrery/tests/js/neural_map_overlays.test.mjs``. A missing ``node`` is a failure, not a skip.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

ROOT = Path(__file__).resolve().parents[2]
MAP_DIR = ROOT / "orrery-zero" / "ops" / "neural_map"
JS_TEST = Path(__file__).resolve().parent / "js" / "neural_map_overlays.test.mjs"

torch = pytest.importorskip("torch")

ARCH = {"num_layers": 2, "intermediate_size": 48, "num_q_heads": 4, "num_kv_heads": 2, "head_dim": 8}
HIDDEN = 32


@pytest.fixture(scope="module")
def ov():
    if str(MAP_DIR) not in sys.path:
        sys.path.insert(0, str(MAP_DIR))
    spec = importlib.util.spec_from_file_location("overlays", MAP_DIR / "overlays.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["overlays"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------------------------------------
def test_rope_spectrum_matches_the_model_formula(ov):
    r = ov.rope_spectrum(128, 10000.0, 2048)
    assert r["pairs"] == 64 and len(r["wavelength_tokens"]) == 64 and r["kind"] == "structural"
    inv = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float64) / 128))  # RotaryEmbedding convention
    assert np.allclose(r["inv_freq"], inv.numpy(), rtol=1e-6)
    assert r["wavelength_tokens"][0] == pytest.approx(2 * math.pi, rel=1e-6)
    assert r["wavelength_tokens"][-1] == pytest.approx(2 * math.pi * 10000 ** (126 / 128), rel=1e-6)
    assert r["turns_in_window"][0] == pytest.approx(2048 / (2 * math.pi), rel=1e-6)
    assert all(a < b for a, b in zip(r["wavelength_tokens"], r["wavelength_tokens"][1:]))


@pytest.mark.parametrize("bad", [(127, 10000.0, 2048), (0, 10000.0, 2048), (128, 0.0, 2048), (128, 1e4, 0)])
def test_rope_spectrum_refuses_bad_config(ov, bad):
    with pytest.raises(ValueError):
        ov.rope_spectrum(*bad)


def test_structural_overlay_mask_note_and_missing_config(ov):
    cfg = {"rope_theta": 10000.0, "head_dim": 128, "intra_doc_mask": True, "bos_token_id": 15,
           "max_position_embeddings": 32768}
    out = ov.structural_overlay(cfg, "x config.json", window=2048, doc_start_text="<|file_sep|>")
    assert out["rope"]["status"] == "ok" and out["rope"]["window_tokens"] == 2048
    mask = out["mask"]
    assert mask["intra_doc_mask"] is True and mask["document_start_id"] == 15
    assert "restart" in mask["note"] and "blocked across files" in mask["note"]
    assert ov.structural_overlay(cfg, "x", window=None, doc_start_text=None)["rope"]["window_tokens"] == 32768
    off = ov.structural_overlay(dict(cfg, intra_doc_mask=False), "x", window=2048, doc_start_text=None)
    assert "blocked" not in off["mask"]["note"]
    none = ov.structural_overlay(None, None, window=2048, doc_start_text=None)
    assert none["rope"]["status"] == "not_recorded" and none["mask"]["status"] == "not_recorded"


# ---------------------------------------------------------------------------------------------------------
# Schedule, FP8 switch, precision regime
# ---------------------------------------------------------------------------------------------------------
RUN_CONFIG = {
    "schedule": "wsd", "total_tokens": 15_000_000, "seq_len": 100, "batch_size": 10, "grad_accum": 1,
    "warmup": 50, "decay_frac": 0.15, "min_lr_ratio": None, "muon_lr": 1e-3, "adam_lr": 6e-4,
    "optimizer": "hybrid", "optim_opts": {"normuon": True},
    "lowprec_opts": {"ocp_fp8_linear": True, "ocp_fp8_recipe": "tensorwise", "fp8_decay_to_bf16_frac": 0.15,
                     "sr_bf16_weights": True},
}


def test_schedule_config_and_curve_match_the_trainer(ov):
    train_lm = pytest.importorskip("orrery.train_lm")
    cfg = ov.schedule_config(RUN_CONFIG)
    assert cfg["unit_tokens"] == 1000 and cfg["warmup_tokens"] == 50_000
    assert cfg["stable_end_tokens"] == 12_750_000 and cfg["min_lr_ratio"] == 0.0
    assert cfg["fp8"]["switch_tokens"] == 12_750_000 and cfg["fp8"]["recipe"] == "tensorwise"
    ref = train_lm.LRSchedule("wsd", total=15_000_000, warmup=50_000, decay_frac=0.15, unit=1000)
    assert ref.stable_end == cfg["stable_end_tokens"]
    for pos in (0, 1000, 49_000, 50_000, 6_000_000, 12_749_000, 12_750_000, 13_000_000, 14_999_000, 15_000_000):
        assert ov.lr_mult_at(pos, cfg) == pytest.approx(ref(pos), abs=1e-12), pos
    cos = ov.schedule_config(dict(RUN_CONFIG, schedule="cosine"))
    ref_cos = train_lm.LRSchedule("cosine", total=15_000_000, warmup=50_000, decay_frac=0.15, unit=1000)
    for pos in (0, 50_000, 7_000_000, 15_000_000):
        assert ov.lr_mult_at(pos, cos) == pytest.approx(ref_cos(pos), abs=1e-12), pos


def test_schedule_config_none_without_a_token_schedule(ov):
    assert ov.schedule_config({"schedule": "wsd"}) is None
    assert ov.schedule_config(dict(RUN_CONFIG, schedule="linear")) is None
    assert ov.schedule_config({"schedule": "wsd", "total_tokens": 10}) is None  # no seq_len / batch_size


def test_fp8_switch_and_precision_regime(ov):
    cfg = ov.schedule_config(RUN_CONFIG)
    before = ov.precision_regime(12_749_999, cfg)
    after = ov.precision_regime(12_750_000, cfg)
    assert (before["regime"], after["regime"]) == ("fp8", "bf16") and before["kind"] == "structural"
    no_switch = ov.schedule_config(dict(RUN_CONFIG, lowprec_opts={"ocp_fp8_linear": True, "fp8_decay_to_bf16_frac": 0.0}))
    assert no_switch["fp8"]["switch_tokens"] is None
    assert ov.precision_regime(14_999_999, no_switch)["regime"] == "fp8"
    off = ov.schedule_config(dict(RUN_CONFIG, lowprec_opts={"ocp_fp8_linear": False, "fp8_decay_to_bf16_frac": 0.15}))
    assert off["fp8"]["switch_tokens"] is None and ov.precision_regime(0, off)["regime"] == "bf16"
    assert ov.precision_regime(0, None)["status"] == "not_recorded"
    # a run whose own token 0 sits at the hand-off: the switch is reported in global tokens
    shifted = ov.precision_regime(2_000_000 + 12_749_999, cfg, origin=2_000_000)
    assert shifted["regime"] == "fp8" and shifted["switch_tokens"] == 14_750_000
    assert ov.precision_regime(2_000_000 + 12_750_000, cfg, origin=2_000_000)["regime"] == "bf16"


def _write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + "not json\n", encoding="utf-8")


def test_schedule_overlay_reads_local_and_cloud_records(ov, tmp_path: Path):
    _write_jsonl(tmp_path / "metrics.jsonl", [
        {"event": "run_start", "run_id": "r1", "run_config": RUN_CONFIG},
        {"event": "diloco_sync", "global_tokens_seen": 20_000, "lr_mult": 0.4},
        {"event": "diloco_sync", "global_tokens_seen": 60_000, "lr_mult": 1.0},
        {"event": "train", "tokens_seen": 5, "lr_mult": 0.123},          # not a sync record: ignored
    ])
    _write_jsonl(tmp_path / "cloud_relay" / "cloud_metrics.jsonl", [
        {"event": "train", "tokens": 3_000_000, "lr_mult": 1.0},
        {"event": "eval", "tokens": 3_100_000, "lr_mult": 0.5},
    ])
    s = ov.schedule_overlay(tmp_path)
    assert s["status"] == "ok" and s["config"]["total_tokens"] == 15_000_000
    assert s["recorded"]["local"]["points"] == [[20_000, 0.4], [60_000, 1.0]]
    assert s["recorded"]["cloud"]["points"] == [[3_000_000, 1.0]]
    xs = [p[0] for p in s["curve"]]
    assert xs == sorted(xs) and xs[0] == 0 and xs[-1] == 15_000_000 and 12_750_000 in xs
    assert dict(map(tuple, s["curve"]))[12_750_000] == 1.0 and s["curve"][-1][1] == 0.0
    assert ov.lr_at_tokens(s["_all"]["local"], 61_000, max_gap=5_000) == {"lr_mult": 1.0, "at_tokens": 60_000, "gap_tokens": 1_000}
    assert ov.lr_at_tokens(s["_all"]["local"], 900_000, max_gap=5_000) is None
    assert ov.lr_at_tokens(s["_all"]["local"], 10, max_gap=5_000) is None


def test_schedule_overlay_not_recorded_without_metrics(ov, tmp_path: Path):
    s = ov.schedule_overlay(tmp_path)
    assert s["status"] == "not_recorded" and s["recorded"]["local"]["count"] == 0


# ---------------------------------------------------------------------------------------------------------
# Under-trained tokens
# ---------------------------------------------------------------------------------------------------------
def _embedding(vocab: int = 200, dim: int = 16, seed: int = 0):
    """Trained rows are random; never-trained rows (ids 0-4, 10-12) and two look-alikes (150, 151) share a direction."""
    g = np.random.default_rng(seed)
    emb = g.normal(size=(vocab, dim)).astype(np.float32)
    shared = g.normal(size=dim).astype(np.float32) * 4.0
    never = [0, 1, 2, 3, 4, 10, 11, 12]
    for i in never + [150, 151]:
        emb[i] = shared + 0.05 * g.normal(size=dim).astype(np.float32)
    hist = np.full(vocab, 100, dtype=np.int64)
    hist[never] = 0
    return emb, hist, never


def test_undertrained_overlay_flags_never_and_weak(ov):
    emb, hist, never = _embedding()
    basis = np.eye(16, 3, dtype=np.float32)
    out = ov.undertrained_overlay(emb, hist, top_k=10, basis=basis, coord_scale=2.0, texts={150: "look", 0: "<pad>"})
    assert out["status"] == "ok" and out["kind"] == "measured"
    assert out["never_trained_count"] == 8 and out["weak_count"] == 2
    by_id = {m["id"]: m for m in out["markers"]}
    assert sorted(i for i, m in by_id.items() if m["k"] == "never") == never
    assert sorted(i for i, m in by_id.items() if m["k"] == "weak") == [150, 151]
    assert by_id[150]["t"] == "look" and by_id[0]["t"] == "<pad>" and by_id[151]["t"] == "tok_151"
    assert by_id[150]["count"] == 100 and by_id[0]["count"] == 0 and by_id[150]["cos"] > 0.99
    # markers sit where the embedding base would draw the row: (row @ basis) / scale
    assert [by_id[150]["x"], by_id[150]["y"], by_id[150]["z"]] == pytest.approx((emb[150, :3] / 2.0).tolist(), abs=1e-3)
    assert all(m["rank"] is not None and m["rank"] <= 10 for m in out["markers"])


def test_undertrained_overlay_agrees_with_the_scan_module(ov):
    scan = ov._import_undertrained()
    assert scan is not None, "orrery-zero/eval/undertrained_tokens.py must be importable"
    emb, hist, _ = _embedding(seed=3)
    out = ov.undertrained_overlay(emb, hist, top_k=10)
    report = scan.analyse(emb, hist, top_k=10, neighbours=2)
    assert out["never_trained_count"] == report["never_trained_count"]
    never = set(report["never_trained_ids"])
    assert {m["id"] for m in out["markers"] if m["k"] == "never"} == never
    assert [m["id"] for m in out["markers"] if m["k"] == "weak"] == [t["id"] for t in report["top_k"] if not t["never_trained"]]
    cos = {t["id"]: t["cosine"] for t in report["top_k"]}
    for m in out["markers"]:
        if m["id"] in cos:
            assert m["cos"] == pytest.approx(cos[m["id"]], abs=1e-4)


def test_undertrained_fim_rate_treats_fim_ids_as_trained(ov):
    emb, hist, _ = _embedding()
    out = ov.undertrained_overlay(emb, hist, fim_rate=0.1, top_k=10)
    assert out["never_trained_count"] == 5 and out["fim_ids_treated_as_trained"] is True
    assert {m["id"] for m in out["markers"] if m["k"] == "never"} == {0, 1, 2, 3, 4}


def test_undertrained_not_recorded_states(ov):
    emb, hist, _ = _embedding()
    assert ov.undertrained_overlay(emb, hist[:50])["status"] == "not_recorded"
    full = ov.undertrained_overlay(emb, np.full(200, 5))
    assert full["status"] == "ok" and full["never_trained_count"] == 0 and full["markers"] == []


def test_token_texts_prefers_added_tokens(ov, tmp_path: Path):
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"\u0120hello": 50, "a\u010ab": 51}}, "added_tokens": [{"id": 15, "content": "<|file_sep|>"}],
    }), encoding="utf-8")
    assert ov.token_texts(tmp_path, [15, 50, 51, 77]) == {15: "<|file_sep|>", 50: " hello", 51: "a\\nb", 77: "tok_77"}
    assert ov.token_texts(None, [77]) == {77: "tok_77"}


# ---------------------------------------------------------------------------------------------------------
# Optimizer state
# ---------------------------------------------------------------------------------------------------------
class _Mixer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        q, kv = ARCH["num_q_heads"] * ARCH["head_dim"], ARCH["num_kv_heads"] * ARCH["head_dim"]
        self.qkv_proj = torch.nn.Linear(HIDDEN, q + 2 * kv, bias=False)
        self.qkv_proj.weight._muon_split_sizes = (q, kv, kv)
        self.o_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.value_lam = torch.nn.Parameter(torch.tensor(0.5))


class _Ffn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        n = ARCH["intermediate_size"]
        self.gate_up_proj = torch.nn.Linear(HIDDEN, 2 * n, bias=False)
        self.gate_up_proj.weight._muon_split_sizes = (n, n)
        self.down_proj = torch.nn.Linear(n, HIDDEN, bias=False)


class _FfnWrap(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ffn = _Ffn()


class _Norm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(HIDDEN))


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn_norm, self.mixer, self.ffn_norm, self.ffn = _Norm(), _Mixer(), _Norm(), _FfnWrap()


class _Inner(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(96, HIDDEN)
        self.trunk = torch.nn.ModuleList([_Block() for _ in range(ARCH["num_layers"])])
        self.norm = _Norm()


class _Tiny(torch.nn.Module):
    """Parameter names and shapes laid out like the Orrery trunk, with a tied head (one shared parameter)."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _Inner()
        self.lm_head = torch.nn.Linear(HIDDEN, 96, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight


@pytest.fixture(scope="module")
def stepped():
    """A real HybridMuonAdamW (NorMuon on) stepped three times on random gradients, and its checkpoint dict."""
    from orrery import muon

    torch.manual_seed(0)
    model = _Tiny()
    opt = muon.HybridMuonAdamW.from_model(model, normuon=True, muon_lr=1e-3, adam_lr=6e-4)
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        for name, p in model.named_parameters():
            p.grad = torch.randn(p.shape, generator=g) * (0.01 if "gate_up" in name else 1.0)
            if name == "model.embed_tokens.weight":
                p.grad[90:] = 0.0  # rows 90-95 never get a gradient
        opt.step()
    truth = {}
    index = 0
    for group in opt.param_groups:
        for p in group["params"]:
            truth[index] = next(n for n, q in model.named_parameters() if q is p)
            index += 1
    ckpt = {"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(), "step": 3,
            "tokens_seen": 3000, "extra": {"run_id": "tiny", "run_config": {
                "lowprec_opts": {"ocp_fp8_linear": True, "ocp_fp8_recipe": "tensorwise", "fp8_decay_to_bf16_frac": 0.15},
                "data_order": {"fim_rate": 0.0}}}}
    return model, opt, ckpt, truth


def test_param_mapping_matches_the_real_optimizer(ov, stepped):
    model, opt, ckpt, truth = stepped
    mapping = ov.map_optimizer_params(ckpt["model_state_dict"], ckpt["optimizer_state_dict"])
    assert mapping is not None
    assert {m["index"]: m["name"] for m in mapping} == truth
    kinds = {m["name"]: m["kind"] for m in mapping}
    assert kinds["model.trunk.0.mixer.qkv_proj.weight"] == "muon"
    assert kinds["model.embed_tokens.weight"] == "adamw" and kinds["model.trunk.1.mixer.value_lam"] == "adamw"
    assert "lm_head.weight" not in kinds


def test_optimizer_overlay_reads_what_normuon_stores(ov, stepped):
    model, opt, ckpt, _ = stepped
    summary, neuron = ov.optimizer_overlay(ckpt, ARCH)
    assert summary["status"] == "ok" and summary["normuon"] is True and summary["kind"] == "measured"
    assert summary["optimizer_options"]["normuon_beta2"] == 0.95
    n = ARCH["intermediate_size"]
    assert neuron is not None and neuron.shape == (ARCH["num_layers"], n, 2) and neuron.dtype == np.dtype("<f2")
    by_name = {t["name"]: t for t in summary["tensors"]}
    for layer in range(ARCH["num_layers"]):
        p = model.model.trunk[layer].ffn.ffn.gate_up_proj.weight
        st = opt.state[p]
        assert tuple(st["normuon_v"].shape) == (2 * n, 1)      # one second moment per output row
        v = st["normuon_v"].reshape(-1).double().numpy()
        expect = np.concatenate([ov.normuon_row_gain(v[:n], (n,)), ov.normuon_row_gain(v[n:], (n,))])
        assert np.allclose(neuron[layer, :, 0], expect[:n], rtol=2e-3)
        assert np.allclose(neuron[layer, :, 1], expect[n:], rtol=2e-3)
        rec = by_name[f"model.trunk.{layer}.ffn.ffn.gate_up_proj.weight"]
        assert rec["blocks"] == [n, n] and rec["rows_never_updated"] == 0
        assert rec["momentum_norm"] == pytest.approx(float(st["momentum_buffer"].norm()), rel=1e-4)
        q = by_name[f"model.trunk.{layer}.mixer.qkv_proj.weight"]
        assert q["blocks"] == [32, 16, 16]
    lay0 = summary["layers"][0]
    assert set(lay0["momentum_norm"]) == {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}
    assert len(lay0["q_gain"]) == 4 and len(lay0["k_gain"]) == 2 and len(lay0["v_gain"]) == 2
    emb = by_name["model.embed_tokens.weight"]
    ref = opt.state[model.model.embed_tokens.weight]["exp_avg_sq"]
    assert emb["exp_avg_sq"]["mean"] == pytest.approx(float(ref.mean()), rel=1e-4)
    assert emb["exp_avg_sq"]["max"] == pytest.approx(float(ref.max()), rel=1e-4)
    assert summary["embedding_rows_never_updated"] == {
        "count": 6, "ids": [90, 91, 92, 93, 94, 95], "definition": "embedding rows whose AdamW exp_avg_sq is all zero"}
    assert by_name["model.norm.weight"]["exp_avg_sq"]["zero_frac"] == 0.0
    json.dumps(summary)  # serialisable as written


def _normuon_tall_block(rows: int = 256, cols: int = 64, steps: int = 40):
    """A tall block driven the way Muon drives it: momentum -> Newton-Schulz -> NorMuon, with rows whose
    gradients differ in scale by a log-normal factor (as the gate rows of a real layer do)."""
    from orrery import muon

    g = torch.Generator().manual_seed(7)
    v_views = [torch.zeros(rows, 1)]
    mom = torch.zeros(rows, cols)
    scale = torch.exp(torch.randn(rows, 1, generator=g))
    orth = out = None
    for _ in range(steps):
        mom = 0.95 * mom + torch.randn(rows, cols, generator=g) * scale
        orth = muon.newton_schulz_5(mom, steps=5)
        out = muon.normuon_normalize_(orth.unsqueeze(0).clone(), v_views, beta2=0.95)[0]
    return orth, out, v_views[0].reshape(-1).double().numpy()


def test_row_gain_is_the_factor_normuon_applies(ov):
    """What the number is: the factor NorMuon multiplies each row of the orthogonalised update by, relative to
    the other rows of the block. A high gain marks a row whose orthogonalised update has been small."""
    orth, out, v = _normuon_tall_block()
    gain = ov.normuon_row_gain(v, (v.shape[0],))
    assert math.sqrt(float(np.mean(gain ** 2))) == pytest.approx(1.0, rel=1e-9)     # 1.0 = the block's RMS gain
    in_norm = orth.norm(dim=-1).double().numpy()
    per_row = (out.norm(dim=-1).double().numpy() / in_norm) / gain
    # out_row = orth_row * gain * (one scalar for the whole matrix: the Frobenius rescale)
    assert float(per_row.std() / per_row.mean()) < 1e-5
    # the gain is high exactly where the row's orthogonalised update is small (measured -0.99)
    assert float(np.corrcoef(np.log(gain), np.log(in_norm))[0, 1]) < -0.95


def test_row_gain_is_not_the_step_size(ov):
    """What the number is not: the size of the step a row takes. After Newton-Schulz and the gain the rows' steps
    are nearly equal while the gain spans almost a decade, and the two are uncorrelated."""
    _, out, v = _normuon_tall_block()
    gain = ov.normuon_row_gain(v, (v.shape[0],))
    step = out.norm(dim=-1).double().numpy()
    step = step / math.sqrt(float(np.mean(step ** 2)))
    g05, g95 = np.percentile(gain, [5, 95])
    s05, s95 = np.percentile(step, [5, 95])
    assert g95 / g05 > 5.0                                        # measured 7.9: the gain varies widely
    assert s95 / s05 < 1.6                                        # measured 1.37: the steps do not
    assert abs(float(np.corrcoef(gain, step)[0, 1])) < 0.3        # measured -0.09


def test_row_gain_blocks_and_never_updated_rows(ov):
    v = np.array([1.0, 4.0, 0.0, 9.0, 9.0], dtype=np.float64)
    out = ov.normuon_row_gain(v, (3, 2))
    inv = np.array([1.0, 0.5])
    assert np.allclose(out[:2], inv / math.sqrt(float(np.mean(inv ** 2))))
    assert math.isnan(out[2]) and np.allclose(out[3:], [1.0, 1.0])
    assert np.isnan(ov.normuon_row_gain(np.zeros(4), (4,))).all()


def test_optimizer_overlay_fails_closed(ov, stepped):
    _, _, ckpt, _ = stepped
    weights_only = {"model_state_dict": ckpt["model_state_dict"]}
    summary, neuron = ov.optimizer_overlay(weights_only, ARCH)
    assert summary["status"] == "not_recorded" and neuron is None
    # a parameter the optimizer never saw: counts no longer agree
    extra = dict(ckpt["model_state_dict"])
    extra["model.extra_gain.weight"] = torch.ones(HIDDEN)
    summary, neuron = ov.optimizer_overlay(dict(ckpt, model_state_dict=extra), ARCH)
    assert summary["status"] == "mapping_failed" and neuron is None
    # a state whose buffer shape disagrees with its parameter
    opt_sd = dict(ckpt["optimizer_state_dict"])
    state = {k: dict(v) for k, v in opt_sd["state"].items()}
    state[0]["momentum_buffer"] = torch.zeros(3, 3)
    opt_sd["state"] = state
    summary, _ = ov.optimizer_overlay(dict(ckpt, optimizer_state_dict=opt_sd), ARCH)
    assert summary["status"] == "mapping_failed"
    # a separate embedding group (embed_lr_mult != 1) cannot be told apart by order: refused
    opt_sd = dict(ckpt["optimizer_state_dict"])
    groups = [dict(gr) for gr in opt_sd["param_groups"]]
    last = groups[-1]["params"]
    groups[-1]["params"] = last[:-1]
    groups.append(dict(groups[-1], params=last[-1:]))
    opt_sd["param_groups"] = groups
    summary, _ = ov.optimizer_overlay(dict(ckpt, optimizer_state_dict=opt_sd), ARCH)
    assert summary["status"] == "mapping_failed"


def test_optimizer_overlay_without_normuon_has_no_neuron_field(ov):
    from orrery import muon

    torch.manual_seed(0)
    model = _Tiny()
    opt = muon.HybridMuonAdamW.from_model(model, normuon=False)
    for p in model.parameters():
        p.grad = torch.randn(p.shape)
    opt.step()
    summary, neuron = ov.optimizer_overlay({"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict()}, ARCH)
    assert summary["status"] == "ok" and summary["normuon"] is False
    assert neuron is None and summary["neuron_field"]["available"] is False
    assert "normuon_v" not in summary["tensors"][0] and summary["tensors"][0]["momentum_norm"] > 0


def test_fp8_state_facts_reports_no_stored_scales(ov, stepped):
    _, _, ckpt, _ = stepped
    facts = ov.fp8_state_facts(ckpt)
    assert facts["scales_stored"] is False and facts["scale_tensors_stored"] == []
    assert facts["lowprec_opts"]["ocp_fp8_recipe"] == "tensorwise" and facts["run_id"] == "tiny"
    sd = dict(ckpt["model_state_dict"])
    sd["model.trunk.0.mixer.o_proj._fp8_sw_buf"] = torch.ones(())
    facts = ov.fp8_state_facts(dict(ckpt, model_state_dict=sd))
    assert facts["scales_stored"] is True
    assert facts["scale_tensors_stored"] == ["model_state_dict.model.trunk.0.mixer.o_proj._fp8_sw_buf"]


def test_fp8_structural_note_matches_the_trainer_source(ov):
    """The panel says FP8 scales are computed on the fly and never saved: check that against lowprec_training.py."""
    src = (ROOT / "orrery" / "lowprec_training.py").read_text(encoding="utf-8")
    assert 'register_buffer("_fp8_sw_buf", None, persistent=False)' in src
    assert 'register_buffer("_fp8_inv_sw_buf", None, persistent=False)' in src
    for line in src.splitlines():
        if "register_buffer(" in line and "_fp8_" in line:
            assert "persistent=False" in line, line
    from orrery import lowprec_training as lp

    assert (lp.OCP_E4M3_MAX, lp.OCP_E5M2_MAX) == (448.0, 57344.0)
    assert ov.FP8_STRUCTURAL["scales_stored"] is False and "448" in ov.FP8_STRUCTURAL["note"]
    from orrery import muon

    assert ov.NORMUON_EPS == muon._NORMUON_EPS


# ---------------------------------------------------------------------------------------------------------
# Benchmark receipts (fixture follows docs/EVALUATION.md section 3 and the field names quality_baseline.py writes)
# ---------------------------------------------------------------------------------------------------------
SHA_A = "a" * 64
SHA_B = "b" * 64


def _receipt(label: str, sha: str) -> dict:
    def suite(name: str, lang: str, passed: int, n: int, valid: bool, reason: str, ended: dict) -> dict:
        return {
            "suite": name, "language": lang, "status": "ok", "problems_selected": n, "passed": passed,
            "pass_at_1": {"passed": passed, "n": n, "rate": passed / n, "ci_lo": 0.01, "ci_hi": 0.2},
            "stop_behavior": {"ended_by": ended, "eos_rate": ended.get("eos", 0) / n, "stop_string_rate": ended.get("stop_string", 0) / n,
                              "output_limit_rate": ended.get("length", 0) / n, "immediate_eos": 1},
            "repetition": {"definition": "rep4 >= 0.5 with >= 32 tokens", "repetitive": 3, "rate": 3 / n, "rep4_mean": 0.12},
            "controls": "passed" if valid else "partial", "valid": valid, "validity_reason": reason,
        }
    return {
        "schema": "orrery-quality-baseline-v1", "created_utc": "2026-12-10T16:09:34+00:00", "mode": "full",
        "checkpoint": {"label": label, "weights_sha256": {"model.safetensors": sha},
                       "training_progress": {"step": 12600, "global_tokens": 2_224_160_768, "source": "stage_receipt.json"}},
        "environment": {"device": "cpu", "dtype": "float32"},
        "anchor": {"anchor_id": "18f8b5d64c7b2f56", "seq_len": 2048,
                   "total": {"nll_nats": 1.0, "scored_tokens": 2047, "scored_bytes": 8284, "bpb": 0.6530, "macro_bpb": 0.7012,
                             "languages_scored": 5}},
        "pass_at_1": {"greedy": True, "max_new_tokens": 512, "valid_suites": ["humaneval_plus"], "suites": {
            "humaneval_plus": suite("humaneval_plus", "python", 8, 164, True, "references passed and every negative control was caught",
                                    {"eos": 100, "stop_string": 40, "length": 24}),
            "multipl_e_cpp": suite("multipl_e_cpp", "cpp", 2, 100, False, "negative controls only: no reference solutions",
                                   {"eos": 10, "length": 90}),
            "bash_suite": {"suite": "bash_suite", "status": "UNMEASURED", "valid": False, "reason": "dataset missing"},
        }},
    }


def test_receipt_summary_fields(ov):
    s = ov.summarise_receipt(_receipt("1b-stage-2.25B-relay", SHA_A), "1b-stage-2.25B-relay.baseline.json")
    assert s["label"] == "1b-stage-2.25B-relay" and s["weights_sha256"] == [SHA_A]
    assert s["anchor"]["bpb"] == 0.6530 and s["anchor"]["macro_bpb"] == 0.7012 and s["anchor"]["languages_scored"] == 5
    suites = {x["suite"]: x for x in s["suites"]}
    he = suites["humaneval_plus"]
    assert (he["passed"], he["n"], he["valid"]) == (8, 164, True) and he["rate"] == pytest.approx(8 / 164)
    assert he["repetition_rate"] == pytest.approx(3 / 164) and he["output_limit_rate"] == pytest.approx(24 / 164)
    assert he["eos_rate"] == pytest.approx(100 / 164) and he["stop_string_rate"] == pytest.approx(40 / 164)
    assert he["ended_by"] == {"eos": 100, "stop_string": 40, "length": 24} and he["immediate_eos"] == 1
    assert suites["multipl_e_cpp"]["valid"] is False and "negative controls" in suites["multipl_e_cpp"]["validity_reason"]
    un = suites["bash_suite"]
    assert un["status"] == "UNMEASURED" and un["valid"] is False and un["rate"] is None
    assert ov.summarise_receipt({"schema": "something-else"}, "x") is None
    no_anchor = _receipt("x", SHA_A)
    no_anchor["anchor"] = {"status": "not run"}
    assert ov.summarise_receipt(no_anchor, "x")["anchor"] is None


def test_receipt_matching_sha_first_then_label(ov, tmp_path: Path):
    (tmp_path / "a.baseline.json").write_text(json.dumps(_receipt("label-a", SHA_A)), encoding="utf-8")
    (tmp_path / "b.baseline.json").write_text(json.dumps(_receipt("1b-stage-1.00B", SHA_B)), encoding="utf-8")
    (tmp_path / "broken.baseline.json").write_text("{", encoding="utf-8")
    (tmp_path / "other.json").write_text(json.dumps(_receipt("ignored", SHA_A)), encoding="utf-8")
    receipts = ov.load_receipts(tmp_path)
    assert sorted(r["file"] for r in receipts) == ["a.baseline.json", "b.baseline.json"]
    # the sidecar hash wins over a label that names another receipt
    hit = ov.match_receipt({"tag": "1b-stage-1.00B"}, {"weights_sha256": SHA_A}, receipts)
    assert (hit["status"], hit["matched_by"], hit["receipt"]["label"]) == ("ok", "sha256", "label-a")
    hit = ov.match_receipt({"tag": "x", "identity": {"weight_sha256": SHA_B.upper()}}, None, receipts)
    assert (hit["matched_by"], hit["receipt"]["label"]) == ("sha256", "1b-stage-1.00B")
    hit = ov.match_receipt({"tag": "1b-stage-1.00B"}, None, receipts)
    assert (hit["status"], hit["matched_by"]) == ("ok", "label")
    assert ov.match_receipt({"tag": "nope"}, {"weights_sha256": "c" * 64}, receipts)["status"] == "no_receipt_for_snapshot"


def test_no_receipts_state(ov, tmp_path: Path):
    assert ov.load_receipts(None) == [] and ov.load_receipts(tmp_path / "missing") == [] and ov.load_receipts(tmp_path) == []
    assert ov.match_receipt({"tag": "x"}, None, [])["status"] == "no_receipts"


# ---------------------------------------------------------------------------------------------------------
# sync_overlays + GET routes on a tiny run directory
# ---------------------------------------------------------------------------------------------------------
def _tiny_run(ov, tmp_path: Path, stepped) -> tuple[Path, Path, Path]:
    """A run directory with one local state checkpoint (step 3), its snapshot index entry, metrics and a tokenizer."""
    import extractor  # the module overlays.py itself imports

    model, _, ckpt, _ = stepped
    run = tmp_path / "run"
    snaps = run / "neural_map" / "snapshots"
    snaps.mkdir(parents=True)
    _write_jsonl(run / "metrics.jsonl", [
        {"event": "run_start", "run_id": "r1", "run_config": RUN_CONFIG},
        {"event": "diloco_sync", "global_tokens_seen": 2_000, "lr_mult": 0.06},
    ])
    tok = tmp_path / "tok"
    tok.mkdir()
    vocab = {f"w{i}": i for i in range(24, 96)}
    (tok / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": vocab}, "added_tokens": [{"id": i, "content": f"<|s{i}|>"} for i in range(24)]}), encoding="utf-8")
    hist = np.full(96, 7, dtype=np.int64)
    hist[[0, 1, 2, 90]] = 0
    hist_path = tmp_path / "token_histogram.npy"
    np.save(hist_path, hist)
    state_path = tmp_path / "training_state.pt"
    torch.save(ckpt, state_path)
    index = {"snapshots": [
        {"id": "pt_step_0000003", "kind": "pt", "step": 3, "global_tokens": 3000, "tag": "state.step3", "label": "3K"},
        {"id": "hf_step_0000009", "kind": "hf_cloud", "step": 9, "global_tokens": 13_000_000, "tag": "cloud", "label": "13M",
         "identity": {"weight_sha256": SHA_A}},
    ]}
    (snaps / "index.json").write_text(json.dumps(index), encoding="utf-8")
    sd = ckpt["model_state_dict"]
    doc = {"global_stats": {"final_norm_mean": float(sd["model.norm.weight"].mean())}, "layers": [
        {"layer": l, "attn_norm_mean": float(sd[f"model.trunk.{l}.attn_norm.weight"].mean()),
         "ffn_norm_mean": float(sd[f"model.trunk.{l}.ffn_norm.weight"].mean()),
         "value_lam": float(sd[f"model.trunk.{l}.mixer.value_lam"])} for l in range(ARCH["num_layers"])]}
    (snaps / "pt_step_0000003.json").write_text(json.dumps(doc), encoding="utf-8")
    assert extractor.NUM_LAYERS == 20  # the tiny arch is passed explicitly below; the module constants stay the 1B's
    return run, tok, hist_path


def test_sync_overlays_and_routes(ov, tmp_path: Path, stepped, monkeypatch):
    run, tok, hist_path = _tiny_run(ov, tmp_path, stepped)
    state_path = tmp_path / "training_state.pt"
    before = hashlib.sha256(state_path.read_bytes()).hexdigest()
    monkeypatch.setattr(ov, "optimizer_overlay", functools.partial(ov.optimizer_overlay, arch=ARCH))
    logs: list[str] = []
    res = ov.sync_overlays(run, tok_dir=tok, histogram_path=hist_path, log=logs.append,
                           train_states=[("pt_step_0000003", state_path)])
    assert res["written"] == ["pt_step_0000003"], logs
    assert hashlib.sha256(state_path.read_bytes()).hexdigest() == before          # the state file is only read
    ov_dir = run / "neural_map" / "overlays"
    doc = json.loads((ov_dir / "pt_step_0000003.json").read_text(encoding="utf-8"))
    assert doc["schema"] == ov.OVERLAY_SCHEMA
    assert doc["optimizer"]["status"] == "ok" and doc["optimizer"]["matched_by"] == "explicit"
    assert doc["optimizer"]["weights_check"]["consistent"] is True
    assert doc["optimizer"]["neuron_field"]["shape"] == [2, 48, 2]
    assert (ov_dir / "pt_step_0000003.opt.f16").stat().st_size == 2 * 48 * 2 * 2
    assert doc["fp8_state"]["scales_stored"] is False
    assert doc["undertrained"]["status"] == "not_recorded"       # the snapshot's own weights file is not on disk
    assert not list(ov_dir.glob("*.tmp"))
    # a second run writes nothing; the hf snapshot has neither weights nor a state, so it has no sidecar
    assert ov.sync_overlays(run, tok_dir=tok, histogram_path=hist_path, log=logs.append,
                            train_states=[("pt_step_0000003", state_path)])["written"] == []
    assert not (ov_dir / "hf_step_0000009.json").exists()

    get = lambda path, **kw: ov.handle_get(path, run_dir=run, tok_dir=tok, **kw)  # noqa: E731
    assert get("/api/snapshots") is None and get("/") is None
    status, ctype, body = get("/overlays.mjs")
    assert status == 200 and ctype.startswith("application/javascript") and b"__orreryOverlayHost" in body
    status, _, body = get("/api/overlays/run")
    run_doc = json.loads(body)
    assert status == 200 and run_doc["schedule"]["status"] == "ok" and "_all" not in run_doc["schedule"]
    assert run_doc["schedule"]["snapshots"] == [
        {"id": "pt_step_0000003", "label": "3K", "kind": "pt", "side": "local", "global_tokens": 3000, "lr_mult": 0.06,
         "at_tokens": 2000, "regime": "fp8", "relay_regime": None, "has_state": True},
        # a cloud pull: the local config says BF16 past 12.75M tokens, and that must not be applied to it
        {"id": "hf_step_0000009", "label": "13M", "kind": "hf_cloud", "side": "cloud", "global_tokens": 13_000_000, "lr_mult": None,
         "at_tokens": None, "regime": None, "relay_regime": None, "has_state": False},
    ]
    assert run_doc["schedule"]["label"] == "local run_start schedule"
    assert run_doc["schedule"]["cloud"]["status"] == "not_recorded"
    assert run_doc["schedule"]["cloud"]["reason"].startswith(ov.CLOUD_NOT_RECORDED)
    assert run_doc["available"] == {"optimizer": ["pt_step_0000003"], "undertrained": []}
    assert run_doc["fp8"]["scales_stored"] is False and run_doc["fp8"]["configured"]["switch_tokens"] == 12_750_000
    assert run_doc["rope"]["status"] == "not_recorded"            # no config.json in this run directory
    assert run_doc["benchmark"] == {"baseline_dir_configured": False, "receipts": 0,
                                    "matching": "weights SHA-256 first, else checkpoint label = snapshot tag with the same step and tokens"}
    status, _, body = get("/api/overlays/snapshot/pt_step_0000003")
    snap = json.loads(body)
    assert status == 200 and snap["optimizer"]["status"] == "ok" and snap["precision"]["regime"] == "fp8"
    assert snap["lr"]["status"] == "ok" and snap["lr"]["lr_mult"] == 0.06 and snap["lr"]["muon_lr"] == pytest.approx(6e-5)
    assert snap["lr"]["scheduled_lr_mult"] == pytest.approx(4000 / 50_000)
    assert snap["benchmark"]["status"] == "no_receipts"
    status, _, body = get("/api/overlays/snapshot/hf_step_0000009")
    cloud = json.loads(body)
    assert cloud["optimizer"]["status"] == "not_recorded" and "no optimizer state" in cloud["optimizer"]["reason"]
    assert cloud["undertrained"]["status"] == "not_recorded"
    assert cloud["side"]["side"] == "cloud" and cloud["precision"]["status"] == "not_recorded"
    assert cloud["precision"]["reason"] == ov.CLOUD_NOT_RECORDED and "regime" not in cloud["precision"]
    assert "Do not assume the local run's FP8 -> BF16 switch" in cloud["precision"]["assume"]
    assert cloud["lr"]["status"] == "not_recorded" and "scheduled_lr_mult" not in cloud["lr"]
    assert cloud["lr"]["config_note"] == ov.LR_CLOUD_NOT_RECORDED and "relay" not in cloud["lr"]
    assert snap["side"]["side"] == "local" and snap["precision"]["config_source"] == "local run_start record"
    assert snap["lr"]["config_source"] == "local run_start record"
    status, ctype, body = get("/api/overlays/opt/pt_step_0000003.opt.f16")
    assert status == 200 and ctype == "application/octet-stream" and len(body) == 384
    for bad in ("/api/overlays/opt/hf_step_0000009.opt.f16", "/api/overlays/opt/..%2f..%2fx.opt.f16",
                "/api/overlays/opt/../../metrics.jsonl", "/api/overlays/snapshot/nope", "/api/overlays/unknown"):
        assert get(bad)[0] == 404, bad
    assert get("/api/overlays/snapshot/a/b")[0] == 400

    # receipts: matched by the cloud snapshot's identity hash, then by label
    bdir = tmp_path / "baselines"
    bdir.mkdir()
    (bdir / "c.baseline.json").write_text(json.dumps(_receipt("anything", SHA_A)), encoding="utf-8")
    same_progress = _receipt("state.step3", SHA_B)
    same_progress["checkpoint"]["training_progress"] = {"step": 3, "global_tokens": 3000}
    (bdir / "s.baseline.json").write_text(json.dumps(same_progress), encoding="utf-8")
    cloud = json.loads(get("/api/overlays/snapshot/hf_step_0000009", baseline_dir=bdir)[2])
    assert cloud["benchmark"]["matched_by"] == "sha256" and cloud["benchmark"]["receipt"]["file"] == "c.baseline.json"
    local = json.loads(get("/api/overlays/snapshot/pt_step_0000003", baseline_dir=bdir)[2])
    assert local["benchmark"]["matched_by"] == "label" and local["benchmark"]["receipt"]["anchor"]["bpb"] == 0.6530
    assert local["benchmark"]["progress_checked"] == ["global_tokens", "step"]
    assert json.loads(get("/api/overlays/run", baseline_dir=bdir)[2])["benchmark"]["receipts"] == 2


def test_sync_overlays_refuses_a_state_that_does_not_match(ov, tmp_path: Path, stepped, monkeypatch):
    run, tok, hist_path = _tiny_run(ov, tmp_path, stepped)
    snap_json = run / "neural_map" / "snapshots" / "pt_step_0000003.json"
    doc = json.loads(snap_json.read_text(encoding="utf-8"))
    doc["layers"][0]["value_lam"] += 0.25
    snap_json.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(ov, "optimizer_overlay", functools.partial(ov.optimizer_overlay, arch=ARCH))
    ov.sync_overlays(run, tok_dir=tok, histogram_path=hist_path, log=lambda *_: None,
                     train_states=[("pt_step_0000003", tmp_path / "training_state.pt")])
    out = json.loads((run / "neural_map" / "overlays" / "pt_step_0000003.json").read_text(encoding="utf-8"))
    assert out["optimizer"]["status"] == "state_mismatch" and out["fp8_state"]["status"] == "not_recorded"
    assert not (run / "neural_map" / "overlays" / "pt_step_0000003.opt.f16").exists()


def test_find_snapshots_for_state(ov):
    entries = [
        {"id": "pt_a", "kind": "pt", "step": 100, "global_tokens": 1000},
        {"id": "export_b", "kind": "export", "step": 150, "global_tokens": 1500},
        {"id": "hf_c", "kind": "hf_cloud", "step": 150, "global_tokens": 1500},
        {"id": "hf_d", "kind": "hf_cloud", "step": 180, "global_tokens": 9999},
    ]
    handoff = {"global_tokens": 1000, "step": 100}
    assert ov.find_snapshots_for_state({"step": 50, "tokens_seen": 500}, entries, handoff) == (["export_b", "hf_c"], "handoff+tokens")
    assert ov.find_snapshots_for_state({"step": 100, "tokens_seen": 77}, entries, None) == (["pt_a"], "step")
    assert ov.find_snapshots_for_state({"step": 80, "tokens_seen": 1}, entries, handoff) == (["hf_d"], "handoff+step")
    assert ov.find_snapshots_for_state({"step": 7, "tokens_seen": 1}, entries, handoff) == ([], None)


def test_parse_state_arg(ov, tmp_path: Path):
    assert ov._parse_state_arg("pt_step_1=some/state.pt") == ("pt_step_1", Path("some/state.pt"))
    assert ov._parse_state_arg("some/state.pt") == (None, Path("some/state.pt"))


def test_no_user_paths_in_the_overlay_sources():
    for name in ("overlays.py", "overlays.mjs"):
        text = (MAP_DIR / name).read_text(encoding="utf-8")
        for needle in ("OrreryRuns", "Users\\", "Users/", "AppData", "D:\\", "D:/", "C:\\", "C:/"):
            assert needle not in text, f"{name} contains {needle!r}"


# ---------------------------------------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------------------------------------
def test_overlay_frontend_node_tests():
    exe = shutil.which("node")
    if not exe:
        pytest.fail("node is not on PATH: the overlay front-end tests cannot run (this is a failure, not a skip)")
    proc = subprocess.run([exe, "--test", "--test-reporter=tap", str(JS_TEST)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300, cwd=str(ROOT))
    out = proc.stdout + "\n" + proc.stderr
    counts = {k: int(v) for k, v in re.findall(r"^# (tests|pass|fail|cancelled|skipped|todo) (\d+)$", out, re.M)}
    assert proc.returncode == 0, f"node --test failed (exit {proc.returncode}):\n{out[-6000:]}"
    # An exit code of 0 with nothing run would also look green: require real, fully passing tests.
    assert counts.get("tests", 0) >= 18, f"expected the node suite to run its tests, got {counts}:\n{out[-2000:]}"
    assert counts.get("pass") == counts.get("tests"), counts
    assert counts.get("fail") == 0 and counts.get("cancelled") == 0 and counts.get("skipped") == 0, counts


def test_index_html_hooks_for_the_overlay_module():
    html = (MAP_DIR / "index.html").read_text(encoding="utf-8")
    assert '<script type="module" src="/overlays.mjs"></script>' in html
    assert "window.__orreryOverlayHost" in html and "attribute float aOverlay" in html
    for key in ("headColor", "pick", "bandTooltip"):
        assert f"overlayHost.{key}(" in html, key


def test_run_overlay_prefers_the_trainers_model_config(ov, tmp_path: Path):
    """The mask note follows run_start's model_config; a checkpoint config that disagrees is named, not used."""
    trained = {"rope_theta": 10000.0, "head_dim": 128, "intra_doc_mask": True, "bos_token_id": 15,
               "max_position_embeddings": 32768}
    run = tmp_path / "run"
    _write_jsonl(run / "metrics.jsonl", [{"event": "run_start", "run_id": "r9", "run_config": dict(RUN_CONFIG, model_config=trained)}])
    ov_dir = run / "neural_map" / "overlays"
    ov_dir.mkdir(parents=True)
    exported = dict(trained, intra_doc_mask=False, bos_token_id=1)
    (ov_dir / "model_config.json").write_text(json.dumps({"source": "early-export config.json", "config": exported}), encoding="utf-8")
    doc = ov.run_overlay(run, tok_dir=None, baseline_dir=None)
    assert doc["rope"]["status"] == "ok" and doc["rope"]["pairs"] == 64 and doc["rope"]["window_tokens"] == 100
    assert "run_start r9" in doc["rope"]["source"] and "_run" not in doc["schedule"] and "_all" not in doc["schedule"]
    assert doc["mask"]["intra_doc_mask"] is True and doc["mask"]["document_start_id"] == 15
    assert "early-export config.json records intra_doc_mask = false" in doc["mask"]["checkpoint_config_note"]
    # without a run_start model_config the checkpoint config is used, and there is nothing to disagree with
    other = tmp_path / "other"
    _write_jsonl(other / "metrics.jsonl", [{"event": "run_start", "run_id": "r1", "run_config": RUN_CONFIG}])
    (other / "neural_map" / "overlays").mkdir(parents=True)
    (other / "neural_map" / "overlays" / "model_config.json").write_text(
        json.dumps({"source": "early-export config.json", "config": exported}), encoding="utf-8")
    doc = ov.run_overlay(other, tok_dir=None, baseline_dir=None)
    assert doc["rope"]["source"] == "early-export config.json" and doc["mask"]["intra_doc_mask"] is False
    assert "checkpoint_config_note" not in doc["mask"]


# ---------------------------------------------------------------------------------------------------------
# Review fixes: the logged FP8 switch, the cloud relay's own config, sidecar redo, receipt cross-check, dirs
# ---------------------------------------------------------------------------------------------------------
def test_precision_prefers_the_logged_switch_event(ov, tmp_path: Path):
    """train_lm logs ``ocp_fp8_decay_to_bf16`` when it really switches; that record beats the configured point."""
    _write_jsonl(tmp_path / "metrics.jsonl", [
        {"event": "run_start", "run_id": "r1", "run_config": RUN_CONFIG},
        {"event": "ocp_fp8_decay_to_bf16", "step": 12_700, "global_tokens_seen": 12_760_000, "decay_frac": 0.15, "modules": 181},
        {"event": "ocp_fp8_decay_to_bf16", "step": 12_600, "global_tokens_seen": 12_755_000, "decay_frac": 0.15, "modules": 181},
    ])
    sched = ov.schedule_overlay(tmp_path)
    event = sched["fp8_event"]
    assert event["global_tokens"] == 12_755_000 and event["modules"] == 181          # the earliest record
    cfg = sched["config"]
    assert cfg["fp8"]["switch_tokens"] == 12_750_000
    between = ov.precision_regime(12_752_000, cfg, event=event)       # past the configured point, before the real switch
    assert (between["regime"], between["kind"], between["switch_source"]) == ("fp8", "measured", "logged event")
    after = ov.precision_regime(12_755_000, cfg, event=event)
    assert (after["regime"], after["switch_tokens"]) == ("bf16", 12_755_000) and "logged" in after["reason"]
    assert ov.precision_regime(12_752_000, cfg)["regime"] == "bf16"   # without the record: the configured point
    # a run with no such record has no event
    _write_jsonl(tmp_path / "plain" / "metrics.jsonl", [{"event": "run_start", "run_id": "r1", "run_config": RUN_CONFIG}])
    assert ov.schedule_overlay(tmp_path / "plain")["fp8_event"] is None


CLOUD_RUN_CONFIG = dict(RUN_CONFIG, total_tokens=20_000_000, warmup=20, decay_frac=0.0,
                        lowprec_opts={"ocp_fp8_linear": True, "ocp_fp8_recipe": "tensorwise", "fp8_decay_to_bf16_frac": 0.0})


def _relay_run(tmp_path: Path) -> Path:
    """A run that handed over to a cloud relay at 2M tokens; the local config switches FP8 -> BF16 at 12.75M."""
    run = tmp_path / "relay"
    _write_jsonl(run / "metrics.jsonl", [
        {"event": "run_start", "run_id": "r1", "run_config": RUN_CONFIG},
        {"event": "diloco_sync", "global_tokens_seen": 1_999_000, "lr_mult": 1.0},
    ])
    _write_jsonl(run / "cloud_relay" / "cloud_metrics.jsonl", [
        {"event": "train", "tokens": 2_001_000, "lr_mult": 0.05},
        {"event": "train", "tokens": 2_499_000, "lr_mult": 1.0},
        {"event": "train", "tokens": 13_999_000, "lr_mult": 1.0},
    ])
    (run / "cloud_relay" / "handoff_receipt.json").write_text(json.dumps({"global_tokens": 2_000_000, "step": 2000}), encoding="utf-8")
    snaps = run / "neural_map" / "snapshots"
    snaps.mkdir(parents=True)
    (snaps / "index.json").write_text(json.dumps({"snapshots": [
        {"id": "export_handoff", "kind": "export", "step": 2000, "global_tokens": 2_000_000, "tag": "h", "label": "2M"},
        {"id": "pt_local", "kind": "live_pt", "step": 2000, "global_tokens": 2_100_000, "tag": "p", "label": "2.1M"},
        {"id": "hf_a", "kind": "hf_cloud", "step": 2500, "global_tokens": 2_500_000, "tag": "a", "label": "2.5M"},
        {"id": "export_b", "kind": "export", "step": 14000, "global_tokens": 14_000_000, "tag": "b", "label": "14M"},
    ]}), encoding="utf-8")
    (run / "neural_map" / "overlays").mkdir()
    return run


def test_cloud_snapshots_never_get_the_local_schedule_or_switch(ov, tmp_path: Path):
    run = _relay_run(tmp_path)
    get = lambda sid: ov.snapshot_overlay(run, sid, baseline_dir=None)  # noqa: E731
    # the last local state and a local checkpoint file stay on the local config
    for sid in ("export_handoff", "pt_local"):
        doc = get(sid)
        assert doc["side"]["side"] == "local" and doc["precision"]["regime"] == "fp8", sid
        assert doc["precision"]["config_source"] == "local run_start record"
    # export_b is past the LOCAL switch point (12.75M). With no relay state nothing is known about its precision.
    late = get("export_b")
    assert late["side"]["side"] == "cloud" and "exported after the hand-off" in late["side"]["reason"]
    assert late["precision"]["status"] == "not_recorded" and late["precision"]["reason"] == ov.CLOUD_NOT_RECORDED
    assert "regime" not in late["precision"] and "relay" not in late["precision"]
    assert late["lr"]["lr_mult"] == 1.0 and late["lr"]["log"] == "cloud"           # the logged multiplier is still shown
    assert "muon_lr" not in late["lr"] and "scheduled_lr_mult" not in late["lr"]   # no peak LR or schedule is made up
    run_doc = ov.run_overlay(run, tok_dir=None, baseline_dir=None)
    assert run_doc["schedule"]["cloud"]["status"] == "not_recorded"
    assert run_doc["schedule"]["cloud"]["reason"].startswith(ov.CLOUD_NOT_RECORDED)
    assert run_doc["schedule"]["handoff"]["global_tokens"] == 2_000_000
    assert [(s["id"], s["side"], s["regime"]) for s in run_doc["schedule"]["snapshots"]] == [
        ("export_handoff", "local", "fp8"), ("pt_local", "local", "fp8"), ("hf_a", "cloud", None), ("export_b", "cloud", None)]
    assert run_doc["fp8"]["configured"]["switch_tokens"] == 12_750_000 and run_doc["fp8"]["cloud_configured"] is None

    # A relay training state for hf_a arrives: its extra.run_config is the relay's own schedule.
    cloud_cfg = ov.schedule_config(CLOUD_RUN_CONFIG)
    facts = ov.state_run_facts({"step": 500, "tokens_seen": 500_000, "extra": {"run_id": "cloud-1", "run_config": CLOUD_RUN_CONFIG}})
    assert facts["schedule"] == cloud_cfg and facts["run_id"] == "cloud-1" and facts["tokens_seen"] == 500_000
    (run / "neural_map" / "overlays" / "hf_a.json").write_text(json.dumps({"state_run": facts}), encoding="utf-8")
    run_doc = ov.run_overlay(run, tok_dir=None, baseline_dir=None)
    cloud = run_doc["schedule"]["cloud"]
    assert cloud["status"] == "ok" and cloud["origin_tokens"] == 2_000_000 and cloud["end_tokens"] == 22_000_000
    assert cloud["source_snapshot"] == "hf_a" and "hf_a" in cloud["config_source"] and cloud["differing_snapshots"] == []
    curve = dict(map(tuple, cloud["curve"]))
    assert min(curve) == 2_000_000 and curve[2_000_000 + cloud_cfg["warmup_tokens"]] == 1.0 and curve[22_000_000] == 1.0
    assert run_doc["fp8"]["cloud_configured"]["switch_tokens"] is None
    own = get("hf_a")
    assert own["precision"]["status"] == "ok" and own["precision"]["regime"] == "fp8" and own["precision"]["switch_tokens"] is None
    assert own["precision"]["config_source"] == "this snapshot's training state (run cloud-1)"
    assert own["lr"]["scheduled_lr_mult"] == 1.0 and own["lr"]["config_source"] == "this snapshot's training state"
    # export_b has no state of its own: still "not recorded", now with the relay config named as a hint, not as fact
    late = get("export_b")
    assert late["precision"]["status"] == "not_recorded" and "regime" not in late["precision"]
    assert late["precision"]["relay"]["regime"] == "fp8" and "hf_a" in late["precision"]["relay"]["config_source"]
    assert "applies here only if" in late["precision"]["assume"]
    # ... and the same for its learning rate: the logged multiplier stays, nothing absolute is taken from hf_a's state
    assert late["lr"]["lr_mult"] == 1.0 and late["lr"]["config_note"] == ov.LR_CLOUD_NOT_RECORDED
    assert not {"muon_lr", "adam_lr", "scheduled_lr_mult", "config_source"} & set(late["lr"])
    assert "hf_a" in late["lr"]["relay"]["config_source"] and late["lr"]["relay"]["scheduled_lr_mult"] == 1.0
    assert late["lr"]["relay"]["base_lr"] == cloud_cfg["base_lr"] and "applies here only if" in late["lr"]["assume"]
    by_id = {s["id"]: s for s in run_doc["schedule"]["snapshots"]}
    assert (by_id["hf_a"]["regime"], by_id["export_b"]["regime"], by_id["export_b"]["relay_regime"]) == ("fp8", None, "fp8")

    # a state written by a LOCAL run id, or one whose token counter does not start at the hand-off, is not a relay state
    sched = ov.schedule_overlay(run)
    entry = {"id": "hf_a", "kind": "hf_cloud", "global_tokens": 2_500_000}
    assert ov.cloud_state_origin(entry, dict(facts, run_id="r1"), sched) is None
    assert ov.cloud_state_origin(entry, dict(facts, tokens_seen=400_000), sched) is None
    assert ov.cloud_state_origin(entry, facts, sched) == 2_000_000


def test_label_match_needs_the_same_training_progress(ov, tmp_path: Path):
    (tmp_path / "r.baseline.json").write_text(json.dumps(_receipt("tag-x", SHA_B)), encoding="utf-8")
    receipts = ov.load_receipts(tmp_path)
    same = ov.match_receipt({"tag": "tag-x", "step": 12600, "global_tokens": 2_224_160_768}, None, receipts)
    assert (same["status"], same["matched_by"], same["progress_checked"]) == ("ok", "label", ["global_tokens", "step"])
    other = ov.match_receipt({"tag": "tag-x", "step": 12600, "global_tokens": 2_233_073_664}, None, receipts)
    assert other["status"] == "no_receipt_for_snapshot" and "different global_tokens" in other["reason"]
    assert "receipt" not in other
    # a hash match does not depend on the label or the progress fields
    assert ov.match_receipt({"tag": "tag-x", "step": 1}, {"weights_sha256": SHA_B}, receipts)["matched_by"] == "sha256"
    # an entry or receipt without progress fields can only be matched by label, and says nothing was checked
    assert ov.match_receipt({"tag": "tag-x"}, None, receipts)["progress_checked"] == []


def test_sync_redoes_a_sidecar_when_an_input_arrives_and_loads_nothing_otherwise(ov, tmp_path: Path, stepped, monkeypatch):
    import extractor
    from safetensors.torch import save_file

    run, tok, hist_path = _tiny_run(ov, tmp_path, stepped)
    model, _, ckpt, _ = stepped
    weights = tmp_path / "export" / "model.safetensors"
    weights.parent.mkdir()
    save_file({"model.embed_tokens.weight": ckpt["model_state_dict"]["model.embed_tokens.weight"].detach().clone().contiguous()}, str(weights))
    np.save(run / "neural_map" / "semantic_basis.npy", np.linalg.qr(np.random.default_rng(3).normal(size=(HIDDEN, 3)))[0].astype(np.float32))
    monkeypatch.setattr(extractor, "discover_sources", lambda _run: [{"id": "pt_step_0000003", "path": str(weights), "tag": "state.step3"}])
    # the base's token selection is built for the 1B vocabulary; this table has 96 rows
    monkeypatch.setattr(extractor, "select_embedding_tokens", lambda _tok: [{"id": i} for i in range(24, 96)])
    monkeypatch.setattr(ov, "optimizer_overlay", functools.partial(ov.optimizer_overlay, arch=ARCH))
    loads: list[str] = []
    real_load = torch.load

    def track_load(path, *args, **kwargs):
        # The Windows reader passes the same open file object for metadata and tensor reads.
        loads.append(str(path if isinstance(path, (str, Path)) else path.name))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", track_load)
    state_path = tmp_path / "training_state.pt"
    side = run / "neural_map" / "overlays" / "pt_step_0000003.json"
    quiet = dict(tok_dir=tok, log=lambda *_: None)

    # 1. weights only, no histogram, no state: the hash is recorded all the same
    assert ov.sync_overlays(run, **quiet)["written"] == ["pt_step_0000003"]
    doc = json.loads(side.read_text(encoding="utf-8"))
    assert doc["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert doc["undertrained"]["status"] == "not_recorded" and "--token-histogram" in doc["undertrained"]["reason"]
    assert doc["inputs"] == {"weights": True, "histogram": False, "state": False} and loads == []
    assert ov.sync_overlays(run, **quiet)["written"] == []
    # 2. a histogram is supplied later: the sidecar is redone, once
    assert ov.sync_overlays(run, histogram_path=hist_path, **quiet)["written"] == ["pt_step_0000003"]
    doc = json.loads(side.read_text(encoding="utf-8"))
    assert doc["undertrained"]["status"] == "ok" and doc["undertrained"]["never_trained_count"] == 4
    assert doc["optimizer"]["status"] == "not_recorded" and doc["state_run"]["status"] == "not_recorded"
    assert ov.sync_overlays(run, histogram_path=hist_path, **quiet)["written"] == []
    # 3. a training state is supplied later, without an id: opened once to find its snapshot and once to read it
    states = [(None, state_path)]
    assert ov.sync_overlays(run, histogram_path=hist_path, train_states=states, **quiet)["written"] == ["pt_step_0000003"]
    doc = json.loads(side.read_text(encoding="utf-8"))
    assert doc["optimizer"]["status"] == "ok" and doc["optimizer"]["matched_by"] == "step"
    assert doc["undertrained"]["status"] == "ok" and doc["inputs"] == {"weights": True, "histogram": True, "state": True}
    assert doc["state_run"]["run_id"] == "tiny" and doc["state_run"]["tokens_seen"] == 3000 and doc["state_run"]["schedule"] is None
    assert loads == [str(state_path), str(state_path)]
    # 4. the watcher's later ticks: nothing to write, and the state file is not opened again
    for _ in range(3):
        assert ov.sync_overlays(run, histogram_path=hist_path, train_states=states, **quiet)["written"] == []
    assert len(loads) == 2
    # 5. the weights go away: a forced rewrite keeps the scan and the hash made while they were on disk
    monkeypatch.setattr(extractor, "discover_sources", lambda _run: [])
    assert ov.sync_overlays(run, histogram_path=hist_path, train_states=states, force=True, **quiet)["written"] == ["pt_step_0000003"]
    kept = json.loads(side.read_text(encoding="utf-8"))
    assert kept["undertrained"]["status"] == "ok" and kept["weights_sha256"] == doc["weights_sha256"]


def test_snapshot_and_overlay_dirs_are_parameters(ov, tmp_path: Path):
    run = _relay_run(tmp_path)
    moved = tmp_path / "elsewhere"
    shutil.copytree(run / "neural_map", moved)
    shutil.rmtree(run / "neural_map")
    (moved / "overlays" / "hf_a.opt.f16").write_bytes(b"\x00\x3c" * 4)
    assert ov.nm_dirs(run) == (run / "neural_map" / "snapshots", run / "neural_map" / "overlays")
    assert ov.nm_dirs(run, moved / "snapshots") == (moved / "snapshots", moved / "overlays")
    assert ov.nm_dirs(run, moved / "snapshots", tmp_path / "ov") == (moved / "snapshots", tmp_path / "ov")
    get = lambda path, **kw: ov.handle_get(path, run_dir=run, **kw)  # noqa: E731
    assert get("/api/overlays/snapshot/hf_a")[0] == 404                       # the default location is empty now
    assert json.loads(get("/api/overlays/run")[2])["schedule"]["snapshots"] == []
    status, _, body = get("/api/overlays/snapshot/hf_a", snapshot_dir=moved / "snapshots")
    assert status == 200 and json.loads(body)["side"]["side"] == "cloud"
    assert len(json.loads(get("/api/overlays/run", snapshot_dir=moved / "snapshots")[2])["schedule"]["snapshots"]) == 4
    assert get("/api/overlays/opt/hf_a.opt.f16", snapshot_dir=moved / "snapshots")[0] == 200
    assert get("/api/overlays/opt/hf_a.opt.f16", snapshot_dir=moved / "snapshots", overlay_dir=tmp_path / "ov")[0] == 404


def test_only_an_export_borrows_the_other_runs_lr_log(ov, tmp_path: Path):
    sched = {"config": None, "_all": {"local": [[1_000_000, 1.0]], "cloud": [[2_001_000, 0.05], [2_400_000, 1.0]]}}
    at = lambda kind, side: ov.logged_lr({"kind": kind, "global_tokens": 2_450_000}, sched, side)[0]  # noqa: E731
    # a cloud checkpoint reads the cloud log
    own = at("hf_cloud", "cloud")
    assert own["log"] == "cloud" and own["log_matches_side"] is True and own["log_source"] == "cloud relay log"
    # a local checkpoint is never given the relay's record, however near
    far = {"config": None, "_all": {"local": [], "cloud": sched["_all"]["cloud"]}}
    assert ov.logged_lr({"kind": "live_pt", "global_tokens": 2_450_000}, far, "local")[0] is None
    assert ov.logged_lr({"kind": "hf_cloud", "global_tokens": 2_450_000}, {"config": None, "_all": {"local": [[2_449_000, 1.0]], "cloud": []}}, "cloud")[0] is None
    # an export may, and the record says so
    borrowed = ov.logged_lr({"kind": "export", "global_tokens": 2_450_000}, far, "local")[0]
    assert borrowed["log"] == "cloud" and borrowed["log_matches_side"] is False
    assert "cloud relay log" in borrowed["log_source"] and "no record in the local run log" in borrowed["log_source"]

    # end to end: a local-side export whose only nearby record is the relay's gets no base-LR product
    run = _relay_run(tmp_path)
    _write_jsonl(run / "metrics.jsonl", [{"event": "run_start", "run_id": "r1", "run_config": RUN_CONFIG}])
    _write_jsonl(run / "cloud_relay" / "cloud_metrics.jsonl", [{"event": "train", "tokens": 1_999_500, "lr_mult": 0.25}])
    doc = ov.snapshot_overlay(run, "export_handoff", baseline_dir=None)
    assert doc["side"]["side"] == "local" and doc["lr"]["log"] == "cloud" and doc["lr"]["lr_mult"] == 0.25
    assert "muon_lr" not in doc["lr"] and "adam_lr" not in doc["lr"]
    assert "other run's log" in doc["lr"]["config_note"]
    # the local checkpoint beside it shows no multiplier at all
    assert ov.snapshot_overlay(run, "pt_local", baseline_dir=None)["lr"]["status"] == "not_recorded"


def test_a_missing_explicit_train_state_is_skipped_with_a_log_line(ov, tmp_path: Path):
    run = _relay_run(tmp_path)
    lines: list[str] = []
    ov.sync_overlays(run, train_states=[("hf_a", tmp_path / "gone" / "training_state.pt"), (None, tmp_path / "also_gone.pt")],
                     log=lines.append)
    skipped = [ln for ln in lines if "training state not found; skipped" in ln]
    assert len(skipped) == 2 and "training_state.pt" in skipped[0] and "also_gone.pt" in skipped[1]
    assert not list((run / "neural_map" / "overlays").glob("*"))        # nothing was written for it


def test_server_keeps_overlay_sidecars_under_the_run_dir(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(MAP_DIR))
    name = "neural_map_server_overlay_dir_test"
    spec = importlib.util.spec_from_file_location(name, str(MAP_DIR / "server.py"))
    srv = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, srv)
    spec.loader.exec_module(srv)
    run = tmp_path / "run"
    srv.configure_paths(run)
    srv.SNAP_DIR = (tmp_path / "read_only_elsewhere" / "snapshots").resolve()      # what --snapshot-dir does
    assert srv.overlay_dir() == run.resolve() / "neural_map" / "overlays"
    assert tmp_path / "read_only_elsewhere" not in srv.overlay_dir().parents
    # both overlay entry points are given that directory explicitly (the default would sit beside SNAP_DIR)
    src = (MAP_DIR / "server.py").read_text(encoding="utf-8")
    assert src.count("overlay_dir=overlay_dir()") == 2
    assert len(re.findall(r"overlays\.(?:sync_overlays|handle_get)\(", src)) == 2


def test_load_model_config_and_seq_len_fall_back_to_run_json(ov, tmp_path: Path):
    run = tmp_path / "run_only_json"
    rj = run / "runs" / "20261223T101532-test" / "run.json"
    rj.parent.mkdir(parents=True)
    rj.write_text(json.dumps({
        "run_config": {
            "seq_len": 4096,
            "model_config": {
                "rope_theta": 50000.0,
                "head_dim": 128,
                "intra_doc_mask": True,
                "bos_token_id": 15,
            },
        }
    }), encoding="utf-8")
    cfg, src = ov.load_model_config(run, run / "neural_map" / "overlays")
    assert cfg is not None and cfg["rope_theta"] == 50000.0 and cfg["head_dim"] == 128
    assert src == "runs/20261223T101532-test/run.json run_config.model_config"
    assert ov.load_run_seq_len(run) == 4096
    doc = ov.run_overlay(run, tok_dir=None, baseline_dir=None)
    assert doc["rope"]["status"] == "ok" and doc["rope"]["theta"] == 50000.0
    assert doc["rope"]["window_tokens"] == 4096 and doc["rope"]["pairs"] == 64
