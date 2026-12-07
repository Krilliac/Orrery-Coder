"""The c3 and c13 rung fragments merge into rungs.json, expand, validate and build the intended configs (CPU, meta device)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE), str(REPO_ROOT / "orrery-zero" / "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402

C3 = HERE / "rungs_lane_c3.json"
C13 = HERE / "rungs_lane_c13.json"
LANG = "orrery-zero/pretrain_shards_ml_v2"
C3_IDS = ["Q0L_rp", "C1_rp", "Q6h_rp", "Q6e_rp", "C1g_h", "C1g_e", "R1_ratio", "R3_ratio", "R7_ratio", "R3g_ratio", "T5h_base", "T5h"]
C13_IDS = ["Q0L_ck", "M1_ck", "T_350m_base", "T_350m_mtp1", "T_1b_base", "T_1b_mtp1",
            "T_flex_62m_sdpa", "T_flex_62m_flex", "T_flex_350m_sdpa", "T_flex_350m_flex"]


class _FakeTok:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __len__(self) -> int:
        return 32768


def _fragment(path: Path, lane: str) -> dict:
    frag = json.loads(path.read_text(encoding="utf-8"))
    assert frag["schema"] == "orrery-ladder-rung-fragment-v1" and frag["lane"] == lane and frag["notes"]
    return frag


def _merged(tmp_path: Path, *paths_lanes) -> Path:
    doc = json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))
    for path, lane in paths_lanes:
        doc["rungs"] += copy.deepcopy(_fragment(path, lane)["rungs"])
    out = tmp_path / "merged.json"
    out.write_text(json.dumps(doc), encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def merged_doc(tmp_path_factory):
    return L.load_rungs(_merged(tmp_path_factory.mktemp("frag"), (C3, "c3"), (C13, "c13")))  # unique ids, known run keys


def test_fragments_have_the_expected_rungs_and_no_id_clash_with_rungs_json():
    base_ids = {r["id"] for r in json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))["rungs"]}
    assert [r["id"] for r in _fragment(C3, "c3")["rungs"]] == C3_IDS
    assert [r["id"] for r in _fragment(C13, "c13")["rungs"]] == C13_IDS
    assert not base_ids & set(C3_IDS + C13_IDS)


def test_every_rung_expands_validates_and_pairs_with_its_baseline(merged_doc):
    by_id = {r["id"]: r for r in merged_doc["rungs"]}
    runs = L.expand_runs(merged_doc, only=C3_IDS + C13_IDS)
    for spec, meta in runs:
        L.validate_spec(spec)
        base = meta["compare_to"]
        if base is None:
            continue
        assert base in by_id, f"{spec['rung']} compares to the missing rung {base}"
        base_seeds = list(by_id[base].get("seeds", merged_doc.get("defaults", {}).get("seeds")))
        assert spec["seed"] in base_seeds, f"{spec['rung']} seed {spec['seed']} has no paired baseline seed in {base}"
    quality = [(s, m) for s, m in runs if m["kind"] == "quality"]
    assert all(m["kind"] == "throughput" or s["heldout_lang_dir"] == LANG for s, m in runs if s["eval"] == "full")
    assert {s["rung"] for s, m in quality if s["recall_probes"] is not None} == set(C3_IDS) - {"T5h", "T5h_base"}
    assert all(s["tail_evals"] == {"count": 5, "every_steps": 76} for s, m in quality if s["rung"] in C3_IDS)
    assert all(s["save_checkpoints"] == {"final": True} for s, m in quality if s["rung"] in ("Q0L_ck", "M1_ck"))
    assert all(m["export_cost"] for s, m in quality if s["rung"] in {"Q6h_rp", "Q6e_rp", "C1g_h", "C1g_e"} | {"R1_ratio", "R3_ratio", "R7_ratio", "R3g_ratio"})


def test_tail_points_fall_inside_the_62m_run():
    steps = L.tail_eval_steps(-(-50_000_000 // (2048 * 8 * 2)), 5, 76)
    assert steps == [1222, 1298, 1374, 1450, 1526]


def _config(spec):
    cfg = L.build_config(spec, SimpleNamespace(tok=_FakeTok()))
    from orrery.modeling_orrery import OrreryForCausalLM

    with torch.device("meta"):
        params = sum(p.numel() for p in OrreryForCausalLM(cfg).parameters())
    return cfg, params


def test_gate_and_ratio_arms_build_the_intended_models(merged_doc):
    specs = {s["rung"]: s for s, _ in L.expand_runs(merged_doc, only=C3_IDS, seeds=[1337])}
    base_cfg, base_params = _config(specs["Q0L_rp"])
    assert base_cfg.attn_output_gate is False and base_cfg.intra_doc_mask is False
    for name, mode in (("Q6h_rp", "headwise"), ("Q6e_rp", "elementwise")):
        cfg, params = _config(specs[name])
        assert cfg.attn_output_gate == mode and params > base_params
    c1_cfg, _ = _config(specs["C1_rp"])
    assert c1_cfg.attn_value_residual and c1_cfg.intra_doc_mask and specs["C1_rp"]["optim_opts"]["normuon"] is True
    for name, mode in (("C1g_h", "headwise"), ("C1g_e", "elementwise")):
        cfg, _ = _config(specs[name])
        assert cfg.attn_output_gate == mode and cfg.attn_value_residual and cfg.intra_doc_mask
    patterns = {"R1_ratio": "DG" * 8, "R3_ratio": "DDDG" * 4, "R7_ratio": ("D" * 7 + "G") * 2, "R3g_ratio": "GDDD" * 4}
    for name, pat in patterns.items():
        cfg, params = _config(specs[name])
        got = "".join("D" if t == "deltanet" else "G" for t in cfg.trunk_layer_types)
        assert got == pat and cfg.intra_doc_mask is False and specs[name]["loader_opts"]["doc_shuffle"] is False
        assert abs(params - base_params) / base_params < 0.011, f"{name}: {params} vs {base_params}"
    # R3 uses the same intermediate size the repo's 62m-hybrid preset solved for the same 3:1 ratio
    from orrery.train_lm import PRESETS

    assert specs["R3_ratio"]["config_overrides"]["intermediate_size"] == PRESETS["zero-core-62m-hybrid"]["intermediate_size"]


def test_throughput_rungs_use_the_intended_presets_and_report_only(merged_doc):
    specs = {s["rung"]: (s, m) for s, m in L.expand_runs(merged_doc, only=["T5h"] + C13_IDS[2:])}
    s, m = specs["T5h"]
    assert s["preset"] == "zero-core-62m-hybrid" and m["compare_to"] == "T5h_base" and s["eval"] == "none"
    for size, preset in (("350m", "zero-core-350m-gqa"), ("1b", "zero-core-1b-gqa")):
        base, bm = specs[f"T_{size}_base"]
        mtp, mm = specs[f"T_{size}_mtp1"]
        assert base["preset"] == mtp["preset"] == preset and bm["compare_to"] is None and mm["compare_to"] == f"T_{size}_base"
        assert mtp["config_overrides"] == {"mtp_steps": 1, "mtp_loss_weight": 0.3} and base["config_overrides"] == {}
        for key in ("batch_size", "grad_accum", "tokens", "compile_mode", "seq_len"):
            assert base[key] == mtp[key], key
        assert base["batch_size"] * base["grad_accum"] * base["seq_len"] == 32768
    # measurement only: the ladder verdict can never be REJECT/ADOPT noise
    assert L.decide_throughput(100.0, 70.0, 3.0, 3.4, mm["adopt_min_gain"], mm["loss_tol"])["decision"] == "ADOPT"


def test_mtp_rung_matches_the_existing_m1_recipe(merged_doc):
    specs = {s["rung"]: s for s, _ in L.expand_runs(merged_doc, only=["M1_mtp1_w0.3", "M1_ck", "Q0L", "Q0L_ck"], seeds=[1337])}
    m1, ck = specs["M1_mtp1_w0.3"], specs["M1_ck"]
    for key in ("config_overrides", "heldout_lang_dir", "tokens", "preset", "muon_lr"):
        assert m1[key] == ck[key], key
    assert specs["Q0L"]["heldout_lang_dir"] == specs["Q0L_ck"]["heldout_lang_dir"] == LANG


def test_intra_doc_backend_spec_key_validates_and_is_hash_neutral_at_default():
    base = {"rung": "x", **{k: copy.deepcopy(v) for k, v in L.RUN_DEFAULTS.items() if k != "rung"}}
    fp = {"d": 1}
    ident = {"code_sha256": {}, "runner_sha256": "r", "heldout_lang_sha256": None}
    legacy = {k: v for k, v in base.items() if k != "intra_doc_backend"}
    h_auto = L.spec_hash(base, fp, "cuda", identity=ident)
    assert h_auto == L.spec_hash(legacy, fp, "cuda", identity=ident)  # default is not hashed: old receipts stay valid
    h_flex = L.spec_hash({**base, "intra_doc_backend": "flex"}, fp, "cuda", identity=ident)
    h_sdpa = L.spec_hash({**base, "intra_doc_backend": "sdpa"}, fp, "cuda", identity=ident)
    assert len({h_auto, h_flex, h_sdpa}) == 3
    L.validate_spec({**base, "intra_doc_backend": "flex"})
    with pytest.raises(ValueError, match="intra_doc_backend"):
        L.validate_spec({**base, "intra_doc_backend": "triton"})


def test_flex_throughput_rungs_differ_only_in_the_backend(merged_doc):
    specs = {s["rung"]: (s, m) for s, m in L.expand_runs(merged_doc, only=C13_IDS[6:])}
    assert set(specs) == set(C13_IDS[6:])
    for size, preset in (("62m", "zero-core-62m-gqa"), ("350m", "zero-core-350m-gqa")):
        sd, sm = specs[f"T_flex_{size}_sdpa"]
        fx, fm = specs[f"T_flex_{size}_flex"]
        L.validate_spec(sd)
        L.validate_spec(fx)
        assert sd["preset"] == fx["preset"] == preset and sm["compare_to"] is None and fm["compare_to"] == f"T_flex_{size}_sdpa"
        assert (sd["intra_doc_backend"], fx["intra_doc_backend"]) == ("sdpa", "flex")
        assert sd["config_overrides"] == fx["config_overrides"] == {"intra_doc_mask": True}
        assert sd["eval"] == fx["eval"] == "none"
        for key in L.THROUGHPUT_INVARIANT_SPEC:
            assert sd[key] == fx[key], key


def test_flex_arms_keep_the_ce_check_and_throughput_rungs_run_three_seeds(merged_doc):
    by_id = {r["id"]: r for r in merged_doc["rungs"]}
    for rid in C13_IDS[6:] + ["T_350m_base", "T_350m_mtp1", "T_1b_base", "T_1b_mtp1", "T5h_base", "T5h"]:
        assert by_id[rid]["seeds"] == [1337, 2027, 3407], rid
    for rid in ("T_flex_62m_flex", "T_flex_350m_flex"):
        assert "loss_tol" not in by_id[rid]  # default 0.02 applies
        tol = float(by_id[rid].get("loss_tol", 0.02))
        res = L.decide_throughput(1000.0, 1500.0, 3.00, 3.10, float(by_id[rid]["adopt_min_gain"]), tol)
        assert res["decision"] == "REJECT" and res["ce_delta"] == pytest.approx(0.10)
        assert L.decide_throughput(1000.0, 1500.0, 3.00, 3.01, float(by_id[rid]["adopt_min_gain"]), tol)["decision"] == "ADOPT"


def test_throughput_tps_is_the_median_of_runs():
    assert L._tps_agg("throughput", [100.0, 300.0, 110.0]) == 110.0
    assert L._tps_agg("quality", [100.0, 300.0, 110.0]) == pytest.approx(170.0)
    assert L._tps_agg("throughput", [None, None]) is None
