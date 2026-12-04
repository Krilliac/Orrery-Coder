"""The arch_mlp rung fragment merges into rungs.json, expands, validates and builds real configs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402

FRAGMENT = HERE / "rungs_lane_arch_mlp.json"
IDS = ["B1_relu2", "B2_untied", "B3_rope_theta_100k", "B4_rope_theta_1m", "B5_softcap_30"]


def _merged(tmp_path: Path) -> dict:
    base = json.loads((HERE / "rungs.json").read_text(encoding="utf-8"))
    frag = json.loads(FRAGMENT.read_text(encoding="utf-8"))
    assert frag["schema"] == "orrery-ladder-rung-fragment-v1" and frag["lane"] == "arch_mlp"
    base["rungs"] = base["rungs"] + frag["rungs"]
    path = tmp_path / "merged.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    return L.load_rungs(path)


def test_fragment_merges_expands_and_validates(tmp_path):
    doc = _merged(tmp_path)
    runs = L.expand_runs(doc, only=IDS)
    by_rung = {}
    for spec, meta in runs:
        L.validate_spec(spec)
        by_rung.setdefault(meta["rung"], (spec, meta))
    assert sorted(by_rung) == sorted(IDS)
    assert {k for k, (_, m) in by_rung.items() if m["export_cost"]} == {"B1_relu2", "B5_softcap_30"}
    assert all(m["compare_to"] == "Q0" for _, m in by_rung.values())


def test_fragment_run_fields_are_accepted_run_keys():
    for rung in json.loads(FRAGMENT.read_text(encoding="utf-8"))["rungs"]:
        assert set(rung["run"]) <= set(L.RUN_KEYS)
        assert rung["id"].startswith("B") and rung["hypothesis"]


def test_overrides_build_real_configs_and_relu2_matches_baseline_params(tmp_path):
    import torch
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import PRESETS

    doc = _merged(tmp_path)
    counts = {}
    for spec, meta in L.expand_runs(doc, only=["Q0"] + IDS, seeds=[1337]):
        kw = dict(PRESETS[spec["preset"]], vocab_size=32768)
        kw.update(spec["config_overrides"])
        cfg = OrreryConfig(**kw)
        for key, want in spec["config_overrides"].items():
            assert getattr(cfg, key) == want, (meta["rung"], key)
        with torch.device("meta"):
            counts[meta["rung"]] = sum(p.numel() for p in OrreryForCausalLM(cfg).parameters())
    # relu2 at 1.5x intermediate: identical parameter count to the SwiGLU baseline
    assert counts["B1_relu2"] == counts["Q0"]
    assert counts["B2_untied"] == counts["Q0"] + 32768 * 512
    for rid in ("B3_rope_theta_100k", "B4_rope_theta_1m", "B5_softcap_30"):
        assert counts[rid] == counts["Q0"]
