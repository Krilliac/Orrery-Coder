"""The arch_skip lane's rung fragment merges into rungs.json, expands, validates and builds real configs."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402

FRAGMENT = HERE / "rungs_lane_arch_skip.json"
IDS = ["A1_unet", "A2_smear", "A3_value_embeds", "A4_all_three"]


class _FakeTok:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __len__(self) -> int:
        return 32768


def _merged(tmp_path: Path) -> Path:
    base = json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))
    frag = json.loads(FRAGMENT.read_text(encoding="utf-8"))
    assert frag["schema"] == "orrery-ladder-rung-fragment-v1" and frag["lane"] == "arch_skip"
    base["rungs"] = base["rungs"] + frag["rungs"]
    path = tmp_path / "merged_rungs.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    return path


def test_fragment_merges_expands_and_validates(tmp_path):
    doc = L.load_rungs(_merged(tmp_path))  # also checks unique ids and run-field names
    runs = L.expand_runs(doc, only=["A"])
    assert [s["rung"] for s, _ in runs if s["seed"] == 1337] == IDS
    for spec, meta in runs:
        L.validate_spec(spec)
        assert meta["export_cost"] is True and meta["compare_to"] == "Q0" and meta["group"] == "A"
        assert spec["preset"] == "zero-core-62m-gqa" and spec["tokens"] == 50_000_000
    frag = json.loads(FRAGMENT.read_text(encoding="utf-8"))
    for rung in frag["rungs"]:
        assert rung["id"].startswith("A") and rung["hypothesis"] and set(rung["run"]) <= set(L.RUN_KEYS)
    # the shared rungs.json itself is untouched by the lane
    assert not any(r["id"].startswith("A") for r in json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))["rungs"])


def test_fragment_configs_build_with_the_flags_applied(tmp_path):
    from orrery.modeling_orrery import OrreryForCausalLM

    runs = L.expand_runs(L.load_rungs(_merged(tmp_path)), only=["A", "Q0"], seeds=[1337])
    ctx = SimpleNamespace(tok=_FakeTok())
    totals = {}
    for spec, _ in runs:
        cfg = L.build_config(spec, ctx)  # raises if an override is misspelt or was not applied
        with torch.device("meta"):
            model = OrreryForCausalLM(cfg)
        totals[spec["rung"]] = sum(p.numel() for p in model.parameters())
        want = {
            "Q0": (False, False, 0), "A1_unet": (True, False, 0), "A2_smear": (False, True, 0),
            "A3_value_embeds": (False, False, 2), "A4_all_three": (True, True, 2),
        }[spec["rung"]]
        assert (cfg.unet_skips, cfg.smear_gate, cfg.value_embeds) == want
    assert totals["A1_unet"] - totals["Q0"] == 8  # 16 layers -> 8 skip gates
    assert totals["A2_smear"] - totals["Q0"] == 12 + 1 + 1
    # 2 tables of 32768 x (2 kv heads x 64) plus 4 layer gates (first 2 + last 2)
    assert totals["A3_value_embeds"] - totals["Q0"] == 2 * 32768 * 128 + 4
    assert totals["A4_all_three"] - totals["Q0"] == 8 + 14 + 2 * 32768 * 128 + 4
