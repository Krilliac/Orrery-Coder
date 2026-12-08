"""The c5 (C5-MU mu-centering) rung fragment merges into rungs.json, expands, validates and reaches the training spec (CPU, meta device)."""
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
C5 = HERE / "rungs_lane_c5.json"
SCALES = {"0p5": 0.5, "1": 1.0, "2": 2.0}
ARMS = ["base", "mu", "muloss", "zloss", "cap30"]
C5_IDS = [f"C5MU_{arm}_lr{s}" for s in SCALES for arm in ARMS]
# the only fields an arm may change relative to the base at the same LR scale
ARM_DIFF = {
    "mu": {("optim_opts", "mu_centering"): True},
    "muloss": {("optim_opts", "mu_loss_coef"): 1e-4},
    "zloss": {("optim_opts", "z_loss_coef"): 1e-4},
    "cap30": {("config_overrides", "logit_softcap"): 30.0},
}


class _FakeTok:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __len__(self) -> int:
        return 32768


def _fragment(path: Path, lane: str) -> dict:
    frag = json.loads(path.read_text(encoding="utf-8"))
    assert frag["schema"] == "orrery-ladder-rung-fragment-v1" and frag["lane"] == lane and frag["notes"]
    return frag


@pytest.fixture(scope="module")
def merged_doc(tmp_path_factory):
    doc = json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))
    for path, lane in ((C3, "c3"), (C5, "c5")):
        doc["rungs"] += copy.deepcopy(_fragment(path, lane)["rungs"])
    out = tmp_path_factory.mktemp("frag") / "merged.json"
    out.write_text(json.dumps(doc), encoding="utf-8")
    return L.load_rungs(out)


@pytest.fixture(scope="module")
def specs(merged_doc):
    runs = L.expand_runs(merged_doc, only=C5_IDS)
    return runs


def _by_key(runs):
    return {(s["rung"], s["seed"]): (s, m) for s, m in runs}


def test_fragment_has_the_expected_rungs_and_no_id_clash():
    base_ids = {r["id"] for r in json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))["rungs"]}
    base_ids |= {r["id"] for r in _fragment(C3, "c3")["rungs"]}
    assert [r["id"] for r in _fragment(C5, "c5")["rungs"]] == C5_IDS
    assert len(C5_IDS) == 15 and not base_ids & set(C5_IDS)


def test_every_rung_expands_validates_and_pairs_with_the_base_at_the_same_lr(merged_doc, specs):
    assert len(specs) == 30  # 15 rungs x seeds 1337, 2027
    by_id = {r["id"]: r for r in merged_doc["rungs"]}
    for spec, meta in specs:
        L.validate_spec(spec)
        assert spec["seed"] in (1337, 2027)
        arm, scale = spec["rung"][len("C5MU_"):].split("_lr")
        if arm == "base":
            assert meta["compare_to"] is None
        else:
            assert meta["compare_to"] == f"C5MU_base_lr{scale}"
            assert spec["seed"] in by_id[meta["compare_to"]]["seeds"]
        assert meta["kind"] == "quality" and meta["export_cost"] == (arm == "cap30")
        assert spec["eval"] == "full" and spec["recall_probes"] is None and spec["tail_evals"] is None


def test_lr_scale_is_recorded_in_the_spec_and_scales_both_optimizers_jointly(specs):
    for spec, _ in specs:
        scale = SCALES[spec["rung"].rsplit("_lr", 1)[1]]
        assert spec["muon_lr"] == pytest.approx(1e-3 * scale) and spec["adam_lr"] == pytest.approx(6e-4 * scale)


def test_spec_hashes_are_distinct_across_rungs_and_seeds(specs):
    fp = {"d": 1}
    ident = {"code_sha256": {}, "runner_sha256": "r", "heldout_lang_sha256": None}
    hashes = [L.spec_hash(s, fp, "cuda", identity=ident) for s, _ in specs]
    assert len(hashes) == 30 and len(set(hashes)) == 30


def test_each_arm_differs_from_the_base_only_in_its_intended_fields(specs):
    runs = _by_key(specs)
    for scale in SCALES:
        for seed in (1337, 2027):
            base = runs[(f"C5MU_base_lr{scale}", seed)][0]
            for arm, diff in ARM_DIFF.items():
                got = runs[(f"C5MU_{arm}_lr{scale}", seed)][0]
                want = copy.deepcopy(base)
                want["rung"] = got["rung"]
                for (group, key), value in diff.items():
                    want[group][key] = value
                assert got == want, f"{arm} lr{scale} s{seed} differs beyond {diff}"
                assert got != base


def test_base_is_the_c1_recipe_with_softcap_zero_and_no_extra_terms(specs):
    c1 = {s["rung"]: s for s, _ in L.expand_runs(L.load_rungs(_merged_c3_path(specs)), only=["C1_rp"], seeds=[1337])}["C1_rp"]
    base = _by_key(specs)[("C5MU_base_lr1", 1337)][0]
    for key in ("config_overrides", "loader_opts", "optim_opts", "muon_lr", "adam_lr", "preset", "tokens", "heldout_lang_dir", "weight_decay"):
        assert base[key] == c1[key], key
    resolved = {**L.OPTIM_OPT_DEFAULTS, **base["optim_opts"]}  # the spec holds only the keys the rung sets
    assert resolved["mu_centering"] is False and resolved["mu_loss_coef"] == 0.0 and resolved["z_loss_coef"] == 0.0
    assert "logit_softcap" not in base["config_overrides"]


def _merged_c3_path(_specs):  # helper: a rungs file holding rungs.json + the c3 fragment (for the C1_rp reference)
    import tempfile

    doc = json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))
    doc["rungs"] += copy.deepcopy(_fragment(C3, "c3")["rungs"])
    path = Path(tempfile.mkdtemp()) / "c3.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _config(spec):
    cfg = L.build_config(spec, SimpleNamespace(tok=_FakeTok()))
    from orrery.modeling_orrery import OrreryForCausalLM

    with torch.device("meta"):
        model = OrreryForCausalLM(cfg)
    return cfg, model


def test_softcap_and_mu_options_reach_the_config_and_the_training_spec(specs):
    runs = _by_key(specs)
    cfg, model = _config(runs[("C5MU_base_lr1", 1337)][0])
    assert cfg.logit_softcap == 0.0 and cfg.attn_value_residual and cfg.intra_doc_mask and model.config.tie_word_embeddings
    cfg30, _ = _config(runs[("C5MU_cap30_lr1", 1337)][0])
    assert cfg30.logit_softcap == 30.0
    mu = {**L.OPTIM_OPT_DEFAULTS, **runs[("C5MU_mu_lr2", 2027)][0]["optim_opts"]}
    assert mu["mu_centering"] is True and mu["mu_loss_coef"] == 0.0
    ml = {**L.OPTIM_OPT_DEFAULTS, **runs[("C5MU_muloss_lr0p5", 1337)][0]["optim_opts"]}
    assert ml["mu_centering"] is False and ml["mu_loss_coef"] == 1e-4
    assert runs[("C5MU_zloss_lr1", 1337)][0]["optim_opts"]["z_loss_coef"] == 1e-4
    for key in ("mu_centering", "mu_loss_coef", "z_loss_coef"):
        assert key in L.OPTIM_OPT_KEYS


def test_mu_options_change_the_hash_but_defaults_stay_hash_neutral(specs):
    runs = _by_key(specs)
    fp = {"d": 1}
    ident = {"code_sha256": {}, "runner_sha256": "r", "heldout_lang_sha256": None}
    base = runs[("C5MU_base_lr1", 1337)][0]
    explicit = copy.deepcopy(base)
    for key in L.HASH_NEUTRAL_OPT_KEYS:
        explicit["optim_opts"][key] = L.OPTIM_OPT_DEFAULTS[key]
    assert L.spec_hash(base, fp, "cuda", identity=ident) == L.spec_hash(explicit, fp, "cuda", identity=ident)
    assert L.spec_hash(runs[("C5MU_mu_lr1", 1337)][0], fp, "cuda", identity=ident) != L.spec_hash(base, fp, "cuda", identity=ident)
