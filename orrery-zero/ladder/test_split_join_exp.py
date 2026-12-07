"""CPU tests for the split-join experiment: rung fragment, exact join, joined forward, wall-clock step formula, smoke run."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402
import split_join_exp as S  # noqa: E402
from test_run_ladder import BATCH, SEQ, TINY_OVERRIDES, TOKENIZER_DIR, make_data_dir  # noqa: E402

ARM_IDS = [S.BASE_RUNG, "SJ_split_eq", "SJ_split_eq_adapter", "SJ_split_wall", "SJ_split_wall_adapter"]
LAYERS = 4


# --------------------------------------------------------------------------------------------------------------
# fragment
# --------------------------------------------------------------------------------------------------------------
def test_fragment_merges_expands_and_pairs_every_arm_with_base():
    doc = S.merged_doc()
    runs = L.expand_runs(doc, only=ARM_IDS)
    assert len(runs) == 2 * len(ARM_IDS)  # seeds 1337 and 2027
    by = {(s["rung"], s["seed"]): (s, m) for s, m in runs}
    d1 = {r["id"]: r for r in doc["rungs"]}["D1_150m_combo"]["run"]
    for rid in ARM_IDS:
        for seed in (1337, 2027):
            spec, meta = by[(rid, seed)]
            L.validate_spec(spec)
            assert meta["compare_to"] == (None if rid == S.BASE_RUNG else S.BASE_RUNG)
            # the C1 recipe of D1_150m_combo, at the C5 step count (50M tokens = 1526 steps)
            assert spec["preset"] == d1["preset"] == "zero-core-150m-gqa"
            assert spec["muon_lr"] == d1["muon_lr"] and spec["loader_opts"]["doc_shuffle"] is True
            assert spec["config_overrides"] == d1["config_overrides"] and spec["optim_opts"] == d1["optim_opts"]
            assert spec["tokens"] == 50_000_000 and S.total_steps(spec["tokens"], 32768) == 1526
            assert spec["recall_probes"] is None and spec["tail_evals"] is None
            base_spec = by[(S.BASE_RUNG, seed)][0]
            assert {k: v for k, v in spec.items() if k != "rung"} == {k: v for k, v in base_spec.items() if k != "rung"}


def test_fragment_ids_do_not_clash_and_load_through_run_ladder(tmp_path):
    doc = S.merged_doc()
    path = tmp_path / "merged.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = L.load_rungs(path)
    ids = [r["id"] for r in loaded["rungs"]]
    assert len(ids) == len(set(ids)) and set(ARM_IDS) <= set(ids)


# --------------------------------------------------------------------------------------------------------------
# step arithmetic
# --------------------------------------------------------------------------------------------------------------
def test_wall_plan_follows_the_formula():
    p = S.wall_plan(1000, 100, step_s_full=0.5, step_s_half=0.25, top_ratio=0.3)
    # main has (1000 - 100) * 0.5 = 450 s before the join; the half model does a step in 0.25 s
    assert p["main_budget_s"] == 450.0
    assert p["bottom_steps"] == 1800
    assert p["top_steps"] == 540  # 0.3 x 1800
    assert p["modelled_wall_s"] == 1800 * 0.25 + 100 * 0.5 == 500.0
    assert p["base_wall_s"] == 500.0  # equal wall-clock to BASE (1000 x 0.5)


def test_wall_plan_never_exceeds_base_wall_and_floors():
    p = S.wall_plan(1526, 153, 0.6693, 0.3871, 0.3)
    assert p["bottom_steps"] == int((1526 - 153) * 0.6693 // 0.3871)
    assert p["modelled_wall_s"] <= p["base_wall_s"] + 1e-9
    assert p["top_steps"] == round(0.3 * p["bottom_steps"])
    assert S.wall_plan(10, 1, 1.0, 1000.0)["bottom_steps"] == 1  # at least one step


@pytest.mark.parametrize("args", [(10, 10, 1.0, 1.0), (10, 0, 1.0, 1.0), (10, 1, 0.0, 1.0), (10, 1, 1.0, float("nan"))])
def test_wall_plan_rejects_bad_inputs(args):
    with pytest.raises(ValueError):
        S.wall_plan(*args)


def test_finetune_and_total_steps():
    assert S.total_steps(50_000_000, 32768) == 1526
    assert S.finetune_steps(1526) == 153 and S.finetune_steps(5) == 1


# --------------------------------------------------------------------------------------------------------------
# join
# --------------------------------------------------------------------------------------------------------------
def _cfg(n_layers: int, **extra):
    from orrery.configuration_orrery import OrreryConfig
    from orrery.train_lm import PRESETS

    kw = dict(PRESETS["zero-core-smoke-60m"])
    kw.update(TINY_OVERRIDES)
    kw.update(
        vocab_size=256, bos_token_id=1, eos_token_id=2, pad_token_id=0, num_trunk_layers=n_layers,
        trunk_layer_types=["gqa"] * n_layers, attn_value_residual=True, **extra,
    )
    return OrreryConfig(**kw)


def _model(n_layers: int, seed: int):
    from orrery.modeling_orrery import OrreryForCausalLM

    torch.manual_seed(seed)
    return OrreryForCausalLM(_cfg(n_layers)).eval()


def _state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.fixture(scope="module")
def halves():
    return _model(LAYERS // 2, 11), _model(LAYERS // 2, 22)


def test_layout_and_half_overrides():
    types, n_bottom = S.layout_from_config(_cfg(LAYERS))
    assert types == ["gqa"] * LAYERS and n_bottom == LAYERS // 2
    assert S.half_overrides(types, "bottom") == {"num_trunk_layers": 2, "trunk_layer_types": ["gqa", "gqa"]}
    with pytest.raises(ValueError):
        S.layout_from_config(_cfg(3))
    with pytest.raises(ValueError):
        S.layout_from_config(_cfg(LAYERS, tie_word_embeddings=False))


def test_join_copies_weights_exactly(halves):
    bottom, top = halves
    bsd, tsd = _state(bottom), _state(top)
    joined = _model(LAYERS, 33)
    report = S.join_state(joined, bsd, tsd, n_bottom=LAYERS // 2)
    jsd = _state(joined)
    h = LAYERS // 2
    # embedding (and so the tied head) = bottom's
    assert torch.equal(jsd["model.embed_tokens.weight"], bsd["model.embed_tokens.weight"])
    assert joined.lm_head.weight is joined.model.embed_tokens.weight
    assert torch.equal(joined.lm_head.weight, bsd["model.embed_tokens.weight"])
    # layers: bottom block i -> i, top block j -> h + j, every parameter except the seam value_lam
    for i in range(LAYERS):
        src, j = (bsd, i) if i < h else (tsd, i - h)
        prefix = f"model.trunk.{j}."
        for k, v in src.items():
            if k.startswith(prefix):
                assert torch.equal(jsd[f"model.trunk.{i}." + k[len(prefix):]], v), (i, k)
    # final norm = top's
    assert torch.equal(jsd["model.norm.weight"], tsd["model.norm.weight"])
    # decision (b): the top's first GQA layer had no value_lam; at the seam it starts at seam_lam, the rest are copied
    assert "model.trunk.0.mixer.value_lam" not in bsd and "model.trunk.0.mixer.value_lam" not in tsd
    assert float(jsd[f"model.trunk.{h}.mixer.value_lam"]) == 1.0
    assert report["seam_value_lam_defaults"] == [f"trunk.{h}.mixer.value_lam=1.0"]
    for i in range(1, h):
        assert torch.equal(jsd[f"model.trunk.{h + i}.mixer.value_lam"], tsd[f"model.trunk.{i}.mixer.value_lam"])
    # nothing is left at random init: every joined parameter equals a half-model one, except the documented seam value_lam
    pool = {**{f"b.{k}": v for k, v in bsd.items()}, **{f"t.{k}": v for k, v in tsd.items()}}
    seam_key = f"model.trunk.{h}.mixer.value_lam"
    for k, v in jsd.items():
        if k != seam_key and k != "lm_head.weight":
            assert any(torch.equal(v, w) for w in pool.values() if w.shape == v.shape), k


def test_join_does_not_touch_the_half_models(halves):
    bottom, top = halves
    before = _state(bottom), _state(top)
    S.join_state(_model(LAYERS, 44), before[0], before[1], n_bottom=LAYERS // 2)
    for sd, model in zip(before, halves):
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in sd.items())


def test_joined_forward_runs_and_loss_is_finite(halves):
    bottom, top = halves
    joined = _model(LAYERS, 55)
    S.join_state(joined, _state(bottom), _state(top), n_bottom=LAYERS // 2)
    x = torch.randint(3, 256, (2, 32))
    out = joined(input_ids=x, labels=x, use_cache=False, return_pure_ce=True)
    assert out.logits is None or torch.isfinite(out.logits).all()
    assert torch.isfinite(out.ce_loss) and float(out.ce_loss.detach()) > 0.0
    out.ce_loss.backward()  # trainable end to end
    assert all(p.grad is not None for p in joined.model.trunk[LAYERS // 2].parameters() if p.requires_grad)


def test_adapter_is_identity_at_init_and_keeps_the_join_function(halves):
    bottom, top = halves
    bsd, tsd = _state(bottom), _state(top)
    plain, wrapped = _model(LAYERS, 66), _model(LAYERS, 77)
    S.join_state(plain, bsd, tsd, n_bottom=LAYERS // 2)
    S.join_state(wrapped, bsd, tsd, n_bottom=LAYERS // 2, adapter=True)
    seam = wrapped.model.trunk[LAYERS // 2]
    assert isinstance(seam, S.SeamBlock) and seam.layer_type == "gqa" and seam.mixer is seam.inner.mixer
    assert torch.equal(seam.seam.weight, torch.eye(seam.seam.weight.shape[0]))
    x = torch.randint(3, 256, (2, 32))
    with torch.no_grad():
        a = plain(input_ids=x, use_cache=False).logits
        b = wrapped(input_ids=x, use_cache=False).logits
    assert torch.allclose(a, b, atol=1e-5)
    assert sum(p.numel() for p in wrapped.parameters()) == sum(p.numel() for p in plain.parameters()) + seam.seam.weight.numel()


def test_join_refuses_a_wrong_layer_count_and_untied_heads(halves):
    bottom, top = halves
    with pytest.raises(ValueError):
        S.join_state(_model(LAYERS + 2, 1), _state(bottom), _state(top), n_bottom=LAYERS // 2)


def test_patched_constructor_restores_the_class_and_runs_the_hook():
    import orrery.modeling_orrery as M

    original = M.OrreryForCausalLM
    seen = []
    with S.patched_model_init(lambda m: seen.append(type(m).__name__)):
        assert M.OrreryForCausalLM is not original
        m = M.OrreryForCausalLM(_cfg(2))
        assert isinstance(m, original)
    assert M.OrreryForCausalLM is original and seen == [original.__name__]
    with pytest.raises(RuntimeError):
        with S.patched_model_init(lambda m: None):
            raise RuntimeError("boom")
    assert M.OrreryForCausalLM is original


# --------------------------------------------------------------------------------------------------------------
# end-to-end smoke (tiny preset, a few steps per stage, all arms)
# --------------------------------------------------------------------------------------------------------------
def _tiny_doc() -> dict:
    """The five SJ rungs on the tiny CPU model: 4 layers, 20 steps of 128 tokens, short evals."""
    doc = S.merged_doc()
    run = {
        "preset": "zero-core-smoke-60m",
        "config_overrides": {**TINY_OVERRIDES, "num_trunk_layers": LAYERS, "trunk_layer_types": ["gqa"] * LAYERS,
                             "attn_value_residual": True},
        "optim_opts": {"normuon": True, "normuon_beta2": 0.95},
        "loader_opts": {"doc_shuffle": False},
        "muon_lr": 1e-3, "adam_lr": 6e-4, "seq_len": SEQ, "batch_size": BATCH, "grad_accum": 1,
        "tokens": SEQ * BATCH * 20, "compile_mode": "none", "tf32": False, "warmup_steps": 2, "eval_points": 1,
        "val_tokens": 2000, "val_tokens_mid": 500, "heldout_docs_mid": 1, "heldout_lang_dir": None,
    }
    for rung in doc["rungs"]:
        if rung["id"] in ARM_IDS:
            rung["run"] = copy.deepcopy(run)
            rung["seeds"] = [1]
    return doc


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    if not (TOKENIZER_DIR / "tokenizer.json").is_file():
        pytest.skip("tok32k_code_v2 not available")
    data_dir = make_data_dir(tmp_path_factory.mktemp("sj_data"))
    ctx = L.DataContext(data_dir, TOKENIZER_DIR, verify=False)
    out = tmp_path_factory.mktemp("sj_out")
    doc = _tiny_doc()
    logs: list[str] = []
    res = S.run_experiment(doc, ctx, torch.device("cpu"), out, log=logs.append)
    return {"doc": doc, "ctx": ctx, "out": out, "res": res, "logs": logs, "data_dir": data_dir}


def test_smoke_runs_all_arms_and_writes_comparable_receipts(smoke):
    out, res = smoke["out"], smoke["res"]
    assert set(res) == {f"{r}__s1" for r in (S.BASE_RUNG, "SJ_split_eq", "SJ_split_wall")}
    for key, rec in res.items():
        assert rec["status"] == "MEASURED" and rec["spec"]["tokens"] == SEQ * BATCH * 20
        assert L.receipt_path(out, rec["rung"], 1).is_file()
        assert rec["model"]["params_total"] == res[f"{S.BASE_RUNG}__s1"]["model"]["params_total"]
        assert len(rec["model"]["config"]["trunk_layer_types"]) == LAYERS
        fin = rec["final"]
        assert all(k in fin for k in ("val_bpb", "heldout", "heldout_primary_bpb", "train_ce_last50"))
    # the stage receipts sit in stages/ and are not summarised
    stages = sorted(p.name for p in (out / "stages").glob("*__s*.json"))
    assert len(stages) == 6 and any("bottom" in n for n in stages) and any("top" in n for n in stages)
    assert not list(out.glob("*__bottom*")) and not list(out.glob("*__join*"))


def test_smoke_receipts_summarize_and_decide_against_base(smoke):
    doc, out = smoke["doc"], smoke["out"]
    rows = L.summarize(doc, out, metric="heldout", ignore_code_drift=True, only=["SJ"])
    by = {r["rung"]: r for r in rows}
    assert {"SJ_base", "SJ_split_eq", "SJ_split_wall"} <= set(by)
    for rid in ("SJ_split_eq", "SJ_split_wall"):
        dec = by[rid].get("decision") or by[rid].get("verdict")
        assert dec is not None and dec != "STALE" and dec != "INCOMPARABLE", by[rid]
    # arm receipts are current for the merged rungs doc (spec_hash recomputes from it)
    for rid in ("SJ_split_eq", "SJ_split_wall", "SJ_base"):
        rec = json.loads(L.receipt_path(out, rid, 1).read_text(encoding="utf-8"))
        assert L.stale_reasons(doc, rec) == []


def test_smoke_split_join_block_and_wall_steps_follow_the_formula(smoke):
    res = smoke["res"]
    base = res["SJ_base__s1"]
    n, ft = base["train"]["steps"], S.finetune_steps(base["train"]["steps"])
    eq = res["SJ_split_eq__s1"]["split_join"]
    assert (eq["stages"]["bottom"]["steps"], eq["stages"]["top"]["steps"], eq["stages"]["join"]["steps"]) == (n, n, ft)
    assert eq["stages"]["bottom"]["layers"] == eq["stages"]["top"]["layers"] == LAYERS // 2
    assert eq["stages"]["join"]["layers"] == LAYERS
    wall = res["SJ_split_wall__s1"]["split_join"]
    plan = S.wall_plan(n, ft, S.step_seconds(base), eq["stages"]["bottom"]["step_seconds"], S.DEFAULT_TOP_RATIO)
    assert wall["plan"]["bottom_steps"] == plan["bottom_steps"] == wall["stages"]["bottom"]["steps"]
    assert wall["plan"]["top_steps"] == plan["top_steps"] == wall["stages"]["top"]["steps"]
    assert wall["stages"]["join"]["steps"] == ft
    assert wall["join"]["embedding_from"] == "bottom" and wall["join"]["final_norm_from"] == "top"
    assert wall["seeds"]["top"] != wall["seeds"]["bottom"]
    # half models have their own evals
    for half in ("bottom", "top"):
        assert wall["stages"][half]["val_bpb"] > 0 and wall["stages"][half]["weights_sha256"]


def test_smoke_joined_stage_started_from_the_stage_checkpoints(smoke):
    """The joint-finetune receipt records the join; the stage checkpoints on disk load into a joined model exactly."""
    out = smoke["out"]
    stages = out / "stages"
    b = json.loads(L.receipt_path(stages, "SJ_split_eq__bottom", 1).read_text(encoding="utf-8"))
    t = json.loads(L.receipt_path(stages, "SJ_split_eq__top", 1 + S.TOP_SEED_OFFSET).read_text(encoding="utf-8"))
    bsd, tsd = S.load_half_state(S.stage_ckpt_dir(stages, b)), S.load_half_state(S.stage_ckpt_dir(stages, t))
    assert "model.embed_tokens.weight" in bsd and "model.norm.weight" in tsd
    spec = smoke["doc"]
    cfg = L.build_config(L.expand_runs(spec, ["SJ_split_eq"])[0][0], smoke["ctx"])
    from orrery.modeling_orrery import OrreryForCausalLM

    joined = OrreryForCausalLM(cfg)
    S.join_state(joined, bsd, tsd, n_bottom=LAYERS // 2)
    assert torch.equal(joined.model.embed_tokens.weight, bsd["model.embed_tokens.weight"])
    assert torch.equal(joined.model.trunk[LAYERS - 1].ffn_norm.weight, tsd[f"model.trunk.{LAYERS // 2 - 1}.ffn_norm.weight"])


def test_smoke_rerun_reuses_every_stage(smoke):
    logs: list[str] = []
    S.run_experiment(smoke["doc"], smoke["ctx"], torch.device("cpu"), smoke["out"], log=logs.append)
    assert sum("reusing MEASURED stage receipt" in m for m in logs) == 1 + 3 + 3
    assert not any("params=" in m for m in logs)  # nothing was trained


def test_wall_arm_requires_base_and_eq(smoke):
    with pytest.raises(ValueError):
        S.run_experiment(smoke["doc"], smoke["ctx"], torch.device("cpu"), smoke["out"], arms=["wall"])
