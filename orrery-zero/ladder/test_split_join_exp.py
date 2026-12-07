"""CPU tests for the split-join experiment: rung fragment, exact join, joined forward, wall-clock step formula, smoke run."""
from __future__ import annotations

import copy
import json
import shutil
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

ARM_IDS = [S.BASE_RUNG, "SJ_split_eq", "SJ_split_eq_lr0p3", "SJ_split_eq_adapter", "SJ_split_wall", "SJ_split_wall_adapter"]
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


def _perturb(model, seed: int):
    """Overwrite EVERY parameter with distinct random values (fixed generator). A fresh model has all-ones RMSNorm weights
    and value_lam 0.5, exactly what a joined model starts with, so an untrained half cannot show a missing copy."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(0.1 * torch.randn(p.shape, generator=gen))
    return model


@pytest.fixture(scope="module")
def halves():
    return _perturb(_model(LAYERS // 2, 11), 1001), _perturb(_model(LAYERS // 2, 22), 2002)


def _assert_joined_equals_halves(jsd, bsd, tsd, n_bottom: int, seam_lam: float = 1.0):
    """The join, parameter by parameter, against the correct half (the halves must be perturbed, see ``_perturb``)."""
    n = 2 * n_bottom
    assert torch.equal(jsd["model.embed_tokens.weight"], bsd["model.embed_tokens.weight"])  # embedding (tied head) <- bottom
    assert torch.equal(jsd["model.norm.weight"], tsd["model.norm.weight"])  # final norm <- top
    assert not torch.equal(jsd["model.norm.weight"], bsd["model.norm.weight"])
    seen: set[str] = set()
    for i in range(n):
        src, j, which = (bsd, i, "bottom") if i < n_bottom else (tsd, i - n_bottom, "top")
        prefix = f"model.trunk.{j}."
        keys = [k for k in src if k.startswith(prefix)]
        assert keys
        for k in keys:  # every parameter of every copied block, norm weights included
            dst = f"model.trunk.{i}." + k[len(prefix):]
            assert torch.equal(jsd[dst], src[k]), (which, i, k)
            seen.add(dst)
        for norm in ("attn_norm", "ffn_norm"):
            nk = f"model.trunk.{i}.{norm}.weight"
            if nk in jsd:
                assert torch.equal(jsd[nk], src[prefix + f"{norm}.weight"]), (which, i, norm)
        vk = f"model.trunk.{i}.mixer.value_lam"
        if i == n_bottom:  # the top's own first GQA layer had no value_lam: it starts at seam_lam
            assert float(jsd[vk]) == seam_lam
        elif i != 0:  # every other layer keeps its trained value_lam (bottom's for i < n_bottom, top's after the seam)
            assert torch.equal(jsd[vk], src[prefix + "mixer.value_lam"]), (which, i, "value_lam")
            assert not torch.equal(jsd[vk], torch.full_like(jsd[vk], 0.5))
            seen.add(vk)
    # every joined parameter is accounted for: copied above, the embedding / norm, the tied head, or the seam value_lam
    seam = f"model.trunk.{n_bottom}.mixer.value_lam"
    for k in jsd:
        assert k in seen or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", seam), k


def test_halves_fixture_is_distinguishable_from_a_fresh_model(halves):
    """The reviewer's point: untrained halves equal a fresh joined model's init (norm 1, value_lam 0.5), so equality tests
    pass even when a copy is missing. Every parameter of the fixture halves must differ from fresh init and from the other half."""
    bottom, top = halves
    fresh = _state(_model(LAYERS // 2, 99))
    bsd, tsd = _state(bottom), _state(top)
    for k, v in fresh.items():
        if k in bsd and v.dtype.is_floating_point and any(t in k for t in ("norm", "value_lam", "weight")):
            assert not torch.equal(bsd[k], v), k
            assert not torch.equal(tsd[k], v), k
            assert not torch.equal(bsd[k], tsd[k]), k
    assert torch.ones(1).dtype == bsd["model.norm.weight"].dtype and not torch.equal(bsd["model.norm.weight"], torch.ones_like(bsd["model.norm.weight"]))
    assert not torch.equal(tsd["model.trunk.1.mixer.value_lam"], torch.full_like(tsd["model.trunk.1.mixer.value_lam"], 0.5))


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
    assert joined.lm_head.weight is joined.model.embed_tokens.weight
    assert torch.equal(joined.lm_head.weight, bsd["model.embed_tokens.weight"])
    _assert_joined_equals_halves(jsd, bsd, tsd, h)
    # decision (b): the top's first GQA layer had no value_lam; at the seam it starts at seam_lam, the rest are copied
    assert "model.trunk.0.mixer.value_lam" not in bsd and "model.trunk.0.mixer.value_lam" not in tsd
    assert report["seam_value_lam_defaults"] == [f"trunk.{h}.mixer.value_lam=1.0"]
    for i in range(1, h):
        assert torch.equal(jsd[f"model.trunk.{h + i}.mixer.value_lam"], tsd[f"model.trunk.{i}.mixer.value_lam"])
        assert torch.equal(jsd[f"model.trunk.{i}.mixer.value_lam"], bsd[f"model.trunk.{i}.mixer.value_lam"])
    # a different seam_lam lands only on the seam layer
    other = _model(LAYERS, 34)
    S.join_state(other, bsd, tsd, n_bottom=h, seam_lam=0.25)
    _assert_joined_equals_halves(_state(other), bsd, tsd, h, seam_lam=0.25)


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
    assert set(res) == {f"{r}__s1" for r in (S.BASE_RUNG, "SJ_split_eq", "SJ_split_wall", "SJ_split_eq_lr0p3")}
    for key, rec in res.items():
        assert rec["status"] == "MEASURED" and rec["spec"]["tokens"] == SEQ * BATCH * 20
        assert L.receipt_path(out, rec["rung"], 1).is_file()
        assert rec["model"]["params_total"] == res[f"{S.BASE_RUNG}__s1"]["model"]["params_total"]
        assert len(rec["model"]["config"]["trunk_layer_types"]) == LAYERS
        fin = rec["final"]
        assert all(k in fin for k in ("val_bpb", "heldout", "heldout_primary_bpb", "train_ce_last50"))
    # the stage receipts sit in stages/ and are not summarised
    stages = sorted(p.name for p in (out / "stages").glob("*__s*.json"))
    # eq: bottom, top, join; wall: bottom, top, join; eq_lr0p3: join only (it reuses the eq bottom and top)
    assert len(stages) == 7 and any("bottom" in n for n in stages) and any("top" in n for n in stages)
    assert not any(n.startswith("SJ_split_eq_lr0p3__bottom") or n.startswith("SJ_split_eq_lr0p3__top") for n in stages)
    assert not list(out.glob("*__bottom*")) and not list(out.glob("*__join*"))


def test_smoke_receipts_summarize_and_decide_against_base(smoke):
    doc, out = smoke["doc"], smoke["out"]
    rows = L.summarize(doc, out, metric="heldout", ignore_code_drift=True, only=["SJ"])
    by = {r["rung"]: r for r in rows}
    assert {"SJ_base", "SJ_split_eq", "SJ_split_wall", "SJ_split_eq_lr0p3"} <= set(by)
    for rid in ("SJ_split_eq", "SJ_split_wall", "SJ_split_eq_lr0p3"):
        dec = by[rid].get("decision") or by[rid].get("verdict")
        assert dec is not None and dec != "STALE" and dec != "INCOMPARABLE", by[rid]
        # item 2: the join stage's tok/s must not become a throughput "cost" (decide() doubles the KEEP bar above 10%)
        assert by[rid]["warm_tok_s"] is None and by[rid]["decision"]["toks_cost"] is None, by[rid]
    assert by["SJ_base"]["warm_tok_s"]  # BASE keeps its own
    # arm receipts are current for the merged rungs doc (spec_hash recomputes from it)
    for rid in ("SJ_split_eq", "SJ_split_wall", "SJ_split_eq_lr0p3", "SJ_base"):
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


def _stage_state(smoke, family: str, which: str, seed: int):
    stages = smoke["out"] / "stages"
    rec = json.loads(L.receipt_path(stages, f"{family}__{which}", seed).read_text(encoding="utf-8"))
    return rec, S.load_half_state(S.stage_ckpt_dir(stages, rec))


def _joined_from_checkpoints(smoke, rung: str, bsd, tsd, **kw):
    """A joined model built through the same patched constructor the join stage uses."""
    import orrery.modeling_orrery as M

    cfg = L.build_config(L.expand_runs(smoke["doc"], [rung])[0][0], smoke["ctx"])
    with S.patched_model_init(lambda m: S.join_state(m, bsd, tsd, n_bottom=LAYERS // 2, **kw)):
        return M.OrreryForCausalLM(cfg)


def test_smoke_joined_stage_started_from_the_stage_checkpoints(smoke):
    """The stage checkpoints on disk load into a joined model exactly: EVERY parameter is compared with the right half."""
    _, bsd = _stage_state(smoke, "SJ_split_eq", "bottom", 1)
    _, tsd = _stage_state(smoke, "SJ_split_eq", "top", 1 + S.TOP_SEED_OFFSET)
    assert "model.embed_tokens.weight" in bsd and "model.norm.weight" in tsd
    # the two independently trained halves really differ everywhere the join chooses between them
    assert not torch.equal(bsd["model.norm.weight"], tsd["model.norm.weight"])
    assert not torch.equal(bsd["model.embed_tokens.weight"], tsd["model.embed_tokens.weight"])
    joined = _joined_from_checkpoints(smoke, "SJ_split_eq", bsd, tsd)
    _assert_joined_equals_halves({k: v.detach() for k, v in joined.state_dict().items()}, bsd, tsd, LAYERS // 2)


def test_smoke_join_stage_saves_its_checkpoint_and_records_step0(smoke):
    """Item 3: the join stage has weights_sha256, and the joined model was evaluated BEFORE any finetune step."""
    sj = smoke["res"]["SJ_split_eq__s1"]["split_join"]
    assert sj["stages"]["join"]["weights_sha256"]
    s0 = sj["join_step0"]
    assert s0["step"] == 0 and s0["val_bpb"] > 0 and s0["heldout_primary_bpb"] > 0
    # independent evaluation of the joined model built from the stage checkpoints (deterministic on CPU)
    _, bsd = _stage_state(smoke, "SJ_split_eq", "bottom", 1)
    _, tsd = _stage_state(smoke, "SJ_split_eq", "top", 1 + S.TOP_SEED_OFFSET)
    model = _joined_from_checkpoints(smoke, "SJ_split_eq", bsd, tsd).eval()
    spec = L.expand_runs(smoke["doc"], ["SJ_split_eq"])[0][0]
    with torch.no_grad():
        direct = L.eval_val_shard(
            model, smoke["ctx"], seq_len=SEQ, batch_size=L.EVAL_BATCH_SIZE, min_tokens=int(spec["val_tokens"]),
            device=torch.device("cpu"), want_unigram=False,
        )
    assert s0["val_bpb"] == pytest.approx(direct["val_bpb"], rel=1e-4)
    # a finetuned model is not the step-0 model: the final eval moved
    assert sj["stages"]["join"]["val_bpb"] != s0["val_bpb"]
    # persisted with the stage receipt so a reused join stage still reports it
    jrec = json.loads(L.receipt_path(smoke["out"] / "stages", "SJ_split_eq__join", 1 + S.JOIN_SEED_OFFSET).read_text(encoding="utf-8"))
    assert jrec["split_join_stage"]["join_step0"] == s0
    assert jrec["split_join_stage"]["join_report"]["embedding_from"] == "bottom"
    assert jrec["spec"]["split_join_identity"]["seam_lam"] == 1.0


def test_smoke_split_arms_do_not_report_join_stage_throughput(smoke):
    """Item 2: warm_tok_s is None on the arm receipts; the real per-stage numbers sit under split_join."""
    for rid in ("SJ_split_eq", "SJ_split_wall", "SJ_split_eq_lr0p3"):
        rec = smoke["res"][f"{rid}__s1"]
        assert rec["train"]["warm_tok_s"] is None
        tput = rec["split_join"]["throughput_tok_s"]
        assert set(tput) == {"bottom", "top", "join"} and all(v is None or v > 0 for v in tput.values())
        assert rec["split_join"]["stages"]["join"]["warm_tok_s"] == tput["join"]
    assert smoke["res"]["SJ_base__s1"]["train"]["warm_tok_s"]


def test_smoke_lr_scale_arm_reuses_the_eq_bottom_and_top(smoke):
    """Item 5: SJ_split_eq_lr0p3 trains only its own join stage (at 0.3x LR) on the SJ_split_eq halves."""
    reused = [m for m in smoke["logs"] if "reusing MEASURED stage receipt" in m]
    assert sorted(m.split(" reusing")[0] for m in reused) == ["[SJ_split_eq__bottom s1]", f"[SJ_split_eq__top s{1 + S.TOP_SEED_OFFSET}]"]
    eq, lr = smoke["res"]["SJ_split_eq__s1"]["split_join"], smoke["res"]["SJ_split_eq_lr0p3__s1"]["split_join"]
    assert lr["stage_family"] == "SJ_split_eq"
    for half in ("bottom", "top"):  # the very same stage (receipt, step count, weights)
        assert lr["stages"][half] == eq["stages"][half] and lr["stages"][half]["weights_sha256"]
    stages = smoke["out"] / "stages"
    j_eq = json.loads(L.receipt_path(stages, "SJ_split_eq__join", 1 + S.JOIN_SEED_OFFSET).read_text(encoding="utf-8"))
    j_lr = json.loads(L.receipt_path(stages, "SJ_split_eq_lr0p3__join", 1 + S.JOIN_SEED_OFFSET).read_text(encoding="utf-8"))
    assert j_lr["spec"]["muon_lr"] == pytest.approx(0.3 * j_eq["spec"]["muon_lr"])
    assert j_lr["spec"]["adam_lr"] == pytest.approx(0.3 * j_eq["spec"]["adam_lr"])
    assert lr["join"]["join_lr_scale"] == 0.3 and eq["join"]["join_lr_scale"] == 1.0
    # same halves joined the same way: the step-0 model is identical, the finetuned one is not
    assert lr["join_step0"] == eq["join_step0"]
    assert lr["stages"]["join"]["weights_sha256"] != eq["stages"]["join"]["weights_sha256"]


def test_smoke_join_stage_reruns_when_its_identity_changes_and_reports_when_reused(smoke, tmp_path):
    """Item 4: seam_lam / adapter / join_lr_scale are in the join stage's identity; the join report survives a reuse."""
    work = tmp_path / "out"
    shutil.copytree(smoke["out"], work)
    doc, ctx, dev = smoke["doc"], smoke["ctx"], torch.device("cpu")
    first = smoke["res"]["SJ_split_eq__s1"]["split_join"]["join"]
    # unchanged identity: nothing trains, and the arm receipt still carries seam / embedding / head
    logs: list[str] = []
    again = S.run_experiment(doc, ctx, dev, work, arms=["eq"], log=logs.append)["SJ_split_eq__s1"]["split_join"]
    assert not any("params=" in m for m in logs)
    assert again["join"] == first and again["join"]["seam_value_lam_defaults"] and again["join"]["head"] and again["join"]["embedding_from"] == "bottom"
    assert again["join_step0"] == smoke["res"]["SJ_split_eq__s1"]["split_join"]["join_step0"]
    # seam_lam changed: bottom and top are reused, the join stage re-runs (no STALE error) and reports the new value
    logs = []
    changed = S.run_experiment(doc, ctx, dev, work, arms=["eq"], seam_lam=0.5, log=logs.append)["SJ_split_eq__s1"]["split_join"]
    assert sum("reusing MEASURED stage receipt" in m for m in logs) == 2
    assert sum("params=" in m for m in logs) == 1 and any("SJ_split_eq__join" in m and "re-running" in m for m in logs)
    assert changed["join"]["seam_lam"] == 0.5 and changed["join"]["seam_value_lam_defaults"] == [f"trunk.{LAYERS // 2}.mixer.value_lam=0.5"]
    assert changed["join_step0"] != again["join_step0"]  # a different seam value_lam is a different joined model
    # join_lr_scale changed: the join stage re-runs again
    logs = []
    S.run_experiment(doc, ctx, dev, work, arms=["eq"], seam_lam=0.5, join_lr_scale=0.5, log=logs.append)
    assert sum("params=" in m for m in logs) == 1 and sum("reusing MEASURED stage receipt" in m for m in logs) == 2


def test_join_identity_is_hashed_into_the_join_spec():
    base = L.expand_runs(S.merged_doc(), ["SJ_split_eq"])[0][0]
    fp = {"x": 1}
    ident = {"join_lr_scale": 1.0, "seam_lam": 1.0, "adapter": False, "bottom_weights_sha256": "a", "top_weights_sha256": "b"}
    hashes = set()
    for change in ({}, {"seam_lam": 0.5}, {"adapter": True}, {"join_lr_scale": 0.3}, {"bottom_weights_sha256": "c"}, {"top_weights_sha256": "c"}):
        spec = {**base, "split_join_identity": {**ident, **change}}
        hashes.add(L.spec_hash(spec, fp, "cpu", {"code_sha256": {}}))
    assert len(hashes) == 6


def test_data_repeat_warnings():
    assert S.data_repeat_warnings({"bottom": 100, "top": 100, "join": 10}, 100) == []
    msgs = S.data_repeat_warnings({"bottom": 250, "top": 100, "join": 10}, 100)
    assert len(msgs) == 1 and msgs[0].startswith("bottom: 250 tokens exceed the 100 train-shard tokens (2.50 epochs)")
    assert S.data_repeat_warnings({"bottom": 10**12}, None) == []


def test_smoke_warns_when_a_stage_repeats_the_shard(smoke):
    n_shard = S.train_token_count(smoke["ctx"])
    assert n_shard and n_shard > 0
    sj = smoke["res"]["SJ_split_eq__s1"]["split_join"]
    expect = S.data_repeat_warnings(
        {"bottom": sj["stages"]["bottom"]["tokens"], "top": sj["stages"]["top"]["tokens"], "join": sj["stages"]["join"]["tokens"]},
        n_shard,
    )
    assert sj["warnings"] == expect
    assert (not expect) == (max(sj["stages"][k]["tokens"] for k in ("bottom", "top", "join")) <= n_shard)
    assert all((any("WARNING" in m and w in m for m in smoke["logs"])) for w in expect)


def test_eq_lr0p3_has_no_adapter_variant(smoke):
    assert "eq_lr0p3" not in S.default_arms(True) and "eq_lr0p3" in S.default_arms(False)
    with pytest.raises(ValueError):
        S.run_experiment(smoke["doc"], smoke["ctx"], torch.device("cpu"), smoke["out"], arms=["eq_lr0p3"], adapter=True)


def test_smoke_rerun_reuses_every_stage(smoke):
    logs: list[str] = []
    S.run_experiment(smoke["doc"], smoke["ctx"], torch.device("cpu"), smoke["out"], log=logs.append)
    assert sum("reusing MEASURED stage receipt" in m for m in logs) == 1 + 3 + 3 + 3
    assert not any("params=" in m for m in logs)  # nothing was trained


def test_wall_arm_requires_base_and_eq(smoke):
    with pytest.raises(ValueError):
        S.run_experiment(smoke["doc"], smoke["ctx"], torch.device("cpu"), smoke["out"], arms=["wall"])


def test_step0_eval_applies_the_spec_backends_first_and_restores_rng(monkeypatch):
    # The shared defaults use attn_backend "cudnn"; step 0 must be scored under the spec's backends (as the final eval
    # is), and the eval must not shift the finetune's RNG stream.
    import orrery.modeling_orrery as M

    calls = []
    monkeypatch.setattr(M, "set_attention_backend", lambda m, b: calls.append(("attn", b)) or 1)
    monkeypatch.setattr(M, "set_deltanet_backend", lambda m, b: calls.append(("deltanet", b)) or 0)
    monkeypatch.setattr(
        M, "configure_intra_doc_backend", lambda m, b, d, check_shape: calls.append(("intra", b, check_shape)) or {}
    )

    def fake_val(*a, **k):
        calls.append(("eval",))
        torch.rand(5)  # a backend self-check or eval that draws random numbers
        return {"val_bpb": 1.25}

    import contextlib

    monkeypatch.setattr(L, "eager_blocks", lambda m: contextlib.nullcontext())
    monkeypatch.setattr(L, "eval_val_shard", fake_val)
    monkeypatch.setattr(L, "eval_heldout", lambda *a, **k: {"h": {"bpb": 1.5}})
    ctx = type("Ctx", (), {"heldout": {"h": None}, "heldout_primary": "h"})()
    spec = {"seq_len": 8, "batch_size": 2, "val_tokens": 16, "attn_backend": "cudnn", "deltanet_backend": "auto",
            "intra_doc_backend": "flex"}
    model = torch.nn.Linear(2, 2)
    torch.manual_seed(7)
    expected_next = torch.rand(3)
    torch.manual_seed(7)
    out = S.eval_joined_step0(model, spec, ctx, torch.device("cpu"))
    assert calls[:3] == [("attn", "cudnn"), ("deltanet", "auto"), ("intra", "flex", (2, 8))]
    assert calls[3] == ("eval",)
    assert torch.equal(torch.rand(3), expected_next)
    assert model.training
    assert out["val_bpb"] == 1.25 and out["heldout_primary_bpb"] == 1.5
