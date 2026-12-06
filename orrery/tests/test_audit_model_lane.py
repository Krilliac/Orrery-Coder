"""Regression tests for the 2026-12-06 API-audit "model" lane (modeling_orrery, muon, sparseloco).

Each test names the audit finding it pins. CPU only; no GPU, no network beyond loopback, no model-written code run.
"""
from __future__ import annotations

import copy
import io
import json
import logging
import sys
import urllib.error
import urllib.request
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.modeling_orrery as modeling
import orrery.muon as muon_mod
import orrery.sparseloco as sl
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryCache, OrreryForCausalLM
from orrery.muon import DualOptimizer, HybridMuonAdamW, SparseEngramAdamW
from orrery.tests.test_core_v2_model import BOS, DOC_ROW, _doc_model, _ids
from orrery.tests.test_model_fixes import tiny_cfg

# ======================================================================================================================
# muon.py
# ======================================================================================================================


def _muon_params(shapes, seed=0):
    torch.manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(*s)) for s in shapes]


def _muon_opt(params, **kw) -> HybridMuonAdamW:
    return HybridMuonAdamW(
        [{"params": params, "use_muon": True, "lr": 1e-2, "weight_decay": 0.1}], muon_lr=1e-2, **kw
    )


def test_audit_muon7_batched_step_does_not_keep_every_update_alive(monkeypatch):
    """#7: every parameter's fp32 update used to stay referenced until the end of the step."""
    params = _muon_params([(48, 64), (64, 48), (40, 56), (56, 40)])  # four distinct shapes -> four buckets
    opt = _muon_opt(params)
    for p in params:
        p.grad = torch.randn_like(p)

    refs: list[weakref.ref] = []
    real_update = HybridMuonAdamW._momentum_update

    def spy_update(self, p, g, mom, nesterov):
        out = real_update(self, p, g, mom, nesterov)
        refs.append(weakref.ref(out))
        return out

    alive_at_ns: list[int] = []
    real_ns = muon_mod.newton_schulz_5_batched

    def spy_ns(G, *a, **k):
        alive_at_ns.append(sum(r() is not None for r in refs))
        return real_ns(G, *a, **k)

    monkeypatch.setattr(HybridMuonAdamW, "_momentum_update", spy_update)
    monkeypatch.setattr(muon_mod, "newton_schulz_5_batched", spy_ns)
    opt.step()
    assert len(alive_at_ns) == 4 and len(refs) == 4
    assert max(alive_at_ns) <= 1, alive_at_ns  # was [4, 4, 4, 4]: all updates referenced for the whole step


def test_audit_muon7_per_bucket_application_matches_the_unbatched_path():
    shapes = [(48, 64), (96, 64), (48, 64), (64, 48)]
    a, b = _muon_params(shapes, 3), _muon_params(shapes, 3)
    a[1]._muon_split_dim0 = 3
    b[1]._muon_split_dim0 = 3
    grads = [[torch.randn(*s) for s in shapes] for _ in range(3)]
    for params, batched in ((a, True), (b, False)):
        opt = _muon_opt(params, batched_ns=batched, cautious_wd=True, normuon=True)
        for step_grads in grads:
            for p, g in zip(params, step_grads):
                p.grad = g.clone()
            opt.step()
    for pa, pb in zip(a, b):
        assert (pa - pb).abs().max().item() < 1e-5


def test_audit_muon24_sharded_parameters_are_refused_not_silently_orthogonalised_per_shard():
    from torch.distributed.fsdp._flat_param import FlatParameter

    # a real FSDP1 FlatParameter reports type 'Parameter' (it is built with nn.Parameter.__new__ and flagged _is_flat_param)
    flat = FlatParameter(torch.randn(48, 64))
    assert type(flat).__name__ == "Parameter"
    # FSDP1 use_orig_params=True hands the optimizer plain Parameters marked _fsdp_flattened
    view = torch.nn.Parameter(torch.randn(48, 64))
    view._fsdp_flattened = True
    for shard in (flat, view):
        shard.grad = torch.randn(48, 64)
        for batched in (True, False):
            opt = _muon_opt([shard], batched_ns=batched)
            with pytest.raises(NotImplementedError, match="sharded parameter"):
                opt.step()
    plain = _muon_params([(48, 64)])
    plain[0].grad = torch.randn(48, 64)
    _muon_opt(plain).step()  # replicated (DDP) parameters are untouched by the guard
    assert not muon_mod._is_sharded_param(plain[0])


def _two_step_opt(seed=0, **kw):
    params = _muon_params([(48, 64), (32, 64)], seed)
    opt = _muon_opt(params, **kw)
    for _ in range(2):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
    return params, opt


def test_audit_muon88_hybrid_telemetry_counters_survive_a_resume():
    _, opt = _two_step_opt()
    opt._total_unique_rows, opt._engram_steps, opt._total_engram_step_ms = 30, 3, 6.0
    sd = copy.deepcopy(opt.state_dict())
    assert sd["telemetry"]["core_steps"] == 2
    params2 = _muon_params([(48, 64), (32, 64)])
    opt2 = _muon_opt(params2)
    opt2.load_state_dict(sd)
    assert opt2._core_steps == 2 and opt2._total_core_step_ms == pytest.approx(opt._total_core_step_ms)
    assert opt2.engram_stats()["mean_core_step_ms"] == pytest.approx(opt.engram_stats()["mean_core_step_ms"], abs=1e-4)
    assert opt2.engram_stats()["mean_unique_rows"] == 10.0
    # a state dict from before the counters existed loads with zeros
    legacy = {k: v for k, v in sd.items() if k != "telemetry"}
    opt3 = _muon_opt(_muon_params([(48, 64), (32, 64)]))
    opt3.load_state_dict(legacy)
    assert opt3._core_steps == 0 and opt3._total_unique_rows == 0


def test_audit_muon88_sparse_engram_telemetry_survives_a_resume():
    table = torch.nn.Parameter(torch.zeros(16, 4))
    opt = SparseEngramAdamW([{"params": [table], "lr": 1e-3, "weight_decay": 0.0}])
    opt._engram_steps, opt._total_step_ms, opt._total_unique_rows, opt._last_unique_rows = 4, 8.0, 20, 5
    sd = opt.state_dict()
    opt2 = SparseEngramAdamW([{"params": [torch.nn.Parameter(torch.zeros(16, 4))], "lr": 1e-3, "weight_decay": 0.0}])
    opt2.load_state_dict(sd)
    assert (opt2._engram_steps, opt2._total_step_ms, opt2._total_unique_rows, opt2._last_unique_rows) == (4, 8.0, 20, 5)
    assert opt2.engram_stats()["mean_unique_rows"] == 5.0


def _dual(with_engram=True):
    core = torch.nn.Parameter(torch.randn(4, 4))
    core_opt = torch.optim.AdamW([core], lr=1e-3)
    core.grad = torch.randn_like(core)
    core_opt.step()
    engram_opt = None
    if with_engram:
        engram_opt = SparseEngramAdamW([{"params": [torch.nn.Parameter(torch.zeros(8, 4))], "lr": 1e-3, "weight_decay": 0.0}])
    return DualOptimizer(core_opt, engram_opt)


def test_audit_muon93_dual_optimizer_refuses_foreign_and_partial_state():
    dual = _dual()
    full = dual.state_dict()
    dual.load_state_dict(full)  # a faithful state still loads

    foreign = HybridMuonAdamW([{"params": _muon_params([(48, 64)]), "use_muon": True}]).state_dict()
    with pytest.raises(ValueError, match="not a DualOptimizer"):
        dual.load_state_dict(foreign)
    with pytest.raises(ValueError, match="not a DualOptimizer"):
        dual.load_state_dict(torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))]).state_dict())

    core_only = _dual(with_engram=False).state_dict()
    with pytest.raises(ValueError, match="no engram optimizer state"):
        dual.load_state_dict(core_only)
    with pytest.warns(RuntimeWarning, match="no engram optimizer state"):
        dual.load_state_dict(core_only, allow_partial=True)
    # the inverse (checkpoint has more than this optimizer needs) stays fine
    _dual(with_engram=False).load_state_dict(full)


def test_audit_muon22_25_resume_warns_when_options_or_group_hyperparameters_change(recwarn):
    params, opt = _two_step_opt(normuon=True, cautious_wd=True)
    sd = copy.deepcopy(opt.state_dict())
    assert sd["optimizer_options"]["normuon"] is True and sd["optimizer_options"]["cautious_wd"] is True

    # identical recipe: silent
    same = _muon_opt(_muon_params([(48, 64), (32, 64)]), normuon=True, cautious_wd=True)
    same.load_state_dict(copy.deepcopy(sd))
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    # resumed without the launcher flags and with a different weight decay / momentum
    other_params = _muon_params([(48, 64), (32, 64)])
    other = HybridMuonAdamW(
        [{"params": other_params, "use_muon": True, "lr": 1e-2, "weight_decay": 0.3}], muon_lr=1e-2, momentum=0.9
    )
    with pytest.warns(RuntimeWarning) as caught:
        other.load_state_dict(copy.deepcopy(sd))
    text = " ".join(str(w.message) for w in caught)
    assert "normuon" in text and "cautious_wd" in text
    assert "momentum" in text
    assert "weight_decay" not in text  # train_lm re-applies this run's weight decay, so it is not warned about

    # a state written before optimizer_options existed loads silently
    legacy = {k: v for k, v in sd.items() if k != "optimizer_options"}
    recwarn.clear()
    _muon_opt(_muon_params([(48, 64), (32, 64)]), normuon=True, cautious_wd=True).load_state_dict(legacy)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("state_dtype", ["bf16", "fp32"])
def test_audit_muon109_load_does_not_let_torch_cast_the_moments_first(monkeypatch, state_dtype):
    params, opt = _two_step_opt(state_dtype=state_dtype)
    sd = copy.deepcopy(opt.state_dict())
    seen: list[set[str]] = []
    real = torch.optim.Optimizer.load_state_dict

    def spy(self, state_dict):
        seen.append({k for e in state_dict["state"].values() for k in e})
        return real(self, state_dict)

    monkeypatch.setattr(torch.optim.Optimizer, "load_state_dict", spy)
    params2 = _muon_params([(48, 64), (32, 64)])
    opt2 = _muon_opt(params2, state_dtype=state_dtype)
    opt2.load_state_dict(sd)
    assert seen and not (seen[0] & {"momentum_buffer", "exp_avg", "exp_avg_sq", "normuon_v"}), seen
    want = torch.bfloat16 if state_dtype == "bf16" else torch.float32
    for p, q in zip(params, params2):
        got = opt2.state[q]["momentum_buffer"]
        assert got.dtype == want and torch.equal(got, opt.state[p]["momentum_buffer"])
        saved = sd["state"][0]["momentum_buffer"]
        assert got.data_ptr() != saved.data_ptr()  # the optimizer owns its state, never the checkpoint's tensor
    # the caller's dict is left intact
    assert "momentum_buffer" in sd["state"][0]


# ======================================================================================================================
# modeling_orrery.py
# ======================================================================================================================


def test_audit_model89_kv_cache_appends_in_place_with_geometric_growth():
    cache = OrreryCache()
    torch.manual_seed(0)
    ks, vs = [], []
    ptrs = set()
    with torch.no_grad():
        prefill = (torch.randn(2, 2, 5, 8), torch.randn(2, 2, 5, 8))
        ks.append(prefill[0])
        vs.append(prefill[1])
        cache.update_kv(0, *prefill)
        for _ in range(40):
            k, v = torch.randn(2, 2, 1, 8), torch.randn(2, 2, 1, 8)
            ks.append(k)
            vs.append(v)
            out_k, out_v = cache.update_kv(0, k, v)
            ptrs.add(out_k.untyped_storage().data_ptr())
            assert torch.equal(out_k, torch.cat(ks, dim=2)) and torch.equal(out_v, torch.cat(vs, dim=2))
            assert cache.get_seq_length(0) == out_k.shape[2]
    assert len(ptrs) <= 3, len(ptrs)  # was one fresh allocation per step (40)
    cache.crop(10)
    assert cache.get_seq_length(0) == 10
    with torch.no_grad():
        k, v = torch.randn(2, 2, 3, 8), torch.randn(2, 2, 3, 8)
        out_k, _ = cache.update_kv(0, k, v)
    assert torch.equal(out_k[:, :, :10], torch.cat(ks, dim=2)[:, :, :10]) and torch.equal(out_k[:, :, 10:], k)


def test_audit_model89_kv_cache_survives_batch_reordering_and_grad_tracked_updates():
    cache = OrreryCache()
    with torch.no_grad():
        cache.update_kv(0, torch.randn(3, 1, 4, 8), torch.randn(3, 1, 4, 8))
        cache.update_kv(0, torch.randn(3, 1, 1, 8), torch.randn(3, 1, 1, 8))
        before = cache.kv_cache[0][0].clone()
        cache.batch_select_indices(torch.tensor([2, 0]))
        assert torch.equal(cache.kv_cache[0][0], before[[2, 0]])
        out_k, _ = cache.update_kv(0, torch.randn(2, 1, 1, 8), torch.randn(2, 1, 1, 8))
        assert out_k.shape == (2, 1, 6, 8) and torch.equal(out_k[:, :, :5], before[[2, 0]])
    # an autograd-tracked update must not write into a shared buffer (saved views would be invalidated)
    g_cache = OrreryCache()
    g_cache.update_kv(0, torch.randn(1, 1, 2, 4, requires_grad=True), torch.randn(1, 1, 2, 4, requires_grad=True))
    k, _ = g_cache.update_kv(0, torch.randn(1, 1, 1, 4, requires_grad=True), torch.randn(1, 1, 1, 4, requires_grad=True))
    k.sum().backward()
    assert not g_cache._kv_buf


def test_audit_model89_cache_built_under_inference_mode_can_be_extended_outside_it():
    cache = OrreryCache()
    ks, vs = [], []
    with torch.inference_mode():
        for n in (4, 1, 1):  # the second update allocates the in-place buffers as inference tensors
            k, v = torch.randn(1, 2, n, 8), torch.randn(1, 2, n, 8)
            ks.append(k.clone())
            vs.append(v.clone())
            cache.update_kv(0, k, v)
    assert cache._kv_buf[0][0].is_inference()
    with torch.no_grad():  # outside inference mode an in-place write into an inference tensor would raise
        k, v = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8)
        ks.append(k)
        vs.append(v)
        out_k, out_v = cache.update_kv(0, k, v)
        k2, v2 = torch.randn(1, 2, 2, 8), torch.randn(1, 2, 2, 8)
        ks.append(k2)
        vs.append(v2)
        out_k, out_v = cache.update_kv(0, k2, v2)
    assert torch.equal(out_k, torch.cat(ks, dim=2)) and torch.equal(out_v, torch.cat(vs, dim=2))
    # and the reverse (a normal cache extended inside inference mode) keeps working
    with torch.inference_mode():
        out_k, _ = cache.update_kv(0, torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    assert out_k.shape[2] == 10


def test_audit_model89_generation_still_matches_full_recompute_with_the_in_place_cache():
    torch.manual_seed(1)
    model = OrreryForCausalLM(tiny_cfg(trunk_layer_types=["gqa", "gqa", "gqa"])).eval()
    prompt = torch.randint(2, 100, (1, 6))
    out = model.generate(prompt, max_new_tokens=12, do_sample=False, use_cache=True)
    cur = prompt
    with torch.no_grad():
        for _ in range(12):
            nxt = model(input_ids=cur).logits[:, -1].argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
    assert torch.equal(out[:, : cur.shape[1]], cur)


def test_audit_model43_block_mask_is_compiled_on_cuda_only_and_never_while_tracing(monkeypatch):
    assert modeling._block_mask_compile(torch.device("cuda", 0)) is True
    assert modeling._block_mask_compile(torch.device("cpu")) is False
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert modeling._block_mask_compile(torch.device("cuda", 0)) is False

    monkeypatch.undo()
    captured = {}
    import torch.nn.attention.flex_attention as flex

    def fake_create(mask_mod, **kw):
        captured.update(kw)
        return "mask"

    compiled_calls = []

    def fake_compile(fn):
        compiled_calls.append(fn)
        return fn

    monkeypatch.setattr(flex, "create_block_mask", fake_create)
    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(modeling, "_COMPILED_CREATE_BLOCK_MASK", None)
    monkeypatch.setattr(modeling, "_block_mask_compile", lambda device: True)
    for _ in range(2):  # the deprecated _compile=True flag is not used, and the compiled wrapper is built once
        ctx = modeling._AttnForwardCtx(doc_ids=torch.zeros(1, 4, dtype=torch.long))
        assert ctx.block_mask() == "mask"
        assert "_compile" not in captured
    assert compiled_calls == [fake_create]


def test_audit_model43_dense_fallback_warns_once_for_long_sequences(monkeypatch, caplog):
    monkeypatch.setattr(modeling, "_DENSE_DOC_MASK_WARN_T", 8)
    monkeypatch.setattr(modeling, "_WARNED_DENSE_DOC_MASK", set())
    ctx = modeling._AttnForwardCtx(doc_ids=torch.zeros(1, 16, dtype=torch.long))
    with caplog.at_level(logging.WARNING, logger="orrery.modeling_orrery"):
        ctx.dense_mask()
        modeling._AttnForwardCtx(doc_ids=torch.zeros(1, 16, dtype=torch.long)).dense_mask()
    assert sum("dense SDPA fallback" in r.getMessage() for r in caplog.records) == 1


def test_audit_model108_fla_import_errors_are_kept_and_named(monkeypatch, caplog):
    assert isinstance(modeling._FLA_IMPORT_ERRORS, dict)
    monkeypatch.setattr(modeling, "_FLA_FLCE", None)
    monkeypatch.setitem(modeling._FLA_IMPORT_ERRORS, "FusedLinearCrossEntropyLoss", "ImportError: triton 3.x mismatch")
    with pytest.raises(RuntimeError, match="triton 3.x mismatch"):
        modeling.require_fla()
    monkeypatch.setattr(modeling, "_WARNED_FLA_FALLBACKS", set())
    monkeypatch.setattr(modeling, "_fused_ce_device", lambda flat_h: True)
    h = torch.randn(80, 8, requires_grad=True)
    w = torch.randn(32, 8)
    y = torch.randint(0, 32, (80,))
    with caplog.at_level(logging.WARNING, logger="orrery.modeling_orrery"):
        modeling._chunked_lm_loss(h, w, y)
        modeling._chunked_lm_loss(h, w, y)
    msgs = [r.getMessage() for r in caplog.records if "slow fallback" in r.getMessage()]
    assert len(msgs) == 1 and "triton 3.x mismatch" in msgs[0]


def test_audit_model108_no_warning_when_fla_ce_is_available_or_off_cuda(monkeypatch, caplog):
    monkeypatch.setattr(modeling, "_WARNED_FLA_FALLBACKS", set())
    h, w, y = torch.randn(80, 8, requires_grad=True), torch.randn(32, 8), torch.randint(0, 32, (80,))
    with caplog.at_level(logging.WARNING, logger="orrery.modeling_orrery"):
        modeling._chunked_lm_loss(h, w, y)  # CPU: the fused kernel is never used, so no warning
    assert not [r for r in caplog.records if "slow fallback" in r.getMessage()]


def _legacy_logsigmoid_checkpoint(tmp_path: Path) -> OrreryForCausalLM:
    cfg = tiny_cfg(deltanet_decay_mode="logsigmoid", trunk_layer_types=["deltanet", "gqa", "deltanet"])
    torch.manual_seed(2)
    model = OrreryForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    cfg_path = tmp_path / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw.pop("deltanet_decay_mode")  # what a checkpoint written before the field existed looks like
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    return model


def test_audit_model42_old_deltanet_checkpoint_without_decay_mode_is_refused(tmp_path):
    _legacy_logsigmoid_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="deltanet_decay_mode"):
        OrreryForCausalLM.from_pretrained(tmp_path)
    # loading it knowingly, or after fixing its config, works
    OrreryForCausalLM.from_pretrained(tmp_path, allow_deltanet_decay_mismatch=True)
    raw = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    raw["deltanet_decay_mode"] = "logsigmoid"
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    fixed, info = OrreryForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]


def test_audit_model42_matching_mamba2_checkpoint_loads_unchanged(tmp_path):
    torch.manual_seed(3)
    model = OrreryForCausalLM(tiny_cfg(trunk_layer_types=["deltanet", "gqa", "deltanet"])).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    loaded = OrreryForCausalLM.from_pretrained(tmp_path).eval()
    for (n1, p1), (_, p2) in zip(model.named_parameters(), loaded.named_parameters()):
        assert torch.equal(p1, p2), n1


def _doc_batch():
    return _ids(DOC_ROW)


def test_audit_model7u_batch_with_no_document_start_warns_once(caplog):
    model = _doc_model()
    no_bos = _ids([5, 6, 7, 8, 9, 10, 11, 12, 13])
    with caplog.at_level(logging.WARNING, logger="orrery.modeling_orrery"):
        with torch.no_grad():
            model(input_ids=no_bos)
            model(input_ids=no_bos)
    assert sum("no token in this batch equals config.bos_token_id" in r.getMessage() for r in caplog.records) == 1
    caplog.clear()
    healthy = _doc_model()
    with caplog.at_level(logging.WARNING, logger="orrery.modeling_orrery"):
        with torch.no_grad():
            healthy(input_ids=_doc_batch())
    assert not [r for r in caplog.records if "bos_token_id" in r.getMessage()]
    assert healthy.model._intra_doc_bos_seen is True


def test_audit_model20_23_packed_doc_mask_lets_validation_use_the_training_regime():
    model = _doc_model()
    row = _doc_batch()
    with torch.no_grad():
        train_logits = model(input_ids=row).logits
        model.eval()
        eval_default = model(input_ids=row).logits
        eval_packed = model(input_ids=row, packed_doc_mask=True).logits
        model.train()
        train_causal = model(input_ids=row, packed_doc_mask=False).logits
    assert (eval_default - train_logits).abs().max().item() > 1e-3  # default eval: cross-document context leaks in
    assert (eval_packed - train_logits).abs().max().item() < 1e-5
    assert torch.equal(train_causal, eval_default)


def test_audit_model20_23_packed_doc_mask_is_refused_without_the_config_or_with_a_cache():
    plain = OrreryForCausalLM(tiny_cfg()).eval()
    with pytest.raises(ValueError, match="intra_doc_mask=True"):
        plain(input_ids=_doc_batch(), packed_doc_mask=True)
    model = _doc_model().eval()
    with pytest.raises(ValueError, match="cache"):
        model(input_ids=_doc_batch(), packed_doc_mask=True, use_cache=True)


# ======================================================================================================================
# sparseloco.py
# ======================================================================================================================


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)
        self.out = torch.nn.Linear(8, 4)


def _url(host, port):
    return f"http://{host}:{port}"


def test_audit_sl76_push_streams_the_delta_and_commits_error_feedback_only_on_success(monkeypatch):
    torch.manual_seed(0)
    coord = sl.SparseLoCoCoordinator(_Toy(), outer_lr=1.0, outer_momentum=0.0)
    host, port = coord.start_http("127.0.0.1", 0)
    try:
        worker = sl.SparseLoCoWorker(_url(host, port), "w", density=0.5)
        local = _Toy()
        worker.pull(local)
        with torch.no_grad():
            for p in local.parameters():
                p.add_(0.1)
        seen = {}
        real_pack = sl.pack_sparse_delta

        def spy(delta, error_feedback, density=0.05, new_error_feedback=None):
            seen["type"] = type(delta)
            seen["old_ef"] = error_feedback
            seen["new_ef"] = new_error_feedback
            return real_pack(delta, error_feedback, density, new_error_feedback)

        monkeypatch.setattr(sl, "pack_sparse_delta", spy)
        rec = worker.push_and_pull(local, local_steps=1)
        assert rec["version"] == 1
        assert seen["type"] is not dict  # a generator: the whole-model fp32 delta dict is never built
        assert seen["new_ef"] is not seen["old_ef"] and worker.error_feedback is seen["new_ef"]
        assert set(worker.error_feedback) == set(worker.anchor)
    finally:
        coord.stop_http()


def test_audit_sl76_pack_accepts_a_mapping_and_an_iterator_alike():
    delta = {"a": torch.randn(4096), "b": torch.randn(16)}
    blob_map, _ = sl.pack_sparse_delta(delta, {}, density=0.1)
    ef_iter: dict[str, torch.Tensor] = {}
    blob_it, _ = sl.pack_sparse_delta(iter(delta.items()), {}, density=0.1, new_error_feedback=ef_iter)
    assert set(ef_iter) == {"a", "b"}
    template = {"a": torch.zeros(4096), "b": torch.zeros(16)}
    a = sl.unpack_sparse_delta(blob_map, template)
    b = sl.unpack_sparse_delta(blob_it, template)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_audit_sl76_weights_blob_is_built_once_per_version():
    coord = sl.SparseLoCoCoordinator(_Toy(), outer_lr=1.0, outer_momentum=0.0)
    v0, b0 = coord.serialize_weights()
    v0b, b0b = coord.serialize_weights()
    assert v0 == v0b == 0 and b0 is b0b  # concurrent pulls share one buffer
    template = {k: torch.zeros_like(v) for k, v in coord.weights.items()}
    blob = _blob_for(template)
    coord.apply_worker_delta("w", 0, 1, blob)
    v1, b1 = coord.serialize_weights()
    assert v1 == 1 and b1 is not b0


def _blob_for(template: dict[str, torch.Tensor], value: float = 0.5) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"{k}__dense": np.full(v.numel(), value, dtype=np.float16) for k, v in template.items()})
    return buf.getvalue()


def _raw_request(url, *, method="GET", data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def test_audit_sl94_push_refuses_browser_origin_and_wrong_content_type_even_without_a_secret():
    coord = sl.SparseLoCoCoordinator(_Toy(), outer_lr=1.0, outer_momentum=0.0)
    host, port = coord.start_http("127.0.0.1", 0)
    try:
        blob = _blob_for(coord.weights)
        url = _url(host, port) + "/push"
        octet = {"Content-Type": "application/octet-stream"}
        assert _raw_request(url, method="POST", data=blob, headers={"Content-Type": "text/plain"})[0] == 415
        assert _raw_request(url, method="POST", data=blob, headers={**octet, "Origin": "http://evil.example"})[0] == 403
        assert coord.version == 0
        assert _raw_request(url, method="POST", data=blob, headers=octet)[0] == 200
        assert coord.version == 1
    finally:
        coord.stop_http()


def test_audit_sl94_refused_push_drains_the_body_so_the_client_reads_the_reply():
    coord = sl.SparseLoCoCoordinator(_Toy(), outer_lr=1.0, outer_momentum=0.0)
    host, port = coord.start_http("127.0.0.1", 0, auth_token="s3cret")
    try:
        url = _url(host, port) + "/push"
        big = b"x" * (600 * 1024)  # several socket buffers: an undrained close would reset the connection
        for _ in range(3):
            assert _raw_request(url, method="POST", data=big, headers={"Content-Type": "application/octet-stream"})[0] == 403
            bad_type = {"Content-Type": "text/plain", "X-Orrery-Auth": "s3cret"}
            assert _raw_request(url, method="POST", data=big, headers=bad_type)[0] == 415
        assert coord.version == 0
    finally:
        coord.stop_http()


def test_audit_sl94_shared_secret_gates_push_and_weights_and_authenticates_the_pull():
    torch.manual_seed(0)
    coord = sl.SparseLoCoCoordinator(_Toy(), outer_lr=1.0, outer_momentum=0.0)
    host, port = coord.start_http("127.0.0.1", 0, auth_token="s3cret")
    try:
        base = _url(host, port)
        blob = _blob_for(coord.weights)
        octet = {"Content-Type": "application/octet-stream"}
        assert _raw_request(base + "/weights")[0] == 403
        assert _raw_request(base + "/weights", headers={"X-Orrery-Auth": "wrong"})[0] == 403
        assert _raw_request(base + "/push", method="POST", data=blob, headers=octet)[0] == 403
        assert _raw_request(base + "/push", method="POST", data=blob, headers={**octet, "X-Orrery-Auth": "nope"})[0] == 403
        assert coord.version == 0
        assert _raw_request(base + "/health")[0] == 200  # liveness probe stays open

        status, headers, body = _raw_request(base + "/weights", headers={"X-Orrery-Auth": "s3cret"})
        assert status == 200 and headers["X-Orrery-Weights-MAC"] == sl._weights_mac("s3cret", 0, body)

        worker = sl.SparseLoCoWorker(base, "w", density=0.5, auth_token="s3cret")
        local = _Toy()
        worker.pull(local)
        with torch.no_grad():
            for p in local.parameters():
                p.add_(0.1)
        assert worker.push_and_pull(local, local_steps=1)["version"] == 1

        stranger = sl.SparseLoCoWorker(base, "x", density=0.5, auth_token="other")
        with pytest.raises(urllib.error.HTTPError) as err:
            stranger.pull(_Toy())
        assert err.value.code == 403
        bare = sl.SparseLoCoWorker(base, "y", density=0.5, auth_token="")
        with pytest.raises(urllib.error.HTTPError):
            bare.pull(_Toy())
    finally:
        coord.stop_http()


def test_audit_sl94_worker_rejects_a_weights_body_with_a_bad_or_missing_mac():
    ok = sl._weights_mac("k", 3, b"payload")
    sl.SparseLoCoWorker._verify_weights_mac("k", 3, b"payload", ok)
    for bad in (None, ok[:-1] + ("0" if ok[-1] != "0" else "1"), sl._weights_mac("k", 4, b"payload"), sl._weights_mac("z", 3, b"payload")):
        with pytest.raises(ValueError, match="HMAC"):
            sl.SparseLoCoWorker._verify_weights_mac("k", 3, b"payload", bad)
    with pytest.raises(ValueError, match="HMAC"):
        sl.SparseLoCoWorker._verify_weights_mac("k", 3, b"tampered", ok)


def test_audit_sl94_secret_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv(sl.AUTH_ENV_VAR, "envsecret")
    assert sl.SparseLoCoWorker("http://x", "w").auth_token == "envsecret"
    assert sl.SparseLoCoWorker("http://x", "w", auth_token="explicit").auth_token == "explicit"
    monkeypatch.delenv(sl.AUTH_ENV_VAR)
    assert sl.SparseLoCoWorker("http://x", "w").auth_token is None
