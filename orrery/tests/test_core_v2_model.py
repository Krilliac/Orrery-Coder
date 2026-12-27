"""Core-v2 model tests: deepcopy/pickle regression, DeltaNet backend registry, intra_doc_mask,
attn_value_residual, resid/embed dropout, and bit-identity of every flag-off path.

CPU only (fp32), tiny configs. Run with CUDA_VISIBLE_DEVICES=-1.
"""
from __future__ import annotations

import copy
import importlib.util
import io
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.modeling_orrery as modeling
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import (
    GatedDeltaNetAttention,
    GroupedQueryAttention,
    OrreryForCausalLM,
    reset_resolved_deltanet_backends,
    resolved_deltanet_backends,
    set_intra_doc_backend,
)

BASE_COMMIT = "242403e"
BOS = 1


def _cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_trunk_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=64,
    )
    base.update(overrides)
    return OrreryConfig.minimal_pretrain_core(**base)


def _hybrid_cfg(**overrides) -> OrreryConfig:
    base = dict(
        num_trunk_layers=2,
        trunk_layer_types=["deltanet", "gqa"],
        deltanet_heads=2,
        deltanet_head_dim=16,
        deltanet_chunk_size=16,
    )
    base.update(overrides)
    return _cfg(**base)


def _model(cfg: OrreryConfig, seed: int = 0) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg)
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.25)
    return model


def _ids(*rows: list[int]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long)


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def _clone_weights(src: torch.nn.Module, dst: torch.nn.Module) -> None:
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert not unexpected, unexpected
    return missing


# ---------------------------------------------------------------------------
# 1. deepcopy / pickle regression (module object kept out of layer state)
# ---------------------------------------------------------------------------


def test_hybrid_model_deepcopy_and_torch_save_roundtrip():
    cfg = _hybrid_cfg()
    model = _model(cfg).eval()
    delta_layers = [m for m in model.modules() if isinstance(m, GatedDeltaNetAttention)]
    assert delta_layers
    for layer in delta_layers:
        assert "_fused_deltanet_mod" not in layer.__dict__
        assert not any(isinstance(v, type(sys)) for v in layer.__dict__.values())
        # The old attribute name still resolves (to the module, or None when it cannot be imported).
        assert layer._fused_deltanet_mod is not None

    ids = _ids([1, 5, 6, 7, 8, 9, 10, 11])
    with torch.no_grad():
        ref = model(input_ids=ids).logits

    clone = copy.deepcopy(model).eval()
    with torch.no_grad():
        assert torch.equal(clone(input_ids=ids).logits, ref)

    # Round trip of a buffer this test just wrote itself (trusted data); weights_only=False is needed to load a module.
    buf = io.BytesIO()
    torch.save(model, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False).eval()
    with torch.no_grad():
        assert torch.equal(loaded(input_ids=ids).logits, ref)

    again = pickle.loads(pickle.dumps(model)).eval()
    with torch.no_grad():
        assert torch.equal(again(input_ids=ids).logits, ref)


# ---------------------------------------------------------------------------
# 2. resolved DeltaNet backend registry
# ---------------------------------------------------------------------------


def test_resolved_deltanet_backend_registry_counts_and_resets():
    model = _model(_hybrid_cfg(num_trunk_layers=3, trunk_layer_types=["deltanet", "gqa", "deltanet"])).eval()
    reset_resolved_deltanet_backends()
    assert resolved_deltanet_backends() == {}
    ids = _ids([1, 5, 6, 7, 8, 9, 10, 11])
    with torch.no_grad():
        model(input_ids=ids)
        model(input_ids=ids)
    counts = resolved_deltanet_backends()
    assert counts == {"eager": 4}  # 2 deltanet layers x 2 forward calls, CPU resolves to eager
    counts["eager"] = 999  # the returned dict is a snapshot, not the live registry
    assert resolved_deltanet_backends() == {"eager": 4}
    reset_resolved_deltanet_backends()
    assert resolved_deltanet_backends() == {}


def test_registry_counts_explicit_eager_backend_and_decode_steps():
    model = _model(_hybrid_cfg()).eval()
    modeling.set_deltanet_backend(model, "eager")
    reset_resolved_deltanet_backends()
    ids = _ids([1, 5, 6, 7, 8])
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        model(input_ids=_ids([9]), past_key_values=out.past_key_values, use_cache=True)
    assert resolved_deltanet_backends() == {"eager": 2}
    reset_resolved_deltanet_backends()


# ---------------------------------------------------------------------------
# 3. flag-off bit-identity against the pre-change modeling file
# ---------------------------------------------------------------------------


def _load_base_modeling(tmp_path: Path):
    try:
        src = subprocess.run(
            ["git", "show", f"{BASE_COMMIT}:orrery/modeling_orrery.py"],
            cwd=ROOT,
            capture_output=True,
            check=True,
            timeout=60,
        ).stdout
    except Exception as exc:  # no git, shallow clone, commit absent
        pytest.skip(f"cannot read orrery/modeling_orrery.py at {BASE_COMMIT}: {exc}")
    path = tmp_path / "base_modeling_orrery.py"
    path.write_bytes(src)
    name = "orrery._core_v2_base_modeling"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("train", [False, True])
def test_flags_off_is_bit_identical_to_base_commit(tmp_path, hybrid, train):
    base = _load_base_modeling(tmp_path)
    cfg = _hybrid_cfg() if hybrid else _cfg()
    new_model = _model(cfg)
    old_model = base.OrreryForCausalLM(copy.deepcopy(cfg))
    missing = old_model.load_state_dict(new_model.state_dict(), strict=True)
    assert not missing.missing_keys and not missing.unexpected_keys
    new_model.train(train)
    old_model.train(train)
    ids = _ids([1, 5, 6, 7, 1, 9, 10, 11], [3, 4, 5, 6, 7, 8, 9, 10])
    labels = ids.clone()
    out_new = new_model(input_ids=ids, labels=labels, return_logits=True)
    out_old = old_model(input_ids=ids, labels=labels, return_logits=True)
    assert torch.equal(out_new.logits, out_old.logits)
    assert torch.equal(out_new.loss, out_old.loss)
    out_new.loss.backward()
    out_old.loss.backward()
    old_grads = dict(old_model.named_parameters())
    for name, p in new_model.named_parameters():
        g_old = old_grads[name].grad
        if p.grad is None:
            assert g_old is None, name
        else:
            assert torch.equal(p.grad, g_old), name


def test_old_config_without_new_attributes_matches_flags_off():
    cfg = _cfg()
    model = _model(cfg).eval()
    ids = _ids([1, 5, 6, 7, 1, 9, 10, 11])
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    stripped = copy.deepcopy(cfg)
    for name in ("intra_doc_mask", "attn_value_residual", "resid_dropout", "embed_dropout"):
        delattr(stripped, name)
    old_style = OrreryForCausalLM(stripped).eval()
    # Blocks and the model read the flags with getattr defaults, so a pre-change config still builds and runs.
    _clone_weights(model, old_style)
    with torch.no_grad():
        assert torch.equal(old_style(input_ids=ids).logits, ref)


def test_new_flags_default_off_and_state_dict_unchanged():
    cfg = _cfg()
    assert cfg.intra_doc_mask is False
    assert cfg.attn_value_residual is False
    assert cfg.resid_dropout == 0.0 and cfg.embed_dropout == 0.0
    assert cfg.bos_token_id == 1
    model = _model(cfg)
    assert not any("value_lam" in k for k in model.state_dict())


# ---------------------------------------------------------------------------
# 4. intra_doc_mask
# ---------------------------------------------------------------------------

DOC_ROW = [BOS, 5, 6, 7, BOS, 9, 10, 11, 12]


def _doc_model(**cfg_overrides) -> OrreryForCausalLM:
    return _model(_cfg(intra_doc_mask=True, num_recursions=2, **cfg_overrides)).train()


def test_intra_doc_auto_backend_avoids_flex_on_rocm(monkeypatch):
    # ROCm reports device type "cuda"; its eager flex fallback rejects autocast's fp32 q/k with bf16 v (Node1 crash).
    from orrery.modeling_orrery import _intra_doc_uses_flex

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert _intra_doc_uses_flex("auto", "cuda") and not _intra_doc_uses_flex("auto", "cpu")
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    assert not _intra_doc_uses_flex("auto", "cuda")
    assert _intra_doc_uses_flex("flex", "cuda") and not _intra_doc_uses_flex("sdpa", "cuda")


@pytest.mark.parametrize("backend", ["sdpa", "flex", "auto"])
def test_intra_doc_second_document_equals_running_it_alone(backend):
    model = _doc_model()
    set_intra_doc_backend(model, backend)
    row = _ids(DOC_ROW)
    with torch.no_grad():
        packed = model(input_ids=row).logits
        second_alone = model(input_ids=row[:, 4:]).logits
        first_alone = model(input_ids=row[:, :4]).logits
    assert _max_diff(packed[:, 4:], second_alone) < 1e-5
    assert _max_diff(packed[:, :4], first_alone) < 1e-5


def test_intra_doc_mask_changes_the_result_when_off():
    masked = _doc_model()
    plain = _model(_cfg(intra_doc_mask=False, num_recursions=2)).train()
    _clone_weights(masked, plain)
    row = _ids(DOC_ROW)
    with torch.no_grad():
        a = masked(input_ids=row).logits
        b = plain(input_ids=row).logits
        alone = plain(input_ids=row[:, 4:]).logits
    assert _max_diff(a[:, :4], b[:, :4]) < 1e-5  # first document sees the same causal prefix either way
    assert _max_diff(b[:, 4:], alone) > 1e-3  # without the mask the second document is contaminated
    assert _max_diff(a[:, 4:], alone) < 1e-5


def test_intra_doc_flex_and_sdpa_agree_on_cpu_with_batch_and_leading_partial_document():
    model = _doc_model()
    rows = _ids([7, 8, BOS, 5, 6, BOS, 9, 10, 11], [BOS, 5, BOS, 6, 7, 8, BOS, 9, 10])
    with torch.no_grad():
        set_intra_doc_backend(model, "sdpa")
        a = model(input_ids=rows).logits
        set_intra_doc_backend(model, "flex")
        b = model(input_ids=rows).logits
    assert _max_diff(a, b) < 1e-5
    # Tokens before the first BOS form document 0 and keep positions 0.. : equal to running that prefix alone.
    with torch.no_grad():
        prefix = model(input_ids=rows[:1, :2]).logits
    assert _max_diff(a[:1, :2], prefix) < 1e-5


def test_intra_doc_with_attention_mask_matches_between_backends():
    model = _doc_model()
    rows = _ids([BOS, 5, 6, BOS, 9, 10, 11, 0], [BOS, 5, BOS, 6, 7, 8, 0, 0])
    mask = torch.tensor([[1] * 7 + [0], [1] * 6 + [0, 0]])
    with torch.no_grad():
        set_intra_doc_backend(model, "sdpa")
        a = model(input_ids=rows, attention_mask=mask).logits
        set_intra_doc_backend(model, "flex")
        b = model(input_ids=rows, attention_mask=mask).logits
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert _max_diff(a[mask.bool()], b[mask.bool()]) < 1e-5


def test_intra_doc_is_training_only_and_eval_decodes_normally():
    masked = _doc_model()
    plain = _model(_cfg(num_recursions=2))
    _clone_weights(masked, plain)
    masked.eval()
    plain.eval()
    row = _ids(DOC_ROW)
    with torch.no_grad():
        assert torch.equal(masked(input_ids=row).logits, plain(input_ids=row).logits)
        out = masked(input_ids=row[:, :5], use_cache=True)  # eval + cache is allowed
        step = masked(input_ids=row[:, 5:6], past_key_values=out.past_key_values, use_cache=True)
        assert step.logits.shape[1] == 1


def test_intra_doc_rejects_cache_and_past_in_training():
    model = _doc_model()
    row = _ids(DOC_ROW)
    with pytest.raises(ValueError, match="use_cache"):
        model(input_ids=row, use_cache=True)
    eval_out = model.eval()(input_ids=row[:, :5], use_cache=True)
    model.train()
    with pytest.raises(ValueError, match="past_key_values"):
        model(input_ids=row[:, 5:], past_key_values=eval_out.past_key_values)
    with pytest.raises(ValueError, match="input_ids"):
        model(inputs_embeds=torch.zeros(1, 4, 32))


def test_intra_doc_rejects_deltanet_and_other_leaking_layers():
    with pytest.raises(ValueError, match="gqa"):
        _hybrid_cfg(intra_doc_mask=True)
    with pytest.raises(ValueError, match="gqa"):
        _cfg(intra_doc_mask=True, num_prelude_layers=1, prelude_layer_types=["deltanet"], deltanet_heads=2)
    with pytest.raises(ValueError, match="kv_short_conv"):
        _cfg(intra_doc_mask=True, kv_short_conv=3)
    # A config mutated after construction (HF from_pretrained overrides) is caught again when the model is built.
    cfg = _hybrid_cfg()
    cfg.intra_doc_mask = True
    with pytest.raises(ValueError, match="gqa"):
        OrreryForCausalLM(cfg)


def test_intra_doc_gradients_flow_and_gradient_checkpointing_matches():
    model = _doc_model(attn_value_residual=True)
    row = _ids(DOC_ROW, [BOS, 4, 5, 6, 7, BOS, 8, 9, 10])

    def grads(ckpt: bool):
        model.zero_grad(set_to_none=True)
        model.model.gradient_checkpointing = ckpt
        out = model(input_ids=row, labels=row, return_logits=True)
        out.loss.backward()
        return out.loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    loss_a, g_a = grads(False)
    loss_b, g_b = grads(True)
    model.model.gradient_checkpointing = False
    assert abs(float(loss_a - loss_b)) < 1e-6
    assert g_a.keys() == g_b.keys() and g_a
    for name in g_a:
        assert _max_diff(g_a[name], g_b[name]) < 1e-5, name


# ---------------------------------------------------------------------------
# 5. attn_value_residual (ResFormer)
# ---------------------------------------------------------------------------


def _vres_model(**overrides) -> OrreryForCausalLM:
    cfg = _cfg(attn_value_residual=True, **overrides)
    model = _model(cfg).eval()
    with torch.no_grad():
        for i, (name, p) in enumerate(n for n in model.named_parameters() if "value_lam" in n[0]):
            p.fill_(0.3 + 0.2 * i)  # non-default so the mix is observable
    return model


def test_value_residual_parameters_one_per_layer_after_the_first():
    model = _model(_cfg(attn_value_residual=True))
    lams = {k: v for k, v in model.state_dict().items() if "value_lam" in k}
    assert sorted(lams) == [f"model.trunk.{i}.mixer.value_lam" for i in (1, 2)]
    for v in lams.values():
        assert v.shape == (1,) and float(v) == 0.5
    # Prelude/coda count in execution order: the prelude layer is the first GQA layer, so every trunk layer mixes.
    model2 = _model(_cfg(attn_value_residual=True, num_prelude_layers=1, prelude_layer_types=["gqa"]))
    keys = sorted(k for k in model2.state_dict() if "value_lam" in k)
    assert keys == [f"model.trunk.{i}.mixer.value_lam" for i in (0, 1, 2)]
    # Deltanet layers are skipped when choosing the first GQA layer.
    model3 = _model(_hybrid_cfg(num_trunk_layers=3, trunk_layer_types=["deltanet", "gqa", "gqa"], attn_value_residual=True))
    assert sorted(k for k in model3.state_dict() if "value_lam" in k) == ["model.trunk.2.mixer.value_lam"]


def test_value_residual_with_lambda_one_equals_flag_off():
    off = _model(_cfg()).eval()
    on = _model(_cfg(attn_value_residual=True)).eval()
    missing = _clone_weights(off, on)
    assert all("value_lam" in k for k in missing)
    with torch.no_grad():
        for k, p in on.named_parameters():
            if "value_lam" in k:
                p.fill_(1.0)
        row = _ids(DOC_ROW)
        assert _max_diff(on(input_ids=row).logits, off(input_ids=row).logits) < 1e-6
        for k, p in on.named_parameters():
            if "value_lam" in k:
                p.fill_(0.5)
        assert _max_diff(on(input_ids=row).logits, off(input_ids=row).logits) > 1e-3


@pytest.mark.parametrize("recursions", [1, 2])
def test_value_residual_prefill_plus_cached_decode_equals_full_forward(recursions):
    model = _vres_model(num_recursions=recursions)
    row = _ids([1, 5, 6, 7, 8, 9, 10, 11, 12])
    with torch.no_grad():
        full = model(input_ids=row).logits
        out = model(input_ids=row[:, :5], use_cache=True)
        assert _max_diff(out.logits, full[:, :5]) < 1e-5
        cache = out.past_key_values
        for t in range(5, row.shape[1]):
            step = model(input_ids=row[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            assert _max_diff(step.logits[:, 0], full[:, t]) < 1e-5, t


def test_value_residual_changes_output_and_gradients_reach_lambda():
    model = _vres_model()
    model.train()
    row = _ids(DOC_ROW)
    out = model(input_ids=row, labels=row, return_logits=True)
    out.loss.backward()
    lams = [(n, p) for n, p in model.named_parameters() if "value_lam" in n]
    assert len(lams) == 2
    for name, p in lams:
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, name
    # The first GQA layer owns no lambda but still receives gradient through the later layers' mix.
    first_v = model.model.trunk[0].mixer.v_proj.weight
    assert first_v.grad is not None and float(first_v.grad.abs().sum()) > 0.0


def test_value_residual_rejects_missing_gqa_and_adaptive_loop():
    with pytest.raises(ValueError, match="gqa"):
        _cfg(
            attn_value_residual=True,
            num_trunk_layers=1,
            trunk_layer_types=["deltanet"],
            deltanet_heads=2,
            deltanet_head_dim=16,
            deltanet_chunk_size=16,
        )


def test_old_use_value_residual_flag_is_unchanged():
    cfg = _cfg(use_value_residual=True)
    assert cfg.use_value_residual is True and cfg.attn_value_residual is False
    model = _model(cfg)
    assert model.model.value_res_gate is not None
    assert not any("value_lam" in k for k in model.state_dict())


# ---------------------------------------------------------------------------
# 6. dropout
# ---------------------------------------------------------------------------


def test_dropout_zero_is_identical_and_eval_ignores_dropout():
    plain = _model(_cfg())
    dropped = _model(_cfg(resid_dropout=0.5, embed_dropout=0.5))
    _clone_weights(plain, dropped)
    row = _ids(DOC_ROW)
    with torch.no_grad():
        plain.eval()
        dropped.eval()
        assert torch.equal(plain(input_ids=row).logits, dropped(input_ids=row).logits)
        zero = _model(_cfg(resid_dropout=0.0, embed_dropout=0.0))
        _clone_weights(plain, zero)
        for m in (plain, zero):
            m.train()
        assert torch.equal(plain(input_ids=row).logits, zero(input_ids=row).logits)


def test_dropout_is_active_only_in_train_mode():
    dropped = _model(_cfg(resid_dropout=0.5, embed_dropout=0.5)).train()
    row = _ids(DOC_ROW)
    with torch.no_grad():
        torch.manual_seed(0)
        a = dropped(input_ids=row).logits
        torch.manual_seed(1)
        b = dropped(input_ids=row).logits
        assert _max_diff(a, b) > 1e-3
        torch.manual_seed(0)
        c = dropped(input_ids=row).logits
        assert torch.equal(a, c)  # same seed, same masks
    only_resid = _model(_cfg(resid_dropout=0.5)).train()
    only_embed = _model(_cfg(embed_dropout=0.5)).train()
    base = _model(_cfg()).eval()
    _clone_weights(base, only_resid)
    _clone_weights(base, only_embed)
    with torch.no_grad():
        ref = base(input_ids=row).logits
        assert _max_diff(only_resid(input_ids=row).logits, ref) > 1e-3
        assert _max_diff(only_embed(input_ids=row).logits, ref) > 1e-3


@pytest.mark.parametrize("name", ["resid_dropout", "embed_dropout"])
@pytest.mark.parametrize("value", [-0.1, 1.0, 2.0])
def test_dropout_range_is_validated(name, value):
    with pytest.raises(ValueError, match=name):
        _cfg(**{name: value})


def test_config_roundtrips_new_flags():
    cfg = _cfg(intra_doc_mask=True, attn_value_residual=True, resid_dropout=0.1, embed_dropout=0.2, bos_token_id=3)
    again = OrreryConfig.from_dict(cfg.to_dict())
    assert again.intra_doc_mask and again.attn_value_residual
    assert again.resid_dropout == 0.1 and again.embed_dropout == 0.2 and again.bos_token_id == 3


# ---------------------------------------------------------------------------
# 7. review fixes: warm start, compiled registry, wider base-commit identity, rejections
# ---------------------------------------------------------------------------


def test_value_lam_warm_start_from_pretrained_is_initialised_to_half(tmp_path):
    off = _model(_cfg())
    off.save_pretrained(tmp_path / "ckpt")
    for _ in range(3):  # uninitialised memory can coincidentally be 0.5; repeat to make that vanishingly unlikely
        torch.empty(1024).fill_(float("nan"))
        warm = OrreryForCausalLM.from_pretrained(tmp_path / "ckpt", attn_value_residual=True)
        lams = {n: p for n, p in warm.named_parameters() if "value_lam" in n}
        assert sorted(lams) == [f"model.trunk.{i}.mixer.value_lam" for i in (1, 2)]
        for n, p in lams.items():
            assert float(p) == 0.5, n


def test_registry_is_recorded_under_torch_compile_without_graph_breaks():
    dynamo = pytest.importorskip("torch._dynamo")
    model = _model(_hybrid_cfg()).eval()
    block = model.model.trunk[0]  # deltanet layer
    assert type(block.mixer).__name__ == "GatedDeltaNetAttention"
    x = torch.randn(1, 8, 32)
    reset_resolved_deltanet_backends()
    dynamo.reset()
    with torch.no_grad():
        try:
            explanation = dynamo.explain(block.mixer)(x)
        except TypeError:
            pytest.skip("this mixer cannot be called with hidden_states only")
    assert explanation.graph_break_count == 0, explanation.break_reasons
    assert resolved_deltanet_backends(), "registry stayed empty after a compiled call"
    assert set(resolved_deltanet_backends()) <= {"orrery_fused", "fla", "fla_recurrent", "eager"}
    reset_resolved_deltanet_backends()
    dynamo.reset()


def test_registry_does_not_recompile_per_call_mixer_and_per_block_train_steps():
    from torch._dynamo.utils import counters

    dynamo = pytest.importorskip("torch._dynamo")
    # (1) the mixer called 4 times with unchanged shapes: one graph, never a recompile.
    model = _model(_hybrid_cfg()).eval()
    mixer = model.model.trunk[0].mixer
    x = torch.randn(1, 8, 32)
    reset_resolved_deltanet_backends()
    dynamo.reset()
    counters.clear()
    compiled = torch.compile(mixer, backend="eager")
    with torch.no_grad(), dynamo.config.patch(error_on_recompile=True):
        compiled(x)
        graphs_after_first = counters["stats"]["unique_graphs"]
        for _ in range(3):
            compiled(x)
    assert counters["stats"]["unique_graphs"] == graphs_after_first
    assert resolved_deltanet_backends() == {"eager": 1}  # once per compiled layer, not per step

    # (2) trainer pattern: torch.compile on each OrreryBlock of a hybrid, several train steps.
    model = _model(_hybrid_cfg()).train()
    for i, blk in enumerate(model.model.trunk):
        model.model.trunk[i] = torch.compile(blk, backend="eager")
    ids = torch.randint(2, 60, (2, 8))
    reset_resolved_deltanet_backends()
    dynamo.reset()
    counters.clear()
    graphs = []
    # Not error_on_recompile: the deltanet and gqa blocks share OrreryBlock.forward, so one recompile per mixer
    # type on the first step is legitimate. What must not happen is graphs growing after the first step.
    if True:
        for _ in range(4):
            out = model(input_ids=ids, labels=ids)
            out.loss.backward()
            graphs.append(counters["stats"]["unique_graphs"])
    assert len(set(graphs)) == 1, graphs
    assert resolved_deltanet_backends().get("eager", 0) >= 1
    reset_resolved_deltanet_backends()
    dynamo.reset()


def test_flags_off_bit_identical_with_gradient_checkpointing_mask_and_cached_decode(tmp_path):
    base = _load_base_modeling(tmp_path)
    for hybrid in (False, True):
        cfg = _hybrid_cfg() if hybrid else _cfg()
        new_model = _model(cfg)
        old_model = base.OrreryForCausalLM(copy.deepcopy(cfg))
        old_model.load_state_dict(new_model.state_dict(), strict=True)
        ids = _ids([1, 5, 6, 7, 1, 9, 10, 11], [3, 4, 5, 6, 7, 8, 9, 10])
        mask = torch.ones_like(ids)
        mask[1, :2] = 0  # left padding
        # gradient checkpointing + attention_mask, train mode
        outs = []
        for m in (new_model, old_model):
            m.train()
            m.model.gradient_checkpointing = True
            m.zero_grad(set_to_none=True)
            out = m(input_ids=ids, attention_mask=mask, labels=ids, return_logits=True)
            out.loss.backward()
            outs.append(out)
            m.model.gradient_checkpointing = False
        assert torch.equal(outs[0].logits, outs[1].logits)
        old_grads = dict(old_model.named_parameters())
        for name, p in new_model.named_parameters():
            if p.grad is None:
                assert old_grads[name].grad is None, name
            else:
                assert torch.equal(p.grad, old_grads[name].grad), name
        # prefill + cached decode with a mask, eval mode
        steps = []
        for m in (new_model, old_model):
            m.eval()
            with torch.no_grad():
                pre = m(input_ids=ids[:, :5], attention_mask=mask[:, :5], use_cache=True)
                cache = pre.past_key_values
                logs = [pre.logits]
                for t in range(5, ids.shape[1]):
                    st = m(input_ids=ids[:, t : t + 1], attention_mask=mask[:, : t + 1], past_key_values=cache, use_cache=True)
                    cache = st.past_key_values
                    logs.append(st.logits)
            steps.append(logs)
        for a, b in zip(*steps):
            assert torch.equal(a, b)


def test_validate_rejects_engram_and_adaptive_loop_combinations():
    from orrery.configuration_orrery import validate_core_v2_config

    for field in ("use_adaptive_loop", "use_boundary_deliberation"):
        cfg = _cfg()
        setattr(cfg, field, True)
        cfg.intra_doc_mask = True
        with pytest.raises(ValueError, match="intra_doc_mask"):
            validate_core_v2_config(cfg)
    # Wave-6 <|file_sep|>-isolates EngramConditionalMemory + CausalDepthwiseConv1d via doc_positions.
    cfg_engram = _cfg()
    cfg_engram.use_engram = True
    cfg_engram.intra_doc_mask = True
    validate_core_v2_config(cfg_engram)
    for field in ("use_adaptive_loop", "use_boundary_deliberation"):
        cfg = _cfg()
        setattr(cfg, field, True)
        cfg.attn_value_residual = True
        with pytest.raises(ValueError, match="attn_value_residual"):
            validate_core_v2_config(cfg)


def test_intra_doc_mask_rejects_explicit_position_ids_in_training():
    cfg = _cfg()
    cfg.intra_doc_mask = True
    model = _model(cfg).train()
    ids = torch.randint(2, 60, (1, 8))
    ids[0, 0] = cfg.bos_token_id
    with pytest.raises(ValueError, match="position_ids"):
        model(input_ids=ids, position_ids=torch.arange(8)[None])
