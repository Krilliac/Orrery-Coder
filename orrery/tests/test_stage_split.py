"""Pipeline seams of OrreryModel / OrreryForCausalLM (lane M, PIPELINE-1B-2GPU-DESIGN-2026-12-07 sections 4.2-4.4, 4.8).

``forward`` is ``prepare_ctx -> embed -> run_blocks -> head_loss``. These tests run the seams the way a pipeline would
("T1-lite" at the model level, CPU, fp32): each chunk is a separate stage with its own context rebuilt from
``input_ids`` alone, every boundary tensor (hidden state, the attn_value_residual ``v_first`` stream) is detached and
re-attached as a leaf, and the backward runs chunk by chunk in reverse with the boundary gradients routed by hand.
Loss and every parameter gradient must match ``forward`` to 1e-6 relative; mutants that drop ``v_first`` or its
gradient must fail.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM, OrreryForwardCtx, OrreryStageOutput  # noqa: E402

BOS = 1
REL = 1e-6


def _tiny_c1(**kw) -> OrreryConfig:
    """C1 recipe features at toy size: GQA (4 q heads / 2 kv), intra-doc mask, value residual, tied embeddings."""
    base = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_trunk_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, bos_token_id=BOS,
        intra_doc_mask=True, attn_value_residual=True,
    )
    base.update(kw)
    return OrreryConfig.minimal_pretrain_core(**base)


def _c1_62m(**kw) -> OrreryConfig:
    """``zero-core-62m-gqa`` exactly as train_lm builds it (16L d=512 8h/2kv, vocab 32,768, tied) + the C1 flags."""
    from orrery.train_lm import PRESETS

    cfg = dict(PRESETS["zero-core-62m-gqa"])
    cfg.update(vocab_size=32768, bos_token_id=BOS, intra_doc_mask=True, attn_value_residual=True)
    cfg.update(kw)
    return OrreryConfig(**cfg)


def _build(cfg: OrreryConfig, seed: int = 0) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).train()
    assert model.lm_head.weight is model.model.embed_tokens.weight  # tied: one parameter, two stages use it
    return model


def _packed_ids(vocab: int, batch: int, seq: int, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, vocab, (batch, seq), generator=gen)
    ids[:, 0] = BOS
    for b in range(batch):  # several documents per row, boundaries differing per row
        for cut in (seq // 5 + 3 * b, seq // 2 - b, (4 * seq) // 5 + 2 * b):
            ids[b, cut] = BOS
    return ids


def _grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _uses_aux(model: OrreryForCausalLM) -> bool:
    return model.config.num_experts > 1 and model.model.router_requires_grad()


def _reference(model: OrreryForCausalLM, ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    return out.loss.detach().clone(), _grads(model)


def _produces_v_first(model: OrreryForCausalLM, start: int, end: int) -> bool:
    stack = model.model._stack_blocks()
    return any(b.layer_type == "gqa" and b.mixer.vres_role == "first" for b in stack[start:end])


def _pipeline(
    model: OrreryForCausalLM,
    ids: torch.Tensor,
    ranges: list[tuple[int, int]],
    *,
    mutant: str | None = None,
    checkpoint_chunks: set[int] = frozenset(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run ``ranges`` as separate stages over the seams; returns (loss, grads).

    Each stage calls prepare_ctx itself (the context crosses no boundary; only ``input_ids`` does). The first stage
    embeds; each later stage starts from a detached copy of the previous hidden state, and every stage after the
    producer of ``v_first`` gets a detached copy of it. Backward: the head, then each chunk in reverse order with
    the downstream gradients of its outputs. MoE aux: each chunk seeds its own ``aux_sum / total aux_layers``.
    Mutants: "drop_v_first" (not sent), "zero_v_first" (wrong value sent), "no_v_grad" (its gradient not sent back).
    """
    inner = model.model
    model.zero_grad(set_to_none=True)
    chunks: list[dict] = []
    v_src: torch.Tensor | None = None
    for c, (start, end) in enumerate(ranges):
        ctx = inner.prepare_ctx(ids)
        x_leaf = None
        if c == 0:
            x = inner.embed(ctx)
        else:
            x = x_leaf = chunks[-1]["out"].hidden.detach().requires_grad_(True)
        v_leaf = None
        if v_src is not None and mutant != "drop_v_first":
            v = torch.zeros_like(v_src) if mutant == "zero_v_first" else v_src.detach()
            v_leaf = v.requires_grad_(True)
        layers = set(range(start, end)) if c in checkpoint_chunks else set()
        out = inner.run_blocks(x, ctx, (start, end), v_first=v_leaf, checkpoint_layers=layers)
        assert isinstance(out, OrreryStageOutput)
        produced = _produces_v_first(model, start, end)
        if produced:
            v_src = out.v_first
        chunks.append(dict(x_leaf=x_leaf, v_leaf=v_leaf, out=out, produced=produced))

    aux_total_layers = sum(ch["out"].aux_layers for ch in chunks)
    use_aux = _uses_aux(model)

    def aux_seed(ch) -> torch.Tensor | None:
        if not use_aux or ch["out"].aux_sum is None:
            return None
        return ch["out"].aux_sum / aux_total_layers

    head = model.head_loss(chunks[-1]["out"].hidden, ids, input_ids=ids, aux_loss=None)
    last_aux = aux_seed(chunks[-1])
    total = head.loss if last_aux is None else head.loss + last_aux
    total.backward()
    loss = total.detach().clone()

    v_grads: list[torch.Tensor] = []
    for c in reversed(range(len(chunks))):
        ch = chunks[c]
        if c != len(chunks) - 1:
            tensors = [ch["out"].hidden]
            grads = [chunks[c + 1]["x_leaf"].grad]
            if ch["produced"] and v_grads and mutant != "no_v_grad":
                tensors.append(ch["out"].v_first)
                grads.append(torch.stack(v_grads).sum(0))
            seed = aux_seed(ch)
            if seed is not None:
                tensors.append(seed)
                grads.append(torch.ones_like(seed))
                loss = loss + seed.detach()
            torch.autograd.backward(tensors, grads)
        if ch["v_leaf"] is not None and ch["v_leaf"].grad is not None:
            v_grads.append(ch["v_leaf"].grad)
    return loss, _grads(model)


def _parity(ref, got) -> tuple[float, float, str]:
    """(relative loss error, worst per-parameter max|dg| / max|g_ref|, that parameter's name)."""
    (ref_loss, ref_grads), (loss, grads) = ref, got
    assert set(ref_grads) == set(grads), set(ref_grads) ^ set(grads)
    loss_rel = float((loss - ref_loss).abs() / ref_loss.abs())
    worst, worst_name = 0.0, ""
    for name, g in ref_grads.items():
        err = float((grads[name] - g).abs().max() / g.abs().max().clamp_min(1e-30))
        if err > worst:
            worst, worst_name = err, name
    return loss_rel, worst, worst_name


def _assert_reference_is_not_vacuous(model: OrreryForCausalLM, grads: dict[str, torch.Tensor]) -> None:
    names = {n for n, _ in model.named_parameters()}
    assert set(grads) == names, names - set(grads)
    zero = [n for n, g in grads.items() if not bool(g.abs().max() > 0)]
    assert not zero, zero
    # The value-residual mixing weights of later layers and the first layer's V projection carry v_first gradient.
    assert any(n.endswith("mixer.value_lam") for n in grads)


# --- parity ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ranges",
    [
        [(0, 1), (1, 3), (3, 4)],  # V layout: A1 = layer 0 (produces v_first), B, A2
        [(0, 2), (2, 4)],
        [(0, 1), (1, 2), (2, 3), (3, 4)],
    ],
)
def test_tiny_c1_seams_match_forward(ranges):
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    ref = _reference(model, ids)
    _assert_reference_is_not_vacuous(model, ref[1])
    loss_rel, worst, name = _parity(ref, _pipeline(model, ids, ranges))
    assert loss_rel <= REL and worst <= REL, (loss_rel, worst, name)


def test_62m_shaped_c1_v_layout_matches_forward():
    model = _build(_c1_62m())
    assert len(model.model.trunk) == 16 and model.config.num_key_value_heads == 2
    ids = _packed_ids(32768, batch=2, seq=96)
    ref = _reference(model, ids)
    _assert_reference_is_not_vacuous(model, ref[1])
    loss_rel, worst, name = _parity(ref, _pipeline(model, ids, [(0, 2), (2, 9), (9, 16)]))
    print(f"62m-shaped V layout: loss rel {loss_rel:.3g}, worst grad rel {worst:.3g} ({name})")
    assert loss_rel <= REL and worst <= REL, (loss_rel, worst, name)


def test_seams_with_z_loss_and_mtp_match_forward():
    model = _build(_tiny_c1(mtp_steps=2))
    model.z_loss_coef = 1e-3
    ids = _packed_ids(64, batch=2, seq=24)
    ref = _reference(model, ids)
    loss_rel, worst, name = _parity(ref, _pipeline(model, ids, [(0, 1), (1, 3), (3, 4)]))
    assert loss_rel <= REL and worst <= REL, (loss_rel, worst, name)


def test_seams_with_moe_aux_seeded_per_chunk_match_forward():
    # minimal_pretrain_core sets router_aux_loss_coef=0.0; a real coefficient makes the aux term (and its
    # per-chunk seeding) carry gradient.
    model = _build(_tiny_c1(num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.01))
    ids = _packed_ids(64, batch=2, seq=24)
    with torch.no_grad():
        assert float(model(input_ids=ids, labels=ids).aux_loss) > 0.0
    assert model.model.router_requires_grad()
    ref = _reference(model, ids)
    loss_rel, worst, name = _parity(ref, _pipeline(model, ids, [(0, 1), (1, 3), (3, 4)]))
    assert loss_rel <= REL and worst <= REL, (loss_rel, worst, name)


def test_checkpointed_middle_stage_matches_unchecked_forward():
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    ref = _reference(model, ids)
    model.model.gradient_checkpointing = True
    got = _pipeline(model, ids, [(0, 1), (1, 3), (3, 4)], checkpoint_chunks={1})
    loss_rel, worst, name = _parity(ref, got)
    assert loss_rel <= REL and worst <= REL, (loss_rel, worst, name)


# --- mutants: the parity check must catch a missing v_first ------------------------------------------------------------


def test_mutant_v_first_not_sent_fails():
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    with pytest.raises(RuntimeError, match="mixing GQA layer ran before the first GQA layer"):
        _pipeline(model, ids, [(0, 1), (1, 3), (3, 4)], mutant="drop_v_first")


def test_mutant_v_first_gradient_not_sent_back_fails():
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    ref = _reference(model, ids)
    loss_rel, worst, name = _parity(ref, _pipeline(model, ids, [(0, 1), (1, 3), (3, 4)], mutant="no_v_grad"))
    assert loss_rel <= REL  # the forward is still right ...
    assert worst > 1e-3, (worst, name)  # ... but the producer's parameters miss B's and A2's dL/dv_first


def test_mutant_wrong_v_first_value_fails():
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    ref = _reference(model, ids)
    loss_rel, worst, _ = _parity(ref, _pipeline(model, ids, [(0, 1), (1, 3), (3, 4)], mutant="zero_v_first"))
    assert loss_rel > 1e-4 and worst > 1e-3


# --- forward is the composition of the seams --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg_fn",
    [
        lambda: _tiny_c1(mtp_steps=1),
        lambda: _tiny_c1(num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.01, use_chunked_ce=False),
        lambda: _tiny_c1(num_recursions=2, attn_value_residual=False),  # non-linear stack: whole-stack path
    ],
)
def test_forward_is_bitwise_the_seam_composition(cfg_fn):
    model = _build(cfg_fn())
    model.z_loss_coef = 1e-3
    ids = _packed_ids(64, batch=2, seq=24)
    ref_loss, ref_grads = _reference(model, ids)
    model.zero_grad(set_to_none=True)
    inner = model.model
    ctx = inner.prepare_ctx(ids)
    assert isinstance(ctx, OrreryForwardCtx)
    stage = inner.run_blocks(inner.embed(ctx), ctx)
    aux = stage.aux_sum / stage.aux_layers if stage.aux_sum is not None else None
    out = model.head_loss(stage.hidden, ids, input_ids=ids, aux_loss=aux)
    out.loss.backward()
    assert torch.equal(out.loss.detach(), ref_loss)
    grads = _grads(model)
    assert set(grads) == set(ref_grads)
    assert all(torch.equal(grads[n], ref_grads[n]) for n in ref_grads)


def test_boundary_tensors_under_bf16_autocast():
    """Doc section 4.3: x crosses as fp32 (fp32 embedding + bf16 branch outputs), v_first as bf16 [B, kv, T, hd]."""
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    inner = model.model
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ctx = inner.prepare_ctx(ids)
        out = inner.run_blocks(inner.embed(ctx), ctx, (0, 1))
    assert out.hidden.dtype == torch.float32 and out.hidden.shape == (2, 24, 32)
    assert out.v_first.dtype == torch.bfloat16 and out.v_first.shape == (2, 2, 24, 8)
    # A transposed view of v_proj's output: a transport must send .contiguous() (same bytes).
    assert not out.v_first.is_contiguous()
    assert ctx.cos.dtype == torch.float32 and ctx.doc_positions is not None


def test_stage_context_is_rebuilt_from_input_ids_alone():
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    a, b = model.model.prepare_ctx(ids), model.model.prepare_ctx(ids.clone())
    assert torch.equal(a.cos, b.cos) and torch.equal(a.sin, b.sin)
    assert torch.equal(a.doc_positions, b.doc_positions) and torch.equal(a.attn_ctx.doc_ids, b.attn_ctx.doc_ids)
    assert torch.equal(a.attn_ctx.dense_mask(), b.attn_ctx.dense_mask())


def test_stage_without_the_embedding_builds_the_same_context():
    """A middle stage need not hold the embedding: device and RoPE dtype can be given explicitly."""
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    inner = model.model
    ref_ctx = inner.prepare_ctx(ids)
    x_mid = inner.run_blocks(inner.embed(ref_ctx), ref_ctx, (0, 1))
    ref_out = inner.run_blocks(x_mid.hidden.detach(), ref_ctx, (1, 3), v_first=x_mid.v_first.detach())
    inner.embed_tokens = torch.nn.Embedding(64, 32, device="meta")  # what a pruned stage might leave behind
    ctx = inner.prepare_ctx(ids, device="cpu", rope_dtype=torch.float32)
    assert ctx.device == torch.device("cpu")
    assert torch.equal(ctx.cos, ref_ctx.cos) and torch.equal(ctx.sin, ref_ctx.sin)
    out = inner.run_blocks(x_mid.hidden.detach(), ctx, (1, 3), v_first=x_mid.v_first.detach())
    assert torch.equal(out.hidden, ref_out.hidden)


# --- refusals --------------------------------------------------------------------------------------------------------


def _blocker_cfg(**kw) -> OrreryConfig:
    """Plain (no intra-doc) tiny config, so the delta-core features below are allowed."""
    base = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_prelude_layers=0, num_trunk_layers=4,
        num_coda_layers=0, num_recursions=1, max_recursions=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, trunk_layer_types=["gqa"] * 4, use_loop_cond=False, logit_softcap=0.0,
        max_position_embeddings=64, bos_token_id=BOS,
    )
    base.update(kw)
    return OrreryConfig(**base)


@pytest.mark.parametrize(
    "overrides,blocker",
    [
        (dict(num_recursions=2), "num_recursions=2"),
        (dict(use_adaptive_loop=True, adaptive_loop_range=(1, 3), adaptive_max_passes=2, adaptive_msg_rank=16),
         "adaptive_loop"),
        (dict(use_pkm_memory=True, pkm_subkeys=16, pkm_top_k=4, pkm_dim=32), "use_pkm_memory"),
        (dict(use_loop_cond=True), "use_loop_cond"),
        (dict(use_mor_gating=True), "use_mor_gating"),
        (dict(use_value_residual=True), "use_value_residual"),
        (dict(unet_skips=True), "unet_skips"),
        (dict(resid_dropout=0.1), "resid_dropout=0.1"),
    ],
)
def test_partial_range_refused_for_every_split_blocker(overrides, blocker):
    torch.manual_seed(0)
    model = OrreryForCausalLM(_blocker_cfg(**overrides)).train()
    assert model.model.split_blockers() == [blocker]  # each feature is detected on its own
    ids = _packed_ids(64, batch=1, seq=16)
    ctx = model.model.prepare_ctx(ids)
    x = model.model.embed(ctx)
    with pytest.raises(ValueError, match="linear layer stack"):
        model.model.run_blocks(x, ctx, (0, 2))
    assert model.model.run_blocks(x, ctx).hidden.shape == x.shape  # the whole stack always runs
    assert model.model.run_blocks(x, ctx, (0, 4)).hidden.shape == x.shape


def test_linear_stack_has_no_blockers():
    assert _build(_tiny_c1()).model.split_blockers() == []
    torch.manual_seed(0)
    assert OrreryForCausalLM(_blocker_cfg(embed_dropout=0.1)).model.split_blockers() == []  # embed dropout: stage 1


def test_device_override_needs_an_explicit_rope_dtype():
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=1, seq=16)
    with pytest.raises(ValueError, match="explicit rope_dtype"):
        model.model.prepare_ctx(ids, device="cpu")


def test_bad_arguments_refused():
    model = _build(_tiny_c1(attn_value_residual=False))
    ids = _packed_ids(64, batch=1, seq=16)
    ctx = model.model.prepare_ctx(ids)
    x = model.model.embed(ctx)
    with pytest.raises(ValueError, match="not within"):
        model.model.run_blocks(x, ctx, (2, 9))
    with pytest.raises(ValueError, match="no attn_value_residual"):
        model.model.run_blocks(x, ctx, (1, 2), v_first=torch.zeros(1, 2, 16, 8))
    model.delta_head = torch.nn.Identity()
    with pytest.raises(ValueError, match="head_loss does not cover"):
        model.head_loss(x, ids)


# --- selective checkpointing -------------------------------------------------------------------------------------------


def _count_checkpoints(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = torch.utils.checkpoint.checkpoint

    def counting(fn, *args, **kwargs):
        calls.append(1)
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counting)
    return calls


def test_selective_checkpoint_layers(monkeypatch):
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    ref_loss, ref_grads = _reference(model, ids)
    calls = _count_checkpoints(monkeypatch)
    model.model.gradient_checkpointing = True
    for layers, expect in (({1, 3}, 2), (None, 4), (set(), 0)):
        model.model.set_checkpoint_layers(layers)
        calls.clear()
        loss, grads = _reference(model, ids)
        assert len(calls) == expect, (layers, len(calls))
        assert torch.equal(loss, ref_loss)
        assert all(torch.allclose(grads[n], ref_grads[n], rtol=0, atol=REL * float(ref_grads[n].abs().max()))
                   for n in ref_grads)
    with pytest.raises(ValueError, match="out of range"):
        model.model.set_checkpoint_layers({4})
    # The run_blocks override wins over the model attribute for that call.
    model.model.set_checkpoint_layers(None)
    calls.clear()
    ctx = model.model.prepare_ctx(ids)
    model.model.run_blocks(model.model.embed(ctx), ctx, (0, 4), checkpoint_layers={2})
    assert len(calls) == 1


def test_checkpoint_skip_layers(monkeypatch):
    """Lane O's ``--grad-checkpoint-every`` seam: skipped blocks run without checkpoint(); loss/grads identical."""
    model = _build(_tiny_c1())
    ids = _packed_ids(64, batch=2, seq=24)
    model.model.gradient_checkpointing = True
    assert model.model.checkpoint_skip_layers == frozenset()  # default: unchanged behaviour
    calls = _count_checkpoints(monkeypatch)
    results = {}
    for skip, expect in ((set(), 4), ({1}, 3), ({0, 1, 2, 3}, 0)):
        model.model.set_checkpoint_skip_layers(skip)
        calls.clear()
        results[frozenset(skip)] = _reference(model, ids)
        assert len(calls) == expect, (skip, len(calls))
    (ref_loss, ref_grads), *others = results.values()
    for loss, grads in others:
        assert torch.equal(loss, ref_loss)
        assert set(grads) == set(ref_grads)
        assert all(torch.equal(grads[n], ref_grads[n]) for n in ref_grads)
    # The skip set wins over checkpoint_layers.
    model.model.set_checkpoint_layers({1, 2})
    model.model.set_checkpoint_skip_layers({1})
    calls.clear()
    _reference(model, ids)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="out of range"):
        model.model.set_checkpoint_skip_layers({4})
