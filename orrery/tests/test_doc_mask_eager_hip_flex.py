"""F143 (intra-doc masks built eagerly, outside checkpointed blocks) and the HIP flex operand path (F144: no change).

F143: with ``--compile-mode blocks --grad-checkpoint`` and the intra-doc flex path, the BlockMask used to be built
lazily inside the first checkpointed, compiled block, so the recompute took a different path from the forward
(CheckpointError on the 5070 Ti). ``prepare_ctx`` now builds every mask the layers read before any block runs. CPU has
no flex backward, so these tests check the placement directly (no mask is ever first built inside a block, and a
mutant without the eager build is caught), and run checkpointed + dynamo-compiled (aot_eager) blocks with the SDPA
intra-doc path end to end. Only a CUDA run can confirm the compiled-flex CheckpointError itself is gone.

HIP flex: q/k are cast to v's dtype (eager flex on ROCm rejects mixed operands). Under bf16 autocast this is the same
kernel NVIDIA runs, because flex_attention's own autocast rule casts q/k/v to bf16 first; these tests pin that the
HIP-flagged and plain model forwards are bitwise equal with a bf16 flex output, and that the ROCm self-check tests
that bf16 kernel.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.modeling_orrery as modeling  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    GroupedQueryAttention,
    OrreryForCausalLM,
    OrreryModel,
    _AttnForwardCtx,
    intra_doc_selfcheck,
    set_intra_doc_backend,
)

BOS = 1
IDS = torch.tensor(
    [[BOS, 5, 6, 7, 8, BOS, 9, 10, 11, 12, 13, BOS, 3, 4, 20, 21],
     [BOS, 30, 31, 32, BOS, 33, 34, 35, 36, 37, 38, 39, 40, BOS, 41, 42]]
)


def _model(**kw) -> OrreryForCausalLM:
    base = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_trunk_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, bos_token_id=BOS,
        intra_doc_mask=True, attn_value_residual=True,
    )
    base.update(kw)
    torch.manual_seed(0)
    return OrreryForCausalLM(OrreryConfig.minimal_pretrain_core(**base)).train()


# --- F143 ------------------------------------------------------------------------------------------------------------


class _MaskBuildRecorder:
    """Records every mask request: whether a block was running and whether the mask had to be built right then."""

    def __init__(self, monkeypatch, model: OrreryForCausalLM):
        self.events: list[tuple[str, bool, bool]] = []
        self.in_block = 0
        real_block, real_dense = _AttnForwardCtx.block_mask, _AttnForwardCtx.dense_mask
        rec = self

        def block_mask(ctx):
            rec.events.append(("block", rec.in_block > 0, ctx._block_mask is None))
            return real_block(ctx)

        def dense_mask(ctx):
            rec.events.append(("dense", rec.in_block > 0, ctx._dense is None))
            return real_dense(ctx)

        monkeypatch.setattr(_AttnForwardCtx, "block_mask", block_mask)
        monkeypatch.setattr(_AttnForwardCtx, "dense_mask", dense_mask)
        for block in model.model._stack_blocks():
            block.register_forward_pre_hook(lambda *_: setattr(rec, "in_block", rec.in_block + 1))
            block.register_forward_hook(lambda *_: setattr(rec, "in_block", rec.in_block - 1))

    def built_inside_a_block(self) -> list[tuple[str, bool, bool]]:
        return [e for e in self.events if e[1] and e[2]]


@pytest.mark.parametrize("backend,kind,grad", [("flex", "block", False), ("sdpa", "dense", True), ("auto", "dense", True)])
def test_prepare_ctx_builds_the_mask_before_any_block(monkeypatch, backend, kind, grad):
    model = _model()
    set_intra_doc_backend(model, backend)
    ctx = model.model.prepare_ctx(IDS)
    built = {"block": ctx.attn_ctx._block_mask is not None, "dense": ctx.attn_ctx._dense is not None}
    assert built == {"block": kind == "block", "dense": kind == "dense"}  # only the mask this device/backend reads

    rec = _MaskBuildRecorder(monkeypatch, model)
    with torch.set_grad_enabled(grad):
        out = model(input_ids=IDS, labels=IDS)
        if grad:
            out.loss.backward()
    used = [e for e in rec.events if e[0] == kind and e[1]]
    assert len(used) == 3  # every GQA layer read the mask ...
    assert rec.built_inside_a_block() == []  # ... and none had to build it


def test_mutant_without_eager_build_is_detected(monkeypatch):
    """Without the eager build the first block builds the mask (the F143 placement); the recorder must see it."""
    model = _model()
    set_intra_doc_backend(model, "sdpa")
    monkeypatch.setattr(OrreryModel, "_prebuild_doc_masks", lambda self, attn_ctx, device: None)
    rec = _MaskBuildRecorder(monkeypatch, model)
    model(input_ids=IDS, labels=IDS).loss.backward()
    assert rec.built_inside_a_block() == [("dense", True, True)]


def _ref_grads(model: OrreryForCausalLM) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    out = model(input_ids=IDS, labels=IDS)
    out.loss.backward()
    return out.loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters()}


def test_checkpointed_blocks_with_intra_doc_match_unchecked():
    model = _model()
    set_intra_doc_backend(model, "sdpa")
    ref_loss, ref = _ref_grads(model)
    model.model.gradient_checkpointing = True
    loss, got = _ref_grads(model)
    assert torch.equal(loss, ref_loss)
    for n, g in ref.items():
        assert float((got[n] - g).abs().max()) <= 1e-6 * float(g.abs().max()), n


def test_compiled_checkpointed_blocks_with_intra_doc_backward():
    """``--compile-mode blocks`` + ``--grad-checkpoint`` + intra-doc, with dynamo's aot_eager backend (no C++ compiler)
    and the SDPA intra-doc path (flex has no CPU backward)."""
    model = _model()
    set_intra_doc_backend(model, "sdpa")
    ref_loss, ref = _ref_grads(model)
    model.model.gradient_checkpointing = True
    trunk = model.model.trunk
    try:
        for i in range(len(trunk)):
            trunk[i] = torch.compile(trunk[i], dynamic=False, backend="aot_eager")
        loss, got = _ref_grads(model)
    finally:
        torch._dynamo.reset()
    got = {n.replace("._orig_mod", ""): g for n, g in got.items()}  # compiled blocks add an _orig_mod level
    assert set(got) == set(ref)
    assert float((loss - ref_loss).abs()) <= 1e-6 * float(ref_loss.abs())
    for n, g in ref.items():
        assert float((got[n] - g).abs().max()) <= 1e-6 * float(g.abs().max()), n


# --- HIP flex operands (F144) ----------------------------------------------------------------------------------------


class _FlexRecorder:
    def __init__(self, delegate: bool):
        self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.delegate = delegate

    def __call__(self, q, k, v, block_mask=None, enable_gqa=False):
        self.calls.append((q, k, v))
        if not self.delegate:
            return torch.zeros_like(q)
        from torch.nn.attention.flex_attention import flex_attention

        return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)


def _gqa_and_inputs():
    gqa = next(m for m in _model().modules() if isinstance(m, GroupedQueryAttention))
    gqa.intra_doc_backend = "flex"
    gen = torch.Generator().manual_seed(3)
    b, t = 2, 24
    q = torch.randn(b, 4, t, 8, generator=gen)
    k = torch.randn(b, 2, t, 8, generator=gen)
    v = torch.randn(b, 2, t, 8, generator=gen).bfloat16()
    doc = torch.zeros(b, t, dtype=torch.long)
    doc[:, 9:] = 1
    doc[1, 17:] = 2
    return gqa, q, k, v, _AttnForwardCtx(doc_ids=doc)


def test_non_hip_flex_operands_are_untouched(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    rec = _FlexRecorder(delegate=False)
    monkeypatch.setattr(modeling, "_get_flex_attention", lambda device_type: rec)
    gqa, q, k, v, ctx = _gqa_and_inputs()
    with torch.no_grad():
        gqa._doc_attention(q, k, v, ctx)
    (fq, fk, fv), = rec.calls
    assert fq is q and fk is k and fv is v  # the CUDA path hands flex the same tensors
    assert fv.dtype == torch.bfloat16


def _autocast_flex_forward(monkeypatch, hip: str | None):
    """Model forward under CPU bf16 autocast (the recipe's dtypes: fp32 q/k after the norms and RoPE, bf16 v), flex
    backend, with HIP flagged or not. Returns (loss, last hidden state, flex output dtypes)."""
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    from torch.nn.attention.flex_attention import flex_attention

    out_dtypes: list[torch.dtype] = []

    def recording_flex(q, k, v, block_mask=None, enable_gqa=False):
        out = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)
        out_dtypes.append(out.dtype)
        return out

    monkeypatch.setattr(modeling, "_get_flex_attention", lambda device_type: recording_flex)
    model = _model(num_trunk_layers=4)
    set_intra_doc_backend(model, "flex")
    ids = torch.randint(2, 64, (2, 32), generator=torch.Generator().manual_seed(3))
    ids[:, 0] = BOS
    ids[:, 11] = BOS
    ids[1, 20] = BOS
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(input_ids=ids, labels=ids).loss
        hidden = model.model(input_ids=ids).last_hidden_state
    return loss, hidden, out_dtypes


def test_hip_and_non_hip_autocast_flex_forward_are_bitwise_equal(monkeypatch):
    loss_n, hidden_n, dtypes_n = _autocast_flex_forward(monkeypatch, None)
    loss_h, hidden_h, dtypes_h = _autocast_flex_forward(monkeypatch, "7.0")
    # Both paths run the bf16 kernel: flex's autocast rule casts q/k/v to bf16 even when they arrive mixed.
    assert dtypes_n == dtypes_h == [torch.bfloat16] * 8  # 4 GQA layers x (loss forward + hidden forward)
    assert torch.isfinite(loss_n)
    assert torch.equal(loss_n, loss_h)
    assert torch.equal(hidden_n, hidden_h)


def test_hip_selfcheck_tests_the_bf16_training_kernel(monkeypatch):
    """The self-check runs outside autocast, so it must hand flex the bf16 operands autocast training ends up with."""
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    rec = _FlexRecorder(delegate=True)
    monkeypatch.setattr(modeling, "_get_flex_attention", lambda device_type: rec)
    info = intra_doc_selfcheck(4, 2, 16, "cpu", dtype=torch.bfloat16, seq_len=128, backward=False)
    (fq, fk, fv), = rec.calls
    assert (fq.dtype, fk.dtype, fv.dtype) == (torch.bfloat16,) * 3
    # bf16 rounding is visible (an fp32 kernel would be ~1e-7) and well inside the documented 2e-2 tolerance.
    assert info["ok"], info
    assert 1e-3 < info["max_rel_err"] < info["rel_tol"] / 4
