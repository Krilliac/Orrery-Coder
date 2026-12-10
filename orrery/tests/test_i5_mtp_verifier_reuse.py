"""I5 tests: MTP verifier correction/bonus token emission and steady-state hidden-state reuse.

All tests run on CPU with tiny configs (no GPU, no network).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.v3_core import generate_mtp_speculative, speculative_mtp_step  # noqa: E402


def _tiny_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=4,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        trunk_layer_types=["gqa"] * 4,
        use_loop_cond=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=0.0,
        use_chunked_ce=False,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        mtp_steps=1,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def _make_sensitive_model(cfg: OrreryConfig, seed: int = 7) -> OrreryForCausalLM:
    """Tiny model whose greedy continuation varies tokens and depends on full KV/recurrent context."""
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).eval()
    gen = torch.Generator().manual_seed(seed + 4)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2 and "mtp" not in name:
                p.add_(0.15 * torch.randn(p.shape, generator=gen))
    return model


def _greedy_reference(model: OrreryForCausalLM, prompt: torch.Tensor, new_tokens: int) -> torch.Tensor:
    ids = prompt.clone()
    with torch.no_grad():
        for _ in range(new_tokens):
            logits = model(input_ids=ids, use_cache=False).logits
            ids = torch.cat([ids, logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
    return ids


class _ScheduledOracleHead(nn.Module):
    """Deterministic MTP head that proposes a sequence of targets or aligns/mismatches against a reference."""

    def __init__(self, weight: torch.Tensor, targets: list[int]):
        super().__init__()
        self.weight = weight
        self.targets = list(targets)
        self.calls = 0

    def forward(self, h: torch.Tensor, next_embeds: torch.Tensor) -> torch.Tensor:
        idx = min(self.calls, len(self.targets) - 1)
        self.calls += 1
        target = self.targets[idx]
        row = self.weight[target].detach().to(h.dtype) * 10.0
        return row.view(1, 1, -1).expand(h.size(0), h.size(1), -1).contiguous()


class _ReferenceGuidedOracleHead(nn.Module):
    """Oracle head whose draft matches or mismatches the true greedy sequence according to a mode/pattern."""

    def __init__(self, weight: torch.Tensor, ref_tokens: list[int], prompt_len: int, pattern: list[bool]):
        super().__init__()
        self.weight = weight
        self.ref_tokens = ref_tokens
        self.prompt_len = prompt_len
        self.pattern = pattern
        self.pos = prompt_len
        self.step_idx = 0

    def forward(self, h: torch.Tensor, next_embeds: torch.Tensor) -> torch.Tensor:
        # Called when drafting the token at self.pos + 1 (after tok_cur at self.pos).
        want_accept = self.pattern[self.step_idx % len(self.pattern)]
        self.step_idx += 1
        true_draft_pos = self.pos + 1
        true_tok = self.ref_tokens[true_draft_pos] if true_draft_pos < len(self.ref_tokens) else 0
        vocab = self.weight.shape[0]
        target = true_tok if want_accept else (true_tok + 1) % vocab
        # Advance cursor: reject emits 1 new token (v_next), accept emits 2 (tok_draft + v_bonus).
        self.pos += 2 if want_accept else 1
        row = self.weight[target].detach().to(h.dtype) * 10.0
        return row.view(1, 1, -1).expand(h.size(0), h.size(1), -1).contiguous()


# ---------------------------------------------------------------------------------------------------------------
# 1. speculative_mtp_step(..., emit_verifier_tokens=True)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layer_types", [["gqa"] * 4, ["deltanet", "deltanet", "deltanet", "gqa"]])
@pytest.mark.parametrize("use_span_delta", [False, True])
def test_speculative_mtp_step_emits_correction_on_reject_and_bonus_on_accept(layer_types, use_span_delta):
    cfg = _tiny_cfg(trunk_layer_types=layer_types, use_span_delta=use_span_delta, use_delta_head=use_span_delta)
    model = _make_sensitive_model(cfg, seed=13)
    prompt = torch.randint(3, 120, (1, 9), generator=torch.Generator().manual_seed(13))
    ref = _greedy_reference(model, prompt, 6)
    p_len = prompt.shape[1]

    # Case A: Forced rejection -> emits [tok1, v2] (2 new tokens), cache covers p_len + 1
    wrong_tok2 = (int(ref[0, p_len + 1].item()) + 1) % cfg.vocab_size
    model.mtp_heads[0] = _ScheduledOracleHead(model.lm_head.weight, [wrong_tok2])
    out_rej, acc_rej, cache_rej = speculative_mtp_step(
        model, prompt, None, return_cache=True, emit_verifier_tokens=True
    )
    assert acc_rej == 0
    assert out_rej.shape[1] == p_len + 2
    assert torch.equal(out_rej, ref[:, : p_len + 2])
    assert cache_rej.get_seq_length() == p_len + 1

    # Continue from cache_rej with forced acceptance -> emits [tok1, tok2_draft, v3] (3 new tokens)
    true_tok_after_next = int(ref[0, p_len + 3].item())
    model.mtp_heads[0] = _ScheduledOracleHead(model.lm_head.weight, [true_tok_after_next])
    out_acc, acc_acc, cache_acc = speculative_mtp_step(
        model, out_rej, cache_rej, return_cache=True, emit_verifier_tokens=True
    )
    assert acc_acc == 1
    assert out_acc.shape[1] == p_len + 5
    assert torch.equal(out_acc, ref[:, : p_len + 5])
    assert cache_acc.get_seq_length() == p_len + 4


def _distinct_prompt(model: OrreryForCausalLM, length: int = 8, min_unique: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    for s in range(100):
        prompt = torch.randint(3, 120, (1, length), generator=torch.Generator().manual_seed(s))
        ref = _greedy_reference(model, prompt, min_unique + 2)
        gen_toks = ref[0, length : length + min_unique].tolist()
        if len(set(gen_toks)) == min_unique:
            return prompt, ref
    raise AssertionError("failed to find prompt with distinct greedy continuation")


def test_speculative_mtp_step_respects_max_new_tokens_and_eos():
    cfg = _tiny_cfg()
    model = _make_sensitive_model(cfg, seed=19)
    prompt, ref = _distinct_prompt(model, length=8, min_unique=4)
    p_len = prompt.shape[1]
    true_tok1 = int(ref[0, p_len].item())
    true_tok2 = int(ref[0, p_len + 1].item())
    assert true_tok1 != true_tok2

    # Budget = 1 stops at tok1 without running extra tokens
    model.mtp_heads[0] = _ScheduledOracleHead(model.lm_head.weight, [true_tok2])
    out1, acc1, c1 = speculative_mtp_step(
        model, prompt, None, return_cache=True, emit_verifier_tokens=True, max_new_tokens=1
    )
    assert out1.shape[1] == p_len + 1 and acc1 == 0 and c1.get_seq_length() == p_len
    assert torch.equal(out1, ref[:, : p_len + 1])

    # Budget = 2 on accept caps bonus token v3 cleanly and keeps cache == next_ids.shape[1] - 1
    model.mtp_heads[0] = _ScheduledOracleHead(model.lm_head.weight, [true_tok2])
    out2, acc2, c2 = speculative_mtp_step(
        model, prompt, None, return_cache=True, emit_verifier_tokens=True, max_new_tokens=2
    )
    assert out2.shape[1] == p_len + 2 and acc2 == 1 and c2.get_seq_length() == p_len + 1
    assert torch.equal(out2, ref[:, : p_len + 2])

    # EOS on tok2_draft stops before v3
    model.mtp_heads[0] = _ScheduledOracleHead(model.lm_head.weight, [true_tok2])
    out_eos2, acc_eos2, c_eos2 = speculative_mtp_step(
        model, prompt, None, return_cache=True, emit_verifier_tokens=True, eos_token_id=true_tok2
    )
    assert out_eos2.shape[1] == p_len + 2 and acc_eos2 == 1 and c_eos2.get_seq_length() == p_len + 1

    # EOS on tok1 stops immediately at tok1
    model.mtp_heads[0] = _ScheduledOracleHead(model.lm_head.weight, [true_tok2])
    out_eos1, acc_eos1, c_eos1 = speculative_mtp_step(
        model, prompt, None, return_cache=True, emit_verifier_tokens=True, eos_token_id=true_tok1
    )
    assert out_eos1.shape[1] == p_len + 1 and acc_eos1 == 0 and c_eos1.get_seq_length() == p_len


# ---------------------------------------------------------------------------------------------------------------
# 2. generate_mtp_speculative: hidden-state reuse + exact parity + fewer forwards
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layer_types", [["gqa"] * 4, ["deltanet", "deltanet", "deltanet", "gqa"]])
@pytest.mark.parametrize("pattern", [[True], [False], [True, False, True, False]])
def test_generate_mtp_speculative_matches_hf_greedy_across_accept_reject(layer_types, pattern):
    cfg = _tiny_cfg(trunk_layer_types=layer_types)
    model = _make_sensitive_model(cfg, seed=23)
    prompt = torch.randint(3, 120, (1, 9), generator=torch.Generator().manual_seed(23))
    n_new = 15
    hf_ref = model.generate(prompt, max_new_tokens=n_new, do_sample=False, use_cache=True)
    ref_list = hf_ref[0].tolist()
    assert len(set(ref_list[prompt.shape[1] :])) >= 5

    model.mtp_heads[0] = _ReferenceGuidedOracleHead(model.lm_head.weight, ref_list, prompt.shape[1], pattern)

    calls = 0
    orig_model_fwd = model.model.forward

    def _spy_model_fwd(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_model_fwd(*args, **kwargs)

    model.model.forward = _spy_model_fwd  # type: ignore[method-assign]
    try:
        got, stats = generate_mtp_speculative(model, prompt, max_new_tokens=n_new, return_stats=True)
    finally:
        model.model.forward = orig_model_fwd  # type: ignore[method-assign]

    assert torch.equal(got, hf_ref)
    assert stats["generated_tokens"] == n_new
    assert stats["target_forwards"] == calls
    if any(pattern):
        assert stats["accepted"] > 0
        assert stats["target_forwards"] < n_new, stats
        assert stats["tokens_per_forward"] > 1.0
    else:
        assert stats["accepted"] == 0 and stats["rejected"] > 0
        if layer_types == ["gqa"] * 4:
            # Pure GQA croppable cache: steady-state hidden-state reuse does at most 1 forward per generated token!
            assert stats["target_forwards"] == n_new, stats


def test_generate_mtp_speculative_with_span_delta_and_real_mtp_head():
    cfg = _tiny_cfg(use_span_delta=True, use_delta_head=True)
    model = _make_sensitive_model(cfg, seed=31)
    # Also perturb mtp_heads so it produces real non-zero predictions.
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for p in model.mtp_heads.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=gen))
    prompt = torch.randint(3, 120, (1, 10), generator=torch.Generator().manual_seed(31))
    hf_ref = model.generate(prompt, max_new_tokens=12, do_sample=False, use_cache=True)

    got, stats = generate_mtp_speculative(model, prompt, max_new_tokens=12, return_stats=True)
    assert torch.equal(got, hf_ref)
    assert stats["generated_tokens"] == 12


@pytest.mark.parametrize("stop_offset", [0, 1, 2, 3, 4])
def test_generate_mtp_speculative_eos_termination_at_every_phase(stop_offset):
    cfg = _tiny_cfg()
    model = _make_sensitive_model(cfg, seed=41)
    prompt, full = _distinct_prompt(model, length=8, min_unique=6)
    p_len = prompt.shape[1]
    eos_tok = int(full[0, p_len + stop_offset].item())

    # Alternate accept and reject so stop_offset hits prefill (0), accept draft (1), accept bonus (2), reject (3).
    model.mtp_heads[0] = _ReferenceGuidedOracleHead(model.lm_head.weight, full[0].tolist(), p_len, [True, False])
    got, stats = generate_mtp_speculative(model, prompt, max_new_tokens=12, eos_token_id=eos_tok, return_stats=True)
    expected = full[:, : p_len + stop_offset + 1]
    assert torch.equal(got, expected)
    assert stats["generated_tokens"] == stop_offset + 1


def test_generate_mtp_speculative_handles_zero_budget_and_no_mtp_heads():
    cfg = _tiny_cfg(mtp_steps=0)
    model = _make_sensitive_model(cfg, seed=55)
    prompt = torch.randint(3, 120, (1, 7), generator=torch.Generator().manual_seed(55))
    empty, stats0 = generate_mtp_speculative(model, prompt, max_new_tokens=0, return_stats=True)
    assert torch.equal(empty, prompt) and stats0["generated_tokens"] == 0 and stats0["target_forwards"] == 0

    hf_ref = model.generate(prompt, max_new_tokens=6, do_sample=False, use_cache=True)
    got, stats = generate_mtp_speculative(model, prompt, max_new_tokens=6, return_stats=True)
    assert torch.equal(got, hf_ref) and stats["generated_tokens"] == 6 and stats["target_forwards"] == 6


def test_speculative_mtp_step_rejects_batch_gt_1():
    cfg = _tiny_cfg()
    model = _make_sensitive_model(cfg, seed=61)
    bad_prefix = torch.randint(3, 120, (2, 8))
    with pytest.raises(ValueError, match="requires shape"):
        speculative_mtp_step(model, bad_prefix, None, eos_token_id=2)
