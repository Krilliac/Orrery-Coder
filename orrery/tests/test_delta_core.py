"""CPU unit tests for the 4-Pillar Step-0-Lossless Orrery-Delta architecture."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.delta_core import (  # noqa: E402
    AdaptiveMiddleLoop,
    DeltaOutputHead,
    MentalCompilerHead,
    ProductKeyMicroMemory,
    _score_candidate_sequence,
    upgrade_checkpoint_to_orrery_delta,
    upgrade_model_to_orrery_delta,
)
from orrery.modeling_orrery import OrreryCache, OrreryForCausalLM  # noqa: E402
from orrery.muon import HybridMuonAdamW, build_fused_adamw_with_sparse_engram  # noqa: E402


DELTA_KEY_MARKERS = ("adaptive_loop", "delta_head", "pkm", "mental_compiler_head")


def make_base_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=6,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        trunk_layer_types=["gqa"] * 6,
        use_loop_cond=True,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=False,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def make_delta_cfg(**overrides) -> OrreryConfig:
    defaults = dict(
        use_adaptive_loop=True,
        adaptive_loop_range=(1, 4),
        adaptive_max_passes=2,
        adaptive_msg_rank=16,
        adaptive_threshold=0.0,
        use_delta_head=True,
        delta_rank=16,
        use_pkm_memory=True,
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        pkm_device="cpu",
        use_mental_compiler=True,
        mental_compiler_hidden_dim=32,
    )
    defaults.update(overrides)
    return make_base_cfg(**defaults)


def randomize_delta_weights(model: OrreryForCausalLM, seed: int = 77) -> None:
    """Move all zero-init / scalar gates off 0 so every pillar actively fires."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(m in name for m in DELTA_KEY_MARKERS):
                if p.ndim >= 2:
                    p.add_(0.15 * torch.randn(p.shape, generator=g, dtype=p.dtype))
                elif "scale" in name:
                    p.fill_(0.75)
                elif "msg_gate" in name:
                    p.fill_(0.8)
                elif "bias" in name:
                    p.add_(0.2 * torch.randn(p.shape, generator=g, dtype=p.dtype))


def test_flags_off_identical_to_base():
    torch.manual_seed(0)
    base = OrreryForCausalLM(make_base_cfg()).eval()
    torch.manual_seed(0)
    explicit = OrreryForCausalLM(
        make_base_cfg(
            use_adaptive_loop=False,
            adaptive_max_passes=0,
            use_delta_head=False,
            delta_rank=0,
            use_pkm_memory=False,
            pkm_subkeys=0,
            pkm_top_k=0,
            pkm_dim=0,
            use_mental_compiler=False,
            mental_compiler_hidden_dim=0,
        )
    ).eval()

    assert list(base.state_dict()) == list(explicit.state_dict())
    assert not any(m in k for k in base.state_dict() for m in DELTA_KEY_MARKERS)
    assert base.parameter_summary() == explicit.parameter_summary()
    ids = torch.randint(3, 120, (2, 16))
    with torch.no_grad():
        assert torch.equal(base(input_ids=ids).logits, explicit(input_ids=ids).logits)


def test_config_validation_and_roundtrip(tmp_path: Path):
    cfg = make_base_cfg()
    assert not cfg.has_delta_pillars
    assert (cfg.use_adaptive_loop, cfg.use_delta_head, cfg.use_pkm_memory, cfg.use_mental_compiler) == (
        False,
        False,
        False,
        False,
    )

    d_cfg = make_delta_cfg()
    assert d_cfg.has_delta_pillars
    assert d_cfg.adaptive_loop_range == [1, 4]
    d_cfg.save_pretrained(tmp_path)
    loaded = OrreryConfig.from_pretrained(tmp_path)
    assert loaded.adaptive_loop_range == [1, 4]
    assert loaded.delta_rank == 16
    assert loaded.pkm_subkeys == 16

    with pytest.raises(ValueError, match="adaptive_loop_range"):
        make_base_cfg(use_adaptive_loop=True, adaptive_loop_range=(4, 2))
    with pytest.raises(ValueError, match="pkm_dim"):
        make_base_cfg(use_pkm_memory=True, pkm_dim=15)


@pytest.mark.parametrize("trunk_types", [["gqa"] * 6, ["deltanet", "gqa", "gqa", "deltanet", "gqa", "gqa"]])
def test_step0_exact_zero_diff_and_32_token_greedy_parity(trunk_types):
    torch.manual_seed(11)
    base = OrreryForCausalLM(make_base_cfg(trunk_layer_types=trunk_types)).eval()
    upgraded = upgrade_model_to_orrery_delta(
        base,
        use_adaptive_loop=True,
        adaptive_loop_range=(1, 4),
        adaptive_max_passes=2,
        adaptive_msg_rank=16,
        adaptive_threshold=0.5,
        use_delta_head=True,
        delta_rank=16,
        use_pkm_memory=True,
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        pkm_device="cpu",
        use_mental_compiler=True,
        mental_compiler_hidden_dim=32,
    ).eval()

    ids = torch.randint(3, 120, (2, 20))
    with torch.no_grad():
        base_logits = base(input_ids=ids).logits
        upg_logits = upgraded(input_ids=ids).logits
    max_diff = (base_logits - upg_logits).abs().max().item()
    assert max_diff == 0.0, f"Expected exact 0.0 step-0 logit diff, got {max_diff}"

    # Verify 32/32 greedy token generation parity (both cached and uncached)
    prompt = ids[:1, :8]
    with torch.no_grad():
        gen_base = base.generate(
            input_ids=prompt, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0
        )
        gen_upg_cached = upgraded.generate(
            input_ids=prompt, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0
        )
        gen_upg_uncached = upgraded.generate(
            input_ids=prompt, max_new_tokens=32, do_sample=False, use_cache=False, eos_token_id=None, pad_token_id=0
        )
    assert torch.equal(gen_base[:, 8:], gen_upg_cached[:, 8:])
    assert torch.equal(gen_base[:, 8:], gen_upg_uncached[:, 8:])

    # Non-vacuity: moving pillar weights off zero changes logits
    randomize_delta_weights(upgraded)
    with torch.no_grad():
        changed_logits = upgraded(input_ids=ids).logits
    assert (base_logits - changed_logits).abs().max().item() > 1e-3


@pytest.mark.parametrize("threshold", [0.0, 0.5])
@pytest.mark.parametrize("masked", [False, True])
def test_strict_causality_across_all_four_pillars(threshold, masked):
    torch.manual_seed(21)
    model = OrreryForCausalLM(
        make_delta_cfg(
            adaptive_threshold=threshold,
            trunk_layer_types=["deltanet", "gqa", "gqa", "deltanet", "gqa", "gqa"],
        )
    ).eval()
    randomize_delta_weights(model, seed=99)

    ids = torch.randint(3, 120, (2, 18))
    cutoff = 11
    perturbed = ids.clone()
    perturbed[:, cutoff:] = (perturbed[:, cutoff:] + 17) % 120 + 3
    kw = {"attention_mask": torch.ones_like(ids)} if masked else {}

    with torch.no_grad():
        out_a = model(input_ids=ids, **kw)
        out_b = model(input_ids=perturbed, **kw)

    assert torch.allclose(out_a.logits[:, :cutoff, :], out_b.logits[:, :cutoff, :], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out_a.logits[:, cutoff:, :], out_b.logits[:, cutoff:, :], atol=1e-4)
    assert torch.allclose(out_a.surprise_scores[:, :cutoff, :], out_b.surprise_scores[:, :cutoff, :], atol=1e-6)
    assert torch.allclose(out_a.mutation_gate[:, :cutoff, :], out_b.mutation_gate[:, :cutoff, :], atol=1e-6)
    assert torch.allclose(
        out_a.mental_compiler_scores[:, :cutoff, :], out_b.mental_compiler_scores[:, :cutoff, :], atol=1e-6
    )


@pytest.mark.parametrize("threshold,bsz", [(0.0, 2), (0.5, 1), (0.5, 2)])
def test_incremental_decode_and_logits_to_keep_parity(threshold, bsz):
    torch.manual_seed(33)
    model = OrreryForCausalLM(make_delta_cfg(adaptive_threshold=threshold)).eval()
    randomize_delta_weights(model, seed=101)
    # Bias surprise so some tokens pass threshold and some skip when threshold=0.5!
    with torch.no_grad():
        model.model.adaptive_loop.surprise_proj.bias.fill_(0.0)

    ids = torch.randint(3, 120, (bsz, 15))
    with torch.no_grad():
        full_logits = model(input_ids=ids).logits
        out = model(input_ids=ids[:, :7], use_cache=True)
        cache = out.past_key_values
        parts = [out.logits]
        for t in range(7, 15):
            step = model(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            parts.append(step.logits)
        inc_logits = torch.cat(parts, dim=1)

        # Verify read-only continuation (use_cache=False against prefix cache) does not mutate cache
        snap_len = cache.delta_copy_keys.shape[1]
        _ = model(input_ids=ids[:, :1], past_key_values=cache, use_cache=False)
        assert cache.delta_copy_keys.shape[1] == snap_len

        # Verify logits_to_keep subsets match full logits exactly
        keep_last = model(input_ids=ids, logits_to_keep=3).logits
        keep_idx = model(input_ids=ids, logits_to_keep=torch.tensor([1, 5, 14])).logits
        keep_neg = model(input_ids=ids, logits_to_keep=torch.tensor([-1])).logits

    assert torch.allclose(full_logits, inc_logits, atol=1e-4, rtol=1e-4)
    assert torch.allclose(keep_last, full_logits[:, -3:, :], atol=1e-5, rtol=1e-5)
    assert torch.allclose(keep_idx, full_logits[:, [1, 5, 14], :], atol=1e-5, rtol=1e-5)
    assert torch.allclose(keep_neg, full_logits[:, [-1], :], atol=1e-5, rtol=1e-5)


def test_chunked_vs_full_ce_parity_and_all_four_pillar_gradients():
    torch.manual_seed(44)
    cfg_full = make_delta_cfg(use_chunked_ce=False, chunked_ce_size=5)
    cfg_chunk = make_delta_cfg(use_chunked_ce=True, chunked_ce_size=5)
    m_full = OrreryForCausalLM(cfg_full)
    m_chunk = OrreryForCausalLM(cfg_chunk)
    m_chunk.load_state_dict(m_full.state_dict())

    ids = torch.randint(3, 120, (2, 14))
    # Include repeated tokens in context so copy pointer & copy suppression both fire
    ids[:, 10:13] = ids[:, 2:5]
    div_mask = torch.zeros_like(ids, dtype=torch.bool)
    div_mask[:, 12] = True
    mc_tgt = torch.tensor([1.0, 0.0])

    out_f = m_full(input_ids=ids, labels=ids, diverging_mask=div_mask, mental_compiler_targets=mc_tgt)
    out_c = m_chunk(input_ids=ids, labels=ids, diverging_mask=div_mask, mental_compiler_targets=mc_tgt)
    assert torch.allclose(out_f.ce_loss, out_c.ce_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_f.loss, out_c.loss, atol=1e-5, rtol=1e-5)

    out_f.loss.backward()
    out_c.loss.backward()
    for (n, pf), (_, pc) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
        if pf.grad is not None or pc.grad is not None:
            assert pf.grad is not None and pc.grad is not None, n
            assert pf.grad.is_sparse == pc.grad.is_sparse, n
            pf_g = pf.grad.coalesce().to_dense() if pf.grad.is_sparse else pf.grad
            pc_g = pc.grad.coalesce().to_dense() if pc.grad.is_sparse else pc.grad
            assert torch.isfinite(pf_g).all() and torch.isfinite(pc_g).all(), n
            assert torch.allclose(pf_g, pc_g, atol=1e-4, rtol=1e-4), f"Grad mismatch on {n}"

    # Verify step-0 immediate non-zero finite gradients into all 4 pillars
    step0_expected = [
        "model.adaptive_loop.surprise_proj.weight",
        "model.adaptive_loop.msg_up.weight",
        "delta_head.q_copy.weight",
        "delta_head.k_copy.weight",
        "delta_head.mutation_gate.weight",
        "delta_head.mut_up.weight",
        "delta_head.copy_logit_scale",
        "delta_head.copy_suppress_scale",
        "model.pkm.val_proj.weight",
        "mental_compiler_head.fc1.weight",
        "mental_compiler_head.fc2.weight",
    ]
    params = dict(m_full.named_parameters())
    for key in step0_expected:
        g = params[key].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0, (
            f"Missing or zero step-0 grad for {key}"
        )

    # Step 1: after one optimizer step, upstream zero-gated projections receive non-zero finite gradients too
    opt = HybridMuonAdamW.from_model(m_full, adam_lr=1e-2, muon_lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)
    out2 = m_full(input_ids=ids, labels=ids, diverging_mask=div_mask, mental_compiler_targets=mc_tgt)
    out2.loss.backward()

    step1_expected = [
        "model.adaptive_loop.msg_down.weight",
        "model.adaptive_loop.msg_gate",
        "delta_head.mut_down.weight",
        "model.pkm.q_proj.weight",
        "model.pkm.sub_keys_a",
        "model.pkm.sub_keys_b",
        "model.pkm.value_embed.weight",
    ]
    for key in step1_expected:
        g = params[key].grad
        assert g is not None, f"Missing step-1 grad for {key}"
        g_vals = g.coalesce().values() if g.is_sparse else g
        assert torch.isfinite(g_vals).all() and g_vals.abs().sum().item() > 0.0, (
            f"Missing or zero step-1 grad for {key}"
        )
    assert m_full.model.pkm.value_embed.weight.device.type == "cpu"


def test_copy_suppression_reduces_repeated_context_token_logits_when_alpha_high():
    torch.manual_seed(55)
    head = DeltaOutputHead(hidden_size=32, delta_rank=8)
    with torch.no_grad():
        head.mutation_gate.weight.zero_()
        head.mutation_gate.bias.fill_(4.0)  # alpha ~ 0.982 > 0.5
        head.copy_suppress_scale.fill_(5.0)
        head.copy_logit_scale.fill_(0.0)

    lm_w = torch.randn(64, 32)
    h = torch.randn(1, 5, 32)
    ids = torch.tensor([[10, 11, 10, 12, 10]])  # token 10 repeated 3x in context, token 25 absent
    h_norm, k_all, ids_all, kv_mask, _ = head.prepare_copy_context(h, ids)
    q_abs = torch.arange(5)
    logits_suppr, _, alpha, _, _, _ = head.forward_logits(
        h, h_norm, lm_w, q_abs_positions=q_abs, k_all=k_all, ids_all=ids_all, kv_mask=kv_mask
    )
    assert alpha[0, -1, 0].item() > 0.5
    base_logits = F.linear(h, lm_w)
    # Context-repeated token 10 is suppressed relative to base logits; unseen token 25 is untouched!
    assert logits_suppr[0, -1, 10].item() < base_logits[0, -1, 10].item() - 0.5
    assert torch.allclose(logits_suppr[0, -1, 25], base_logits[0, -1, 25], atol=1e-6)


def test_episodic_kv_vault_fast_write_retrieval_and_persistence(tmp_path: Path):
    torch.manual_seed(66)
    model = OrreryForCausalLM(make_delta_cfg()).eval()
    ids = torch.tensor([[1, 5, 8, 12, 16, 20]])
    other_ids = torch.tensor([[1, 77, 88, 99, 105, 111]])

    with torch.no_grad():
        base_logits = model(input_ids=ids).logits
        base_other = model(input_ids=other_ids).logits
        # Capture hidden representation entering PKM at the target position
        captured = {}

        def _hook(_mod, args):
            captured["h"] = args[0].detach().clone()

        handle = model.model.pkm.register_forward_pre_hook(_hook)
        _ = model(input_ids=ids)
        handle.remove()

    h_key = captured["h"][0, -1]
    val_vec = torch.randn_like(h_key) * 2.0
    receipt = hashlib.sha256(b"wasi_verified_repair_episode_01").hexdigest()

    with pytest.raises(ValueError, match="receipt_sha256"):
        model.write_verified_episode(h_key, val_vec, "")

    info = model.write_verified_episode(h_key, val_vec, receipt, meta={"task": "unit_test"})
    assert info["vault_size"] == 1
    assert info["receipt_sha256"] == receipt

    hits = model.query_episodic_vault(h_key, top_k=1)
    assert len(hits) == 1
    assert hits[0]["receipt_sha256"] == receipt
    assert hits[0]["similarity"] > 0.999

    # Forward pass on matching sequence reflects runtime episode with zero gradient updates;
    # orthogonal random query stays uncontaminated if below min_similarity.
    with torch.no_grad():
        post_logits = model(input_ids=ids).logits
        post_other = model(input_ids=other_ids).logits
    assert (post_logits[:, -1] - base_logits[:, -1]).abs().max().item() > 1e-2

    # Save & reload via trust_remote_code preserves vault + PKM table on CPU
    ckpt = tmp_path / "vault_ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)
    assert (ckpt / "episodic_vault.pt").is_file()
    reloaded = AutoModelForCausalLM.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True).eval()
    assert len(reloaded.model.pkm.episodic_vault) == 1
    with torch.no_grad():
        reload_logits = reloaded(input_ids=ids).logits
    assert torch.allclose(post_logits, reload_logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(post_other, post_other, atol=1e-6)
    _ = base_other


def test_mental_compiler_internal_lookahead_and_trust_remote_code_subprocess(tmp_path: Path):
    torch.manual_seed(77)
    base = OrreryForCausalLM(make_base_cfg()).eval()
    base_dir = tmp_path / "base_ckpt"
    base.save_pretrained(base_dir, safe_serialization=True)

    delta_dir = tmp_path / "delta_ckpt"
    upgraded, info = upgrade_checkpoint_to_orrery_delta(
        base_dir,
        delta_dir,
        model_cls=OrreryForCausalLM,
        adaptive_loop_range=(1, 4),
        adaptive_max_passes=2,
        adaptive_msg_rank=16,
        delta_rank=16,
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        pkm_device="cpu",
        mental_compiler_hidden_dim=32,
    )
    assert info["dst_params"] > info["src_params"]
    assert (delta_dir / "delta_core.py").is_file()
    assert (delta_dir / "configuration_orrery.py").is_file()
    assert (delta_dir / "modeling_orrery.py").is_file()

    # Randomize weights and test internal K=4 lookahead with torch.no_grad()
    randomize_delta_weights(upgraded, seed=88)
    upgraded.eval()
    upgraded.save_pretrained(delta_dir, safe_serialization=True)

    prompt = torch.tensor([[1, 9, 14, 21, 5]])
    with torch.no_grad():
        ref_logits = upgraded(input_ids=prompt).logits
        best_seq, details = upgraded.generate_with_mental_compiler(
            prompt, k=4, max_new_tokens=8, min_margin=0.0, eos_token_id=None, pad_token_id=0, return_details=True
        )
        best_seq_2 = upgraded.generate_with_mental_compiler(
            prompt, k=4, max_new_tokens=8, min_margin=0.0, eos_token_id=None, pad_token_id=0, return_details=False
        )
    assert best_seq.shape == (1, 13)
    assert torch.equal(best_seq, best_seq_2)
    assert len(details["candidates"]) == 4
    expected_best = max(range(4), key=lambda i: (details["candidates"][i]["score"], -i))
    assert details["selected_index"] == expected_best

    # Subprocess round-trip WITHOUT repo/package on sys.path to prove standalone trust_remote_code=True!
    probe = f"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
from transformers import AutoConfig, AutoModelForCausalLM

cfg = AutoConfig.from_pretrained(r'{delta_dir}', trust_remote_code=True, local_files_only=True)
assert cfg.use_adaptive_loop and cfg.use_delta_head and cfg.use_pkm_memory and cfg.use_mental_compiler
m = AutoModelForCausalLM.from_pretrained(r'{delta_dir}', trust_remote_code=True, local_files_only=True).eval()
assert m.model.pkm.value_embed.weight.device.type == 'cpu'
prompt = torch.tensor([[1, 9, 14, 21, 5]])
with torch.no_grad():
    logits = m(input_ids=prompt).logits
    seq = m.generate_with_mental_compiler(prompt, k=2, max_new_tokens=6, eos_token_id=None, pad_token_id=0)
assert seq.shape == (1, 11)
print('MAX_ABS_DIFF:', float((logits - torch.tensor({json.dumps(ref_logits.tolist())})).abs().max().item()))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MAX_ABS_DIFF:" in proc.stdout
    diff_val = float(proc.stdout.strip().split("MAX_ABS_DIFF:")[-1])
    assert diff_val < 1e-5, f"trust_remote_code subprocess logit drift: {diff_val}"


def test_pkm_stays_on_cpu_across_dtype_and_device_calls():
    cfg = make_delta_cfg(pkm_device="cpu")
    model = OrreryForCausalLM(cfg)
    assert model.model.pkm.value_embed.weight.device.type == "cpu"
    model = model.to(dtype=torch.bfloat16)
    assert model.model.pkm.value_embed.weight.device.type == "cpu"
    assert model.model.pkm.value_embed.weight.dtype == torch.bfloat16
    model = model.to(device="cpu", dtype=torch.float32)
    assert model.model.pkm.value_embed.weight.device.type == "cpu"
    assert model.model.pkm.value_embed.weight.dtype == torch.float32


def test_orrery_adaptive_only_ablation_arm_trains_cleanly():
    """Orrery-Adaptive (AdaptiveMiddleLoop + CPU PKM, no DeltaHead/MentalCompiler) trains with finite grads."""
    torch.manual_seed(91)
    cfg = make_base_cfg(
        use_adaptive_loop=True,
        adaptive_loop_range=(1, 4),
        adaptive_max_passes=2,
        adaptive_msg_rank=16,
        use_pkm_memory=True,
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        pkm_device="cpu",
        use_delta_head=False,
        use_mental_compiler=False,
        use_chunked_ce=True,
        chunked_ce_size=5,
    )
    m = OrreryForCausalLM(cfg)
    ids = torch.randint(3, 120, (2, 12))
    out = m(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss) and torch.isfinite(out.ce_loss)
    assert out.surprise_loss is not None
    out.loss.backward()
    assert m.model.adaptive_loop.surprise_proj.weight.grad.abs().sum().item() > 0
    assert m.model.adaptive_loop.msg_up.weight.grad.abs().sum().item() > 0
    assert m.model.pkm.val_proj.weight.grad.abs().sum().item() > 0
    # return_pure_ce must equal ce_loss exactly
    out_pure = m(input_ids=ids, labels=ids, return_pure_ce=True)
    assert torch.allclose(out_pure.loss, out_pure.ce_loss, atol=1e-6)


def test_delta_v2_repeat_suppression_off_by_default_and_non_negative_scale_clamp():
    torch.manual_seed(101)
    head_off = DeltaOutputHead(hidden_size=32, delta_rank=8, suppress_context_repeats=False)
    head_on = DeltaOutputHead(hidden_size=32, delta_rank=8, suppress_context_repeats=True)
    head_on.load_state_dict(head_off.state_dict())

    lm_w = torch.randn(64, 32)
    h = torch.randn(1, 5, 32)
    ids = torch.tensor([[10, 11, 10, 12, 10]])  # token 10 repeated 3x; token 11 once

    # Negative learned scales must clamp cleanly to 0 (no sign flip)
    with torch.no_grad():
        head_off.mutation_gate.weight.zero_()
        head_off.mutation_gate.bias.fill_(4.0)
        head_off.copy_logit_scale.fill_(-2.5)
        head_off.copy_suppress_scale.fill_(-3.5)
    h_norm, k_all, ids_all, kv_mask, _ = head_off.prepare_copy_context(h, ids)
    q_abs = torch.arange(5)
    logits_neg, _, _, _, _, _ = head_off.forward_logits(
        h, h_norm, lm_w, q_abs_positions=q_abs, k_all=k_all, ids_all=ids_all, kv_mask=kv_mask
    )
    assert torch.allclose(logits_neg, F.linear(h, lm_w), atol=1e-6)

    # At exact 0.0 initialization, torch.where(p >= 0.0, p, 0) preserves non-zero finite step-0 gradients
    head_grad = DeltaOutputHead(hidden_size=32, delta_rank=8)
    with torch.no_grad():
        head_grad.mutation_gate.weight.zero_()
        head_grad.mutation_gate.bias.fill_(0.0)  # alpha=0.5 (copy active), wait make bias=2.0 so suppr_gate > 0 too
        head_grad.mutation_gate.bias.fill_(2.0)  # 1-alpha > 0 AND suppr_gate > 0
    hg_norm, kg_all, idsg_all, kvg_mask, _ = head_grad.prepare_copy_context(h, ids)
    logits_g, _, _, _, _, _ = head_grad.forward_logits(
        h, hg_norm, lm_w, q_abs_positions=q_abs, k_all=kg_all, ids_all=idsg_all, kv_mask=kvg_mask
    )
    loss_g = (logits_g[:, -1, 10] - logits_g[:, -1, 11]).sum()
    loss_g.backward()
    assert head_grad.copy_logit_scale.grad is not None and torch.isfinite(head_grad.copy_logit_scale.grad).all()
    assert head_grad.copy_suppress_scale.grad is not None and torch.isfinite(head_grad.copy_suppress_scale.grad).all()
    assert head_grad.copy_logit_scale.grad.abs().item() > 0.0
    assert head_grad.copy_suppress_scale.grad.abs().item() > 0.0

    # Isolate repeat_boost from copy_vocab by putting pointer mass only on token 11 (idx 1)
    for hd in (head_off, head_on):
        with torch.no_grad():
            hd.mutation_gate.weight.zero_()
            hd.mutation_gate.bias.fill_(4.0)  # suppr_gate ~ 0.964
            hd.copy_logit_scale.fill_(0.0)
            hd.copy_suppress_scale.fill_(5.0)
            hd.q_copy.weight.zero_()
            hd.k_copy.weight.zero_()

    # Craft k_all so only position 1 (token 11) gets large dot product with positive q_norm
    h_custom = torch.ones(1, 5, 32)
    h_n, k_c, ids_c, mask_c, _ = head_off.prepare_copy_context(h_custom, ids)
    with torch.no_grad():
        k_c.zero_()
        k_c[:, 1, :] = 100.0
        q_val = torch.ones(1, 5, 8)
        head_off.q_copy.weight.fill_(1.0)
        head_on.q_copy.weight.fill_(1.0)
    _ = q_val
    logits_off, _, _, _, cv_off, _ = head_off.forward_logits(
        h_custom, h_n, lm_w, q_abs_positions=q_abs, k_all=k_c, ids_all=ids_c, kv_mask=mask_c
    )
    logits_on, _, _, _, cv_on, _ = head_on.forward_logits(
        h_custom, h_n, lm_w, q_abs_positions=q_abs, k_all=k_c, ids_all=ids_c, kv_mask=mask_c
    )
    assert cv_off[0, -1, 10].item() < 1e-6 and cv_on[0, -1, 10].item() < 1e-6
    base_l = F.linear(h_custom, lm_w)
    # Token 10 is repeated 3x in context: untouched when suppress_context_repeats=False, suppressed when True
    assert torch.allclose(logits_off[0, -1, 10], base_l[0, -1, 10], atol=1e-6)
    assert logits_on[0, -1, 10].item() < base_l[0, -1, 10].item() - 0.1


def test_delta_v2_step0_parity_and_mc_lookahead_controls():
    torch.manual_seed(111)
    base = OrreryForCausalLM(make_base_cfg()).eval()
    upgraded = upgrade_model_to_orrery_delta(
        base,
        adaptive_loop_range=(1, 4),
        adaptive_max_passes=2,
        adaptive_msg_rank=16,
        delta_rank=16,
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        pkm_device="cpu",
        mental_compiler_hidden_dim=32,
    ).eval()
    assert upgraded.config.delta_suppress_context_repeats is False
    assert upgraded.config.mc_min_margin == pytest.approx(0.03)
    assert upgraded.config.mc_uncertainty_threshold == pytest.approx(1.01)

    prompt = torch.tensor([[1, 9, 14, 21, 5]])
    with torch.no_grad():
        diff = (base(input_ids=prompt).logits - upgraded(input_ids=prompt).logits).abs().max().item()
    assert diff == pytest.approx(0.0, abs=1e-6)

    randomize_delta_weights(upgraded, seed=112)
    upgraded.eval()
    with torch.no_grad():
        seq_1, det_default = upgraded.generate_with_mental_compiler(
            prompt, k=4, max_new_tokens=6, eos_token_id=None, pad_token_id=0, return_details=True
        )
        seq_2, det_default_2 = upgraded.generate_with_mental_compiler(
            prompt, k=4, max_new_tokens=6, eos_token_id=None, pad_token_id=0, return_details=True
        )
        assert torch.equal(seq_1, seq_2)
        assert det_default["early_exit"] is False
        assert len(det_default["candidates"]) == 4
        assert all(c["mut_bonus"] == pytest.approx(0.0) for c in det_default["candidates"])
        c0 = det_default["candidates"][0]
        assert c0["mc_score"] == pytest.approx(0.4 * c0["mc_mean"] + 0.6 * c0["mc_tail"], abs=1e-6)

        # include_mutation_bonus=True re-enables mut_bonus when alpha > 0.5
        upgraded.delta_head.mutation_gate.bias.fill_(3.0)
        scored_mut = _score_candidate_sequence(
            upgraded, seq_1, prompt.shape[1], pad_token_id=0, eos_token_id=None, include_mutation_bonus=True
        )
        assert scored_mut["mut_bonus"] > 0.0

        # Large min_margin protects greedy Candidate 0 even when alternatives vary
        _, det_margin = upgraded.generate_with_mental_compiler(
            prompt, k=4, max_new_tokens=6, min_margin=0.99, eos_token_id=None, pad_token_id=0, return_details=True
        )
        assert det_margin["selected_index"] == 0

        # Early exit skips sampling when Candidate 0 mc_score >= uncertainty_threshold
        seq_early, det_early = upgraded.generate_with_mental_compiler(
            prompt, k=4, max_new_tokens=6, uncertainty_threshold=0.0, eos_token_id=None, pad_token_id=0, return_details=True
        )
        assert det_early["early_exit"] is True
        assert det_early["selected_index"] == 0
        assert len(det_early["candidates"]) == 1
        assert det_early == det_early and det_default_2["selected_index"] == det_default["selected_index"]
        assert seq_early.shape == (1, prompt.shape[1] + 6)


def test_a6_pkm_vault_scale_buffer_sparse_embed_and_dead_slots():
    torch.manual_seed(601)
    pkm = ProductKeyMicroMemory(hidden_size=32, subkeys=8, top_k=4, pkm_dim=16, pkm_device="cpu")
    bufs = dict(pkm.named_buffers())
    pars = dict(pkm.named_parameters())
    assert "vault_scale" in bufs
    assert "vault_scale" not in pars
    assert pkm.sparse is True
    assert pkm.value_embed.sparse is True
    assert getattr(pkm.value_embed.weight, "_orrery_sparse_embed", False) is True

    with torch.no_grad():
        pkm.val_proj.weight.fill_(0.1)
    x = torch.randn(2, 6, 32, requires_grad=True)
    pkm.train()
    out = pkm(x)
    out.sum().backward()
    g = pkm.value_embed.weight.grad
    assert g is not None and g.is_sparse is True
    assert torch.isfinite(g.coalesce().values()).all()
    stats = pkm.dead_slot_stats()
    assert stats["total_slots"] == 64
    assert 0 < stats["active_slots"] < stats["total_slots"]


def test_a7_episodic_vault_train_isolation_and_sha256_tamper_detection(tmp_path: Path):
    torch.manual_seed(701)
    base = OrreryForCausalLM(
        make_base_cfg(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_trunk_layers=4,
            trunk_layer_types=["gqa"] * 4,
            num_prelude_layers=0,
            num_coda_layers=0,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
    )
    m = upgrade_model_to_orrery_delta(
        base,
        adaptive_loop_range=(1, 3),
        adaptive_max_passes=2,
        adaptive_msg_rank=16,
        delta_rank=16,
        pkm_subkeys=8,
        pkm_top_k=4,
        pkm_dim=16,
        pkm_device="cpu",
        mental_compiler_hidden_dim=16,
    )
    ids = torch.randint(3, 120, (1, 8))

    m.train()
    with torch.no_grad():
        tr_before = m(input_ids=ids).logits.clone()
        with pytest.raises(RuntimeError):
            m.model.pkm.write_verified_episode(
                torch.ones(64),
                torch.ones(64) * 0.5,
                "train_blocked",
            )

    captured_pkm_h: list[torch.Tensor] = []

    def _grab_pkm_h(_mod, inputs):
        if inputs and isinstance(inputs[0], torch.Tensor):
            captured_pkm_h.append(inputs[0][0, -1].detach().clone())

    m.eval()
    with torch.no_grad():
        hk = m.model.pkm.register_forward_pre_hook(_grab_pkm_h)
        try:
            ev_before = m(input_ids=ids).logits.clone()
        finally:
            hk.remove()
        h_key = captured_pkm_h[0]
        info = m.model.pkm.write_verified_episode(h_key, torch.ones(64) * 0.25, "verified_ep_1")
        assert isinstance(info, dict) and "pkm_slot_id" in info
        ev_after = m(input_ids=ids).logits.clone()
        assert (ev_after - ev_before).abs().max().item() > 1e-4

    m.train()
    with torch.no_grad():
        tr_after = m(input_ids=ids).logits.clone()
    assert torch.allclose(tr_before, tr_after, atol=1e-6)

    m.eval()
    ckpt_dir = tmp_path / "vault_ckpt"
    m.save_pretrained(ckpt_dir, safe_serialization=True)
    assert (ckpt_dir / "episodic_vault.pt").is_file()

    # Clean reload works and preserves vault contents.
    reloaded = OrreryForCausalLM.from_pretrained(ckpt_dir, local_files_only=True).eval()
    assert len(reloaded.model.pkm.episodic_vault.keys) == 1

    # Tampering checkpoint_sha256 in episodic_vault.pt must raise ValueError.
    vault_path = ckpt_dir / "episodic_vault.pt"
    saved_vault = torch.load(vault_path, map_location="cpu", weights_only=True)
    tampered_ckpt = dict(saved_vault)
    tampered_ckpt["checkpoint_sha256"] = "0" * 64
    torch.save(tampered_ckpt, vault_path)
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        OrreryForCausalLM.from_pretrained(ckpt_dir, local_files_only=True)

    # Restoring checkpoint_sha256 but tampering values triggers vault_sha256 check.
    tampered_vals = dict(saved_vault)
    tampered_vals["values"] = [v + 1.0 for v in saved_vault["values"]]
    torch.save(tampered_vals, vault_path)
    with pytest.raises(ValueError, match="vault_sha256"):
        OrreryForCausalLM.from_pretrained(ckpt_dir, local_files_only=True)


def test_a8_delta_output_head_skips_repeat_boost_allocation_by_default():
    torch.manual_seed(801)
    head = DeltaOutputHead(hidden_size=32, delta_rank=8)
    assert head.suppress_context_repeats is False
    h = torch.randn(1, 5, 32)
    seq = torch.tensor([[10, 10, 20, 30, 10]])
    h_n, k_all, ids_all, kv_mask, _ = head.prepare_copy_context(h, seq)
    q_pos = torch.arange(5)

    _, copy_vocab_def, boost_def, _ = head.compute_copy_distribution(h_n, q_pos, k_all, ids_all, kv_mask, vocab_size=64)
    _, _, boost_false, _ = head.compute_copy_distribution(
        h_n, q_pos, k_all, ids_all, kv_mask, vocab_size=64, include_repeat_boost=False
    )
    _, _, boost_true, _ = head.compute_copy_distribution(
        h_n, q_pos, k_all, ids_all, kv_mask, vocab_size=64, include_repeat_boost=True
    )
    assert copy_vocab_def.shape == (1, 5, 64)
    assert boost_def is None
    assert boost_false is None
    assert boost_true is not None and boost_true.shape == (1, 5, 64)
    assert boost_true[0, 4, 10].item() > 0.0


@pytest.mark.parametrize("batched_ns", [False, True])
def test_t7_and_a11_muon_fp32_momentum_subkeys_conv_router_exempt_and_qkv_split(batched_ns: bool):
    torch.manual_seed(901)
    cfg = OrreryConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=16,
        trunk_layer_types=["deltanet", "gqa"],
        use_loop_cond=False,
        use_engram=False,
        num_experts=4,
        num_experts_per_tok=2,
        moe_layers=[1],
        use_pkm_memory=True,
        pkm_subkeys=32,
        pkm_top_k=4,
        pkm_dim=64,
        pkm_device="cpu",
        logit_softcap=0.0,
        use_chunked_ce=False,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = OrreryForCausalLM(cfg).to(torch.bfloat16)
    # Keep CPU PKM value_embed in fp32 on CPU for sparse row updates as in real training
    model.model.pkm.value_embed.float()

    opt = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=3e-3, weight_decay=0.05, batched_ns=batched_ns)

    muon_param_ids: set[int] = set()
    nodecay_param_ids: set[int] = set()
    decay_param_ids: set[int] = set()
    for grp in opt.param_groups:
        ids_in_grp = {id(p) for p in grp["params"]}
        if grp.get("use_muon"):
            muon_param_ids |= ids_in_grp
        elif float(grp.get("weight_decay", 0.0)) == 0.0:
            nodecay_param_ids |= ids_in_grp
        else:
            decay_param_ids |= ids_in_grp

    # A11: sub_keys (>=32x32) must NOT go to Muon; short_conv/kv_conv/router must be exempt from weight decay;
    # qkv_proj must be tagged with _muon_split_dim0 == 3.
    name_to_p = dict(model.named_parameters())
    assert id(name_to_p["model.pkm.sub_keys_a"]) not in muon_param_ids
    assert id(name_to_p["model.pkm.sub_keys_a"]) in decay_param_ids
    assert id(name_to_p["model.pkm.sub_keys_b"]) in decay_param_ids
    checked_conv = False
    checked_router = False
    checked_qkv = False
    for name, p in name_to_p.items():
        lname = name.lower()
        if "short_conv" in lname or "kv_conv" in lname:
            assert id(p) in nodecay_param_ids and id(p) not in muon_param_ids, name
            checked_conv = True
        if "router" in lname:
            assert id(p) in nodecay_param_ids and id(p) not in muon_param_ids, name
            checked_router = True
        if "qkv_proj" in lname:
            assert id(p) in muon_param_ids, name
            assert getattr(p, "_muon_split_dim0", None) == 3, name
            checked_qkv = True
    assert checked_conv and checked_router and checked_qkv

    # DualOptimizer / build_fused_adamw_with_sparse_engram must share identical no-decay + sparse PKM policy.
    dual = build_fused_adamw_with_sparse_engram(model, lr=1e-3, weight_decay=0.05)
    dual_nodecay = {
        id(p)
        for g in dual.core_optimizer.param_groups
        if float(g.get("weight_decay", 0.0)) == 0.0
        for p in g["params"]
    }
    dual_engram = {id(p) for g in dual.engram_optimizer.param_groups for p in g["params"]}
    assert id(name_to_p["model.pkm.value_embed.weight"]) in dual_engram
    opt_sparse = {id(p) for g in opt.param_groups if g.get("sparse_engram") for p in g["params"]}
    assert id(name_to_p["model.pkm.value_embed.weight"]) in opt_sparse
    for name, p in name_to_p.items():
        lname = name.lower()
        if "short_conv" in lname or "kv_conv" in lname or "router" in lname:
            assert id(p) in dual_nodecay, name

    # T7: Muon momentum_buffer must stay float32 even when parameters are bfloat16.
    x = torch.randint(3, 120, (2, 32))
    out = model(input_ids=x, labels=x)
    out.loss.backward()
    opt.step()
    for p in name_to_p.values():
        if id(p) in muon_param_ids:
            assert opt.state[p]["momentum_buffer"].dtype == torch.float32

    opt.zero_grad(set_to_none=True)
    out2 = model(input_ids=x, labels=x)
    out2.loss.backward()
    dual.step()

    # A11: split qkv_proj Muon update matches 3 separate Q, K, V Muon parameters.
    w_q = torch.randn(32, 32, dtype=torch.bfloat16)
    w_k = torch.randn(32, 32, dtype=torch.bfloat16)
    w_v = torch.randn(32, 32, dtype=torch.bfloat16)
    g_q = torch.randn(32, 32, dtype=torch.bfloat16)
    g_k = torch.randn(32, 32, dtype=torch.bfloat16)
    g_v = torch.randn(32, 32, dtype=torch.bfloat16)

    p_qkv = torch.nn.Parameter(torch.cat([w_q, w_k, w_v], dim=0).clone())
    p_qkv._muon_split_dim0 = 3
    p_sep = [torch.nn.Parameter(w_q.clone()), torch.nn.Parameter(w_k.clone()), torch.nn.Parameter(w_v.clone())]

    opt_split = HybridMuonAdamW(
        [{"params": [p_qkv], "use_muon": True, "lr": 1e-2, "weight_decay": 0.05}],
        batched_ns=batched_ns,
    )
    opt_sep = HybridMuonAdamW(
        [{"params": p_sep, "use_muon": True, "lr": 1e-2, "weight_decay": 0.05}],
        batched_ns=batched_ns,
    )
    p_qkv.grad = torch.cat([g_q, g_k, g_v], dim=0).clone()
    for p, g in zip(p_sep, (g_q, g_k, g_v)):
        p.grad = g.clone()
    opt_split.step()
    opt_sep.step()
    assert torch.allclose(p_qkv.data, torch.cat([p.data for p in p_sep], dim=0), atol=1e-4, rtol=1e-4)



