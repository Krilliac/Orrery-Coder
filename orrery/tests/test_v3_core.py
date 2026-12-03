"""CPU unit tests for the 5-Pillar Step-0-Lossless Orrery-v3 Architecture."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.delta_core import EpisodicVault, upgrade_model_to_orrery_delta  # noqa: E402
from orrery.modeling_orrery import OrreryCache, OrreryForCausalLM  # noqa: E402
from orrery.v3_core import (  # noqa: E402
    KeyRidgeEpisodicVault,
    LineExecutionCritic,
    SpanDeltaHead,
    build_v3_hybrid_layer_types,
    compute_line_critic_loss,
    speculative_mtp_step,
    upgrade_model_to_orrery_v3,
)

V3_MARKERS = (
    "q_span_cont",
    "k_span_cont",
    "span_cont_scale",
    "q_span_start",
    "span_gate",
    "boundary_msg_up",
    "halt_proj",
    "fault_head",
    "noop_head",
)


def make_base_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=8,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        trunk_layer_types=["gqa"] * 8,
        use_loop_cond=True,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=False,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def make_v3_cfg(**overrides) -> OrreryConfig:
    defaults = dict(
        trunk_layer_types=build_v3_hybrid_layer_types(8, ratio=3),
        max_position_embeddings=16384,
        use_span_delta=True,
        span_max_len=16,
        delta_rank=16,
        use_boundary_deliberation=True,
        adaptive_loop_range=(2, 6),
        deliberation_max_steps=3,
        adaptive_msg_rank=16,
        adaptive_threshold=0.0,
        deliberation_boundary_ids=[5, 6],
        use_pkm_memory=True,
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        pkm_device="cpu",
        use_key_ridge_vault=True,
        key_ridge_lambda=0.02,
        use_line_critic=True,
        mental_compiler_hidden_dim=32,
        mtp_steps=2,
    )
    defaults.update(overrides)
    return make_base_cfg(**defaults)


def randomize_v3_weights(model: OrreryForCausalLM, seed: int = 2027) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(m in name for m in V3_MARKERS + ("adaptive_loop.", "delta_head.", "mental_compiler_head.", "model.pkm.")):
                if p.ndim >= 2:
                    p.add_(0.12 * torch.randn(p.shape, generator=g, dtype=p.dtype))
                elif "scale" in name or "boost" in name:
                    p.fill_(0.65)
                elif "msg_gate" in name:
                    p.fill_(0.7)
                elif "bias" in name:
                    p.add_(0.15 * torch.randn(p.shape, generator=g, dtype=p.dtype))


def test_v3_flags_off_identical_to_base():
    torch.manual_seed(0)
    base = OrreryForCausalLM(make_base_cfg()).eval()
    assert not base.config.has_v3_pillars
    assert not any(m in k for k in base.state_dict() for m in V3_MARKERS)


@pytest.mark.parametrize("from_delta_v2", [False, True])
@pytest.mark.parametrize("trunk_types", [["gqa"] * 8, build_v3_hybrid_layer_types(8, ratio=3)])
def test_v3_step0_zero_diff_from_dense_and_delta_v2(from_delta_v2, trunk_types):
    torch.manual_seed(17)
    base = OrreryForCausalLM(make_base_cfg(trunk_layer_types=trunk_types)).eval()
    src = base
    if from_delta_v2:
        src_thr = 0.0 if "deltanet" in trunk_types else 0.5
        src = upgrade_model_to_orrery_delta(
            base,
            adaptive_loop_range=(2, 6),
            adaptive_max_passes=2,
            adaptive_msg_rank=16,
            adaptive_threshold=src_thr,
            delta_rank=16,
            pkm_subkeys=16,
            pkm_top_k=4,
            pkm_dim=32,
            mental_compiler_hidden_dim=32,
        ).eval()
        # Move v2 weights off 0 before upgrading to v3 so non-trivial v2 weights preserve 0.0 parity too!
        with torch.no_grad():
            src.delta_head.mut_up.weight.fill_(0.05)
            src.delta_head.copy_logit_scale.fill_(0.4)
            src.model.adaptive_loop.msg_up.weight.fill_(0.05)
            src.model.pkm.val_proj.weight.fill_(0.05)

    v3 = upgrade_model_to_orrery_v3(
        src,
        span_max_len=16,
        deliberation_max_steps=3,
        deliberation_boundary_ids=[5, 6],
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        mental_compiler_hidden_dim=32,
        mtp_steps=2,
    ).eval()

    ids = torch.randint(3, 120, (2, 18))
    ids[:, 12:16] = ids[:, 2:6]
    with torch.no_grad():
        l_src = src(input_ids=ids).logits
        l_v3 = v3(input_ids=ids).logits
    max_diff = (l_src - l_v3).abs().max().item()
    assert max_diff == pytest.approx(0.0, abs=1e-5), f"Expected 0.0 step-0 parity, got {max_diff}"

    # Verify 24-token greedy parity cached & uncached
    prompt = ids[:1, :8]
    with torch.no_grad():
        g_src = src.generate(input_ids=prompt, max_new_tokens=24, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0)
        g_v3 = v3.generate(input_ids=prompt, max_new_tokens=24, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0)
    assert torch.equal(g_src[:, 8:], g_v3[:, 8:])


def test_v3_hybrid_3to1_kv_memory_and_decode_parity():
    layer_types = build_v3_hybrid_layer_types(8, ratio=3)
    assert layer_types == ["deltanet", "deltanet", "deltanet", "gqa", "deltanet", "deltanet", "deltanet", "gqa"]

    torch.manual_seed(29)
    all_gqa = OrreryForCausalLM(make_v3_cfg(trunk_layer_types=["gqa"] * 8, adaptive_threshold=0.0)).eval()
    hybrid = OrreryForCausalLM(make_v3_cfg(trunk_layer_types=layer_types, adaptive_threshold=0.5)).eval()
    randomize_v3_weights(hybrid, seed=31)

    ids = torch.randint(3, 120, (1, 18))
    ids[:, 10:15] = ids[:, 2:7]
    with torch.no_grad():
        out_gqa = all_gqa(input_ids=ids, use_cache=True)
        full_hyb = hybrid(input_ids=ids, use_cache=False).logits
        pre = hybrid(input_ids=ids[:, :10], use_cache=True)
        cache = pre.past_key_values
        parts = [pre.logits]
        for t in range(10, 18):
            st = hybrid(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = st.past_key_values
            parts.append(st.logits)
        inc_hyb = torch.cat(parts, dim=1)

    assert torch.allclose(full_hyb, inc_hyb, atol=1e-4, rtol=1e-4)

    gqa_kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in out_gqa.past_key_values.kv_cache.values())
    hyb_kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache.kv_cache.values())
    # 3:1 hybrid keeps GQA KV only in 25% of trunk slots vs 100% in all-GQA
    assert hyb_kv_bytes * 4 == gqa_kv_bytes


def test_v3_span_delta_markov_and_span_loss_and_chunked_parity():
    torch.manual_seed(41)
    cfg_full = make_v3_cfg(use_chunked_ce=False, chunked_ce_size=5)
    cfg_chunk = make_v3_cfg(use_chunked_ce=True, chunked_ce_size=5)
    m_full = OrreryForCausalLM(cfg_full)
    m_chunk = OrreryForCausalLM(cfg_chunk)
    m_chunk.load_state_dict(m_full.state_dict())

    ids = torch.randint(3, 120, (2, 16))
    # Contiguous copied span of length 5 (positions 2..6 repeated at 9..13)
    ids[:, 9:14] = ids[:, 2:7]
    labels = ids.clone()
    labels[:, :8] = -100
    div = torch.zeros_like(ids, dtype=torch.bool)
    div[:, 14] = True

    mc_targets = torch.tensor([1.0, 0.0], dtype=torch.float32, device=ids.device)
    out_f = m_full(input_ids=ids, labels=labels, diverging_mask=div, mental_compiler_targets=mc_targets)
    out_c = m_chunk(input_ids=ids, labels=labels, diverging_mask=div, mental_compiler_targets=mc_targets)
    assert out_f.span_loss is not None and out_f.span_loss.item() > 0.0
    assert out_f.ponder_loss is not None and out_f.ponder_loss.item() > 0.0
    assert out_f.mtp_loss is not None and out_f.mtp_loss.item() > 0.0
    assert torch.allclose(out_f.ce_loss, out_c.ce_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_f.span_loss, out_c.span_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_f.loss, out_c.loss, atol=1e-5, rtol=1e-5)

    out_f.loss.backward()
    out_c.loss.backward()
    params = dict(m_full.named_parameters())
    for key in (
        "delta_head.span_cont_scale",
        "delta_head.q_span_start.weight",
        "delta_head.k_span_start.weight",
        "delta_head.q_span_end.weight",
        "delta_head.k_span_end.weight",
        "delta_head.span_gate.weight",
        "model.adaptive_loop.boundary_msg_up.weight",
        "model.adaptive_loop.halt_proj.weight",
        "mental_compiler_head.fc1.weight",
        "mtp_heads.0.proj.weight",
    ):
        g = params[key].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0, f"Zero/missing grad for {key}"

    # Verify Markov continuation boosts copied continuation token when span_cont_scale > 0
    head = SpanDeltaHead(hidden_size=32, delta_rank=8, span_max_len=16)
    with torch.no_grad():
        head.mutation_gate.weight.zero_()
        head.mutation_gate.bias.fill_(-4.0)  # alpha ~ 0.018 (copy mode)
        head.copy_logit_scale.fill_(0.0)
        head.copy_suppress_scale.fill_(0.0)
        head.span_cont_scale.fill_(4.0)
    lm_w = torch.randn(64, 32)
    h = torch.randn(1, 6, 32)
    seq = torch.tensor([[10, 20, 30, 40, 10, 20]])  # at pos 4 (tok=10), pos 1 (20) follows prev=10!
    h_n, k_a, ids_a, m_a, _ = head.prepare_copy_context(h, seq)
    logits_cont, *_ = head.forward_logits(h, h_n, lm_w, q_abs_positions=torch.arange(6), k_all=k_a, ids_all=ids_a, kv_mask=m_a)
    base_logits = F.linear(h, lm_w)
    assert logits_cont[0, 4, 20].item() > base_logits[0, 4, 20].item() + 1.0


def test_v3_key_ridge_vault_beats_cosine_interference_and_zero_orthogonal_drift(tmp_path: Path):
    torch.manual_seed(53)
    dim = 64
    base_dir = torch.randn(dim)
    ortho_1 = torch.randn(dim)
    ortho_2 = torch.randn(dim)
    # Two highly correlated bug keys (cos ~ 0.88) mapping to orthogonal fix deltas
    k1 = F.normalize(base_dir + 0.35 * ortho_1, dim=0)
    k2 = F.normalize(base_dir + 0.35 * ortho_2, dim=0)
    assert float(torch.dot(k1, k2).item()) > 0.80
    v1 = F.normalize(torch.randn(dim), dim=0) * 3.0
    v2 = F.normalize(torch.randn(dim), dim=0) * 3.0

    cos_vault = EpisodicVault(dim, min_similarity=0.72, temperature=12.0)
    kr_vault = KeyRidgeEpisodicVault(dim, min_similarity=0.72, ridge_lambda=0.002)
    for vlt in (cos_vault, kr_vault):
        vlt.write(k1, v1, "sha_bug_1", meta={"bug": 1})
        vlt.write(k2, v2, "sha_bug_2", meta={"bug": 2})

    q_bat = k1.view(1, 1, dim)
    rel_err_cos = float(((cos_vault.retrieve_delta(q_bat)[0, 0] - v1).norm() / v1.norm()).item())
    rel_err_kr = float(((kr_vault.retrieve_delta(q_bat)[0, 0] - v1).norm() / v1.norm()).item())
    assert rel_err_kr < 0.03, f"KeyRidge error too high: {rel_err_kr}"
    assert rel_err_kr * 5.0 < rel_err_cos, f"Expected KeyRidge ({rel_err_kr}) to beat cosine ({rel_err_cos})"

    # Strictly orthogonal query must receive exact 0.0 drift
    q_orth = torch.randn(dim)
    for _ in range(3):
        for basis in (k1, k2):
            q_orth = q_orth - (torch.dot(q_orth, basis) / torch.dot(basis, basis)) * basis
    q_orth = F.normalize(q_orth, dim=0)
    assert float(kr_vault.retrieve_delta(q_orth.view(1, 1, dim)).abs().max().item()) == 0.0

    # Serialization round-trip
    kr2 = KeyRidgeEpisodicVault(dim)
    kr2.load_state_dict(kr_vault.state_dict())
    assert torch.allclose(kr2.retrieve_delta(q_bat), kr_vault.retrieve_delta(q_bat), atol=1e-6)


def test_v3_line_critic_tree_search_mtp_and_trust_remote_code_subprocess(tmp_path: Path):
    torch.manual_seed(67)
    cfg = make_v3_cfg(trunk_layer_types=build_v3_hybrid_layer_types(8, ratio=3), adaptive_threshold=0.5)
    m = OrreryForCausalLM(cfg).eval()
    randomize_v3_weights(m, seed=69)

    ids = torch.randint(3, 120, (1, 16))
    h = m.model(input_ids=ids, use_cache=False).last_hidden_state
    critic_loss = compute_line_critic_loss(m.mental_compiler_head, h, prompt_len=8, passed=0.0, fault_token_pos=3, is_noop=True)
    assert torch.isfinite(critic_loss) and critic_loss.item() > 0.0

    prompt = ids[:, :6]
    with torch.no_grad():
        seq_tree, det = m.generate_v3(
            prompt, k=3, max_new_tokens=10, branch_horizon=5, newline_token_ids=[5], eos_token_id=None, pad_token_id=0, return_details=True
        )
        seq_early, det_e = m.generate_v3(
            prompt, k=3, max_new_tokens=10, uncertainty_threshold=0.0, fault_ceiling=1.0, eos_token_id=None, pad_token_id=0, return_details=True
        )
        mtp_out, _ = speculative_mtp_step(m, prompt)
    assert seq_tree.shape == (1, 16)
    assert det["generated"] == 10
    assert det_e["early_exits"] >= 1 and det_e["branches"] == 0
    assert mtp_out.shape[1] in (prompt.shape[1] + 1, prompt.shape[1] + 2)

    ckpt_dir = tmp_path / "v3_ckpt"
    m.save_pretrained(ckpt_dir, safe_serialization=True)
    assert (ckpt_dir / "v3_core.py").is_file()
    assert (ckpt_dir / "delta_core.py").is_file()

    with torch.no_grad():
        ref_l = m(input_ids=prompt).logits
    probe = f"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
from transformers import AutoConfig, AutoModelForCausalLM

cfg = AutoConfig.from_pretrained(r'{ckpt_dir}', trust_remote_code=True, local_files_only=True)
assert cfg.use_span_delta and cfg.use_boundary_deliberation and cfg.use_line_critic and cfg.use_key_ridge_vault
m = AutoModelForCausalLM.from_pretrained(r'{ckpt_dir}', trust_remote_code=True, local_files_only=True).eval()
assert getattr(m.delta_head, 'is_span_delta', False)
assert getattr(m.mental_compiler_head, 'is_line_critic', False)
prompt = torch.tensor({json.dumps(prompt.tolist())})
with torch.no_grad():
    logits = m(input_ids=prompt).logits
    seq = m.generate_v3(prompt, k=2, max_new_tokens=6, eos_token_id=None, pad_token_id=0)
assert seq.shape == (1, 12)
print('MAX_ABS_DIFF:', float((logits - torch.tensor({json.dumps(ref_l.tolist())})).abs().max().item()))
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
    assert float(proc.stdout.strip().split("MAX_ABS_DIFF:")[-1]) < 1e-5


def test_a2_minimal_pretrain_core_and_no_item_sync_in_forward():
    import ast
    import inspect

    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_trunk_layers=4,
        num_prelude_layers=0,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    assert cfg.trunk_layer_types == ["gqa"] * 4
    assert "deltanet" not in cfg.trunk_layer_types
    assert "deltanet" not in cfg.prelude_layer_types
    assert "deltanet" not in cfg.coda_layer_types
    assert not cfg.has_v3_pillars
    assert not cfg.has_delta_pillars
    assert cfg.use_engram is False
    assert cfg.num_experts == 1
    assert cfg.logit_softcap == pytest.approx(0.0)
    assert cfg.use_chunked_ce is True

    src = inspect.getsource(OrreryForCausalLM.forward)
    tree = ast.parse(src.lstrip())
    item_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert item_calls == [], f"Found .item() host sync calls in OrreryForCausalLM.forward: {item_calls}"

    torch.manual_seed(7)
    m = OrreryForCausalLM(cfg)
    ids = torch.randint(3, 120, (2, 16))
    out = m(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()


def test_a4_boundary_deliberation_train_eval_parity_and_bsz_gt1_skip():
    torch.manual_seed(101)
    hyb_cfg = make_v3_cfg(
        trunk_layer_types=build_v3_hybrid_layer_types(8, ratio=3),
        adaptive_threshold=0.5,
        adaptive_loop_range=(2, 6),
        deliberation_max_steps=3,
    )
    m_hyb = OrreryForCausalLM(hyb_cfg)
    randomize_v3_weights(m_hyb, seed=101)

    ids = torch.randint(3, 120, (2, 16))
    m_hyb.train()
    with torch.no_grad():
        logits_hyb_train = m_hyb(input_ids=ids).logits
    assert m_hyb.model.adaptive_loop.hybrid_adaptive_skip_disabled is True
    m_hyb.eval()
    with torch.no_grad():
        logits_hyb_eval = m_hyb(input_ids=ids).logits
    assert (logits_hyb_train - logits_hyb_eval).abs().max().item() == pytest.approx(0.0, abs=1e-6)

    gqa_cfg = make_v3_cfg(
        trunk_layer_types=["gqa"] * 8,
        adaptive_threshold=0.5,
        adaptive_loop_range=(2, 6),
        deliberation_max_steps=3,
    )
    m_gqa = OrreryForCausalLM(gqa_cfg)
    randomize_v3_weights(m_gqa, seed=103)
    with torch.no_grad():
        # Bias halt_proj slightly positive so part of the bsz=2 batch halts on step 0 while active tokens continue
        m_gqa.model.adaptive_loop.halt_proj.bias.fill_(0.25)

    seen_token_counts: list[int] = []

    def _capture_tokens(_mod, inputs):
        if inputs and isinstance(inputs[0], torch.Tensor):
            x = inputs[0]
            seen_token_counts.append(int(x.numel() // gqa_cfg.hidden_size))

    hook = m_gqa.model.trunk[3].register_forward_pre_hook(_capture_tokens)
    try:
        m_gqa.train()
        with torch.no_grad():
            logits_gqa_train = m_gqa(input_ids=ids).logits
        seen_train = list(seen_token_counts)
        seen_token_counts.clear()
        m_gqa.eval()
        with torch.no_grad():
            logits_gqa_eval = m_gqa(input_ids=ids).logits
        seen_eval = list(seen_token_counts)
    finally:
        hook.remove()

    assert (logits_gqa_train - logits_gqa_eval).abs().max().item() == pytest.approx(0.0, abs=1e-6)
    assert seen_train == seen_eval
    total_tokens = ids.numel()
    # After pass 0, either packed active tokens < total_tokens or all tokens halted (< 3 passes)
    assert (min(seen_eval) < total_tokens) or (len(seen_eval) < 3)


def test_a9_mental_compiler_and_line_critic_no_synthetic_labels_and_detach():
    torch.manual_seed(109)
    cfg = make_v3_cfg(use_line_critic=True)
    m = OrreryForCausalLM(cfg)
    randomize_v3_weights(m, seed=109)
    assert m.mental_compiler_head.fault_head is None
    assert m.mental_compiler_head.noop_head is None
    assert m.mental_compiler_head.detach_trunk is True

    ids = torch.randint(3, 120, (2, 16))
    labels = ids.clone()
    out_none = m(input_ids=ids, labels=labels)
    assert out_none.mental_compiler_loss is None
    out_none.loss.backward()
    assert m.mental_compiler_head.fc1.weight.grad is None
    m.zero_grad(set_to_none=True)

    mc_targets = torch.tensor([1.0, 0.0], dtype=torch.float32)
    out_mc = m(input_ids=ids, labels=labels, mental_compiler_targets=mc_targets)
    assert out_mc.mental_compiler_loss is not None
    out_mc.mental_compiler_loss.backward()
    fc1_grad = m.mental_compiler_head.fc1.weight.grad
    assert fc1_grad is not None and fc1_grad.abs().sum().item() > 0.0
    assert m.model.embed_tokens.weight.grad is None

    cfg_opt = make_v3_cfg(use_line_critic=True, use_line_critic_fault_heads=True)
    m_opt = OrreryForCausalLM(cfg_opt)
    randomize_v3_weights(m_opt, seed=110)
    assert m_opt.mental_compiler_head.fault_head is not None
    assert m_opt.mental_compiler_head.noop_head is not None
    h = m_opt.model(input_ids=ids, use_cache=False).last_hidden_state
    critic_loss = compute_line_critic_loss(m_opt.mental_compiler_head, h, prompt_len=8, passed=0.0, fault_token_pos=3, is_noop=True)
    critic_loss.backward()
    assert m_opt.mental_compiler_head.fault_head.weight.grad.abs().sum().item() > 0.0
    assert m_opt.mental_compiler_head.noop_head.weight.grad.abs().sum().item() > 0.0


def test_a10_speculative_mtp_uses_kv_cache_and_verifies_only_draft_tokens():
    torch.manual_seed(111)
    cfg = make_v3_cfg(trunk_layer_types=build_v3_hybrid_layer_types(8, ratio=3))
    m = OrreryForCausalLM(cfg).eval()
    randomize_v3_weights(m, seed=111)
    prompt = torch.randint(3, 120, (1, 10))

    backbone_calls: list[tuple[int, bool, bool]] = []
    verify_calls: list[tuple[int, bool, bool]] = []
    orig_model_forward = m.model.forward
    orig_forward = m.forward

    def _spy_model_forward(*args, **kwargs):
        inp = kwargs.get("input_ids", args[0] if args else None)
        backbone_calls.append(
            (
                int(inp.shape[1]),
                bool(kwargs.get("use_cache", False)),
                kwargs.get("past_key_values") is not None,
            )
        )
        return orig_model_forward(*args, **kwargs)

    def _spy_forward(*args, **kwargs):
        inp = kwargs.get("input_ids", args[0] if args else None)
        verify_calls.append(
            (
                int(inp.shape[1]),
                bool(kwargs.get("use_cache", False)),
                kwargs.get("past_key_values") is not None,
            )
        )
        return orig_forward(*args, **kwargs)

    try:
        with torch.no_grad():
            ref_logits = orig_forward(input_ids=prompt, use_cache=False).logits
            ref_tok1 = int(torch.argmax(ref_logits[:, -1, :], dim=-1).item())
            m.model.forward = _spy_model_forward  # type: ignore[method-assign]
            m.forward = _spy_forward  # type: ignore[method-assign]
            mtp_out, _ = speculative_mtp_step(m, prompt)
    finally:
        m.model.forward = orig_model_forward  # type: ignore[method-assign]
        m.forward = orig_forward  # type: ignore[method-assign]

    assert backbone_calls[0] == (10, True, False)
    assert verify_calls == [(2, True, True)]
    assert mtp_out.shape[1] in (11, 12)
    assert int(mtp_out[0, 10].item()) == ref_tok1
