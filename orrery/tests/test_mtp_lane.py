"""MTP lane tests: speculative-step cache consistency, export-freeness, and loss/logging separation.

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
from orrery.v3_core import speculative_mtp_step  # noqa: E402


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


class _OracleHead(nn.Module):
    """Stand-in MTP head that emits a hidden state whose argmax token the test controls.

    With tied embeddings ``lm_head.weight[t]`` dotted with itself dominates every other row, so a scaled copy of
    row ``t`` decodes to ``t`` (asserted in the test). This lets one run exercise both the accept and the
    reject branch of the speculative step deterministically.
    """

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = weight
        self.target = 0

    def forward(self, h: torch.Tensor, next_embeds: torch.Tensor) -> torch.Tensor:
        row = self.weight[self.target].detach().to(h.dtype) * 10.0
        return row.view(1, 1, -1).expand(h.size(0), h.size(1), -1).contiguous()


def _make_sensitive_model(cfg: OrreryConfig, seed: int = 7) -> OrreryForCausalLM:
    """Tiny model whose greedy continuation depends on the full context (a default init collapses to one token)."""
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


@pytest.mark.parametrize("layer_types", [["gqa"] * 4, ["deltanet", "deltanet", "deltanet", "gqa"]])
def test_speculative_mtp_multistep_matches_greedy_with_returned_cache(layer_types):
    """Repeated `speculative_mtp_step(..., return_cache=True)` must reproduce plain greedy decoding.

    Regression for the open MTP cache bug: the verify pass appended the draft token(s) to the returned cache even
    when the draft was rejected, and on acceptance the cache already held the last returned token, so the next
    hop re-fed it (duplicate KV / double recurrent-state update).
    """
    cfg = _tiny_cfg(trunk_layer_types=layer_types)
    model = _make_sensitive_model(cfg)
    torch.manual_seed(7)
    prompt = torch.randint(3, 120, (1, 9))
    n_new = 14
    ref = _greedy_reference(model, prompt, n_new + 2)
    assert len(set(ref[0, prompt.shape[1] :].tolist())) >= 5, "reference collapsed; test would not detect cache bugs"

    oracle = _OracleHead(model.lm_head.weight)
    model.mtp_heads[0] = oracle

    ids = prompt
    cache = None
    accepted_flags: list[int] = []
    with torch.no_grad():
        step = 0
        while ids.shape[1] < prompt.shape[1] + n_new:
            true_tok2 = int(ref[0, ids.shape[1] + 1].item())
            # Alternate accept / reject so both branches are exercised across consecutive hops.
            oracle.target = true_tok2 if step % 2 == 0 else (true_tok2 + 1) % cfg.vocab_size
            # The oracle trick requires the target row to win its own argmax.
            row = model.lm_head.weight[oracle.target].float()
            assert int((model.lm_head.weight.float() @ row).argmax().item()) == oracle.target
            ids, accepted, cache = speculative_mtp_step(model, ids, cache, return_cache=True)
            accepted_flags.append(int(accepted))
            step += 1

    n = ids.shape[1]
    assert torch.equal(ids, ref[:, :n]), "speculative decode diverged from greedy reference"
    assert 1 in accepted_flags and 0 in accepted_flags, accepted_flags
    # Contract: the returned cache covers every returned token except the last (which the next hop feeds).
    assert cache.get_seq_length() == n - 1


# ---------------------------------------------------------------------------------------------------------------
# MTP is a training-only auxiliary loss: separate from the main CE, absent from pure-CE scoring
# ---------------------------------------------------------------------------------------------------------------
def test_mtp_loss_is_reported_separately_and_pure_ce_skips_it():
    torch.manual_seed(3)
    cfg = _tiny_cfg(mtp_steps=2, mtp_loss_weight=0.3)
    model = OrreryForCausalLM(cfg).train()
    ids = torch.randint(3, 120, (2, 24))

    full = model(input_ids=ids, labels=ids, use_cache=False)
    assert full.mtp_loss is not None and float(full.mtp_loss) > 0.0
    assert full.ce_loss is not None
    assert float(full.loss) == pytest.approx(float(full.ce_loss) + 0.3 * float(full.mtp_loss), rel=1e-5)
    full.loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mtp_heads.parameters())

    model.zero_grad(set_to_none=True)
    pure = model(input_ids=ids, labels=ids, use_cache=False, return_pure_ce=True)
    assert pure.mtp_loss is None
    assert float(pure.loss) == pytest.approx(float(full.ce_loss), rel=1e-6)
    pure.loss.backward()
    assert all(p.grad is None for p in model.mtp_heads.parameters()), "pure-CE scoring must not touch the MTP heads"

    # Labels-free scoring (the held-out bpb path) returns main-head logits and no MTP term.
    plain = model(input_ids=ids, use_cache=False)
    assert plain.mtp_loss is None and plain.loss is None


def test_mtp_heads_do_not_change_main_logits():
    """A model with MTP heads and the same trunk without them produce identical main-head logits."""
    torch.manual_seed(4)
    with_mtp = OrreryForCausalLM(_tiny_cfg(mtp_steps=2)).eval()
    without = OrreryForCausalLM(_tiny_cfg(mtp_steps=0)).eval()
    missing, unexpected = without.load_state_dict(with_mtp.state_dict(), strict=False)
    assert not missing and all(k.startswith("mtp_heads.") for k in unexpected) and unexpected
    ids = torch.randint(3, 120, (2, 20))
    with torch.no_grad():
        assert torch.equal(with_mtp(input_ids=ids, use_cache=False).logits, without(input_ids=ids, use_cache=False).logits)


# ---------------------------------------------------------------------------------------------------------------
# Export-free: a model trained with MTP exports (heads dropped) with main-head logit parity
# ---------------------------------------------------------------------------------------------------------------
from orrery.tests.test_export_hf_qwen3 import _logits, _save_model, tok_dir  # noqa: E402,F401  (tok_dir is a fixture)


def _train_a_few_steps(model: OrreryForCausalLM, steps: int = 3) -> dict[str, float]:
    """Real optimiser steps on the full (CE + MTP) loss, so the MTP heads hold trained, non-initial weights."""
    model.train()
    before = {k: v.detach().clone() for k, v in model.mtp_heads.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(21)
    losses = {}
    for _ in range(steps):
        ids = torch.randint(3, model.config.vocab_size, (2, 24), generator=gen)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        assert out.mtp_loss is not None
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()
        losses = {"ce": float(out.ce_loss), "mtp": float(out.mtp_loss)}
    after = model.mtp_heads.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before), "MTP heads did not train"
    model.eval()
    return losses


def test_trained_mtp_model_exports_to_hf_qwen3_with_main_logit_parity(tmp_path, tok_dir):
    from safetensors import safe_open
    from transformers import Qwen3ForCausalLM

    from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3

    model = _save_model(tmp_path / "orrery", tok_dir, mtp_steps=2, mtp_loss_weight=0.3)
    assert len(model.mtp_heads) == 2
    _train_a_few_steps(model)
    model.save_pretrained(tmp_path / "orrery", safe_serialization=True)  # now holds trained trunk + trained heads
    with safe_open(str(tmp_path / "orrery" / "model.safetensors"), framework="pt") as f:
        assert any(k.startswith("mtp_heads.") for k in f.keys()), "the checkpoint under test must contain MTP tensors"

    info = export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf", role="base", dtype="float32")  # role="chat" would need a saved chat template (format_cleanup)
    assert info["dropped_training_only"] == ["mtp_heads"]
    with safe_open(str(tmp_path / "hf" / "model.safetensors"), framework="pt") as f:
        assert not any("mtp" in k for k in f.keys())
    hf = Qwen3ForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32, local_files_only=True).eval()
    ids = torch.randint(0, model.config.vocab_size, (3, 37), generator=torch.Generator().manual_seed(5))
    ref, got = _logits(model, ids), _logits(hf, ids)
    assert ref.shape == got.shape
    assert (ref - got).abs().max().item() < 1e-4  # the existing HF parity tolerance
    assert ref.abs().max().item() > 0.05
    assert torch.equal(ref.argmax(-1), got.argmax(-1))


def test_trained_mtp_model_exports_to_gguf_without_mtp_tensors(tmp_path, tok_dir):
    import numpy as np

    from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header
    from orrery.tests.test_gguf_export import _read_f32_tensor

    model = _save_model(tmp_path / "orrery", tok_dir, mtp_steps=2, mtp_loss_weight=0.3)
    _train_a_few_steps(model)
    model.save_pretrained(tmp_path / "orrery", safe_serialization=True)
    twin = _save_model(tmp_path / "twin", tok_dir, mtp_steps=0)  # same trunk init/perturbation, no heads
    twin.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("mtp_heads.")})
    twin.save_pretrained(tmp_path / "twin", safe_serialization=True)

    info = export_orrery_to_gguf(tmp_path / "orrery", tmp_path / "mtp.gguf", outtype="f32", role="chat")
    export_orrery_to_gguf(tmp_path / "twin", tmp_path / "twin.gguf", outtype="f32", role="chat")
    hdr, hdr_twin = read_gguf_header(tmp_path / "mtp.gguf"), read_gguf_header(tmp_path / "twin.gguf")
    assert hdr["metadata"]["general.architecture"] == "qwen3" and info["architecture"] == "qwen3"
    assert not any("mtp" in name for name in hdr["tensors"])
    assert set(hdr["tensors"]) == set(hdr_twin["tensors"]) and hdr["tensor_count"] == hdr_twin["tensor_count"]
    for name in ("token_embd.weight", "blk.0.attn_q.weight", "blk.1.ffn_down.weight", "output_norm.weight"):
        a = _read_f32_tensor(tmp_path / "mtp.gguf", hdr, name)
        b = _read_f32_tensor(tmp_path / "twin.gguf", hdr_twin, name)
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(
        _read_f32_tensor(tmp_path / "mtp.gguf", hdr, "token_embd.weight"),
        model.model.embed_tokens.weight.detach().numpy(), rtol=0, atol=0,
    )


# ---------------------------------------------------------------------------------------------------------------
# train_lm: MTP config reaches the model, the MTP loss is logged on its own, evaluation stays main-head CE
# ---------------------------------------------------------------------------------------------------------------
from orrery.tests.test_training_fixes import _load_state, _read_jsonl, run_env  # noqa: E402,F401  (run_env is a fixture)


def test_train_lm_passes_mtp_config_and_logs_mtp_separately(run_env):
    import orrery.train_lm as train_lm

    train_lm.main(
        run_env["argv"](
            "--steps", "3", "--save-state-every", "1", "--eval-every", "1", "--mtp-steps", "2", "--mtp-loss-weight", "0.1",
        )
    )
    cfg = _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]["model_config"]
    assert cfg["mtp_steps"] == 2 and cfg["mtp_loss_weight"] == 0.1
    records = _read_jsonl(run_env["out"] / "metrics.jsonl")
    trains = [r for r in records if r.get("event") == "train"]
    assert trains and all("mtp_loss" in r and r["mtp_loss"] > 0.0 and "ce_loss" in r for r in trains)
    assert all(abs(r["loss"] - (r["ce_loss"] + 0.1 * r["mtp_loss"])) < 5e-3 for r in trains)  # weight really applied
    evals = [r for r in records if r.get("event") == "eval"]
    assert evals and all("mtp_loss" not in r and "val_loss" in r for r in evals)


def test_train_lm_without_mtp_logs_no_mtp_field_and_keeps_default_weight(run_env):
    import orrery.train_lm as train_lm

    train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1"))
    cfg = _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]["model_config"]
    assert cfg["mtp_steps"] == 0 and cfg["mtp_loss_weight"] == 0.3
    assert all("mtp_loss" not in r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r.get("event") == "train")


def test_negative_mtp_loss_weight_is_refused():
    import orrery.train_lm as train_lm

    args = train_lm.build_arg_parser().parse_args(["--steps", "1", "--mtp-steps", "1", "--mtp-loss-weight", "-0.1"])
    with pytest.raises(ValueError, match="--mtp-loss-weight"):
        train_lm._validate_run_args(args)
