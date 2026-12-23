"""Tests for fine-grained narrower routed experts and N -> N+k expert appending in orrery/grow_model.py.

CPU-only, synthetic tiny models (no live training files or GPU touched).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header
from orrery.grow_model import grow_orrery
from orrery.merge_experts import merge_experts
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

TOK_CACHE = tiny_tokenizer_dir()


def _tiny_dense_cfg(intermediate_size: int = 64, *, attn_value_residual: bool = False) -> OrreryConfig:
    vocab_size = len(json.loads((TOK_CACHE / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"])
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=intermediate_size,
        num_trunk_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_recursions=1,
        max_recursions=1,
        num_experts=1,
        num_experts_per_tok=1,
        use_engram=False,
        attn_value_residual=attn_value_residual,
        logit_softcap=0.0,
        tie_word_embeddings=True,
        max_position_embeddings=64,
    )


def _save_model(cfg: OrreryConfig, path: Path, *, seed: int = 17, dtype: torch.dtype | None = None) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).eval()
    if dtype is not None:
        model = model.to(dtype=dtype)
    model.save_pretrained(path, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_tok = TOK_CACHE / fname
        if src_tok.is_file():
            shutil.copy2(src_tok, path / fname)
    return model


def test_fine_grained_upcycle_preserves_step0_logits_and_exports_glm4moe(tmp_path: Path):
    """Dense (FF=64) -> 8 quarter-width experts (FF=16, shared=64) must be step-0 bit-identical and GGUF-exportable."""
    src_dir = tmp_path / "dense"
    dst_dir = tmp_path / "moe8_qtr"
    src = _save_model(_tiny_dense_cfg(intermediate_size=64), src_dir, dtype=torch.bfloat16)

    info = grow_orrery(
        src_dir,
        dst_dir,
        num_experts=8,
        num_experts_per_tok=2,
        expert_intermediate_size=16,
    )
    dst = OrreryForCausalLM.from_pretrained(dst_dir).eval()

    assert dst.config.num_experts == 8
    assert dst.config.num_experts_per_tok == 2
    assert dst.config.intermediate_size == 16
    assert dst.config.shared_expert_intermediate_size == 64
    assert info["expert_intermediate_size"] == 16
    assert info["shared_expert_intermediate_size"] == 64
    assert info["appended_expert_indices"] == []

    # Shared expert preserves dense FFN bit-identically and BF16 dtype
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    for il in range(2):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert torch.equal(
                src_sd[f"model.trunk.{il}.ffn.ffn.{proj}.weight"],
                dst_sd[f"model.trunk.{il}.ffn.shared_expert.{proj}.weight"],
            )
            assert dst_sd[f"model.trunk.{il}.ffn.shared_expert.{proj}.weight"].dtype == torch.bfloat16
        for e in range(8):
            assert dst_sd[f"model.trunk.{il}.ffn.experts.{e}.gate_proj.weight"].shape == (16, 32)
            assert dst_sd[f"model.trunk.{il}.ffn.experts.{e}.up_proj.weight"].shape == (16, 32)
            assert dst_sd[f"model.trunk.{il}.ffn.experts.{e}.down_proj.weight"].shape == (32, 16)
            assert torch.count_nonzero(dst_sd[f"model.trunk.{il}.ffn.experts.{e}.down_proj.weight"]).item() == 0

    # Exact step-0 logit preservation
    x = torch.randint(3, 120, (2, 10))
    with torch.no_grad():
        assert torch.equal(src(input_ids=x).logits, dst(input_ids=x).logits)

    # Full accounting covers every destination tensor with no overlaps
    acct = info["accounting"]
    classified = set()
    for bucket in ("copied", "upcycled", "zero_init", "fresh_init"):
        assert not (classified & set(acct[bucket]))
        classified |= set(acct[bucket])
    assert classified == set(dst_sd.keys())

    # Active params per token are strictly smaller than full-width 3-expert MoE
    assert dst.parameter_summary()["active_params_per_token"] < src.parameter_summary()["total_params"] * 1.6

    # Direct glm4moe GGUF export verifies fine-grained shared/routed ratio (64 / 16 = 4)
    gguf_path = tmp_path / "moe8_qtr.gguf"
    g_info = export_orrery_to_gguf(dst_dir, gguf_path, outtype="bf16")
    assert g_info["architecture"] == "glm4moe"
    assert g_info["num_experts"] == 8
    meta = read_gguf_header(gguf_path)["metadata"]
    assert meta["glm4moe.expert_count"] == 8
    assert meta["glm4moe.expert_used_count"] == 2
    assert meta["glm4moe.expert_feed_forward_length"] == 16
    assert meta["glm4moe.expert_shared_count"] == 4


def test_append_experts_preserves_existing_experts_and_router_rows(tmp_path: Path):
    """Appending N -> M (3 -> 5) preserves shared_expert, experts[0..2], and router[:3] bit-identically."""
    dense_dir = tmp_path / "dense"
    moe3_dir = tmp_path / "moe3"
    moe5_dir = tmp_path / "moe5"
    _save_model(_tiny_dense_cfg(intermediate_size=64), dense_dir, dtype=torch.bfloat16)

    grow_orrery(dense_dir, moe3_dir, num_experts=3, num_experts_per_tok=2, expert_intermediate_size=32)

    # Simulate trained non-zero weights in experts 0..2 and router rows 0..2
    moe3 = OrreryForCausalLM.from_pretrained(moe3_dir).eval()
    with torch.no_grad():
        torch.manual_seed(99)
        for il in range(2):
            ffn = moe3.model.trunk[il].ffn
            ffn.router.weight.normal_(std=0.05)
            for e in range(3):
                ffn.experts[e].down_proj.weight.normal_(std=0.02)
    moe3.save_pretrained(moe3_dir, safe_serialization=True)

    # Fail-closed without explicit append_experts=True
    with pytest.raises(ValueError, match="not accounted"):
        grow_orrery(moe3_dir, moe5_dir, num_experts=5)
    assert not (moe5_dir / "config.json").exists()

    # Succeeds with append_experts=True and keeps top_k=2 without silently overwriting it
    info = grow_orrery(moe3_dir, moe5_dir, num_experts=5, append_experts=True)
    moe5 = OrreryForCausalLM.from_pretrained(moe5_dir).eval()

    assert moe5.config.num_experts == 5
    assert moe5.config.num_experts_per_tok == 2
    assert moe5.config.intermediate_size == 32
    assert moe5.config.shared_expert_intermediate_size == 64
    assert info["appended_expert_indices"] == [3, 4]

    sd3 = moe3.state_dict()
    sd5 = moe5.state_dict()
    for il in range(2):
        # Shared expert & existing experts 0..2 copied bit-identically
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert torch.equal(
                sd3[f"model.trunk.{il}.ffn.shared_expert.{proj}.weight"],
                sd5[f"model.trunk.{il}.ffn.shared_expert.{proj}.weight"],
            )
            for e in range(3):
                assert torch.equal(
                    sd3[f"model.trunk.{il}.ffn.experts.{e}.{proj}.weight"],
                    sd5[f"model.trunk.{il}.ffn.experts.{e}.{proj}.weight"],
                )
        # Router rows 0..2 preserved bit-identically; new rows 3..4 distinct (symmetry-broken)
        r3 = sd3[f"model.trunk.{il}.ffn.router.weight"]
        r5 = sd5[f"model.trunk.{il}.ffn.router.weight"]
        assert r5.shape == (5, 32)
        assert torch.equal(r3, r5[:3])
        assert not torch.equal(r5[3], r5[4])
        # New experts 3..4 start with exact zero down_proj and non-zero gate/up inherited from shared_expert
        for e in (3, 4):
            assert torch.count_nonzero(sd5[f"model.trunk.{il}.ffn.experts.{e}.down_proj.weight"]).item() == 0
            assert torch.count_nonzero(sd5[f"model.trunk.{il}.ffn.experts.{e}.gate_proj.weight"]).item() > 0

    # Full accounting covers every destination tensor
    acct = info["accounting"]
    classified = set()
    for bucket in ("copied", "upcycled", "zero_init", "fresh_init"):
        assert not (classified & set(acct[bucket]))
        classified |= set(acct[bucket])
    assert classified == set(sd5.keys())

    # End-to-end check: freeze_for_expert + merge_experts works on newly appended expert 3 & 4
    branch3_dir = tmp_path / "branch3"
    merged_dir = tmp_path / "merged5"
    b3 = OrreryForCausalLM.from_pretrained(moe5_dir)
    b3.freeze_for_expert(3, train_router=False, offload_inactive_experts=False)
    with torch.no_grad():
        for il in range(2):
            b3.model.trunk[il].ffn.experts[3].down_proj.weight.fill_(0.01)
    b3.save_pretrained(branch3_dir, safe_serialization=True)

    merge_experts(moe5_dir, [(3, branch3_dir)], merged_dir)
    merged = OrreryForCausalLM.from_pretrained(merged_dir).eval()
    msd = merged.state_dict()
    for il in range(2):
        # Old experts 0..2 untouched, appended expert 3 spliced in
        for e in range(3):
            assert torch.equal(sd3[f"model.trunk.{il}.ffn.experts.{e}.down_proj.weight"], msd[f"model.trunk.{il}.ffn.experts.{e}.down_proj.weight"])
        assert torch.allclose(msd[f"model.trunk.{il}.ffn.experts.3.down_proj.weight"].float(), torch.full((32, 32), 0.01), atol=1e-3)

    # Appended & merged checkpoint also exports cleanly to glm4moe GGUF
    gguf_path = tmp_path / "merged5.gguf"
    g_info = export_orrery_to_gguf(merged_dir, gguf_path, outtype="bf16")
    assert g_info["architecture"] == "glm4moe"
    assert g_info["num_experts"] == 5
    meta = read_gguf_header(gguf_path)["metadata"]
    assert meta["glm4moe.expert_count"] == 5
    assert meta["glm4moe.expert_feed_forward_length"] == 32
    assert meta["glm4moe.expert_shared_count"] == 2


def test_grow_expert_validation_errors_write_nothing(tmp_path: Path):
    dense_dir = tmp_path / "dense"
    moe3_dir = tmp_path / "moe3"
    _save_model(_tiny_dense_cfg(intermediate_size=64), dense_dir)
    grow_orrery(dense_dir, moe3_dir, num_experts=3, num_experts_per_tok=2)

    # append_experts on dense model refused
    with pytest.raises(ValueError, match="existing MoE"):
        grow_orrery(dense_dir, tmp_path / "bad1", num_experts=3, append_experts=True)
    # append_experts shrinking/no-op refused
    with pytest.raises(ValueError, match="num_experts >"):
        grow_orrery(moe3_dir, tmp_path / "bad2", num_experts=3, append_experts=True)
    with pytest.raises(ValueError, match="num_experts >"):
        grow_orrery(moe3_dir, tmp_path / "bad3", num_experts=2, append_experts=True)
    # Changing expert width while appending refused
    with pytest.raises(ValueError, match="intermediate_size"):
        grow_orrery(moe3_dir, tmp_path / "bad4", num_experts=5, expert_intermediate_size=32, append_experts=True)
    # Fine-grained width > dense intermediate_size refused
    with pytest.raises(ValueError, match="exceed"):
        grow_orrery(dense_dir, tmp_path / "bad5", num_experts=4, expert_intermediate_size=128)
    # Fine-grained width without MoE growth refused
    with pytest.raises(ValueError, match="num_experts > 1"):
        grow_orrery(dense_dir, tmp_path / "bad6", expert_intermediate_size=32)

    for i in range(1, 7):
        assert not (tmp_path / f"bad{i}" / "config.json").exists()


def test_resformer_value_residual_upcycle_and_append(tmp_path: Path):
    """Real zero-core-1b-gqa architecture (attn_value_residual=True) preserves value_lam across 1->4 and 4->6."""
    dense_dir = tmp_path / "dense_vr"
    moe4_dir = tmp_path / "moe4_vr"
    moe6_dir = tmp_path / "moe6_vr"
    src = _save_model(_tiny_dense_cfg(intermediate_size=64, attn_value_residual=True), dense_dir, dtype=torch.bfloat16)

    grow_orrery(dense_dir, moe4_dir, num_experts=4, num_experts_per_tok=2, expert_intermediate_size=16)
    moe4 = OrreryForCausalLM.from_pretrained(moe4_dir).eval()
    x = torch.randint(3, 120, (2, 10))
    with torch.no_grad():
        assert torch.equal(src(input_ids=x).logits, moe4(input_ids=x).logits)
    assert torch.equal(src.state_dict()["model.trunk.1.mixer.value_lam"], moe4.state_dict()["model.trunk.1.mixer.value_lam"])

    info = grow_orrery(moe4_dir, moe6_dir, num_experts=6, append_experts=True)
    moe6 = OrreryForCausalLM.from_pretrained(moe6_dir).eval()
    assert info["appended_expert_indices"] == [4, 5]
    assert torch.equal(moe4.state_dict()["model.trunk.1.mixer.value_lam"], moe6.state_dict()["model.trunk.1.mixer.value_lam"])
    assert torch.equal(moe4.state_dict()["model.trunk.0.ffn.router.weight"], moe6.state_dict()["model.trunk.0.ffn.router.weight"][:4])

    # Fine-grained + appended ResFormer MoE exports cleanly to glm4moe GGUF with value_residual!
    gguf_path = tmp_path / "moe6_vr.gguf"
    g_info = export_orrery_to_gguf(moe6_dir, gguf_path, outtype="bf16")
    assert g_info["architecture"] == "glm4moe"
    meta = read_gguf_header(gguf_path)["metadata"]
    assert meta["glm4moe.attention.value_residual"] is True
    assert meta["glm4moe.expert_count"] == 6
    assert meta["glm4moe.expert_shared_count"] == 4


