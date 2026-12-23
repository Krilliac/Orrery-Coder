"""Regression tests for the streaming 3x1 -> 6x1 -> 9x1 -> 12x1 -> 16x1 FlexOlmo MoE ladder."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header
from orrery.merge_experts import merge_experts
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.sparse_adapters import configure_sparse_expert_outputs
from orrery.stream_grow_coder import stream_append_experts, stream_grow
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir
from orrery.train_lm import _validate_run_args, build_arg_parser
from orrery.verify_coder_growth import main as verify_main, verify_append_base, verify_append_updates

TOK_CACHE = tiny_tokenizer_dir()


def _tiny_cfg(*, intermediate_size: int = 64, attn_value_residual: bool = True) -> OrreryConfig:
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
        use_chunked_ce=False,
    )


def _save_dense(cfg: OrreryConfig, path: Path, *, dtype: torch.dtype = torch.bfloat16) -> OrreryForCausalLM:
    torch.manual_seed(13)
    model = OrreryForCausalLM(cfg).to(dtype=dtype).eval()
    model.save_pretrained(path, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_tok = TOK_CACHE / fname
        if src_tok.is_file():
            shutil.copy2(src_tok, path / fname)
    return model


def test_stream_upcycle_no_engram_and_append_3_to_6_to_9_ladder(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    dense_dir = tmp_path / "dense"
    moe3_dir = tmp_path / "moe3"
    moe6_dir = tmp_path / "moe6"
    moe9_dir = tmp_path / "moe9"
    dense = _save_dense(_tiny_cfg(intermediate_size=64, attn_value_residual=True), dense_dir)

    r3 = stream_grow(
        dense_dir, moe3_dir, num_experts=3, top_k=2, enable_engram=False,
        chunk_bytes=128, shard_bytes=8192, seed=7, expert_init_noise=0.0,
    )
    assert r3["enable_engram"] is False
    assert r3["max_chunk_bytes"] <= 128
    moe3 = OrreryForCausalLM.from_pretrained(moe3_dir, local_files_only=True, dtype=torch.bfloat16).eval()
    assert moe3.config.use_engram is False and moe3.config.num_experts == 3
    ids = torch.randint(3, 100, (2, 12))
    with torch.no_grad():
        assert torch.equal(dense(ids).logits, moe3(ids).logits)

    # Simulate trained router rows & non-zero expert weights on 3x1 (save to a fresh dir so stale shard index isn't left behind)
    moe3_trained_dir = tmp_path / "moe3_trained"
    with torch.no_grad():
        torch.manual_seed(99)
        for block in moe3.model.trunk:
            block.ffn.router.weight.normal_(std=0.2)
            for exp in block.ffn.experts:
                exp.down_proj.weight.normal_(std=0.02)
    moe3.save_pretrained(moe3_trained_dir, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (moe3_dir / fname).is_file():
            shutil.copy2(moe3_dir / fname, moe3_trained_dir / fname)

    # Stream append 3 -> 6 -> 9 with tiny chunk cap and multi-shard output
    r6 = stream_append_experts(
        moe3_trained_dir, moe6_dir, num_experts=6, chunk_bytes=64, shard_bytes=8192, seed=11, expert_init_noise=1e-3,
    )
    assert r6["appended_expert_indices"] == [3, 4, 5]
    assert r6["max_chunk_bytes"] <= 64
    r9 = stream_append_experts(
        moe6_dir, moe9_dir, num_experts=9, chunk_bytes=64, shard_bytes=8192, seed=19, expert_init_noise=1e-3,
    )
    assert r9["appended_expert_indices"] == [6, 7, 8]
    assert r9["max_chunk_bytes"] <= 64

    base_ok = verify_append_base(moe6_dir, moe9_dir, chunk_bytes=128)
    assert base_ok["passed"] is True
    assert base_ok["routers_checked"] == 2
    assert base_ok["new_down_proj_zero_checked"] == 6

    cli_receipt = tmp_path / "append_base.json"
    assert verify_main(["append-base", "--prev", str(moe6_dir), "--grown", str(moe9_dir),
                        "--chunk-mib", "1", "--out", str(cli_receipt)]) == 0
    assert json.loads(cli_receipt.read_text(encoding="utf-8"))["passed"] is True

    # Fine-grained quarter-width stream upcycle (FF=64 -> 4x16, no Engram)
    moe4_fg = tmp_path / "moe4_fg"
    stream_grow(
        dense_dir, moe4_fg, num_experts=4, top_k=2, enable_engram=False,
        expert_intermediate_size=16, chunk_bytes=128, shard_bytes=8192, seed=5, expert_init_noise=0.0,
    )
    fg = OrreryForCausalLM.from_pretrained(moe4_fg, local_files_only=True, dtype=torch.bfloat16).eval()
    assert fg.config.intermediate_size == 16 and fg.config.shared_expert_intermediate_size == 64
    with torch.no_grad():
        assert torch.equal(dense(ids).logits, fg(ids).logits)


def test_force_active_prevents_appended_expert_starvation_at_9_experts(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    dense_dir = tmp_path / "dense"
    moe9_dir = tmp_path / "moe9"
    _save_dense(_tiny_cfg(intermediate_size=32, attn_value_residual=True), dense_dir, dtype=torch.float32)
    stream_grow(dense_dir, moe9_dir, num_experts=9, top_k=2, enable_engram=False, seed=3, expert_init_noise=0.0)

    # Make experts 0..5 dominate top-2 logits strongly while expert 6 has zero router row & zero down_proj
    def _load_starved() -> OrreryForCausalLM:
        m = OrreryForCausalLM.from_pretrained(moe9_dir, local_files_only=True)
        with torch.no_grad():
            for blk in m.model.trunk:
                blk.ffn.router.weight.zero_()
                blk.ffn.router.weight[:6].fill_(5.0)
                blk.ffn.experts[6].down_proj.weight.zero_()
        return m

    ids = torch.randint(3, 80, (2, 10))
    # Ensure hidden states push rows 0..5 strongly positive so router[6]=0 never enters top-2
    starved = _load_starved()
    with torch.no_grad():
        starved.model.embed_tokens.weight.abs_().add_(0.5)
    starved.freeze_for_expert(6, train_router=False, offload_inactive_experts=True, force_active=False)
    out_red = starved(input_ids=ids, labels=ids, use_cache=False)
    out_red.loss.backward()
    assert starved.model.trunk[0].ffn.experts[6].down_proj.weight.grad is not None
    assert torch.all(starved.model.trunk[0].ffn.experts[6].down_proj.weight.grad == 0)

    # GREEN: force_active=True delivers exact 1/top_k gradients to every appended expert parameter
    active = _load_starved()
    with torch.no_grad():
        active.model.embed_tokens.weight.abs_().add_(0.5)
    active.freeze_for_expert(6, train_router=False, offload_inactive_experts=True, force_active=True)
    out_green = active(input_ids=ids, labels=ids, use_cache=False)
    out_green.loss.backward()
    assert active.model.trunk[0].ffn.experts[6].down_proj.weight.grad.abs().sum().item() > 0.0
    assert active.model.trunk[1].ffn.experts[6].down_proj.weight.grad.abs().sum().item() > 0.0
    assert active.model.trunk[0].ffn.experts[0].down_proj.weight.grad is None
    assert active.model.trunk[0].ffn.router.weight.grad is None

    # Guardrails
    with pytest.raises(ValueError, match="force_active"):
        active.freeze_for_expert(6, train_router=True, offload_inactive_experts=True, force_active=True)
    with pytest.raises(ValueError, match="force_active"):
        active.freeze_for_expert(6, train_router=False, offload_inactive_experts=False, force_active=True)

    # configure_sparse_expert_outputs resets force-active state cleanly
    configure_sparse_expert_outputs(active)
    assert all(blk.ffn._force_active_branch_weight is None for blk in active.model.trunk)

    # CLI validation refuses --train-expert-force-route without --train-expert
    parser = build_arg_parser()
    bad_args = parser.parse_args(["--train-expert-force-route"])
    with pytest.raises(ValueError, match="train-expert-force-route"):
        _validate_run_args(bad_args)


def test_streaming_merge_experts_sharded_verify_and_gguf_export(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    dense_dir = tmp_path / "dense"
    moe6_dir = tmp_path / "moe6"
    moe9_dir = tmp_path / "moe9"
    merged_dir = tmp_path / "merged9"
    _save_dense(_tiny_cfg(intermediate_size=64, attn_value_residual=True), dense_dir, dtype=torch.bfloat16)
    stream_grow(dense_dir, moe6_dir, num_experts=6, top_k=2, enable_engram=False, seed=4, expert_init_noise=0.0)
    stream_append_experts(moe6_dir, moe9_dir, num_experts=9, chunk_bytes=128, shard_bytes=8192, seed=9, expert_init_noise=1e-3)

    # Create three independent branch checkpoints updating only experts 6, 7, 8
    specs = []
    for idx in (6, 7, 8):
        b_dir = tmp_path / f"branch_{idx}"
        m = OrreryForCausalLM.from_pretrained(moe9_dir, local_files_only=True, dtype=torch.bfloat16)
        with torch.no_grad():
            for blk in m.model.trunk:
                blk.ffn.experts[idx].down_proj.weight.fill_(0.01 * (idx - 5))
        m.save_pretrained(b_dir, safe_serialization=True)
        specs.append((idx, b_dir))

    res = merge_experts(moe9_dir, specs, merged_dir, shard_bytes=8192, chunk_bytes=128)
    assert res["merged_experts"] == 3
    idx_file = merged_dir / "model.safetensors.index.json"
    assert idx_file.is_file()
    index = json.loads(idx_file.read_text(encoding="utf-8"))
    assert len(set(index["weight_map"].values())) > 1

    # verify_append_updates passes and CLI exits 0
    upd = verify_append_updates(moe9_dir, merged_dir, expert_indices=[6, 7, 8], chunk_bytes=128)
    assert upd["passed"] is True
    assert upd["routers_changed"] == 0
    assert all(upd["changed_tensors_by_expert"][i] > 0 for i in (6, 7, 8))

    upd_receipt = tmp_path / "append_upd.json"
    assert verify_main(["append-updates", "--grown", str(moe9_dir), "--trained", str(merged_dir),
                        "--experts", "6,7,8", "--chunk-mib", "1", "--out", str(upd_receipt)]) == 0

    # Tampering a frozen core tensor inside a branch must fail merge_experts before writing output
    bad_branch = tmp_path / "branch_bad"
    bad_m = OrreryForCausalLM.from_pretrained(moe9_dir, local_files_only=True, dtype=torch.bfloat16)
    with torch.no_grad():
        bad_m.model.embed_tokens.weight[0, 0] += 1.0
        bad_m.model.trunk[0].ffn.experts[6].down_proj.weight.fill_(0.02)
    bad_m.save_pretrained(bad_branch, safe_serialization=True)
    bad_out = tmp_path / "merged_bad"
    with pytest.raises(ValueError, match="frozen core"):
        merge_experts(moe9_dir, [(6, bad_branch)], bad_out, shard_bytes=8192, chunk_bytes=128)
    assert not bad_out.exists()

    # Export merged sharded 9x1 ResFormer MoE to glm4moe GGUF
    gguf_path = tmp_path / "moe9_vr.gguf"
    g_info = export_orrery_to_gguf(merged_dir, gguf_path, outtype="bf16")
    assert g_info["architecture"] == "glm4moe"
    meta = read_gguf_header(gguf_path)["metadata"]
    assert meta["glm4moe.attention.value_residual"] is True
    assert meta["glm4moe.expert_count"] == 9
    assert meta["glm4moe.expert_used_count"] == 2
