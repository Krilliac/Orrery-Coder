"""Wave-9 tests: CPLM lexical CLI builder, Priority 5 zero-sync MoE/PI, and Priority 7 DPO SDPA masks.

All tests run strictly on CPU (`0.0 MiB` GPU VRAM).
"""
from __future__ import annotations

import copy
import json
import mmap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from orrery.configuration_orrery import OrreryConfig
from orrery.cplm_lexical import build_cplm_lexical_memory_from_dir, sync_dynamic_lexical_buffers
from orrery.export_gguf import export_orrery_to_gguf
from orrery.modeling_orrery import CPLMPointerHead, FlexOlmoMoEFFN, OrreryForCausalLM
from orrery import posttrain_code, posttrain_preferences, train_lm


def _write_u16_bin(path: Path, tokens: list[int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(tokens, dtype=np.dtype("<u2"))
    path.write_bytes(arr.tobytes())
    return path


def _make_cplm_cfg(vocab_size: int = 128, *, lex: bool = True, top_k: int = 8, num_layers: int = 2) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_prelude_layers=1,
        num_trunk_layers=num_layers,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=["gqa"],
        trunk_layer_types=["gqa"] * num_layers,
        coda_layer_types=[],
        max_position_embeddings=128,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_pmi_prior=False,
        cplm_use_uncertainty_gate=True,
        cplm_use_support_tilt=lex,
        cplm_use_novel_lexical_mem=lex,
        cplm_lexical_top_k=top_k,
        logit_softcap=0.0,
        tie_word_embeddings=True,
    )


def _make_moe_cfg(
    *,
    num_layers: int = 2,
    num_experts: int = 3,
    top_k: int = 2,
    router_bias_mode: str = "pi",
    aux_coef: float = 0.01,
    intra_doc_mask: bool = False,
) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        shared_expert_intermediate_size=32,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        router_aux_loss_coef=aux_coef,
        use_aux_loss_free_router=True,
        router_bias_mode=router_bias_mode,
        router_bias_update_speed=0.01,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_prelude_layers=0,
        num_trunk_layers=num_layers,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * num_layers,
        coda_layer_types=[],
        max_position_embeddings=128,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
        intra_doc_mask=intra_doc_mask,
        tie_word_embeddings=True,
    )


# ---------------------------------------------------------------------------
# Task 1: Zero-mmap CPLM novel lexical memory streaming builder & CLI wiring
# ---------------------------------------------------------------------------


def test_cplm_lexical_streaming_parity_zero_mmap_and_disjointness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    # Ban mmap and numpy.memmap completely for the whole test.
    def _forbid_mmap(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("mmap / np.memmap is forbidden in CPLM lexical builder")

    monkeypatch.setattr(mmap, "mmap", _forbid_mmap)
    monkeypatch.setattr(np, "memmap", _forbid_mmap)

    tok_a = [15, 30, 31, 32, 30, 31, 33, 15, 30, 31, 32, 40, 41, 30, 31, 32]
    tok_b = [15, 50, 51, 52, 50, 51, 53, 50, 51, 52, 15, 30, 31, 32]
    val_tok = [15, 70, 71, 72, 73, 74]

    lex_dir = tmp_path / "lex"
    shard_a = _write_u16_bin(lex_dir / "part_00.bin", tok_a)
    shard_b = _write_u16_bin(lex_dir / "part_01.bin", tok_b)
    val_dir = tmp_path / "val"
    val_shard = _write_u16_bin(val_dir / "val.bin", val_tok)

    cfg = _make_cplm_cfg(vocab_size=128, lex=True, top_k=4)
    ref_head = CPLMPointerHead(cfg)
    stream_head = CPLMPointerHead(cfg)

    # Single-tensor reference: pass shard_a and shard_b with explicit carry break (None)
    ref_stats = ref_head.build_and_set_lexical_memory(
        [torch.tensor(tok_a, dtype=torch.int64), None, torch.tensor(tok_b, dtype=torch.int64)],
        bos_token_id=15,
        min_count=1,
    )
    # Tiny chunk_bytes=6 (3 uint16 tokens per read!) forces multiple chunk boundary crossings per shard.
    receipt_path = tmp_path / "out" / "cplm_lexical_receipt.json"
    receipt = build_cplm_lexical_memory_from_dir(
        stream_head,
        lexical_data_dir=lex_dir,
        max_tokens=1000,
        min_count=1,
        skip_tokens=0,
        bos_token_id=15,
        val_shard_paths=[val_shard],
        chunk_bytes=6,
        receipt_path=receipt_path,
    )

    assert receipt_path.is_file()
    saved_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert saved_receipt["io_mode"] == "streaming_rb_no_mmap"
    assert saved_receipt["disjointness"]["overlap_detected"] is False
    assert saved_receipt["total_tokens_read"] == len(tok_a) + len(tok_b)
    assert saved_receipt["uni_contexts"] == ref_stats["uni_contexts"]
    assert saved_receipt["bi_contexts"] == ref_stats["bi_contexts"]
    assert saved_receipt["stored_entries"] == ref_stats["stored_entries"]
    assert len(saved_receipt["slices"]) == 2
    assert len(saved_receipt["receipt_sha256"]) == 64

    for buf_name in (
        "lex_uni_keys",
        "lex_uni_ids",
        "lex_uni_cnts",
        "lex_bi_keys",
        "lex_bi_ids",
        "lex_bi_cnts",
    ):
        assert torch.equal(getattr(stream_head, buf_name), getattr(ref_head, buf_name)), buf_name

    # Verify shard-boundary isolation: last token of tok_a (32) must NOT transition to first token of tok_b if non-BOS.
    tok_c = [30, 31, 99]
    tok_d = [88, 89, 88]
    cross_dir = tmp_path / "cross"
    _write_u16_bin(cross_dir / "a.bin", tok_c)
    _write_u16_bin(cross_dir / "b.bin", tok_d)
    cross_head = CPLMPointerHead(cfg)
    build_cplm_lexical_memory_from_dir(cross_head, lexical_data_dir=cross_dir, min_count=1, chunk_bytes=4)
    # (99 -> 88) must NOT exist in uni_keys / uni_ids
    uni_k_list = cross_head.lex_uni_keys.tolist()
    assert 99 not in uni_k_list

    # Verify manifest.json real Orrery dict format (`shards.train_shards` + `shards.val`).
    man_dir = tmp_path / "manifest_lex"
    _write_u16_bin(man_dir / "train_000.bin", tok_a)
    _write_u16_bin(man_dir / "val.bin", val_tok)
    (man_dir / "manifest.json").write_text(
        json.dumps(
            {
                "shards": {
                    "train_shards": [{"filename": "train_000.bin"}],
                    "val": {"filename": "val.bin"},
                }
            }
        ),
        encoding="utf-8",
    )
    man_head = CPLMPointerHead(cfg)
    man_receipt = build_cplm_lexical_memory_from_dir(
        man_head, lexical_data_dir=man_dir, min_count=1, chunk_bytes=8
    )
    assert man_receipt["total_tokens_read"] == len(tok_a)
    assert man_receipt["disjointness"]["val_files_checked"] == 1

    # Fail-closed 1: lexical shard shares realpath with val shard
    with pytest.raises(ValueError, match="validation"):
        build_cplm_lexical_memory_from_dir(
            CPLMPointerHead(cfg), lexical_data_dir=val_dir, val_shard_paths=[val_shard]
        )

    # Fail-closed 2: renamed copy with identical SHA-256 content as val shard
    dup_dir = tmp_path / "dup_val"
    _write_u16_bin(dup_dir / "renamed_copy.bin", val_tok)
    with pytest.raises(ValueError, match="identical content"):
        build_cplm_lexical_memory_from_dir(
            CPLMPointerHead(cfg), lexical_data_dir=dup_dir, val_shard_paths=[val_shard]
        )

    # Fail-closed 3: lexical shard shares realpath with unbounded train shard
    with pytest.raises(ValueError, match="unbounded training shard"):
        build_cplm_lexical_memory_from_dir(
            CPLMPointerHead(cfg), lexical_data_dir=lex_dir, train_shard_paths=[shard_a]
        )

    # Fail-closed 4: overlapping token slice range in same shard
    with pytest.raises(ValueError, match="overlaps training slice"):
        build_cplm_lexical_memory_from_dir(
            CPLMPointerHead(cfg),
            lexical_data_dir=lex_dir,
            max_tokens=10,
            skip_tokens=4,
            train_slice_ranges=[(shard_a, 0, 8)],
        )

    # Disjoint slice range in same shard succeeds!
    disjoint_rec = build_cplm_lexical_memory_from_dir(
        CPLMPointerHead(cfg),
        lexical_data_dir=lex_dir,
        max_tokens=6,
        skip_tokens=8,
        min_count=1,
        train_slice_ranges=[(shard_a, 0, 8)],
    )
    assert disjoint_rec["slices"][0]["token_start"] == 8
    assert disjoint_rec["slices"][0]["token_end"] == 14
    assert disjoint_rec["disjointness"]["train_bounded_range_checks"] == 1

    # Fail-closed 5: skip past EOF
    with pytest.raises(ValueError, match="leaves 0 tokens"):
        build_cplm_lexical_memory_from_dir(
            CPLMPointerHead(cfg), lexical_data_dir=lex_dir, skip_tokens=10_000
        )

    # Fail-closed 6: odd byte length truncated shard
    odd_dir = tmp_path / "odd"
    odd_dir.mkdir()
    (odd_dir / "bad.bin").write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="odd byte length"):
        build_cplm_lexical_memory_from_dir(CPLMPointerHead(cfg), lexical_data_dir=odd_dir)

    # Fail-closed 7: path traversal in manifest
    trav_dir = tmp_path / "trav"
    trav_dir.mkdir()
    (trav_dir / "manifest.json").write_text(
        json.dumps({"shards": {"train": {"filename": "../val/val.bin"}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe"):
        build_cplm_lexical_memory_from_dir(CPLMPointerHead(cfg), lexical_data_dir=trav_dir)

    # Keep reference to shard_b used for clarity
    assert shard_b.is_file()


def test_cplm_lexical_cli_validation_and_sidecar_metadata(tmp_path: Path) -> None:
    # train_lm CLI flags & fail-closed validation
    parser = train_lm.build_arg_parser()
    args = parser.parse_args(
        [
            "--out",
            str(tmp_path / "run"),
            "--use-cplm-head",
            "--use-cplm-uncertainty-gate",
            "--use-cplm-support-tilt",
            "--use-cplm-novel-lexical-mem",
            "--cplm-lexical-max-tokens",
            "1234",
            "--cplm-lexical-top-k",
            "8",
            "--cplm-lexical-min-count",
            "3",
            "--cplm-lexical-disjoint-skip-tokens",
            "50",
            "--moe-zero-sync-dispatch",
        ]
    )
    assert args.use_cplm_novel_lexical_mem is True
    assert args.cplm_lexical_max_tokens == 1234
    assert args.cplm_lexical_top_k == 8
    assert args.cplm_lexical_min_count == 3
    assert args.cplm_lexical_disjoint_skip_tokens == 50
    assert args.moe_zero_sync_dispatch is True

    with pytest.raises(ValueError, match="--cplm-lexical-data-dir"):
        train_lm._validate_run_args(args)

    bad_dir_args = parser.parse_args(
        [
            "--out",
            str(tmp_path / "run2"),
            "--use-cplm-head",
            "--use-cplm-novel-lexical-mem",
            "--cplm-lexical-data-dir",
            str(tmp_path / "does_not_exist"),
        ]
    )
    with pytest.raises(ValueError, match="does not exist"):
        train_lm._validate_run_args(bad_dir_args)

    dangling_args = parser.parse_args(
        [
            "--out",
            str(tmp_path / "run3"),
            "--cplm-lexical-data-dir",
            str(tmp_path),
        ]
    )
    with pytest.raises(ValueError, match="requires --use-cplm-novel-lexical-mem"):
        train_lm._validate_run_args(dangling_args)

    # posttrain_code CLI parser exposes matching lexical flags
    pt_args = posttrain_code.build_parser().parse_args(
        [
            "--model",
            str(tmp_path),
            "--train",
            str(tmp_path / "t.jsonl"),
            "--validation",
            str(tmp_path / "v.jsonl"),
            "--out",
            str(tmp_path / "pt_out"),
            "--steps",
            "2",
            "--use-cplm-head",
            "--use-cplm-novel-lexical-mem",
            "--cplm-lexical-data-dir",
            str(tmp_path / "lex"),
            "--cplm-lexical-max-tokens",
            "500",
            "--cplm-lexical-top-k",
            "8",
            "--cplm-lexical-min-count",
            "2",
            "--cplm-lexical-disjoint-skip-tokens",
            "10",
        ]
    )
    assert pt_args.use_cplm_novel_lexical_mem is True
    assert pt_args.cplm_lexical_top_k == 8

    # End-to-end save/resume dynamic buffer sync + GGUF sidecar metadata receipt forwarding
    from orrery.tests.tokenizer_fixture import TINY_VOCAB_SIZE, tiny_tokenizer_dir

    cfg = _make_cplm_cfg(vocab_size=TINY_VOCAB_SIZE, lex=True, top_k=4, num_layers=1)
    model = OrreryForCausalLM(cfg).float()
    lex_dir = tmp_path / "lex_sidecar"
    _write_u16_bin(lex_dir / "s0.bin", [15, 20, 21, 22, 20, 21, 22, 20, 21, 23] * 3)
    ckpt_dir = tmp_path / "ckpt"
    receipt = build_cplm_lexical_memory_from_dir(
        model.cplm_head,
        lexical_data_dir=lex_dir,
        min_count=2,
        receipt_path=ckpt_dir / "cplm_lexical_receipt.json",
    )
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fresh_model = OrreryForCausalLM(cfg).float()
    assert fresh_model.cplm_head.lex_uni_keys.numel() == 0
    sync_dynamic_lexical_buffers(fresh_model, sd)
    fresh_model.load_state_dict(sd, strict=True)
    assert torch.equal(fresh_model.cplm_head.lex_uni_keys, model.cplm_head.lex_uni_keys)

    # Save HF checkpoint + copy fixture tokenizer (BOS=1) + export GGUF sidecar carries receipt metadata
    model.config.bos_token_id = 1
    model.save_pretrained(ckpt_dir)
    tok_dir = tiny_tokenizer_dir()
    for f in tok_dir.iterdir():
        if f.is_file():
            (ckpt_dir / f.name).write_bytes(f.read_bytes())

    out_gguf = tmp_path / "model.gguf"
    export_orrery_to_gguf(ckpt_dir, out_gguf, outtype="f32", write_modelfile=False)
    sidecar = out_gguf.with_suffix(out_gguf.suffix + ".cplm.safetensors")
    assert sidecar.is_file()
    from safetensors import safe_open

    with safe_open(str(sidecar), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        assert meta["orrery_cplm_use_novel_lexical_mem"] == "1"
        assert meta["orrery_cplm_lexical_top_k"] == "4"
        assert meta["orrery_cplm_lex_receipt_sha256"] == receipt["receipt_sha256"]
        assert meta["orrery_cplm_lex_tokens_read"] == str(receipt["total_tokens_read"])
        assert meta["orrery_cplm_lex_overlap_detected"] == "0"
        keys = set(sf.keys())
        for req in (
            "cplm_head.lex_uni_keys",
            "cplm_head.lex_uni_ids",
            "cplm_head.lex_uni_cnts",
            "cplm_head.lex_bi_keys",
            "cplm_head.lex_bi_ids",
            "cplm_head.lex_bi_cnts",
        ):
            assert req in keys


# ---------------------------------------------------------------------------
# Task 2 (Priority 5): Zero-host-sync MoE dispatch & vectorized PI updates
# ---------------------------------------------------------------------------


def _count_host_syncs(monkeypatch: pytest.MonkeyPatch, fn) -> tuple[Any, dict[str, int]]:
    counts = {"tolist": 0, "item": 0, "cpu": 0}
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item
    orig_cpu = torch.Tensor.cpu

    def _wrap_tolist(self):
        counts["tolist"] += 1
        return orig_tolist(self)

    def _wrap_item(self):
        counts["item"] += 1
        return orig_item(self)

    def _wrap_cpu(self, *args, **kwargs):
        counts["cpu"] += 1
        return orig_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "tolist", _wrap_tolist)
    monkeypatch.setattr(torch.Tensor, "item", _wrap_item)
    monkeypatch.setattr(torch.Tensor, "cpu", _wrap_cpu)
    try:
        res = fn()
    finally:
        monkeypatch.setattr(torch.Tensor, "tolist", orig_tolist)
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
        monkeypatch.setattr(torch.Tensor, "cpu", orig_cpu)
    return res, counts


def test_moe_zero_sync_dispatch_red_green_640_to_0(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(99)
    cfg = _make_moe_cfg(num_layers=20, num_experts=3, top_k=2, router_bias_mode="pi")
    ffns = [FlexOlmoMoEFFN(cfg).float().train() for _ in range(20)]
    xs = [torch.randn(1, 16, cfg.hidden_size) for _ in range(4)]

    # RED: legacy segmented dispatch performs 1 counts_i64.tolist() per layer per microbatch.
    def _run_segmented():
        for _mb in range(32):
            x = xs[_mb % len(xs)]
            for ffn in ffns:
                ffn.moe_dispatch_mode = "segmented"
                ffn(x)

    _, sync_red = _count_host_syncs(monkeypatch, _run_segmented)
    assert sync_red["tolist"] == 640, f"Expected 640 RED syncs, got {sync_red}"

    # GREEN: zero-sync padded dispatch performs 0 tolist / 0 item / 0 cpu syncs across all 640 calls!
    def _run_zero_sync():
        for _mb in range(32):
            x = xs[_mb % len(xs)]
            for ffn in ffns:
                ffn.moe_dispatch_mode = "padded_zero_sync"
                ffn(x)

    _, sync_green = _count_host_syncs(monkeypatch, _run_zero_sync)
    assert sync_green == {"tolist": 0, "item": 0, "cpu": 0}, f"Expected 0 GREEN syncs, got {sync_green}"


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("routing_case", ["balanced", "one_empty", "single_active"])
@pytest.mark.parametrize("pad_align", [1, 64, 128])
def test_moe_zero_sync_dispatch_exact_parity_and_alignment(
    top_k: int, use_mask: bool, routing_case: str, pad_align: int
) -> None:
    if routing_case == "single_active" and top_k > 1:
        pytest.skip("single_active requires top_k == 1")
    torch.manual_seed(2026)
    cfg = _make_moe_cfg(num_layers=1, num_experts=3, top_k=top_k, router_bias_mode="pi")
    ffn_seg = FlexOlmoMoEFFN(cfg).float().train()
    if routing_case == "one_empty":
        with torch.no_grad():
            ffn_seg.exp_probs_b[1] = -10.0
    elif routing_case == "single_active":
        with torch.no_grad():
            ffn_seg.exp_probs_b.fill_(-10.0)
            ffn_seg.exp_probs_b[2] = 10.0
    ffn_zs = copy.deepcopy(ffn_seg).float().train()
    ffn_seg.set_moe_dispatch_mode("segmented")
    ffn_zs.set_moe_dispatch_mode("padded_zero_sync")
    ffn_zs._routed_pad_align_override = pad_align

    seen_rows: list[int] = []
    if pad_align > 1:
        for exp in ffn_zs.experts:
            orig_fwd = exp.forward

            def _spy(inp, _orig=orig_fwd):
                seen_rows.append(int(inp.shape[0]))
                return _orig(inp)

            exp.forward = _spy  # type: ignore[method-assign]

    x_seg = torch.randn(3, 11, cfg.hidden_size, requires_grad=True)
    x_zs = x_seg.detach().clone().requires_grad_(True)
    mask = None
    if use_mask:
        mask = torch.ones((3, 11), dtype=torch.long)
        mask[0, 7:] = 0
        mask[2, 9:] = 0

    out_seg, aux_seg = ffn_seg(x_seg, attention_mask=mask)
    out_zs, aux_zs = ffn_zs(x_zs, attention_mask=mask)

    if pad_align > 1:
        assert seen_rows and all((r % pad_align) == 0 for r in seen_rows), seen_rows

    torch.testing.assert_close(out_zs, out_seg, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(aux_zs, aux_seg, atol=1e-7, rtol=1e-6)

    grad_out = torch.randn_like(out_seg)
    ((out_seg * grad_out).sum() + aux_seg).backward()
    ((out_zs * grad_out).sum() + aux_zs).backward()

    torch.testing.assert_close(x_zs.grad, x_seg.grad, atol=1e-6, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(ffn_zs.named_parameters(), ffn_seg.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None or float(p2.grad.abs().max()) == 0.0
        else:
            p2_g = torch.zeros_like(p1.grad) if p2.grad is None else p2.grad
            torch.testing.assert_close(p1.grad, p2_g, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("mode", ["sign", "pi"])
def test_vectorized_router_bias_update_sync_reduction_and_parity(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(321)
    cfg = _make_moe_cfg(num_layers=20, num_experts=3, top_k=2, router_bias_mode=mode)
    m_vec = OrreryForCausalLM(cfg).float()
    m_ref = copy.deepcopy(m_vec).float()

    vec_ffns = [m for m in m_vec.modules() if isinstance(m, FlexOlmoMoEFFN)]
    ref_ffns = [m for m in m_ref.modules() if isinstance(m, FlexOlmoMoEFFN)]
    for i, (fv, fr) in enumerate(zip(vec_ffns, ref_ffns, strict=True)):
        if i == 3:
            # Zero tokens (invalid)
            fv._expert_load_sum.zero_()
            fv._expert_load_tokens.zero_()
            fr._expert_load_sum.zero_()
            fr._expert_load_tokens.zero_()
        elif i == 7:
            # Corrupt non-finite load sum -> must NOT contaminate neighbors
            fv._expert_load_sum.copy_(torch.tensor([float("nan"), 1.0, 2.0]))
            fv._expert_load_tokens.fill_(10.0)
            fr._expert_load_sum.copy_(torch.tensor([float("nan"), 1.0, 2.0]))
            fr._expert_load_tokens.fill_(10.0)
        else:
            ls = torch.rand(3) * 20.0 + 1.0
            lt = ls.sum()
            fv._expert_load_sum.copy_(ls)
            fv._expert_load_tokens.fill_(lt)
            fr._expert_load_sum.copy_(ls)
            fr._expert_load_tokens.fill_(lt)
            if mode == "pi":
                integ = torch.randn(3) * 0.5
                fv._expert_load_integral.copy_(integ)
                fr._expert_load_integral.copy_(integ)

    # RED: legacy per-layer loop triggers 2 .item() syncs per valid layer + 1 per zero-token layer!
    updated_ref, sync_ref = _count_host_syncs(
        monkeypatch, lambda: sum(1 for m in ref_ffns if m.update_router_bias_())
    )
    assert updated_ref == 18
    assert sync_ref["item"] == 39, sync_ref  # 19*2 + 1*1 (layer 3 short-circuits after tok_val == 0)

    # GREEN: vectorized update triggers 1 aggregate .item() sync (or 0 with return_count=False)!
    updated_vec, sync_vec = _count_host_syncs(
        monkeypatch, lambda: m_vec.update_aux_loss_free_router_biases(return_count=True)
    )
    assert updated_vec == updated_ref == 18
    assert sync_vec == {"tolist": 0, "item": 1, "cpu": 0}, sync_vec

    for fv, fr in zip(vec_ffns, ref_ffns, strict=True):
        assert torch.isfinite(fv.exp_probs_b).all()
        torch.testing.assert_close(fv.exp_probs_b, fr.exp_probs_b, atol=0.0, rtol=0.0)
        torch.testing.assert_close(fv._expert_load_integral, fr._expert_load_integral, atol=0.0, rtol=0.0)
        assert float(fv._expert_load_tokens.item()) == 0.0

    # Zero-sync variant with return_count=False
    for fv in vec_ffns:
        fv._expert_load_sum.copy_(torch.tensor([3.0, 5.0, 2.0]))
        fv._expert_load_tokens.fill_(10.0)
    _, sync_zero = _count_host_syncs(
        monkeypatch, lambda: m_vec.update_aux_loss_free_router_biases(return_count=False)
    )
    assert sync_zero == {"tolist": 0, "item": 0, "cpu": 0}, sync_zero


def test_moe_zero_sync_dispatch_dynamo_friendly() -> None:
    torch.manual_seed(7)
    cfg = _make_moe_cfg(num_layers=1, num_experts=3, top_k=2, router_bias_mode="pi")
    ffn = FlexOlmoMoEFFN(cfg).float().eval()
    ffn.set_moe_dispatch_mode("padded_zero_sync")
    # Must NOT be decorated with @torch._dynamo.disable
    assert not hasattr(ffn._dispatch_routed_experts_zero_sync, "__dict__") or not ffn._dispatch_routed_experts_zero_sync.__dict__.get("_torchdynamo_disable", False)
    x = torch.randn(2, 16, cfg.hidden_size)
    exp = torch._dynamo.explain(ffn)(x)
    assert exp.break_reasons == [], f"Unexpected Dynamo graph breaks in padded_zero_sync MoE eval: {exp.break_reasons}"

    # Also verify Dynamo tracing in .train() mode WITH a 2D attention_mask (no graph breaks!).
    ffn_tr = FlexOlmoMoEFFN(cfg).float().train()
    ffn_tr.set_moe_dispatch_mode("padded_zero_sync")
    mask = torch.ones((2, 16), dtype=torch.long)
    mask[0, 11:] = 0
    exp_tr = torch._dynamo.explain(ffn_tr)(x, attention_mask=mask)
    assert exp_tr.break_reasons == [], f"Unexpected Dynamo graph breaks in padded_zero_sync MoE train+mask: {exp_tr.break_reasons}"


def test_wave9_audit_hardening_guards(tmp_path: Path) -> None:
    import argparse
    import os

    cfg = _make_cplm_cfg(vocab_size=128, lex=True, top_k=4)
    tok_a = [15, 30, 31, 32, 30, 31, 33, 15, 30, 31, 32]
    train_dir = tmp_path / "train"
    train_shard = _write_u16_bin(train_dir / "train_000.bin", tok_a)
    lex_dup_dir = tmp_path / "lex_dup_train"
    _write_u16_bin(lex_dup_dir / "renamed_train_copy.bin", tok_a)

    # 1. Renamed/copied training shard with identical SHA-256 content MUST fail closed.
    with pytest.raises(ValueError, match="identical content"):
        build_cplm_lexical_memory_from_dir(
            CPLMPointerHead(cfg),
            lexical_data_dir=lex_dup_dir,
            train_shard_paths=[train_shard],
        )

    # 2. Reject bool chunk_bytes / bos_token_id and >64 MiB chunk_bytes.
    with pytest.raises(ValueError, match="chunk_bytes"):
        build_cplm_lexical_memory_from_dir(CPLMPointerHead(cfg), lexical_data_dir=lex_dup_dir, chunk_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_bytes"):
        build_cplm_lexical_memory_from_dir(
            CPLMPointerHead(cfg), lexical_data_dir=lex_dup_dir, chunk_bytes=64 * 1024 * 1024 + 2
        )
    with pytest.raises(ValueError, match="bos_token_id"):
        build_cplm_lexical_memory_from_dir(CPLMPointerHead(cfg), lexical_data_dir=lex_dup_dir, bos_token_id=True)  # type: ignore[arg-type]

    # 3. Non-dict manifest JSON rejected.
    nondict_dir = tmp_path / "nondict_man"
    nondict_dir.mkdir()
    (nondict_dir / "manifest.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected dict"):
        build_cplm_lexical_memory_from_dir(CPLMPointerHead(cfg), lexical_data_dir=nondict_dir)

    # 4. Symlinked manifest.json escaping directory rejected (when OS permits symlink creation).
    sym_dir = tmp_path / "sym_man"
    sym_dir.mkdir()
    outside_man = tmp_path / "outside_manifest.json"
    outside_man.write_text("{}", encoding="utf-8")
    sym_created = False
    try:
        os.symlink(outside_man, sym_dir / "manifest.json")
        sym_created = True
    except (OSError, NotImplementedError):
        pass
    if sym_created:
        with pytest.raises(ValueError, match="outside directory"):
            build_cplm_lexical_memory_from_dir(CPLMPointerHead(cfg), lexical_data_dir=sym_dir)

    # 5. train_lm._compute_lexical_train_refs bounds ONLY on single-process sequential concat fresh runs.
    man = {"shards": {"train": {"filename": "train_000.bin"}}}
    base_ns = argparse.Namespace(
        data_dir=train_dir,
        steps=2,
        batch_size=1,
        grad_accum=1,
        seq_len=4,
        world_size=1,
        pack_mode="concat",
        randomize_data_order=False,
        doc_shuffle=False,
        allow_epochs=False,
    )
    _, _, ok_bounds = train_lm._compute_lexical_train_refs(
        base_ns, manifest_info=man, family_specs=[], family_manifests={}, resume_file=None, ddp_active=False
    )
    assert len(ok_bounds) == 1 and ok_bounds[0][1:] == (0, 8)

    for label, overrides in (
        ("randomize", {"randomize_data_order": True}),
        ("doc_shuffle", {"doc_shuffle": True}),
        ("allow_epochs", {"allow_epochs": True}),
        ("world_size_2", {"world_size": 2}),
        ("best_fit", {"pack_mode": "best_fit"}),
    ):
        ns = argparse.Namespace(**{**vars(base_ns), **overrides})
        _, _, bad_bounds = train_lm._compute_lexical_train_refs(
            ns, manifest_info=man, family_specs=[], family_manifests={}, resume_file=None, ddp_active=False
        )
        assert bad_bounds == [], f"{label} must NOT emit bounded train slice: {bad_bounds}"

    _, _, res_bounds = train_lm._compute_lexical_train_refs(
        base_ns, manifest_info=man, family_specs=[], family_manifests={}, resume_file=tmp_path / "ckpt", ddp_active=False
    )
    assert res_bounds == []
    _, _, ddp_bounds = train_lm._compute_lexical_train_refs(
        base_ns, manifest_info=man, family_specs=[], family_manifests={}, resume_file=None, ddp_active=True
    )
    assert ddp_bounds == []

    # 6. export_orrery_to_gguf fails closed on overlap_detected=True, corrupt receipt, and symlink escape.
    from orrery.tests.tokenizer_fixture import TINY_VOCAB_SIZE, tiny_tokenizer_dir

    exp_cfg = _make_cplm_cfg(vocab_size=TINY_VOCAB_SIZE, lex=True, top_k=4, num_layers=1)
    exp_cfg.bos_token_id = 1
    m = OrreryForCausalLM(exp_cfg).float()
    lex_ok_dir = tmp_path / "lex_ok"
    _write_u16_bin(lex_ok_dir / "s0.bin", [15, 20, 21, 22, 20, 21, 22, 20, 21, 23] * 3)
    ckpt_dir = tmp_path / "ckpt_audit"
    build_cplm_lexical_memory_from_dir(m.cplm_head, lexical_data_dir=lex_ok_dir, min_count=2)
    m.save_pretrained(ckpt_dir)
    for f in tiny_tokenizer_dir().iterdir():
        if f.is_file():
            (ckpt_dir / f.name).write_bytes(f.read_bytes())

    (ckpt_dir / "cplm_lexical_receipt.json").write_text(
        json.dumps(
            {
                "disjointness": {"overlap_detected": True},
                "total_tokens_read": 10,
                "receipt_sha256": "abc",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap_detected=True"):
        export_orrery_to_gguf(ckpt_dir, tmp_path / "ov.gguf", outtype="f32", write_modelfile=False)

    (ckpt_dir / "cplm_lexical_receipt.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        export_orrery_to_gguf(ckpt_dir, tmp_path / "corrupt.gguf", outtype="f32", write_modelfile=False)

    (ckpt_dir / "cplm_lexical_receipt.json").unlink()
    outside_rc = tmp_path / "outside_receipt.json"
    outside_rc.write_text(
        json.dumps(
            {
                "disjointness": {"overlap_detected": False},
                "total_tokens_read": 10,
                "receipt_sha256": "abc",
            }
        ),
        encoding="utf-8",
    )
    rc_sym_created = False
    try:
        os.symlink(outside_rc, ckpt_dir / "cplm_lexical_receipt.json")
        rc_sym_created = True
    except (OSError, NotImplementedError):
        pass
    if rc_sym_created:
        with pytest.raises(ValueError, match="outside checkpoint directory"):
            export_orrery_to_gguf(ckpt_dir, tmp_path / "sym.gguf", outtype="f32", write_modelfile=False)


# ---------------------------------------------------------------------------
# Task 3 (Priority 7): Unpadded / right-padded DPO SDPA mask elimination
# ---------------------------------------------------------------------------


def _run_with_sdpa_spy(monkeypatch: pytest.MonkeyPatch, fn) -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    orig_sdpa = F.scaled_dot_product_attention

    def _spy(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        mask_bytes = int(attn_mask.numel() * attn_mask.element_size()) if isinstance(attn_mask, torch.Tensor) else 0
        mask_shape = tuple(attn_mask.shape) if isinstance(attn_mask, torch.Tensor) else None
        calls.append({"mask_bytes": mask_bytes, "mask_shape": mask_shape, "is_causal": bool(is_causal)})
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", _spy)
    try:
        out = fn()
    finally:
        monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)
    return out, calls


def test_dpo_right_padding_eliminates_quadratic_sdpa_mask_with_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(555)
    cfg = _make_moe_cfg(num_layers=2, num_experts=3, top_k=2, router_bias_mode="pi", aux_coef=0.02)
    m_exp = OrreryForCausalLM(cfg).float().train()
    m_rp = copy.deepcopy(m_exp).float().train()

    rows = [
        {"input_ids": torch.randint(4, 60, (43,)).tolist(), "target_tokens": 17, "answer_start": 26},
        {"input_ids": torch.randint(4, 60, (19,)).tolist(), "target_tokens": 6, "answer_start": 13},
    ]
    batch = posttrain_code.collate_examples(rows, pad_id=0, device=torch.device("cpu"), causal_right_padding=False, padding_multiple=8)
    assert "attention_mask" in batch

    # RED: explicit boolean mask allocates [B, 1, T, T] bool tensors
    (lp_exp, aux_exp), calls_exp = _run_with_sdpa_spy(
        monkeypatch,
        lambda: posttrain_preferences.sequence_logprobs(
            m_exp, batch, chunk_size=16, return_aux_loss=True, causal_right_padding=False
        ),
    )
    assert all(c["mask_bytes"] > 0 and c["is_causal"] is False for c in calls_exp), calls_exp

    # GREEN: causal_right_padding=True skips quadratic mask (0 bytes, is_causal=True) while keeping router mask!
    (lp_rp, aux_rp), calls_rp = _run_with_sdpa_spy(
        monkeypatch,
        lambda: posttrain_preferences.sequence_logprobs(
            m_rp, batch, chunk_size=16, return_aux_loss=True, causal_right_padding=True
        ),
    )
    assert calls_rp and all(c["mask_bytes"] == 0 and c["is_causal"] is True for c in calls_rp), calls_rp

    torch.testing.assert_close(lp_rp, lp_exp, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(aux_rp, aux_exp, atol=1e-7, rtol=1e-6)

    (lp_exp.sum() + aux_exp).backward()
    (lp_rp.sum() + aux_rp).backward()
    for (n1, p1), (_, p2) in zip(m_rp.named_parameters(), m_exp.named_parameters(), strict=True):
        if p1.grad is None:
            assert p2.grad is None, n1
        else:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    # Router load statistics must be IDENTICAL (right-pad tokens excluded via 2D [B, T] mask).
    for (n1, b1), (_, b2) in zip(m_rp.named_buffers(), m_exp.named_buffers(), strict=True):
        if n1.endswith("_expert_load_sum") or n1.endswith("_expert_load_tokens"):
            torch.testing.assert_close(b1, b2, atol=1e-6, rtol=1e-6)

    # Unpadded batch: collate_examples omits attention_mask completely!
    unpadded_rows = [{"input_ids": torch.randint(4, 60, (32,)).tolist(), "target_tokens": 10, "answer_start": 22}]
    unpad_batch = posttrain_code.collate_examples(
        unpadded_rows, pad_id=0, device=torch.device("cpu"), causal_right_padding=False, padding_multiple=8
    )
    assert "attention_mask" not in unpad_batch
    _, calls_unpad = _run_with_sdpa_spy(
        monkeypatch, lambda: posttrain_preferences.sequence_logprobs(m_rp, unpad_batch, chunk_size=16)
    )
    assert calls_unpad and all(c["mask_bytes"] == 0 and c["is_causal"] is True for c in calls_unpad)

    # CPLM + right-padding parity check
    cplm_cfg = _make_cplm_cfg(vocab_size=64, lex=False, num_layers=2)
    cm_exp = OrreryForCausalLM(cplm_cfg).float().train()
    cm_rp = copy.deepcopy(cm_exp).float().train()
    c_lp_exp, c_calls_exp = _run_with_sdpa_spy(
        monkeypatch,
        lambda: posttrain_preferences.sequence_logprobs(cm_exp, batch, chunk_size=16, causal_right_padding=False),
    )
    c_lp_rp, c_calls_rp = _run_with_sdpa_spy(
        monkeypatch,
        lambda: posttrain_preferences.sequence_logprobs(cm_rp, batch, chunk_size=16, causal_right_padding=True),
    )
    assert all(c["mask_bytes"] > 0 for c in c_calls_exp)
    assert all(c["mask_bytes"] == 0 and c["is_causal"] is True for c in c_calls_rp)
    torch.testing.assert_close(c_lp_rp, c_lp_exp, atol=1e-6, rtol=1e-5)

    # Safety guard 1: packed_doc_mask=True (<|file_sep|>) ALWAYS keeps explicit doc mask even with causal_right_padding=True
    doc_cfg = _make_moe_cfg(num_layers=1, num_experts=3, top_k=2, intra_doc_mask=True)
    dm = OrreryForCausalLM(doc_cfg).float().train()
    doc_ids = torch.tensor([[15, 20, 21, 15, 22, 23, 0, 0]], dtype=torch.long)
    doc_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    _, doc_calls = _run_with_sdpa_spy(
        monkeypatch,
        lambda: dm.model(
            input_ids=doc_ids,
            attention_mask=doc_mask,
            use_cache=False,
            packed_doc_mask=True,
            causal_right_padding=True,
        ),
    )
    assert doc_calls and all(c["mask_bytes"] > 0 and c["is_causal"] is False for c in doc_calls), doc_calls

    # Safety guard 2: left-padded mask with default causal_right_padding=False keeps explicit mask
    lp_ids = torch.tensor([[0, 0, 15, 20, 21, 22]], dtype=torch.long)
    lp_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
    _, left_calls = _run_with_sdpa_spy(
        monkeypatch,
        lambda: m_exp.model(input_ids=lp_ids, attention_mask=lp_mask, use_cache=False),
    )
    assert left_calls and all(c["mask_bytes"] > 0 and c["is_causal"] is False for c in left_calls), left_calls

    # Verify score_pairs and run_sft_microbatches both eliminate quadratic SDPA masks!
    class _Tok:
        pad_token_id = 0

    pair_rows = [{"chosen": rows[0], "rejected": rows[1]}]
    _, pair_calls = _run_with_sdpa_spy(
        monkeypatch,
        lambda: posttrain_preferences.score_pairs(
            m_rp, _Tok(), pair_rows, torch.device("cpu"), 16, pair_pack_max_tokens=1024
        ),
    )
    assert pair_calls and all(c["mask_bytes"] == 0 and c["is_causal"] is True for c in pair_calls), pair_calls

    _, sft_calls = _run_with_sdpa_spy(
        monkeypatch,
        lambda: posttrain_code.run_sft_microbatches(
            m_rp, [rows], 0, torch.device("cpu"), causal_right_padding=False, padding_multiple=8
        ),
    )
    assert sft_calls and all(c["mask_bytes"] == 0 and c["is_causal"] is True for c in sft_calls), sft_calls
