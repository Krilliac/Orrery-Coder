"""Wave-15D CPU-only tests: Daybreak ORR-01, Wave-18 lane07 (W16.13/W16.15/W16.16), and varlen CPU metadata prep."""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import io
import json
import math
import os
import pickle
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import coder_chat
from orrery import data_pipeline as dp
from orrery import modeling_orrery as mo
from orrery import train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.family_mix import parse_family_specs
from orrery.modeling_orrery import (
    OrreryForCausalLM,
    _checkpoint_dir_has_fused_keys,
    _consume_precomputed_rocm_varlen_meta,
    _extract_pickle_keys_safe,
    build_varlen_cu_seqlens_from_ids,
    set_precomputed_rocm_varlen_meta,
)


def _write_minimal_cfg(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=37,
        hidden_size=16,
        intermediate_size=32,
        num_trunk_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
    )
    (ckpt_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")


def _write_zip_bin(ckpt_dir: Path, pkl_bytes: bytes) -> None:
    _write_minimal_cfg(ckpt_dir)
    with zipfile.ZipFile(ckpt_dir / "pytorch_model.bin", "w") as zf:
        zf.writestr("archive/data.pkl", pkl_bytes)


# ---------------------------------------------------------------------------
# 1. Daybreak wave18/lane01 ORR-01 — bounded non-executing pickle key parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
def test_orr01_pickle_parser_dict_and_ordered_dict_protocols(protocol: int) -> None:
    plain_dict = {"plain.weight": 1, "note": "model.trunk.0.ffn.gate_up_proj.weight"}
    fused_dict = {"model.trunk.0.ffn.gate_up_proj.weight": 1, "plain.weight": 2}
    nested_dict = {
        "plain.weight": {
            "model.trunk.0.ffn.gate_up_proj.weight": "model.trunk.0.mixer.qkv_proj.weight",
            "deep": ["model.trunk.0.ffn.gate_up_proj.weight"],
        }
    }
    plain_od = collections.OrderedDict(plain_dict)
    fused_od = collections.OrderedDict(fused_dict)

    assert _extract_pickle_keys_safe(pickle.dumps(plain_dict, protocol=protocol)) == ["plain.weight", "note"]
    assert _extract_pickle_keys_safe(pickle.dumps(plain_od, protocol=protocol)) == ["plain.weight", "note"]
    assert _extract_pickle_keys_safe(pickle.dumps(fused_dict, protocol=protocol)) == [
        "model.trunk.0.ffn.gate_up_proj.weight",
        "plain.weight",
    ]
    assert _extract_pickle_keys_safe(pickle.dumps(fused_od, protocol=protocol)) == [
        "model.trunk.0.ffn.gate_up_proj.weight",
        "plain.weight",
    ]
    assert _extract_pickle_keys_safe(pickle.dumps(nested_dict, protocol=protocol)) == ["plain.weight"]


def test_orr01_checkpoint_dir_fused_key_detection_and_false_positive_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbid_torch_load(*_a, **_kw):
        raise AssertionError("torch.load must not be called for ZIP pytorch_model.bin")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)

    # Fused-looking string stored solely as a dict value -> False (both dict and OrderedDict).
    d_val_dict = tmp_path / "val_dict"
    _write_zip_bin(d_val_dict, pickle.dumps({"plain.weight": "model.trunk.0.ffn.gate_up_proj.weight"}, protocol=4))
    assert _checkpoint_dir_has_fused_keys(d_val_dict) is False

    d_val_od = tmp_path / "val_od"
    buf = io.BytesIO()
    torch.save(
        collections.OrderedDict(
            [
                ("plain.weight", torch.zeros(2, 2)),
                ("metadata_note", "model.trunk.0.ffn.gate_up_proj.weight"),
                ("nested", {"model.trunk.0.ffn.gate_up_proj.weight": 1}),
                ("gqa_note", "model.trunk.0.mixer.qkv_proj.weight"),
            ]
        ),
        buf,
    )
    _write_minimal_cfg(d_val_od)
    (d_val_od / "pytorch_model.bin").write_bytes(buf.getvalue())
    assert _checkpoint_dir_has_fused_keys(d_val_od) is False

    # Real fused gate_up_proj key -> True.
    d_fused = tmp_path / "fused"
    buf2 = io.BytesIO()
    torch.save(collections.OrderedDict([("_orig_mod.model.trunk.0.ffn.gate_up_proj.weight", torch.zeros(2, 2))]), buf2)
    _write_minimal_cfg(d_fused)
    (d_fused / "pytorch_model.bin").write_bytes(buf2.getvalue())
    assert _checkpoint_dir_has_fused_keys(d_fused) is True

    # Real GQA fused qkv_proj key -> True; non-GQA prefix -> False.
    d_qkv = tmp_path / "qkv"
    _write_zip_bin(d_qkv, pickle.dumps({"model.trunk.0.mixer.qkv_proj.weight": 0}, protocol=2))
    assert _checkpoint_dir_has_fused_keys(d_qkv) is True

    d_qkv_other = tmp_path / "qkv_other"
    _write_zip_bin(d_qkv_other, pickle.dumps({"model.trunk.99.mixer.qkv_proj.weight": 0}, protocol=2))
    assert _checkpoint_dir_has_fused_keys(d_qkv_other) is False


def test_orr01_memoized_key_and_ordered_dict_reduce_pairs() -> None:
    # Hand-crafted proto 4: EMPTY_DICT; key="model.trunk.0.ffn.gate_up_proj.weight"; MEMOIZE(0); val=None; SETITEM;
    # BINGET(0); val=1; SETITEM; STOP.
    key_b = b"model.trunk.0.ffn.gate_up_proj.weight"
    pkl_memo = (
        b"\x80\x04}"
        + b"\x8c"
        + bytes([len(key_b)])
        + key_b
        + b"\x94"  # MEMOIZE key as 0
        + b"N"  # value None
        + b"s"  # SETITEM
        + b"h\x00"  # BINGET 0 (reuses memoized string key)
        + b"K\x01"  # value 1
        + b"s"  # SETITEM
        + b"."
    )
    assert _extract_pickle_keys_safe(pkl_memo) == [
        "model.trunk.0.ffn.gate_up_proj.weight",
        "model.trunk.0.ffn.gate_up_proj.weight",
    ]

    # Hand-crafted OrderedDict([(k, v)]) passed via REDUCE 1-tuple of list of 2-tuples.
    pkl_od_pairs = (
        b"\x80\x02"
        b"ccollections\nOrderedDict\n"
        b"]\x8c\x0cplain.weight\x8c\x18fake.gate_up_proj.weight\x86a"
        b"\x85R."
    )
    assert _extract_pickle_keys_safe(pkl_od_pairs) == ["plain.weight"]


@pytest.mark.parametrize(
    "bad_pkl,match",
    [
        (b"\x80\x04}", "STOP"),
        (pickle.dumps(["model.trunk.0.ffn.gate_up_proj.weight"], protocol=4), "expected dict"),
        (pickle.dumps("model.trunk.0.ffn.gate_up_proj.weight", protocol=4), "expected dict"),
        (pickle.dumps(42, protocol=4), "expected dict"),
        (b"\x80\x04}h\x05Ns.", "missing memo entry"),
        (b"\x80\x04}(K\x01u.", "odd item count"),
        (b"\x80\x04}}b.", "BUILD on root dict"),
        (b"\x80\x04\x82\x01.", "EXT1"),
    ],
)
def test_orr01_malformed_and_unsupported_roots_fail_closed(bad_pkl: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _extract_pickle_keys_safe(bad_pkl)


def test_orr01_real_nn_module_state_dict_metadata_and_non_string_entry_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbid_torch_load(*_a, **_kw):
        raise AssertionError("torch.load must not be called for ZIP pytorch_model.bin")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)

    # Real OrreryForCausalLM.state_dict() attaches _metadata (emits BUILD on root OrderedDict).
    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=37,
        hidden_size=16,
        intermediate_size=32,
        num_trunk_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
    )
    model = OrreryForCausalLM(cfg)
    plain_sd = model.state_dict()
    assert hasattr(plain_sd, "_metadata")
    # Inject a fused-looking string ONLY inside _metadata (must NOT false-positive!).
    plain_sd._metadata["note"] = {"fake": "model.trunk.0.ffn.gate_up_proj.weight"}
    for proto in (2, 4):
        d_plain = tmp_path / f"real_plain_p{proto}"
        _write_minimal_cfg(d_plain)
        buf = io.BytesIO()
        torch.save(plain_sd, buf, pickle_protocol=proto)
        (d_plain / "pytorch_model.bin").write_bytes(buf.getvalue())
        assert _checkpoint_dir_has_fused_keys(d_plain) is False

    # Real OrderedDict state_dict with _metadata AND an actual fused key -> True.
    fused_sd = model.state_dict()
    fused_sd["model.trunk.0.ffn.gate_up_proj.weight"] = torch.zeros(2, 2)
    d_fused = tmp_path / "real_fused"
    _write_minimal_cfg(d_fused)
    buf_f = io.BytesIO()
    torch.save(fused_sd, buf_f)
    (d_fused / "pytorch_model.bin").write_bytes(buf_f.getvalue())
    assert _checkpoint_dir_has_fused_keys(d_fused) is True

    # Repeated memoized non-string pair construction must hit the unconditional entry cap.
    # Build a 500-item list of (0, 0) pairs, memoize it as 0, then REDUCE(dict, (list,)) 501 times -> 250,500 > 250,000.
    parts = [b"\x80\x04]("]
    for _ in range(500):
        parts.append(b"K\x00K\x00\x86")
    parts.append(b"e\x94")  # LIST + MEMOIZE as 0
    parts.append(b"\x8c\x08builtins\x8c\x04dict\x93\x94")  # STACK_GLOBAL dict + MEMOIZE as 1
    for _ in range(501):
        parts.append(b"h\x01h\x00\x85R")  # REDUCE(dict, (memo[0],))
        parts.append(b"0")  # POP
    parts.append(b"h\x01)\x81.")  # return empty dict at STOP
    with pytest.raises(ValueError, match="dict entry bound"):
        _extract_pickle_keys_safe(b"".join(parts))


# ---------------------------------------------------------------------------
# 2. Wave-18 lane07 W16.13 — 2-stage split_block_at + trainer wiring
# ---------------------------------------------------------------------------


def _w1613_config(**overrides) -> OrreryConfig:
    return OrreryConfig.minimal_pretrain_core(
        vocab_size=37,
        hidden_size=16,
        intermediate_size=32,
        num_trunk_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        bos_token_id=1,
        intra_doc_mask=True,
        attn_value_residual=True,
        **overrides,
    )


def _w1613_build(overrides: dict, freeze_router: bool) -> OrreryForCausalLM:
    torch.manual_seed(191)
    model = OrreryForCausalLM(_w1613_config(**overrides)).train()
    model.z_loss_coef = 0.013
    if freeze_router:
        for name, param in model.named_parameters():
            if name.endswith(".ffn.router.weight"):
                param.requires_grad_(False)
    return model


@pytest.mark.parametrize(
    "case_name,opts,forward_opts,freeze_router",
    [
        ("dense", {}, {}, False),
        ("moe", {"num_experts": 3, "num_experts_per_tok": 2, "router_aux_loss_coef": 0.07}, {}, False),
        ("mtp", {"mtp_steps": 2, "chunked_ce_size": 3}, {"return_logits": True}, False),
        (
            "moe_mtp",
            {"num_experts": 3, "num_experts_per_tok": 2, "router_aux_loss_coef": 0.07, "mtp_steps": 2, "chunked_ce_size": 3},
            {},
            False,
        ),
        ("moe_frozen_routers", {"num_experts": 3, "num_experts_per_tok": 2, "router_aux_loss_coef": 0.07}, {}, True),
        ("mtp_pure_ce", {"mtp_steps": 2}, {"return_pure_ce": True}, False),
    ],
)
def test_w1613_split_block_at_matches_monolithic_loss_and_grads(
    case_name: str, opts: dict, forward_opts: dict, freeze_router: bool
) -> None:
    torch.set_num_threads(2)
    ids = torch.tensor([[1, 8, 17, 6, 1, 4, 12, 22, 25], [1, 29, 3, 1, 5, 13, 9, 23, 11]])
    labels = ids.clone()
    labels[0, 3] = -100
    labels[1, 6] = -100

    model = _w1613_build(opts, freeze_router)
    ref_out = model(input_ids=ids, labels=labels, **forward_opts)
    ref_out.loss.backward()
    ref_terms = {k: (None if getattr(ref_out, k) is None else getattr(ref_out, k).detach().item())
                 for k in ("loss", "ce_loss", "z_loss", "aux_loss", "mtp_loss")}
    ref_logits = None if ref_out.logits is None else ref_out.logits.detach().clone()
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    for mid in (1, 2, 3):
        model.zero_grad(set_to_none=True)
        calls = []
        orig_run_blocks = model.model.run_blocks

        def traced(hidden, ctx, layer_range, v_first=None):
            res = orig_run_blocks(hidden, ctx, layer_range, v_first=v_first)
            calls.append((layer_range, v_first, res))
            return res

        with patch.object(model.model, "run_blocks", side_effect=traced):
            out = model(input_ids=ids, labels=labels, split_block_at=mid, **forward_opts)
        assert [c[0] for c in calls] == [(0, mid), (mid, 4)]
        assert calls[0][1] is None
        assert calls[0][2].v_first is not None and calls[1][1] is calls[0][2].v_first
        assert calls[1][1].requires_grad
        out.loss.backward()

        for k, ref_v in ref_terms.items():
            val = None if getattr(out, k) is None else getattr(out, k).detach().item()
            if ref_v is None:
                assert val is None, (case_name, mid, k, val)
            else:
                assert abs(val - ref_v) <= 1e-6, (case_name, mid, k, ref_v, val)
        if ref_logits is not None:
            torch.testing.assert_close(out.logits, ref_logits, rtol=0.0, atol=1e-6)
        cur_grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        assert cur_grads.keys() == ref_grads.keys()
        for n, g in cur_grads.items():
            abs_err = (g - ref_grads[n]).abs().max().item()
            assert abs_err <= 1e-6, (case_name, mid, n, abs_err)


def test_w1613_asymmetric_router_aux_aggregation_and_preflights() -> None:
    model = _w1613_build({"num_experts": 3, "num_experts_per_tok": 2, "router_aux_loss_coef": 0.07}, False)
    ids = torch.tensor([[1, 8, 17, 6], [1, 4, 12, 22]])
    labels = ids.clone()
    seen_aux = {}
    orig_head = model.head_loss

    def capture_head(hidden, labels_arg, **kwargs):
        seen_aux["val"] = kwargs.get("aux_loss")
        return orig_head(hidden, labels_arg, **kwargs)

    # S1=1.0, n1=1 and S2=7.0, n2=3 -> exact (1+7)/(1+3) = 2.0.
    fake_stages = [
        SimpleNamespace(hidden=torch.zeros(2, 4, 16), v_first=None, aux_sum=torch.tensor(1.0), aux_layers=1),
        SimpleNamespace(hidden=torch.zeros(2, 4, 16), v_first=None, aux_sum=torch.tensor(7.0), aux_layers=3),
    ]
    with patch.object(model.model, "run_blocks", side_effect=fake_stages), patch.object(
        model, "head_loss", side_effect=capture_head
    ):
        model(input_ids=ids, labels=labels, split_block_at=1)
    assert seen_aux["val"].item() == pytest.approx(2.0, abs=0.0)

    # Negative preflights run before prepare_ctx.
    with patch.object(model.model, "prepare_ctx", side_effect=AssertionError("preflight ran too late")):
        for bad_split in (True, 0, 4, -1, 1.5):
            with pytest.raises(ValueError, match="integer"):
                model(input_ids=ids, labels=labels, split_block_at=bad_split)
        with pytest.raises(ValueError, match="matching labels"):
            model(input_ids=ids, split_block_at=2)
        with pytest.raises(ValueError, match="uncached"):
            model(input_ids=ids, labels=labels, split_block_at=2, use_cache=True)
        with pytest.raises(ValueError, match="num_recursions=2"):
            model(input_ids=ids, labels=labels, split_block_at=2, num_recursions=2)
        model.enable_cplm_head(cplm_dim=8)
        with pytest.raises(ValueError, match="cplm pointer output head"):
            model(input_ids=ids, labels=labels, split_block_at=2)

    parser = train_lm.build_arg_parser()
    assert parser.parse_args([]).split_block_at is None
    assert parser.parse_args(["--split-block-at", "2"]).split_block_at == 2


# ---------------------------------------------------------------------------
# 3. Wave-18 lane07 W16.15 — greedy recurrent contrastive chat decoding
# ---------------------------------------------------------------------------


def test_w1615_loop_contrastive_formula_and_preflights() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(7115)
    config = OrreryConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_prelude_layers=0,
        num_trunk_layers=1,
        num_coda_layers=0,
        prelude_layer_types=[],
        trunk_layer_types=["gqa"],
        coda_layer_types=[],
        num_recursions=2,
        max_recursions=2,
        use_loop_cond=True,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        num_experts_per_tok=1,
        use_chunked_ce=False,
        max_position_embeddings=32,
        logit_softcap=0.0,
    )
    actual = OrreryForCausalLM(config).float().eval()
    ids = torch.tensor([[1, 3, 5]], dtype=torch.long)
    with torch.inference_mode():
        output = actual.model(ids, num_recursions=2, capture_recursion=1, use_cache=False, return_dict=True)
        final_logits = actual.lm_head(output.last_hidden_state[:, -1:, :]).float()
        early_logits = actual.lm_head(output.captured_hidden[:, -1:, :]).float()
        actual_cd = actual.loop_contrastive_logits(ids, alpha=0.5, plausibility_tau=0.1, use_cache=False)
        expected = 1.5 * final_logits - 0.5 * early_logits
        expected.masked_fill_(
            final_logits < math.log(0.1) + final_logits.max(-1, keepdim=True).values,
            torch.finfo(torch.float32).min,
        )
        torch.testing.assert_close(actual_cd, expected, atol=0.0, rtol=0.0)
        assert float((final_logits - early_logits).abs().max()) > 0.0
        g1 = coder_chat.generate_loop_contrastive(actual, ids, max_new_tokens=2)
        g2 = coder_chat.generate_loop_contrastive(actual, ids, max_new_tokens=2)
        assert torch.equal(g1, g2)

    class _Trunk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = []

        def forward(self, input_ids, **kwargs):
            self.calls.append((input_ids.clone(), kwargs))
            shape = (*input_ids.shape, 3)
            return SimpleNamespace(
                last_hidden_state=torch.tensor([2.0, 1.0, -10.0]).expand(shape),
                captured_hidden=torch.tensor([4.0, -2.0, 0.0]).expand(shape),
            )

    class _Synthetic(torch.nn.Module):
        loop_contrastive_logits = OrreryForCausalLM.loop_contrastive_logits

        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(num_recursions=2, max_position_embeddings=32, logit_softcap=0)
            self.delta_head = None
            self.cplm_head = None
            self.model = _Trunk()
            self.lm_head = torch.nn.Identity()
            self.generate_calls = 0

        def generate(self, input_ids, attention_mask, **kwargs):
            self.generate_calls += 1
            return torch.cat((input_ids, torch.zeros(input_ids.shape[0], 1, dtype=torch.long)), dim=1)

    fixture = _Synthetic()
    f_ids = torch.tensor([[0, 1], [1, 1]], dtype=torch.long)
    mask = torch.tensor([[0, 1], [1, 1]], dtype=torch.long)
    chosen = coder_chat.generate_loop_contrastive(fixture, f_ids, attention_mask=mask, max_new_tokens=2, alpha=1.0)
    assert chosen[:, -2:].tolist() == [[1, 1], [1, 1]]
    assert fixture.model.calls[-2][1]["position_ids"].tolist() == [[1, 0], [0, 1]]

    stopped = coder_chat.generate_loop_contrastive(
        fixture, f_ids, attention_mask=mask, max_new_tokens=4, alpha=1.0, eos_token_id=1, pad_token_id=0
    )
    assert stopped.shape[1] == f_ids.shape[1] + 1

    for bad_opts in (
        {"num_recursions": 1},
        {"num_recursions": True},
        {"early_recursion": 0},
        {"early_recursion": 2},
        {"alpha": -1.0},
        {"alpha": float("nan")},
        {"plausibility_tau": 0.0},
        {"plausibility_tau": 1.1},
        {"max_new_tokens": 0},
    ):
        before = len(fixture.model.calls)
        with pytest.raises(ValueError):
            coder_chat.generate_loop_contrastive(fixture, f_ids, **bad_opts)
        assert len(fixture.model.calls) == before

    for head in ("delta_head", "cplm_head"):
        setattr(fixture, head, object())
        before = len(fixture.model.calls)
        with pytest.raises(ValueError, match="output heads"):
            coder_chat.generate_loop_contrastive(fixture, f_ids)
        assert len(fixture.model.calls) == before
        setattr(fixture, head, None)

    with pytest.raises(ValueError, match="bool"):
        coder_chat.generate_loop_contrastive(fixture, f_ids, max_new_tokens=2, eos_token_id=True, pad_token_id=0)

    tok = SimpleNamespace(pad_token_id=0, eos_token_id=2, convert_tokens_to_ids=lambda _t: 2)
    with patch.object(coder_chat, "configure_chat_tokenizer", return_value=tok), patch.object(
        coder_chat, "is_tool_tokenizer", return_value=False
    ), patch.object(coder_chat, "validate_messages", side_effect=lambda msgs, *a: msgs), patch.object(
        coder_chat, "conversation_token_ids", return_value=[1, 1]
    ), patch.object(coder_chat, "decode_tails", side_effect=lambda _t, rows, _tool: [str(r[0]) for r in rows]):
        assert coder_chat.generate_responses(fixture, tok, ["test"], "cpu", max_new_tokens=1) == ["0"]
        gen_before = fixture.generate_calls
        assert (
            coder_chat.generate_responses(
                fixture, tok, ["test"], "cpu", max_new_tokens=1, loop_contrastive=True, loop_alpha=1.0
            )
            == ["1"]
        )
        assert fixture.generate_calls == gen_before
        with pytest.raises(ValueError, match="temperature=0"):
            coder_chat.generate_responses(fixture, tok, ["test"], "cpu", temperature=0.5, loop_contrastive=True)


# ---------------------------------------------------------------------------
# 4. Wave-18 lane07 W16.16 — confined zero-mmap standalone AST span report loader
# ---------------------------------------------------------------------------


def _make_ast_fixture(directory: Path, report_name: str = "ast_spans.json"):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"shards": {"train_shards": []}}
    records = []
    for i in range(2):
        shard = f"train_{i:03d}.bin"
        token_bytes = bytes([i + 1, 0, i + 2, 0])
        marks = bytes([0x81 + i, 0x88 + i])
        filename = f"train_{i:03d}.astb"
        (directory / filename).write_bytes(marks)
        sha = hashlib.sha256(token_bytes).hexdigest()
        manifest["shards"]["train_shards"].append({"filename": shard, "sha256": sha})
        records.append(
            {
                "filename": filename,
                "shard": shard,
                "sha256": hashlib.sha256(marks).hexdigest(),
                "shard_sha256": sha,
            }
        )
    report = {"sidecars": records}
    report_path = directory / report_name
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return manifest, report, report_path


def test_w1616_ast_report_merge_digests_bounds_and_zero_mmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mmap as _mmap

    def _forbid_mmap(*_a, **_kw):
        raise AssertionError("mmap must never be called by standalone AST report loader")

    monkeypatch.setattr(_mmap, "mmap", _forbid_mmap)

    manifest, report, path = _make_ast_fixture(tmp_path / "family_a")
    got = dp.sidecar_specs_from_ast_report(path, manifest)
    assert tuple(p.name for p in got["ast"].paths) == ("train_000.astb", "train_001.astb")
    assert got["ast"].verified and got["ast"].fill_inserted == 0 and got["ast"].fill_pad == 0

    if os.name == "nt":
        ext_root = "\\\\?\\" + str(path.parent.resolve())
        ext = dp.sidecar_specs_from_ast_report(path.resolve(), manifest, report_root=ext_root)
        assert ext["ast"].paths == got["ast"].paths

    def _write_and_load(obj):
        path.write_text(json.dumps(obj), encoding="utf-8")
        return dp.sidecar_specs_from_ast_report(path, manifest)

    swapped = copy.deepcopy(report)
    swapped["sidecars"].reverse()
    with pytest.raises(ValueError, match="was built for shard"):
        _write_and_load(swapped)

    tampered = copy.deepcopy(report)
    tampered["sidecars"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 differs"):
        _write_and_load(tampered)

    _write_and_load(report)
    sc_path = path.parent / report["sidecars"][0]["filename"]
    orig_bytes = sc_path.read_bytes()
    sc_path.write_bytes(bytes([orig_bytes[0] ^ 1]) + orig_bytes[1:])
    with pytest.raises(ValueError, match="sha256 differs"):
        dp.sidecar_specs_from_ast_report(path, manifest)
    sc_path.write_bytes(orig_bytes)

    traversal = copy.deepcopy(report)
    traversal["sidecars"][0]["filename"] = "../outside.astb"
    with pytest.raises(ValueError, match="plain file name"):
        _write_and_load(traversal)

    _write_and_load(report)
    with pytest.raises(ValueError, match="outside"):
        dp.sidecar_specs_from_ast_report(path, manifest, report_root=tmp_path / "family_b")

    with pytest.raises(ValueError, match="local paths"):
        dp.sidecar_specs_from_ast_report(r"\\server\share\ast_spans.json", manifest, report_root=path.parent)

    huge = tmp_path / "oversized.json"
    with huge.open("wb") as fh:
        fh.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="exceeds 16 MiB"):
        dp.sidecar_specs_from_ast_report(huge, manifest)

    # Train merge + per-family override + empty-string disable + resume identity.
    args = argparse.Namespace(
        fim_rate=0.5,
        fim_mode="ast",
        fim_ast_sidecar="ast",
        fim_ast_report="ast_spans.json",
        sidecars=None,
        loss_mask_sidecar=None,
    )
    merged = train_lm._manifest_sidecar_specs(args, manifest, path.parent, "family_a")
    assert merged["ast"] == got["ast"]

    existing = copy.deepcopy(manifest)
    existing["sidecars"] = {
        "ast": {"train_shards": [{"filename": r["filename"], "sha256": r["sha256"]} for r in report["sidecars"]]}
    }
    with pytest.raises(ValueError, match="duplicate sidecar name"):
        train_lm._manifest_sidecar_specs(args, existing, path.parent, "family_a")

    m2, _r2, p2 = _make_ast_fixture(tmp_path / "family_b", "custom.json")
    entries = []
    for name, directory, item, rname in (
        ("a", path.parent, manifest, "ast_spans.json"),
        ("b", p2.parent, m2, "custom.json"),
        ("c", path.parent, existing, ""),
    ):
        mp = directory / "manifest.json"
        mp.write_text(json.dumps(item), encoding="utf-8")
        entries.append({"name": name, "manifest": str(mp), "weight": 1, "fim_ast_report": rname})
    fams = parse_family_specs(entries)
    args.fim_ast_report = "   "
    with pytest.raises(ValueError, match="whitespace-only"):
        train_lm._manifest_sidecar_specs(args, manifest, path.parent, "family_a")

    args.fim_ast_report = "global.json"
    for fam, item in zip(fams, (manifest, m2, existing)):
        eff = train_lm._effective_family_args(args, fam)
        specs = train_lm._manifest_sidecar_specs(eff, item, fam.data_dir, fam.name)
        assert len(specs["ast"].paths) == 2
        assert eff.fim_ast_report == fam.fim_ast_report

    bad_fam = copy.deepcopy(entries[:1])
    bad_fam[0]["fim_ast_report"] = "../escape.json"
    with pytest.raises(ValueError, match="inside the family"):
        parse_family_specs(bad_fam)

    parser = train_lm.build_arg_parser()
    id_args = parser.parse_args(
        ["--fim-rate", "0.5", "--fim-mode", "ast", "--fim-ast-report", "global.json", "--data-families", json.dumps(entries)]
    )
    identity = train_lm._data_order_config(id_args)
    assert identity["fim_ast_report"] == "global.json"
    assert [f["fim_ast_report"] for f in identity["families"]] == ["ast_spans.json", "custom.json", ""]


def test_w1616_ast_report_rejects_symlink_and_has_inline_barriers(tmp_path: Path) -> None:
    import inspect

    src = inspect.getsource(dp._open_ast_report_file)
    assert "if not current_abs.startswith(root_abs_pfx):" in src
    assert "if not path_abs.startswith(root_abs_pfx):" in src
    assert "if not path_real.startswith(root_pfx):" in src
    assert "if not handle_real_nc.startswith(root_pfx):" in src
    assert "if not candidate.startswith(root_pfx) or os.path.dirname(candidate) != walk_real:" in src
    assert "if not leaf_candidate.startswith(root_pfx) or os.path.dirname(leaf_candidate) != walk_real:" in src
    assert "if not recheck_real.startswith(root_pfx):" in src
    assert "prev_fd = directory_fd" in src
    assert "fd_owned = False" in src

    manifest, _report, path = _make_ast_fixture(tmp_path / "sym_dir")
    link = tmp_path / "report_link.json"
    try:
        link.symlink_to(path)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this host: {exc}")
    with pytest.raises(ValueError, match="symlink|reparse|outside"):
        dp.sidecar_specs_from_ast_report(link, manifest)


# ---------------------------------------------------------------------------
# 5. Wave-18 lane08 Rank #4 — build_varlen_cu_seqlens_from_ids CPU prep wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows",
    [
        [[1, 5, 6, 1, 7, 8]],  # multi-doc single row
        [[1, 1, 5, 6], [1, 9, 10, 1]],  # consecutive BOS and trailing BOS
        [[5, 6, 7, 1], [8, 9, 10, 11]],  # no leading BOS + no BOS row
        [[1, 2, 3, 4], [1, 5, 1, 6], [7, 1, 8, 9]],  # varied per-row boundaries
    ],
)
def test_varlen_cu_seqlens_from_ids_matches_doc_ids_builder(rows: list[list[int]]) -> None:
    bos_id = 1
    ids = torch.tensor(rows, dtype=torch.long)
    doc_ids = (ids == bos_id).long().cumsum(dim=-1)
    cu_a, max_a = build_varlen_cu_seqlens_from_ids(ids, bos_id)
    cu_b, max_b = mo._build_varlen_cu_seqlens(doc_ids)
    assert cu_a.dtype == torch.int32 and cu_a.device.type == "cpu"
    assert torch.equal(cu_a, cu_b)
    assert max_a == max_b


def test_varlen_cu_seqlens_from_ids_edges_and_validation() -> None:
    cu0, m0 = build_varlen_cu_seqlens_from_ids(torch.empty((0, 4), dtype=torch.long), 1)
    assert cu0.tolist() == [0] and m0 == 0
    cu1, m1 = build_varlen_cu_seqlens_from_ids(torch.empty((2, 0), dtype=torch.long), 1)
    assert cu1.tolist() == [0] and m1 == 0
    with pytest.raises(ValueError, match="rank-2"):
        build_varlen_cu_seqlens_from_ids(torch.tensor([1, 2, 3]), 1)

    # Cross-dtype/shape/negative max_len rejected cleanly on consume; 4-entry FIFO keeps prefetches.
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    set_precomputed_rocm_varlen_meta(ids, torch.tensor([0, 4], dtype=torch.int64), 4)
    assert _consume_precomputed_rocm_varlen_meta(ids) is None
    set_precomputed_rocm_varlen_meta(ids, torch.tensor([0, 4], dtype=torch.int32), -1)
    assert _consume_precomputed_rocm_varlen_meta(ids) is None
    mo._PRECOMPUTED_ROCM_VARLEN.clear()

    b1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    b2 = torch.tensor([[1, 5, 1, 6]], dtype=torch.long)
    set_precomputed_rocm_varlen_meta(b1, torch.tensor([0, 4], dtype=torch.int32), 4)
    set_precomputed_rocm_varlen_meta(b2, torch.tensor([0, 2, 4], dtype=torch.int32), 2)
    r1 = _consume_precomputed_rocm_varlen_meta(b1)
    r2 = _consume_precomputed_rocm_varlen_meta(b2)
    assert r1 is not None and r1[0].tolist() == [0, 4] and r1[1] == 4
    assert r2 is not None and r2[0].tolist() == [0, 2, 4] and r2[1] == 2
    assert not mo._PRECOMPUTED_ROCM_VARLEN


def test_varlen_loader_prep_and_prepare_ctx_consume_avoid_d2h_sync(tmp_path: Path) -> None:
    bos_id = 1
    data_dir = tmp_path / "varlen_data"
    data_dir.mkdir()
    tokens = np.array([1, 5, 6, 7, 1, 8, 9, 10, 1, 11, 12, 1, 13, 14, 15, 16], dtype=np.uint16)
    shard_path = data_dir / "train_000.bin"
    shard_path.write_bytes(tokens.tobytes())
    loader = dp.PinnedShardLoader(
        shard_path,
        batch_size=2,
        seq_len=8,
        bos_id=bos_id,
        pin_memory=False,
        allow_epochs=True,
    )
    loader._rocm_varlen_bos_id = bos_id
    loader._force_varlen_meta = True
    try:
        with patch.object(mo, "build_varlen_cu_seqlens_from_ids", wraps=mo.build_varlen_cu_seqlens_from_ids) as spy_build:
            x, _y = loader.next_batch(torch.device("cpu"))
        assert spy_build.call_count == 1
        assert len(mo._PRECOMPUTED_ROCM_VARLEN) == 1

        cfg = OrreryConfig.minimal_pretrain_core(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_trunk_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=32,
            bos_token_id=bos_id,
            intra_doc_mask=True,
        )
        model = OrreryForCausalLM(cfg).train()
        with patch.object(mo, "_build_varlen_cu_seqlens", side_effect=AssertionError("D2H fallback must not run")):
            ctx = model.model.prepare_ctx(x)
            assert ctx.attn_ctx is not None
            assert ctx.attn_ctx._rocm_varlen_meta is not None
            cu, max_len = ctx.attn_ctx.varlen_meta()
        expected_cu, expected_max = build_varlen_cu_seqlens_from_ids(x, bos_id)
        assert torch.equal(cu, expected_cu)
        assert max_len == expected_max
        assert not mo._PRECOMPUTED_ROCM_VARLEN

        # Fallback path when no precomputed metadata was registered.
        ctx_fb = model.model.prepare_ctx(x)
        assert ctx_fb.attn_ctx is not None and ctx_fb.attn_ctx._rocm_varlen_meta is None
        cu_fb, max_fb = ctx_fb.attn_ctx.varlen_meta()
        assert torch.equal(cu_fb, expected_cu)
        assert max_fb == expected_max
    finally:
        loader.close()
        mo._PRECOMPUTED_ROCM_VARLEN.clear()
