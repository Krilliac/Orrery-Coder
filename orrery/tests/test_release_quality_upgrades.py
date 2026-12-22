"""Unit tests for release quality & training/export upgrades:
  1. ResFormer value-residual quantization protection (9.31x layer-0 noise guard) + --imatrix in export_gguf.py
  2. Single-document cap (--max-doc-tokens) + overall_capped_clean + overall_macro_clean + --rank-by in eval_val_by_lang.py
  3. WSM (wsm-1sqrt, wsm-linear, wsm-sqrt) irregular-grid averaging + benign HF metadata canonicalization in average_checkpoints.py
  4. Opt-in narrow-GQA (k_proj / v_proj) OCP FP8 filter (--ocp-fp8-skip-narrow-kv) in lowprec_training.py / train_lm.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


def test_resformer_quantize_tensor_types_pins_v0_and_amplified_upper_layers() -> None:
    from orrery.export_gguf import resformer_quantize_tensor_types

    lambdas = {
        1: 0.85,
        2: 0.72,
        13: -1.23,   # |1 - (-1.23)| = 2.23 >= 1.5 -> protect!
        14: 0.60,
        18: -2.05,   # |1 - (-2.05)| = 3.05 (9.31x variance) -> protect!
    }
    overrides = resformer_quantize_tensor_types(lambdas, quantize="Q4_K_M")
    assert ("blk.0.attn_v.weight", "f16") in overrides
    assert ("blk.13.attn_v.weight", "q8_0") in overrides
    assert ("blk.18.attn_v.weight", "q8_0") in overrides
    # Mild positive layers should not be needlessly promoted
    assert all(pat != "blk.1.attn_v.weight" for pat, _ in overrides)
    assert all(pat != "blk.14.attn_v.weight" for pat, _ in overrides)

    # For Q8_0 target, keep blk.0.attn_v at f16, skip redundant q8_0 upper overrides
    q8_overrides = resformer_quantize_tensor_types(lambdas, quantize="Q8_0")
    assert q8_overrides == [("blk.0.attn_v.weight", "f16")]

    # Non-ResFormer (empty lambdas) emits nothing
    assert resformer_quantize_tensor_types({}, quantize="Q4_K_M") == []


def test_export_gguf_passes_tensor_type_and_imatrix_to_llama_quantize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import orrery.export_gguf as eg
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    cfg = OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=3,
        num_coda_layers=0,
        num_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        trunk_layer_types=["gqa"] * 3,
        attn_value_residual=True,
        logit_softcap=0.0,
        use_chunked_ce=False,
        max_position_embeddings=128,
    )
    model = OrreryForCausalLM(cfg)
    with torch.no_grad():
        model.model.trunk[1].mixer.value_lam.fill_(0.8)
        model.model.trunk[2].mixer.value_lam.fill_(-1.8)  # 1 - (-1.8) = 2.8 >= 1.5
    model.save_pretrained(ckpt, safe_serialization=True)
    tok = Tokenizer(models.BPE({f"t{i}": i for i in range(64)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(ckpt / "tokenizer.json"))

    imatrix = tmp_path / "calib.dat"
    imatrix.write_bytes(b"IMATRIX")
    fake_bin = tmp_path / "llama-quantize"
    fake_bin.write_bytes(b"BIN")

    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        # Create output file so stat() succeeds
        out_p = Path(cmd[-2])
        out_p.write_bytes(b"GGUF_Q")
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(eg.subprocess, "run", fake_run)
    info = eg.export_orrery_to_gguf(
        ckpt,
        tmp_path / "out_q4.gguf",
        outtype="f16",
        quantize="Q4_K_M",
        quantize_bin=fake_bin,
        imatrix=imatrix,
        protect_value_residual=True,
        write_modelfile=False,
    )
    assert "--imatrix" in captured_cmd
    assert str(imatrix) in captured_cmd
    assert "--tensor-type" in captured_cmd
    assert "blk.0.attn_v.weight=f16" in captured_cmd
    assert "blk.2.attn_v.weight=q8_0" in captured_cmd
    assert "blk.1.attn_v.weight=q8_0" not in captured_cmd
    assert info["value_residual_protected_tensors"] == [
        ["blk.0.attn_v.weight", "f16"],
        ["blk.2.attn_v.weight", "q8_0"],
    ]


def test_wsm_weights_and_benign_hf_metadata_canonicalization(tmp_path: Path) -> None:
    from orrery.average_checkpoints import AverageError, average_checkpoints, make_weights

    # Uniform grid wsm-linear matches uniform 1/n
    w_lin_eq = make_weights(4, "wsm-linear", None, None)
    assert w_lin_eq == pytest.approx([0.25, 0.25, 0.25, 0.25], abs=1e-6)

    # wsm-sqrt gives strictly higher weight to newer checkpoints on uniform grid
    w_sqrt = make_weights(4, "wsm-sqrt", None, None)
    assert sum(w_sqrt) == pytest.approx(1.0)
    assert w_sqrt[-1] > w_sqrt[0] > 0

    # wsm-1sqrt on irregular committed_tokens sums to 1 and stays strictly positive
    toks = [10.841e9, 11.038e9, 11.352e9, 12.008e9]
    w_1sqrt = make_weights(4, "wsm-1sqrt", None, None, tokens=toks)
    assert sum(w_1sqrt) == pytest.approx(1.0)
    assert all(x > 0 for x in w_1sqrt)

    # Benign transformers 4.49 vs 5.24 metadata differences should average cleanly when arch + tokenizer.json match
    t1 = {"w": torch.tensor([1.0, 2.0])}
    t2 = {"w": torch.tensor([3.0, 4.0])}
    d1, d2 = tmp_path / "c1", tmp_path / "c2"
    d1.mkdir()
    d2.mkdir()
    save_file(t1, str(d1 / "model.safetensors"), metadata={"format": "pt"})
    save_file(t2, str(d2 / "model.safetensors"), metadata={"format": "pt"})
    (d1 / "config.json").write_text(json.dumps({
        "model_type": "orrery", "hidden_size": 8, "torch_dtype": "bfloat16", "transformers_version": "4.49.0",
    }), encoding="utf-8")
    (d2 / "config.json").write_text(json.dumps({
        "model_type": "orrery", "hidden_size": 8, "dtype": "bfloat16", "tie_word_embeddings": True, "transformers_version": "5.24.1",
    }), encoding="utf-8")
    (d1 / "tokenizer.json").write_text("IDENTICAL_TOK", encoding="utf-8")
    (d2 / "tokenizer.json").write_text("IDENTICAL_TOK", encoding="utf-8")
    (d1 / "tokenizer_config.json").write_text('{"a": 1, "extra_449": true}', encoding="utf-8")
    (d2 / "tokenizer_config.json").write_text('{"a": 1}', encoding="utf-8")
    (d1 / "milestone.json").write_text(json.dumps({"committed_tokens": 1000}), encoding="utf-8")
    (d2 / "milestone.json").write_text(json.dumps({"committed_tokens": 2000}), encoding="utf-8")

    receipt = average_checkpoints([d1, d2], tmp_path / "merged", mode="wsm-1sqrt")
    assert receipt["mode"] == "wsm-1sqrt"
    # Output config copied from newest dir (d2)
    assert json.loads((tmp_path / "merged" / "config.json").read_text())["transformers_version"] == "5.24.1"
    got = load_file(str(tmp_path / "merged" / "model.safetensors"))["w"]
    assert torch.isfinite(got).all()

    # Architectural diff MUST still fail closed
    d3 = tmp_path / "c3"
    d3.mkdir()
    save_file(t2, str(d3 / "model.safetensors"), metadata={"format": "pt"})
    (d3 / "config.json").write_text(json.dumps({"model_type": "orrery", "hidden_size": 16, "dtype": "bfloat16"}), encoding="utf-8")
    (d3 / "tokenizer.json").write_text("IDENTICAL_TOK", encoding="utf-8")
    with pytest.raises(AverageError):
        average_checkpoints([d1, d3], tmp_path / "bad_out")


def test_eval_val_by_lang_capped_clean_and_macro_clean() -> None:
    from orrery.eval_val_by_lang import (
        FamilyParams,
        ModelScore,
        build_attribution,
        rank_labels,
        result_for,
    )

    # Build a synthetic slice with 1 giant Python doc (50 scored targets) and 2 small Rust docs (5 targets each)
    # Token IDs: 1 = <|file_sep|>, 2 = 'a' (1 byte), 3 = 'b' (1 byte)
    # Header decoding maps doc 0 -> "big.py\n", doc 1 -> "a.rs\n", doc 2 -> "b.rs\n"
    seq = [1, 10] + [2] * 50 + [1, 11] + [2] * 5 + [1, 12] + [2] * 5
    batch = torch.tensor([seq], dtype=torch.long)
    byte_table = torch.ones(20, dtype=torch.int64)

    def decode(ids: list[int]) -> str:
        if 10 in ids:
            return "big.py\n"
        if 11 in ids:
            return "a.rs\n"
        if 12 in ids:
            return "b.rs\n"
        return "x.txt\n"

    attr = build_attribution([batch], byte_table, doc_start_id=1, decode=decode, params=FamilyParams(), max_doc_tokens=8)
    assert attr.max_doc_tokens == 8
    # Giant doc had >8 targets, capped to 8; small docs keep all their targets
    assert attr.doc_capped_tokens[1] == 8
    assert attr.doc_capped_tokens[2] <= 8

    # Construct ModelScore where big doc has terrible NLL overall, tiny NLL in first 8 tokens
    score = ModelScore(
        nll={"python": 100.0, "rust": 10.0},
        packed_doc_mask=True,
        doc_nll=[0.0, 100.0, 5.0, 5.0],
        doc_capped_nll=[0.0, 4.0, 5.0, 5.0],
    )
    res_a = result_for("ckpt_a", {}, attr, score)
    assert "overall_capped_clean" in res_a
    assert "overall_macro_clean" in res_a
    cap = res_a["overall_capped_clean"]
    assert cap["max_doc_tokens"] == 8
    assert cap["max_doc_token_share"] < 0.5
    assert cap["effective_docs_neff"] > 2.5

    # Compare ranking by overall vs capped_clean
    score_b = ModelScore(
        nll={"python": 50.0, "rust": 10.0},
        packed_doc_mask=True,
        doc_nll=[0.0, 50.0, 5.0, 5.0],
        doc_capped_nll=[0.0, 12.0, 5.0, 5.0],
    )
    res_b = result_for("ckpt_b", {}, attr, score_b)
    assert rank_labels([res_a, res_b], rank_by="overall") == ["ckpt_b", "ckpt_a"]
    assert rank_labels([res_a, res_b], rank_by="capped_clean") == ["ckpt_a", "ckpt_b"]


def test_ocp_fp8_skip_narrow_kv_filter() -> None:
    from orrery.lowprec_training import is_ocp_fp8_eligible_linear

    q_proj = nn.Linear(2048, 2048, bias=False)
    k_proj = nn.Linear(2048, 512, bias=False)
    v_proj = nn.Linear(2048, 512, bias=False)
    o_proj = nn.Linear(2048, 2048, bias=False)
    gate_proj = nn.Linear(2048, 5632, bias=False)

    # Default behavior unchanged (all 5 eligible)
    assert is_ocp_fp8_eligible_linear(k_proj, "model.trunk.0.mixer.k_proj") is True
    assert is_ocp_fp8_eligible_linear(v_proj, "model.trunk.0.mixer.v_proj") is True

    # Opt-in skip_narrow_kv=True skips narrow N=512 k_proj/v_proj while keeping q/o/gate eligible
    assert is_ocp_fp8_eligible_linear(k_proj, "model.trunk.0.mixer.k_proj", skip_narrow_kv=True) is False
    assert is_ocp_fp8_eligible_linear(v_proj, "model.trunk.0.mixer.v_proj", skip_narrow_kv=True) is False
    assert is_ocp_fp8_eligible_linear(q_proj, "model.trunk.0.mixer.q_proj", skip_narrow_kv=True) is True
    assert is_ocp_fp8_eligible_linear(o_proj, "model.trunk.0.mixer.o_proj", skip_narrow_kv=True) is True
    assert is_ocp_fp8_eligible_linear(gate_proj, "model.trunk.0.ffn.gate_proj", skip_narrow_kv=True) is True
