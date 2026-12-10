"""F03-B: the checkpoint pipeline's HF export keeps the training-state dtype of precision-protected tensors.

The fixture is a tiny mixed-dtype training state in the SR-BF16 layout the trainer produces (2-D Linear weights in
BF16; RMSNorm / QK-norm gains, value-residual lambdas and the embedding in float32), saved with fused Q/K/V and gate/up
projections. Norm gains are float32 values that BF16 cannot hold; lambdas include -1.833 and 0.3141592741.

CPU only, tiny model, no network (the upload step is not run; its receipt is built by the pure helper it uses).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import GGML_TYPE_F32, read_gguf_header
from orrery.lowprec_training import apply_sr_bf16_weights
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir
from orrery.train_lm import computation_config

REPO_ROOT = Path(__file__).resolve().parents[2]
LAMBDAS = {"model.trunk.1.mixer.value_lam": -1.833, "model.trunk.2.mixer.value_lam": 0.3141592741}


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("ops_checkpoint_pipeline_precision_t",
                                                  str(REPO_ROOT / "orrery-zero" / "ops" / "checkpoint_pipeline.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def mixed_training_state(folder: Path, *, fused: bool = True) -> tuple[Path, dict[str, torch.Tensor], Path]:
    """Write a tiny SR-BF16-layout training state; return (state path, {canonical HF name: training tensor}, tokenizer
    dir). Shared with ``orrery-zero/eval/test_quant_gate_precision.py``."""
    tok_dir = tiny_tokenizer_dir()
    vocab = len(json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"])
    cfg = OrreryConfig(vocab_size=vocab, hidden_size=128, intermediate_size=256, num_prelude_layers=0,
                       num_trunk_layers=3, num_coda_layers=0, num_recursions=1, max_recursions=1,
                       num_attention_heads=4, num_key_value_heads=2, trunk_layer_types=["gqa"] * 3,
                       use_loop_cond=False, use_engram=False, num_experts=1, logit_softcap=0.0,
                       max_position_embeddings=512, tie_word_embeddings=True, attn_value_residual=True)
    torch.manual_seed(11)
    model = OrreryForCausalLM(cfg)
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if name.endswith("norm.weight"):
                prm.copy_(1.0 + 0.37 * torch.randn(prm.shape, generator=gen))
        for key, lam in LAMBDAS.items():
            model.get_parameter(key).fill_(lam)
    report = apply_sr_bf16_weights(model)  # Linear weights -> BF16; norms, lambdas, embeddings audited as float32
    assert report["fp32_guards_ok"] is True and report["converted_params"] > 0
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert {v.dtype for v in expected.values()} == {torch.float32, torch.bfloat16}
    for name, value in expected.items():
        if value.ndim <= 1:
            assert value.dtype == torch.float32 and bool((value.to(torch.bfloat16).float() != value).all()), name
    if fused:
        assert model.fuse_projections() > 0
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / "training_state.pt"
    sd = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}  # the compiled-model prefix the pipeline strips
    if fused:
        assert any(".qkv_proj." in k for k in sd) and any(".gate_up_proj." in k for k in sd)
    torch.save({"model_state_dict": sd, "step": 3, "tokens_seen": 1234,
                "extra": {"run_config": {"model_config": computation_config(cfg)}}}, state)
    return state, expected, tok_dir


def _safetensors(hf_dir: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(hf_dir / "model.safetensors"), "pt") as fh:
        return {k: fh.get_tensor(k) for k in fh.keys()}


@pytest.fixture(scope="module")
def cp():
    return _load_pipeline()


@pytest.mark.parametrize("outtype", ["bf16", "f16", "f32"])
def test_hf_export_preserves_protected_training_dtypes_and_records_every_conversion(cp, tmp_path, outtype):
    state, expected, tok_dir = mixed_training_state(tmp_path / "state")
    info, model, _ = cp.export_state_to_hf_and_gguf(state, tok_dir, tmp_path / "export", "stage-test", outtype=outtype)
    hf_dir, gguf = Path(info["hf_dir"]), Path(info["gguf_path"])

    stored = _safetensors(hf_dir)
    tied = stored.get("lm_head.weight")
    assert set(stored) <= set(expected) and set(expected) - set(stored) <= {"lm_head.weight"}
    for name, value in stored.items():
        train = expected[name]
        if train.ndim <= 1:  # protected: norm gains, QK-norm gains, value-residual lambdas
            assert value.dtype == train.dtype == torch.float32, name
            assert torch.equal(value, train), name
        else:  # matrices: BF16 (already BF16 in the SR layout; the float32 embedding is converted and recorded)
            assert value.dtype == torch.bfloat16, name
            assert torch.equal(value, train.to(torch.bfloat16)), name
    assert tied is None or torch.equal(tied, stored["model.embed_tokens.weight"])

    # the GGUF's float32 tensors hold the training values, not BF16-rounded copies
    header = read_gguf_header(gguf)
    for il in range(1, 3):
        name = f"blk.{il}.attn_v_residual.weight"
        assert header["tensors"][name]["type"] == GGML_TYPE_F32
    with gguf.open("rb") as fh:
        for gguf_name, hf_name in (("output_norm.weight", "model.norm.weight"),
                                   ("blk.0.attn_q_norm.weight", "model.trunk.0.mixer.q_norm.weight"),
                                   ("blk.1.attn_v_residual.weight", "model.trunk.1.mixer.value_lam"),
                                   ("blk.2.attn_v_residual.weight", "model.trunk.2.mixer.value_lam")):
            t = header["tensors"][gguf_name]
            assert t["type"] == GGML_TYPE_F32
            fh.seek(header["data_offset"] + t["offset"])
            raw = fh.read(4 * expected[hf_name].numel())
            assert raw == expected[hf_name].numpy().astype("<f4").tobytes(), gguf_name
    assert struct_value(gguf, header, "blk.1.attn_v_residual.weight") == torch.tensor(-1.833).item()

    # the manifest: per-tensor training dtype and stored dtype, with each conversion named
    prec = json.loads(json.dumps(info["precision"]))
    assert prec["policy"] == cp.EXPORT_PRECISION_POLICY
    tensors = prec["tensors"]
    assert set(tensors) == set(stored)
    for name, rec in tensors.items():
        assert rec["training_dtype"] == str(expected[name].dtype).removeprefix("torch.")
        assert rec["hf_dtype"] == str(stored[name].dtype).removeprefix("torch.")
        assert rec["converted"] is (rec["training_dtype"] != rec["hf_dtype"])
    assert tensors["model.embed_tokens.weight"] == {"training_dtype": "float32", "hf_dtype": "bfloat16", "converted": True}
    assert tensors["model.trunk.1.mixer.value_lam"] == {"training_dtype": "float32", "hf_dtype": "float32",
                                                         "converted": False}
    assert prec["converted"] == sorted(n for n, r in tensors.items() if r["converted"])
    assert prec["gguf_outtype"] == outtype

    # the in-memory model the smoke test receives has the exported dtypes
    params = dict(model.named_parameters())
    assert params["model.trunk.1.mixer.value_lam"].dtype == torch.float32
    assert params["model.trunk.0.mixer.q_proj.weight"].dtype == torch.bfloat16


def struct_value(gguf: Path, header: dict, name: str) -> float:
    import struct

    t = header["tensors"][name]
    with gguf.open("rb") as fh:
        fh.seek(header["data_offset"] + t["offset"])
        return struct.unpack("<f", fh.read(4))[0]


def test_mixed_dtype_hf_export_loads_through_from_pretrained(cp, tmp_path):
    state, expected, tok_dir = mixed_training_state(tmp_path / "state")
    info, _, _ = cp.export_state_to_hf_and_gguf(state, tok_dir, tmp_path / "export", "stage-test", outtype="bf16")
    hf_dir = Path(info["hf_dir"])
    ids = torch.tensor([[1, 5, 9, 2, 7]])

    bf16 = OrreryForCausalLM.from_pretrained(str(hf_dir), dtype=torch.bfloat16, local_files_only=True).eval()
    # dtype=bfloat16 casts everything except value_lam, which the model constructs as float32 (an existing contract)
    kept = {n for n, p in bf16.named_parameters() if p.dtype != torch.bfloat16}
    assert kept == set(LAMBDAS)
    for name in LAMBDAS:  # so the float32 training lambdas arrive intact even on a bfloat16 load
        assert torch.equal(bf16.get_parameter(name).detach(), expected[name]), name
    with torch.no_grad():
        assert torch.isfinite(bf16(ids).logits.float()).all()

    fp32 = OrreryForCausalLM.from_pretrained(str(hf_dir), dtype=torch.float32, local_files_only=True).eval()
    params = dict(fp32.named_parameters())
    for name, value in expected.items():
        if value.ndim <= 1:
            assert torch.equal(params[name].detach(), value), name
    with torch.no_grad():
        assert torch.isfinite(fp32(ids).logits).all()


def test_stage_receipt_records_precision_and_that_native_parity_was_not_run(cp):
    export_info = {"stage_label": "stage-test", "params": 10, "attn_value_residual": True, "step": 3, "main_tokens": 5,
                   "global_tokens": 5, "gguf_path": "x/model.gguf", "gguf_bytes": 1, "gguf_sha256": "a" * 64,
                   "precision": {"policy": cp.EXPORT_PRECISION_POLICY, "tensors": {}, "converted": []}}
    receipt = cp.build_stage_receipt(export_info, {"ok": True}, {"available": True, "ok": True}, {})
    assert receipt["native_parity"]["status"] == "not run"
    assert receipt["release_status"] == "private archival backup, not a certified runtime release"
    assert receipt["precision"] == export_info["precision"]
    assert receipt["faithful_cpu_smoke"] == {"ok": True}
    assert receipt["sonder_infer_cpu_smoke"] == {"available": True, "ok": True}


def test_the_returned_model_is_mixed_and_the_smoke_runs_it_at_the_exported_precision(cp, tmp_path):
    state, expected, tok_dir = mixed_training_state(tmp_path / "state")
    _, model, tok = cp.export_state_to_hf_and_gguf(state, tok_dir, tmp_path / "export", "stage-test", outtype="bf16")
    with torch.no_grad(), pytest.raises(RuntimeError):  # mixed BF16 / float32 cannot run as returned (the contract)
        model(torch.tensor([[1, 2, 3]]))
    smoke = cp.test_faithful_cpu_pytorch(model, tok, max_new_tokens=2)
    assert smoke["ok"] is True and smoke["all_finite"] is True and len(smoke["prompts"]) == len(cp.SMOKE_PROMPTS)
    assert smoke["param_dtype"] == "float32 (from mixed export)"
    params = dict(model.named_parameters())
    assert {p.dtype for p in params.values()} == {torch.float32}
    for name, value in expected.items():  # the smoke ran exactly the exported values
        if name in params:
            want = value if value.ndim <= 1 else value.to(torch.bfloat16)
            assert torch.equal(params[name].detach(), want.float()), name


def test_with_gguf_false_writes_only_the_hf_directory(cp, tmp_path):
    state, _expected, tok_dir = mixed_training_state(tmp_path / "state")
    info, _model, _tok = cp.export_state_to_hf_and_gguf(state, tok_dir, tmp_path / "export", "stage-test", with_gguf=False)
    assert not list((tmp_path / "export").glob("*.gguf")) and not (tmp_path / "export" / "RUNTIME_NOTE.txt").exists()
    assert not {"gguf_path", "gguf_bytes", "gguf_sha256", "runtime_note"} & set(info)
    assert (Path(info["hf_dir"]) / "model.safetensors").is_file() and info["precision"]["policy"]
