"""F03: one precision contract from training state through the numeric release gate.

The gate's numeric check compares llama-server on the reference GGUF with a float32 PyTorch model whose weights were
rounded to what the GGUF stores, so that only compute error is left. These tests pin that contract across components
instead of testing the rounding loop on its own:

- the reference the production numeric closure hands to ``numeric_check`` holds, tensor by tensor and bit for bit, the
  values the exported GGUF stores (BF16 / F16 / F32 exports; tied and untied output; a fused Q/K/V and gate/up
  checkpoint layout), on a checkpoint whose RMSNorm / QK-norm gains are float32 values that neither BF16 nor F16 can
  hold and whose value-residual scalars include lambda = -1.833 and lambda = 0.3141592741;
- the same holds for a GGUF produced by the checkpoint pipeline from a mixed-dtype training state, and the protected
  tensors equal the training-state values themselves (original state -> HF artifact -> GGUF).

CPU only, tiny models, no network, no llama.cpp binary: the server is never started (the numeric closure is stopped at
``numeric_check`` with the reference in hand).
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE), str(HERE / "multilang")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quant_release_gate as G  # noqa: E402
from orrery import export_gguf  # noqa: E402
from orrery.tests.test_gguf_export import _save_small_model  # noqa: E402
from orrery.tests.test_push_quant_gate import Q8_0, _gguf  # noqa: E402

LAMBDAS = {"model.trunk.1.mixer.value_lam": -1.833, "model.trunk.2.mixer.value_lam": 0.3141592741}
N_LAYERS = 3


def _not_representable(t: torch.Tensor) -> bool:
    """True when every element of the float32 tensor changes under both BF16 and F16 rounding."""
    t = t.detach().float()
    return bool((t.to(torch.bfloat16).float() != t).all() and (t.to(torch.float16).float() != t).all())


def _mixed_checkpoint(folder: Path, *, tied: bool = True, fused: bool = False, **overrides):
    """Save a tiny value-residual checkpoint with float32 norm gains and lambdas that BF16/F16 cannot hold."""
    model = _save_small_model(folder, attn_value_residual=True, num_trunk_layers=N_LAYERS,
                              trunk_layer_types=["gqa"] * N_LAYERS, tie_word_embeddings=tied, **overrides)
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if name.endswith("norm.weight"):
                prm.copy_(1.0 + 0.37 * torch.randn(prm.shape, generator=gen))
        for key, lam in LAMBDAS.items():
            model.get_parameter(key).fill_(lam)
    for name, prm in model.named_parameters():
        if name.endswith("norm.weight") or name in LAMBDAS:
            assert _not_representable(prm), name
    model.save_pretrained(folder, safe_serialization=True)
    if fused:  # the training layout: save_pretrained writes canonical keys, so store the fused state dict directly
        from safetensors.torch import save_file

        assert model.fuse_projections() > 0
        sd = {k: v.contiguous() for k, v in model.state_dict().items() if not (tied and k == "lm_head.weight")}
        assert "model.trunk.0.mixer.qkv_proj.weight" in sd and "model.trunk.0.ffn.ffn.gate_up_proj.weight" in sd
        save_file(sd, str(folder / "model.safetensors"), metadata={"format": "pt"})
        model.unfuse_projections()
    return model


def _stored(gguf: Path, header: dict, name: str) -> torch.Tensor:
    """The values one GGUF tensor stores, as float32, in PyTorch shape (BF16 / F16 / F32 only)."""
    info = header["tensors"][name]
    numel = int(np.prod(info["dims"]))
    width = {export_gguf.GGML_TYPE_F32: 4, export_gguf.GGML_TYPE_F16: 2, export_gguf.GGML_TYPE_BF16: 2}[info["type"]]
    with gguf.open("rb") as fh:
        fh.seek(header["data_offset"] + info["offset"])
        raw = fh.read(numel * width)
    if info["type"] == export_gguf.GGML_TYPE_F32:
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif info["type"] == export_gguf.GGML_TYPE_F16:
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    else:
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    return torch.from_numpy(arr.copy()).reshape(tuple(reversed(info["dims"])))


def _sources(n_layers: int, *, tied: bool) -> dict[str, str]:
    """{GGUF tensor: the float32 reference parameter it was written from} for the dense value-residual fixture
    (written out by hand here, independent of the code under test)."""
    out = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight"}
    if not tied:
        out["output.weight"] = "lm_head.weight"
    for i in range(n_layers):
        p = f"model.trunk.{i}"
        out.update({
            f"blk.{i}.attn_norm.weight": f"{p}.attn_norm.weight",
            f"blk.{i}.attn_q.weight": f"{p}.mixer.q_proj.weight",
            f"blk.{i}.attn_k.weight": f"{p}.mixer.k_proj.weight",
            f"blk.{i}.attn_v.weight": f"{p}.mixer.v_proj.weight",
            f"blk.{i}.attn_output.weight": f"{p}.mixer.o_proj.weight",
            f"blk.{i}.attn_q_norm.weight": f"{p}.mixer.q_norm.weight",
            f"blk.{i}.attn_k_norm.weight": f"{p}.mixer.k_norm.weight",
            f"blk.{i}.ffn_norm.weight": f"{p}.ffn_norm.weight",
            f"blk.{i}.ffn_gate.weight": f"{p}.ffn.ffn.gate_proj.weight",
            f"blk.{i}.ffn_up.weight": f"{p}.ffn.ffn.up_proj.weight",
            f"blk.{i}.ffn_down.weight": f"{p}.ffn.ffn.down_proj.weight",
        })
        if i > 0:
            out[f"blk.{i}.attn_v_residual.weight"] = f"{p}.mixer.value_lam"
    return out


def _gate_reference(monkeypatch, tmp_path: Path, ckpt: Path, reference_gguf: Path):
    """Run the gate's production ``main`` with ``--hf-checkpoint`` up to ``numeric_check`` and return (the float32
    reference model the closure hands it, the receipt). No server is started; the run voids at the capture."""
    captured = []

    def capture(url, model, tok, *, tolerance, **_kw):
        captured.append(model)
        raise RuntimeError("reference captured")

    monkeypatch.setattr(G, "numeric_check", capture)

    @contextlib.contextmanager
    def serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
        assert Path(gguf) == reference_gguf
        yield "http://127.0.0.1:9"

    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"precision")
    binary = tmp_path / "bin" / "llama-server"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"x")
    receipt = G.main(["--reference-gguf", str(reference_gguf), "--quant", f"Q8_0={q8}", "--llama-server", str(binary),
                      "--tokenizer-dir", str(ckpt), "--checkpoint-config", str(ckpt / "config.json"),
                      "--hf-checkpoint", str(ckpt), "--hf-device", "cpu", "--suites", "--limit", "2",
                      "--out", str(tmp_path / "gate.json")], serve=serve)
    assert len(captured) == 1, receipt["void_reasons"]
    assert receipt["status"] == "void" and "reference captured" in receipt["void_reasons"][0]
    return captured[0], receipt


def _assert_reference_is_what_is_stored(reference, gguf: Path, sources: dict[str, str]) -> dict:
    header = export_gguf.read_gguf_header(gguf)
    assert set(header["tensors"]) == set(sources)  # the fixture map covers the export exactly
    params = dict(reference.named_parameters(remove_duplicate=False))
    for gguf_name, param in sources.items():
        stored = _stored(gguf, header, gguf_name)
        ref = params[param].detach()
        assert ref.dtype == torch.float32, (param, ref.dtype)
        assert torch.equal(ref, stored), (gguf_name, param, (ref - stored).abs().max().item())
    return header


@pytest.mark.parametrize("outtype", ["bf16", "f16", "f32"])
@pytest.mark.parametrize("layout", ["tied", "untied", "fused"])
def test_the_gate_reference_holds_exactly_what_the_gguf_stores(monkeypatch, tmp_path, outtype, layout):
    ckpt = tmp_path / "ckpt"
    original = _mixed_checkpoint(ckpt, tied=layout != "untied", fused=layout == "fused")
    gguf = Path(export_gguf.export_orrery_to_gguf(ckpt, tmp_path / f"ref-{outtype}.gguf", outtype=outtype,
                                                  write_modelfile=False)["output_path"])
    reference, receipt = _gate_reference(monkeypatch, tmp_path, ckpt, gguf)
    header = _assert_reference_is_what_is_stored(reference, gguf, _sources(N_LAYERS, tied=layout != "untied"))

    # the protected tensors are stored (and referenced) as the float32 checkpoint values, for every export type
    params = dict(reference.named_parameters())
    for name, prm in original.named_parameters():
        if name.endswith("norm.weight") or name in LAMBDAS:
            assert torch.equal(params[name].detach(), prm.detach()), name
    for key, lam in LAMBDAS.items():
        assert params[key].item() == torch.tensor(lam, dtype=torch.float32).item()
    big = {export_gguf.GGML_TYPE_BF16: "bf16", export_gguf.GGML_TYPE_F16: "f16", export_gguf.GGML_TYPE_F32: "f32"}
    assert big[header["tensors"]["blk.0.attn_q.weight"]["type"]] == outtype
    assert header["tensors"]["blk.0.attn_q_norm.weight"]["type"] == export_gguf.GGML_TYPE_F32
    assert receipt["numeric_check"] is None  # voided at the capture: nothing about the reference is claimed


# ---- training state -> checkpoint pipeline -> HF artifact -> GGUF -> gate reference ---------------------------------
def _load_pipeline():
    spec = importlib.util.spec_from_file_location("ops_checkpoint_pipeline_precision",
                                                  str(REPO_ROOT / "orrery-zero" / "ops" / "checkpoint_pipeline.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("outtype", ["bf16", "f16"])
def test_training_state_to_gate_reference_keeps_the_protected_values(monkeypatch, tmp_path, outtype):
    from orrery.tests.test_checkpoint_pipeline_precision import mixed_training_state

    cp = _load_pipeline()
    state, expected, tok_dir = mixed_training_state(tmp_path / "state")
    info, _model, _tok = cp.export_state_to_hf_and_gguf(state, tok_dir, tmp_path / "export", "stage-test", outtype=outtype)
    hf_dir, gguf = Path(info["hf_dir"]), Path(info["gguf_path"])
    reference, _ = _gate_reference(monkeypatch, tmp_path, hf_dir, gguf)
    _assert_reference_is_what_is_stored(reference, gguf, _sources(N_LAYERS, tied=True))
    params = dict(reference.named_parameters())
    for name, value in expected.items():
        if value.ndim <= 1:  # norm gains and lambdas: the training-state float32 values, end to end
            assert value.dtype == torch.float32 and torch.equal(params[name].detach(), value), name
    assert json.loads(json.dumps(info["precision"]))["policy"] == cp.EXPORT_PRECISION_POLICY


# ---- the per-tensor precision map: layouts the fixture above does not cover, and its fail-closed refusals -----------
def _load_fp32(folder: Path):
    from orrery.modeling_orrery import OrreryForCausalLM

    return OrreryForCausalLM.from_pretrained(str(folder), dtype=torch.float32, local_files_only=True).eval()


def test_moe_reference_keeps_the_f32_router_and_rounds_stacked_experts(tmp_path):
    ckpt = tmp_path / "moe"
    _save_small_model(ckpt, num_experts=4, num_experts_per_tok=2, shared_expert_intermediate_size=256)
    gguf = Path(export_gguf.export_orrery_to_gguf(ckpt, tmp_path / "moe.gguf", outtype="bf16",
                                                  write_modelfile=False)["output_path"])
    model = _load_fp32(ckpt)
    rec = G.round_weights_to_gguf(model, gguf)
    kinds = rec["tensor_kinds"]
    assert kinds["model.trunk.0.ffn.router.weight"] == "f32" and kinds["model.trunk.0.ffn_norm.weight"] == "f32"
    assert kinds["model.trunk.0.ffn.experts.3.down_proj.weight"] == "bf16"
    assert kinds["model.trunk.0.ffn.shared_expert.up_proj.weight"] == "bf16"
    assert rec["rounded_to"] == "bf16" and rec["not_stored"] == [] and rec["loop_cond_folded"] is False
    header = export_gguf.read_gguf_header(gguf)
    ffn = model.model.trunk[0].ffn
    assert torch.equal(_stored(gguf, header, "blk.0.ffn_gate_inp.weight"), ffn.router.weight.detach())
    assert torch.equal(_stored(gguf, header, "blk.0.post_attention_norm.weight"), model.model.trunk[0].ffn_norm.weight.detach())
    gate_exps = _stored(gguf, header, "blk.0.ffn_gate_exps.weight")
    for e in range(4):
        assert torch.equal(gate_exps[e], ffn.experts[e].gate_proj.weight.detach()), e
    assert torch.equal(_stored(gguf, header, "blk.0.ffn_down_shexp.weight"), ffn.shared_expert.down_proj.weight.detach())


def test_fused_in_memory_parameters_and_tied_embeddings_map_to_every_slice(tmp_path):
    ckpt = tmp_path / "ckpt"
    _mixed_checkpoint(ckpt)
    gguf = Path(export_gguf.export_orrery_to_gguf(ckpt, tmp_path / "ref.gguf", outtype="f16",
                                                  write_modelfile=False)["output_path"])
    model = _load_fp32(ckpt)
    assert model.fuse_projections() > 0
    rec = G.round_weights_to_gguf(model, gguf)
    assert rec["tensor_kinds"]["model.trunk.0.mixer.qkv_proj.weight"] == "f16"
    assert rec["tensor_kinds"]["model.trunk.2.ffn.ffn.gate_up_proj.weight"] == "f16"
    assert "lm_head.weight" not in rec["tensor_kinds"]  # tied: one parameter, rounded once
    assert model.lm_head.weight is model.model.embed_tokens.weight
    header = export_gguf.read_gguf_header(gguf)
    qkv = model.model.trunk[0].mixer.qkv_proj.weight.detach()
    stored = torch.cat([_stored(gguf, header, f"blk.0.attn_{x}.weight") for x in "qkv"], dim=0)
    assert torch.equal(qkv, stored)


def test_a_folded_loop_cond_is_recorded_and_its_scalars_stay_float32(tmp_path):
    ckpt = tmp_path / "loop"
    model = _save_small_model(ckpt, use_loop_cond=True, max_recursions=2)
    with torch.no_grad():
        model.model.loop_cond.gamma[0].fill_(0.25)
        model.model.loop_cond.beta[0].fill_(-0.5)
    model.save_pretrained(ckpt, safe_serialization=True)
    gguf = Path(export_gguf.export_orrery_to_gguf(ckpt, tmp_path / "loop.gguf", outtype="bf16",
                                                  write_modelfile=False)["output_path"])
    reference = _load_fp32(ckpt)
    rec = G.round_weights_to_gguf(reference, gguf)
    assert rec["loop_cond_folded"] is True
    assert rec["not_stored"] == ["model.loop_cond.beta", "model.loop_cond.gamma"]
    assert torch.equal(reference.model.loop_cond.gamma.detach(), model.model.loop_cond.gamma.detach())
    header = export_gguf.read_gguf_header(gguf)  # the folded export also writes the tied embedding to output.weight
    assert torch.equal(_stored(gguf, header, "output.weight"), reference.model.embed_tokens.weight.detach())


def test_the_precision_map_fails_closed(tmp_path):
    ckpt = tmp_path / "ckpt"
    _save_small_model(ckpt)
    gguf = Path(export_gguf.export_orrery_to_gguf(ckpt, tmp_path / "ref.gguf", outtype="bf16",
                                                  write_modelfile=False)["output_path"])
    model = _load_fp32(ckpt)
    types = {n: t["type"] for n, t in export_gguf.read_gguf_header(gguf)["tensors"].items()}
    kinds, not_stored = G.reference_precision_map(model, types)
    assert not_stored == [] and set(kinds.values()) == {"bf16", "f32"}
    with pytest.raises(ValueError, match="does not contain"):
        G.reference_precision_map(model, {k: v for k, v in types.items() if k != "blk.1.attn_k_norm.weight"})
    with pytest.raises(ValueError, match="written from no parameter"):
        G.reference_precision_map(model, dict(types, **{"blk.9.attn_norm.weight": 0}))
    with pytest.raises(ValueError, match="only F32 / F16 / BF16"):
        G.reference_precision_map(model, dict(types, **{"blk.0.attn_q.weight": 8}))  # Q8_0: not a reference type
    with pytest.raises(ValueError, match="no tensor in the GGUF export schema"):
        export_gguf.gguf_tensor_names("model.trunk.0.mixer.ve_gate", model.config.to_dict())
    with pytest.raises(ValueError, match="no tensor in the GGUF export schema"):  # value_lam on a model without it
        export_gguf.gguf_tensor_names("model.trunk.1.mixer.value_lam", model.config.to_dict())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    other = tmp_path / "other.gguf"  # a GGUF of a different model: refused before any parameter is touched
    _save_small_model(tmp_path / "three", num_trunk_layers=3, trunk_layer_types=["gqa"] * 3)
    export_gguf.export_orrery_to_gguf(tmp_path / "three", other, outtype="bf16", write_modelfile=False)
    with pytest.raises(ValueError, match="written from no parameter"):
        G.round_weights_to_gguf(model, other)
    assert all(torch.equal(p.detach(), before[n]) for n, p in model.named_parameters())
    assert model.fuse_projections() > 0  # one fused parameter whose slices are stored at different types
    split = dict(types, **{"blk.0.attn_k.weight": 0})
    with pytest.raises(ValueError, match="split across tensors of different types"):
        G.reference_precision_map(model, split)
