"""Configure llama.cpp with -DLLAMA_BUILD_VALUE_RESIDUAL_PARITY=ON, build the
llama-value-residual-parity target, and set ORRERY_LLAMA_PARITY_BIN to its path.
These CPU tests disable flash attention, which llama.cpp requires for a Q8_0 V cache.
"""
from __future__ import annotations

import copy
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import GGUFWriter, export_orrery_to_gguf, read_gguf_header
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.tests.tokenizer_fixture import TINY_VOCAB_SIZE, tiny_tokenizer_dir

PARITY_BIN = os.environ.get("ORRERY_LLAMA_PARITY_BIN")
pytestmark = pytest.mark.skipif(not PARITY_BIN, reason="set ORRERY_LLAMA_PARITY_BIN to run llama.cpp parity")

# The driver returns logits in position-major order (A0, B0, A1, B1, ... for interleaved).
TOKENS = [
    [5, 17, 9, 33, 12, 46, 7, 21, 39, 11, 55, 28],
    [31, 8, 40, 16, 52, 10, 24, 43, 14, 57, 20, 36],
]


def _export(model, root):
    ckpt = root / "checkpoint"
    shutil.copytree(tiny_tokenizer_dir(), ckpt)
    model.save_pretrained(ckpt, safe_serialization=True)
    gguf = root / "model.gguf"
    export_orrery_to_gguf(ckpt, gguf, outtype="f32")
    return gguf


def _decode(gguf, mode, expected_shape):
    output = gguf.with_name(f"{mode}.f32")
    result = subprocess.run([PARITY_BIN, str(gguf), mode, str(output)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    if mode == "split":
        assert re.search(r"\bn_batch\s*= 12\b", result.stderr), result.stderr
        assert re.search(r"\bn_ubatch\s*= 4\b", result.stderr), result.stderr
    if mode == "f16-v":
        assert "V (f16)" in result.stderr, result.stderr
    values = np.fromfile(output, dtype=np.float32)
    assert values.size == expected_shape.numel(), (mode, values.size, expected_shape)
    return torch.from_numpy(values.reshape(expected_shape))


def _check_logits(actual, expected, mode, atol=1e-4):
    # [position, sequence, vocabulary] keeps both sequence IDs visible in failures.
    error = (actual - expected).abs()
    pos, seq, index = np.unravel_index(error.argmax().item(), error.shape)
    worst = (
        f"{mode}: largest absolute error {error[pos, seq, index].item():.8g} at "
        f"position {pos}, sequence {seq}, vocabulary index {index}"
    )
    logging.getLogger(__name__).info(worst)
    torch.testing.assert_close(
        actual, expected, atol=atol, rtol=1e-4,
        msg=lambda detail: f"{worst}\n{detail}",
    )


@pytest.mark.parametrize("lams", [(-0.25, 0.3, 1.25), (1., 1., 1.), (0., 0., 0.)], ids=["mixed", "ones", "zeros"])
@pytest.mark.parametrize("modes", [("full", "chunked", "interleaved"), ("split",), ("f16-v",)], ids=["f32", "split", "f16-v"])
@torch.inference_mode()
def test_value_residual_logits(tmp_path: Path, lams, modes):
    config = OrreryConfig(
        vocab_size=TINY_VOCAB_SIZE, hidden_size=64, intermediate_size=128,
        num_prelude_layers=1, num_trunk_layers=2, num_coda_layers=1,
        prelude_layer_types=["gqa"], trunk_layer_types=["gqa", "gqa"], coda_layer_types=["gqa"],
        num_recursions=1, max_recursions=1, num_attention_heads=4, num_key_value_heads=2,
        use_loop_cond=False, logit_softcap=0.0, intra_doc_mask=True, attn_value_residual=True,
        max_position_embeddings=128,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1907)
        model = OrreryForCausalLM(config).cpu().float().eval()
    for block, lam in zip([*model.model.trunk, *model.model.coda], lams, strict=True):
        block.mixer.value_lam.fill_(lam)

    gguf = _export(model, tmp_path / "residual")
    inputs = torch.tensor(TOKENS)
    expected = model(inputs, use_cache=False, return_logits=True).logits.transpose(0, 1)

    stock_gguf = None
    if lams == (1., 1., 1.):
        stock_config = copy.deepcopy(config)
        stock_config.attn_value_residual = False
        stock = OrreryForCausalLM(stock_config).cpu().float().eval()
        stock.load_state_dict({k: v for k, v in model.state_dict().items() if not k.endswith(".value_lam")})
        stock_gguf = _export(stock, tmp_path / "stock")
        _check_logits(stock(inputs, use_cache=False, return_logits=True).logits.transpose(0, 1), expected, "torch stock")

    for mode in modes:
        reference = expected if mode == "interleaved" else expected[:, :1]
        actual = _decode(gguf, mode, reference.shape)
        _check_logits(actual, reference, mode, atol=2e-4 if mode == "f16-v" else 1e-4)
        if stock_gguf is not None:
            _check_logits(_decode(stock_gguf, mode, reference.shape), actual, f"{mode} stock vs ones")


@pytest.fixture(scope="module")
@torch.inference_mode()
def native_residual_gguf(tmp_path_factory):
    config = OrreryConfig(
        vocab_size=TINY_VOCAB_SIZE, hidden_size=64, intermediate_size=128,
        num_prelude_layers=0, num_trunk_layers=3, num_coda_layers=0,
        trunk_layer_types=["gqa", "gqa", "gqa"],
        num_recursions=1, max_recursions=1, num_attention_heads=4, num_key_value_heads=2,
        use_loop_cond=False, logit_softcap=0.0, attn_value_residual=True,
        max_position_embeddings=128,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1913)
        model = OrreryForCausalLM(config).cpu().float().eval()
    model.model.trunk[1].mixer.value_lam.fill_(0.31415927)
    model.model.trunk[2].mixer.value_lam.fill_(-0.27182818)
    return _export(model, tmp_path_factory.mktemp("native_value_residual"))


def _native_load(gguf, mode="load-check"):
    return subprocess.run(
        [PARITY_BIN, str(gguf), mode], capture_output=True, text=True, timeout=120,
    )


def _assert_native_loads(gguf):
    result = _native_load(gguf)
    assert result.returncode == 0, result.stdout + result.stderr


def test_residual_callback_loader_omits_value_bias(native_residual_gguf):
    result = _native_load(native_residual_gguf, "load-check-user")
    assert result.returncode == 0, result.stderr


def _rewrite_native_gguf(source, destination, replacements=None, removed=(), *, metadata_overrides=None):
    """Rewrite selected parts of an exported F32 GGUF."""
    header = read_gguf_header(source)
    metadata = {**header["metadata"], **(metadata_overrides or {})}
    writer = GGUFWriter()
    for key, value in metadata.items():
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, list):
            if value and isinstance(value[0], str):
                writer.add_string_array(key, value)
            else:
                writer.add_int32_array(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        else:
            writer.add_uint32(key, value)

    replacements = dict(replacements or {})
    with source.open("rb") as model_file:
        for name, tensor in header["tensors"].items():
            if name in removed or name in replacements:
                continue
            assert tensor["type"] == 0, "malformed fixtures start from an F32 export"
            model_file.seek(header["data_offset"] + tensor["offset"])
            data = model_file.read(int(np.prod(tensor["dims"])) * 4)
            writer.add_lazy_tensor(
                name, tuple(reversed(tensor["dims"])), tensor["type"], lambda raw=data: raw,
            )
    for name, (values, tensor_type) in replacements.items():
        writer.add_tensor(name, values, tensor_type)
    writer.write(destination)
    return destination


@torch.inference_mode()
def test_native_loader_rejects_single_layer_value_residual_flag(tmp_path):
    config = OrreryConfig(
        vocab_size=TINY_VOCAB_SIZE, hidden_size=64, intermediate_size=128,
        num_prelude_layers=0, num_trunk_layers=1, num_coda_layers=0,
        trunk_layer_types=["gqa"],
        num_recursions=1, max_recursions=1, num_attention_heads=4, num_key_value_heads=2,
        use_loop_cond=False, logit_softcap=0.0, attn_value_residual=True,
        max_position_embeddings=128,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1919)
        model = OrreryForCausalLM(config).cpu().float().eval()
    plain_gguf = _export(model, tmp_path / "plain")
    flag = "qwen3.attention.value_residual"
    assert flag not in read_gguf_header(plain_gguf)["metadata"]
    malformed_gguf = _rewrite_native_gguf(
        plain_gguf, tmp_path / "single_layer_residual.gguf", metadata_overrides={flag: True},
    )
    header = read_gguf_header(malformed_gguf)
    assert header["metadata"]["qwen3.block_count"] == 1
    assert header["metadata"][flag] is True
    assert not any(name.endswith(".attn_v_residual.weight") for name in header["tensors"])

    for mode in ("load-check", "load-check-buffered"):
        control = _native_load(plain_gguf, mode)
        assert control.returncode == 0, control.stdout + control.stderr
        result = _native_load(malformed_gguf, mode)
        diagnostics = result.stdout + result.stderr
        assert result.returncode == 1, f"{mode} returned {result.returncode}\n{diagnostics}"
        assert f"{flag} requires at least 2 layers" in diagnostics, diagnostics


@pytest.mark.parametrize(
    "malformed",
    ["missing", "extra", "f16", "shape", "rank", "nan", "positive_inf", "negative_inf"],
)
def test_native_loader_rejects_malformed_residual_gguf(tmp_path, native_residual_gguf, malformed):
    _assert_native_loads(native_residual_gguf)
    name = "blk.1.attn_v_residual.weight"
    replacements = {}
    removed = ()
    if malformed == "missing":
        removed = (name,)
        expected_error = f"tensor '{name}' not found"
    elif malformed == "extra":
        replacements["blk.0.attn_v_residual.weight"] = (torch.tensor([0.5]), 0)
        expected_error = "wrong number of tensors"
    elif malformed == "f16":
        replacements[name] = (torch.tensor([0.5]), 1)
        expected_error = f"tensor '{name}' must be F32"
    elif malformed == "shape":
        replacements[name] = (torch.tensor([0.5, 0.5]), 0)
        expected_error = f"tensor '{name}' has wrong shape"
    elif malformed == "rank":
        replacements[name] = (torch.tensor([[0.5]]), 0)
        expected_error = f"tensor '{name}' must have rank 1"
    else:
        value = {"nan": float("nan"), "positive_inf": float("inf"), "negative_inf": -float("inf")}[malformed]
        replacements[name] = (torch.tensor([value]), 0)
        expected_error = f"tensor '{name}' must be finite"
    malformed_gguf = _rewrite_native_gguf(
        native_residual_gguf, tmp_path / f"{malformed}.gguf", replacements, removed,
    )
    for mode in ("load-check", "load-check-buffered"):
        result = _native_load(malformed_gguf, mode)
        diagnostics = result.stdout + result.stderr
        assert result.returncode == 1, f"{mode} returned {result.returncode} for {malformed}\n{diagnostics}"
        assert expected_error in diagnostics, diagnostics


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("bias", ["v", "qkv"])
def test_native_loader_rejects_value_projection_bias(tmp_path, native_residual_gguf, layer, bias):
    source = native_residual_gguf
    n_value = 32
    n_qkv = 128
    if bias == "qkv":
        header = read_gguf_header(source)
        projections = []
        names = tuple(f"blk.{layer}.attn_{projection}.weight" for projection in ("q", "k", "v"))
        with source.open("rb") as model_file:
            for name in names:
                tensor = header["tensors"][name]
                model_file.seek(header["data_offset"] + tensor["offset"])
                raw = model_file.read(int(np.prod(tensor["dims"])) * 4)
                projections.append(torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(tuple(reversed(tensor["dims"]))))
        fused = torch.cat(projections, dim=0)
        n_qkv = fused.shape[0]
        source = _rewrite_native_gguf(
            source, tmp_path / "fused.gguf",
            {f"blk.{layer}.attn_qkv.weight": (fused, 0)}, names,
        )
    _assert_native_loads(source)
    name = f"blk.{layer}.attn_{bias}.bias"
    biased_gguf = _rewrite_native_gguf(
        source, tmp_path / "biased.gguf",
        {name: (torch.full((n_value if bias == "v" else n_qkv,), 0.125), 0)},
    )
    result = _native_load(biased_gguf)
    diagnostics = result.stdout + result.stderr
    assert result.returncode == 1, f"loader returned {result.returncode} for {name}\n{diagnostics}"
    assert f"tensor '{name}' is unsupported with value residual attention" in diagnostics, diagnostics


def _residual_payloads(gguf):
    header = read_gguf_header(gguf)
    assert header["metadata"]["qwen3.attention.value_residual"] is True
    residuals = {}
    with gguf.open("rb") as model_file:
        for name, tensor in header["tensors"].items():
            if name.endswith(".attn_v_residual.weight"):
                assert tensor["type"] == 0, (name, tensor)
                assert tensor["dims"] == [1], (name, tensor)
                model_file.seek(header["data_offset"] + tensor["offset"])
                residuals[name] = model_file.read(4)
    assert len(residuals) == 2
    return residuals


@pytest.mark.parametrize("mode", ["save", "quantize-q8"])
def test_native_round_trip_retains_residual_metadata_and_scalars(tmp_path, native_residual_gguf, mode):
    expected = _residual_payloads(native_residual_gguf)
    output = tmp_path / f"{mode}.gguf"
    result = subprocess.run(
        [PARITY_BIN, str(native_residual_gguf), mode, str(output)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _residual_payloads(output) == expected
    if mode == "quantize-q8":
        header = read_gguf_header(output)
        assert header["tensors"]["blk.1.attn_v.weight"]["type"] == 8  # GGML_TYPE_Q8_0
    _assert_native_loads(output)


def test_native_quantizer_rejects_pruning_residual_to_one_layer(tmp_path, native_residual_gguf):
    output = tmp_path / "pruned.gguf"
    result = subprocess.run(
        [PARITY_BIN, str(native_residual_gguf), "prune-1-2", str(output)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "qwen3.attention.value_residual requires at least 2 layers after pruning" in result.stderr, result.stderr
    assert not output.exists()
