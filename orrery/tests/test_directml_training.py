"""Device selection regressions and opt-in Radeon training parity.

Set ORRERY_TEST_DIRECTML=1 to run the hardware checks on a Windows AMD adapter.
The default run uses CPU tensors and mocked adapter enumeration only.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
import orrery.checkpointing as checkpointing  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.muon import DualOptimizer, _DirectMLAdamW, build_fused_adamw_with_sparse_engram  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402


@pytest.mark.parametrize("cuda_available", [False, True])
def test_auto_preserves_existing_cuda_or_cpu_choice_without_directml(monkeypatch, cuda_available):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setitem(sys.modules, "torch_directml", None)
    args = train_lm.build_arg_parser().parse_args([])
    assert args.device == "auto"
    assert train_lm.resolve_training_device(args.device) == torch.device("cuda" if cuda_available else "cpu")
    assert train_lm.resolve_training_device("cpu") == torch.device("cpu")


def test_explicit_directml_requires_installed_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_directml", None)
    with pytest.raises(RuntimeError, match="[Dd]irect[Mm][Ll]|torch.directml"):
        train_lm.resolve_training_device("directml:0")


def test_directml_adapter_index_is_explicit_and_range_checked(monkeypatch):
    selected = []

    def choose(index):
        selected.append(index)
        return torch.device("privateuseone", index)

    backend = SimpleNamespace(device_count=lambda: 2, device=choose, device_name=lambda index: ["NVIDIA", "Radeon\x00"][index])
    monkeypatch.setitem(sys.modules, "torch_directml", backend)
    device = train_lm.resolve_training_device("directml:1")
    assert device == torch.device("privateuseone", 1)
    assert selected == [1]
    assert "Radeon" in train_lm.training_device_name(device)
    assert "\x00" not in train_lm.training_device_name(device)
    with pytest.raises(ValueError):
        train_lm.resolve_training_device("directml:2")
    assert selected == [1]


@pytest.mark.parametrize("spec", ["directml", "directml:-1", "directml:abc", "directml:1:2", "vulkan:0"])
def test_invalid_device_spec_does_not_fall_back_to_cpu(monkeypatch, spec):
    monkeypatch.setitem(sys.modules, "torch_directml", None)
    with pytest.raises(ValueError):
        train_lm.resolve_training_device(spec)


def test_directml_uses_fp32_context_without_private_backend_autocast(monkeypatch):
    def forbidden_autocast(*args, **kwargs):
        raise AssertionError("DirectML must not enter CUDA or private backend autocast")

    monkeypatch.setattr(torch, "autocast", forbidden_autocast)
    with train_lm.training_autocast(torch.device("privateuseone", 1)):
        value = torch.ones(2, dtype=torch.float32)
    assert value.dtype == torch.float32


@pytest.mark.parametrize("extra", [["--optimizer", "muon"], ["--compile"], ["--compile-ns"], ["--fp8"], ["--attn-backend", "cudnn"], ["--sync-optimizer-timing"]])
def test_directml_rejects_unsupported_training_options(extra):
    args = train_lm.build_arg_parser().parse_args(["--device", "directml:1", "--optimizer", "adamw", *extra])
    with pytest.raises(ValueError):
        train_lm.validate_device_options(args, torch.device("privateuseone", 1))


def test_directml_accepts_eager_adamw_options():
    args = train_lm.build_arg_parser().parse_args(["--device", "directml:1", "--optimizer", "adamw"])
    train_lm.validate_device_options(args, torch.device("privateuseone", 1))


def test_directml_resume_normalizes_cuda_flags_without_mutating_checkpoint(monkeypatch):
    """Check checkpoint adaptation on CPU without creating a DirectML tensor."""
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.002, betas=(0.8, 0.9))
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    saved = optimizer.state_dict()
    saved["param_groups"][0].update(fused=True, foreach=True, capturable=True)
    optimizer.param_groups[0]["params"] = [SimpleNamespace(device=torch.device("privateuseone", 1))]
    captured = []
    monkeypatch.setattr(optimizer, "load_state_dict", captured.append)

    DualOptimizer(optimizer).load_state_dict({"core": saved})
    restored = captured[0]
    group = restored["param_groups"][0]
    assert group["fused"] is False
    assert group["foreach"] is False
    assert group["capturable"] is False
    assert group["lr"] == 0.002
    assert group["betas"] == (0.8, 0.9)
    assert next(iter(restored["state"].values()))["step"].device.type == "cpu"
    assert all(saved["param_groups"][0][flag] is True for flag in ("fused", "foreach", "capturable"))


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
def test_directml_adamw_math_and_resume_match_native_cpu(amsgrad, maximize):
    """The portable update must preserve AdamW moments, decay, schedules, and checkpoints."""
    generator = torch.Generator().manual_seed(85)
    reference = [torch.nn.Parameter(torch.randn(3, 4, generator=generator)), torch.nn.Parameter(torch.ones(4))]
    actual = [torch.nn.Parameter(param.detach().clone()) for param in reference]

    def groups(params):
        return [{"params": [params[0]], "weight_decay": 0.03}, {"params": [params[1]], "weight_decay": 0.0}]

    kwargs = dict(lr=0.01, betas=(0.8, 0.95), eps=1e-7, foreach=False, fused=False, amsgrad=amsgrad, maximize=maximize)
    native = torch.optim.AdamW(groups(reference), **kwargs)
    portable = _DirectMLAdamW(groups(actual), **kwargs)
    for step in range(5):
        if step == 2:
            portable.load_state_dict(copy.deepcopy(native.state_dict()))
        if step == 3:
            for optimizer in (native, portable):
                optimizer.param_groups[0]["lr"] = 0.003
                optimizer.param_groups[1]["lr"] = 0.005
        for index, (ref_param, actual_param) in enumerate(zip(reference, actual)):
            grad = None if step == 1 and index == 1 else torch.randn(ref_param.shape, generator=generator)
            ref_param.grad = grad
            actual_param.grad = None if grad is None else grad.clone()
        native.step()
        portable.step()
        for ref_param, actual_param in zip(reference, actual):
            torch.testing.assert_close(actual_param, ref_param, atol=1e-7, rtol=1e-6)
            assert portable.state[actual_param].keys() == native.state[ref_param].keys()
            for key, expected in native.state[ref_param].items():
                torch.testing.assert_close(portable.state[actual_param][key], expected, atol=1e-7, rtol=1e-6)


@pytest.fixture
def radeon_device():
    if os.environ.get("ORRERY_TEST_DIRECTML") != "1":
        pytest.skip("Set ORRERY_TEST_DIRECTML=1 to enable local Radeon hardware tests")
    if sys.platform != "win32":
        pytest.skip("Native Windows DirectML test")
    backend = pytest.importorskip("torch_directml", reason="torch-directml is not installed")
    adapters = [backend.device_name(index).rstrip("\x00") for index in range(backend.device_count())]
    matches = [index for index, name in enumerate(adapters) if "radeon" in name.lower()]
    selected = os.environ.get("ORRERY_TEST_DIRECTML_ADAPTER")
    if selected is not None:
        if not selected.isascii() or not selected.isdecimal() or int(selected) not in matches:
            pytest.fail(f"ORRERY_TEST_DIRECTML_ADAPTER must name a Radeon index in {adapters}")
        return train_lm.resolve_training_device(f"directml:{selected}")
    if not matches:
        pytest.skip(f"No Radeon DirectML adapter found among {adapters}")
    if len(matches) != 1:
        pytest.fail(f"Set ORRERY_TEST_DIRECTML_ADAPTER to the desired Radeon index in {adapters}")
    return train_lm.resolve_training_device(f"directml:{matches[0]}")


@pytest.mark.parametrize("cpu_engram", [False, True])
def test_radeon_adamw_matches_cpu_gradients_and_parameter_update(radeon_device, cpu_engram, tmp_path, monkeypatch):
    """Exercise trainer placement, tied weights, autocast policy, and real optimizer factory."""
    torch.manual_seed(1234)
    config = OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_trunk_layers=1,
        num_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        use_engram=cpu_engram,
        engram_device="cpu",
        engram_num_buckets=64,
        engram_dim=16,
        engram_num_heads=2,
        tie_word_embeddings=True,
    )
    cpu = OrreryForCausalLM(config).float().train()
    radeon = train_lm.place_model_on_device(copy.deepcopy(cpu), radeon_device, "cpu" if cpu_engram else "off")
    assert radeon.get_input_embeddings().weight is radeon.get_output_embeddings().weight
    if cpu_engram:
        assert radeon.model.engram.table.weight.device.type == "cpu"
    for name, param in radeon.named_parameters():
        expected = torch.device("cpu") if cpu_engram and "engram.table" in name else radeon_device
        assert param.device == expected, name

    tokens = torch.tensor([[1, 11, 5, 16, 7, 31, 3, 2], [1, 15, 4, 13, 22, 18, 12, 2]])
    original = cpu.get_input_embeddings().weight.detach().clone()
    cpu_optimizer = build_fused_adamw_with_sparse_engram(cpu, lr=1e-3)
    radeon_optimizer = build_fused_adamw_with_sparse_engram(radeon, lr=1e-3)
    params = [param for group in radeon_optimizer.param_groups for param in group["params"]]
    assert len(params) == len({id(param) for param in params}), "Tied weights must be optimized once"

    def backward(model, device):
        with train_lm.training_autocast(device):
            output = model(input_ids=tokens.to(device), labels=tokens.to(device), use_cache=False)
        output.loss.backward()
        return output.loss.detach().cpu()

    reference_loss = backward(cpu, torch.device("cpu"))
    actual_loss = backward(radeon, radeon_device)
    torch.testing.assert_close(actual_loss, reference_loss, rtol=2e-4, atol=1e-5)
    cpu_params = dict(cpu.named_parameters())
    radeon_params = dict(radeon.named_parameters())
    assert cpu_params.keys() == radeon_params.keys()
    for name, reference in cpu_params.items():
        actual = radeon_params[name]
        assert (reference.grad is None) == (actual.grad is None), name
        if reference.grad is not None:
            assert actual.grad.device == actual.device, name
            ref_grad = reference.grad.to_dense() if reference.grad.is_sparse else reference.grad
            got_grad = actual.grad.to_dense() if actual.grad.is_sparse else actual.grad
            torch.testing.assert_close(got_grad.cpu(), ref_grad, rtol=1e-3, atol=2e-5, msg=name)

    cpu_optimizer.step()
    radeon_optimizer.step()
    for name, reference in cpu_params.items():
        torch.testing.assert_close(radeon_params[name].detach().cpu(), reference.detach(), rtol=1e-3, atol=2e-5, msg=name)

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    checkpoint = tmp_path / "radeon_training.pt"
    checkpointing.save_training_state(
        checkpoint, radeon, radeon_optimizer, step=2, tokens_seen=32, loader=None,
        tokenizer_dir=tiny_tokenizer_dir(), manifest_path=manifest,
    )
    payload = checkpointing.load_state_file(checkpoint, mmap=True)
    assert all(value.device.type == "cpu" for value in payload["model_state_dict"].values())
    for optimizer_state in (payload["optimizer_state_dict"]["core"], payload["optimizer_state_dict"]["engram"]):
        if optimizer_state is not None:
            for state in optimizer_state["state"].values():
                assert all(value.device.type == "cpu" for value in state.values() if isinstance(value, torch.Tensor))
    restored_cpu = OrreryForCausalLM(config).float()
    restored_optimizer = build_fused_adamw_with_sparse_engram(restored_cpu, lr=1e-3)
    info = checkpointing.load_training_state(
        checkpoint, restored_cpu, restored_optimizer,
        tokenizer_dir=tiny_tokenizer_dir(), manifest_path=manifest,
    )
    assert info["step"] == 2 and info["tokens_seen"] == 32
    for name, value in restored_cpu.state_dict().items():
        torch.testing.assert_close(value, radeon.state_dict()[name].cpu(), atol=0, rtol=0)

    original_save = radeon.save_pretrained
    exported = []

    def save_cpu_state(*args, **kwargs):
        state = kwargs["state_dict"]
        assert all(value.device.type == "cpu" for value in state.values())
        assert state["model.embed_tokens.weight"] is state["lm_head.weight"]
        exported.append(True)
        return original_save(*args, **kwargs)

    monkeypatch.setattr(radeon, "save_pretrained", save_cpu_state)
    monkeypatch.setattr(train_lm, "build_model_card", lambda *args, **kwargs: "# DirectML fixture\n")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tiny_tokenizer_dir(), local_files_only=True)
    release = tmp_path / "release"
    train_lm.package_hf_release(radeon, tokenizer, release, {}, [])
    assert exported == [True]
    restored = OrreryForCausalLM.from_pretrained(release, local_files_only=True)
    for name, reference in radeon_params.items():
        torch.testing.assert_close(dict(restored.named_parameters())[name], reference.detach().cpu())
    assert radeon.get_input_embeddings().weight.device == radeon_device
    assert radeon.get_input_embeddings().weight is radeon.get_output_embeddings().weight
    assert not torch.equal(radeon.get_input_embeddings().weight.detach().cpu(), original)

    saved = copy.deepcopy(cpu_optimizer.state_dict())
    for group in saved["core"]["param_groups"]:
        group.update(fused=True, foreach=True, capturable=True)
    radeon_optimizer.load_state_dict(saved)
    for group in radeon_optimizer.core_optimizer.param_groups:
        assert group["fused"] is False
        assert group["foreach"] is False
        assert group["capturable"] is False
    assert all(state["step"].device.type == "cpu" for state in radeon_optimizer.core_optimizer.state.values())
    assert all(group["fused"] is True for group in saved["core"]["param_groups"])
    cpu_optimizer.zero_grad()
    radeon_optimizer.zero_grad()
    reference_loss = backward(cpu, torch.device("cpu"))
    actual_loss = backward(radeon, radeon_device)
    torch.testing.assert_close(actual_loss, reference_loss, rtol=2e-4, atol=1e-5)
    cpu_optimizer.step()
    radeon_optimizer.step()
    for name, reference in cpu_params.items():
        torch.testing.assert_close(radeon_params[name].detach().cpu(), reference.detach(), rtol=1e-3, atol=2e-5, msg=name)
