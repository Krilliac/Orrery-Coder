"""Unit tests for the portable Orrery code-completion console (CPU-only)."""
from __future__ import annotations

from pathlib import Path
import types
from unittest.mock import patch

import pytest
import torch

import console
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM


def _make_fake_ckpt_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"stub")
    return path


def test_parse_early_device():
    assert console.parse_early_device([]) == "auto"
    assert console.parse_early_device(["--device", "CPU"]) == "cpu"
    assert console.parse_early_device(["--device=both"]) == "both"
    assert console.parse_early_device(["--smoke", "--device", "gpu"]) == "gpu"


def test_hide_gpus_in_env():
    env = {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "1", "ROCR_VISIBLE_DEVICES": "2"}
    console.hide_gpus_in_env(env)
    assert env == {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}


def test_format_prompt():
    assert console.format_prompt("def f():\n", "app.py", False) == "<|file_sep|>app.py\ndef f():\n"
    assert console.format_prompt("def f():\n", "app.py", True) == "def f():\n"


def test_discover_local_model_dir(tmp_path: Path):
    empty_cwd = tmp_path / "cwd"
    empty_cwd.mkdir()
    script_dir = tmp_path / "repo"
    ckpt = _make_fake_ckpt_dir(script_dir / "orrery" / console.DEFAULT_SUBFOLDER)
    assert console.discover_local_model_dir(cwd=empty_cwd, script_dir=script_dir) == ckpt.resolve()


def test_resolve_execution_mode_gpu_error_and_both_fallback():
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        device=torch.device,
    )
    with pytest.raises(RuntimeError, match="No GPU backend is available"):
        console.resolve_execution_mode(fake_torch, "gpu", 0)
    mode, dev, free_b = console.resolve_execution_mode(fake_torch, "both", 0)
    assert (mode, dev, free_b) == ("cpu", None, None)
    mode, dev, free_b = console.resolve_execution_mode(fake_torch, "auto", 0)
    assert (mode, dev, free_b) == ("cpu", None, None)


def test_resolve_execution_mode_auto_picks_hybrid_on_tight_vram():
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            mem_get_info=lambda _idx: (1024 * 1024 * 1024, 16 * 1024**3),
        ),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        device=torch.device,
    )
    mode, dev, free_b = console.resolve_execution_mode(fake_torch, "auto", 0)
    assert mode == "both"
    assert str(dev) == "cuda:0"
    assert free_b == 1024 * 1024 * 1024


def test_place_hybrid_routes_tensors_and_v_first_with_exact_parity():
    cfg = OrreryConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=4,
        num_coda_layers=0,
        num_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_pattern="gggg",
        attn_value_residual=True,
        tie_word_embeddings=True,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model = OrreryForCausalLM(cfg).eval()
    # Give layers distinct non-trivial value_lam scalars (including negative, like Orrery 1B).
    for i, blk in enumerate(model.model.trunk):
        if i > 0 and blk.mixer.value_lam is not None:
            with torch.no_grad():
                blk.mixer.value_lam.fill_(-0.7 if i == 3 else 0.35)

    x = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        ref_logits = model(input_ids=x).logits.clone()

    # Spy on hook target routing (CPU -> CPU on this CPU-only test host, verifying every moved kwarg + attn_ctx.v_first).
    seen_calls: list[tuple[str, bool, bool]] = []
    cpu = torch.device("cpu")
    orig_move = console._move_tensor_to

    def spy_move(value, device):
        seen_calls.append(("move", hasattr(value, "device"), device == cpu))
        return orig_move(value, device)

    with patch.object(console, "_move_tensor_to", side_effect=spy_move):
        placement = console.place_hybrid(model, cpu, gpu_layers=2)
        try:
            assert len(placement.handles) == 5  # 4 trunk blocks + final norm
            assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
            with torch.no_grad():
                hyb_logits = model(input_ids=x).logits.clone()
        finally:
            placement.remove_hooks()

    assert torch.equal(ref_logits, hyb_logits)
    assert any(c[1] for c in seen_calls)


def test_block_pre_hook_moves_attn_ctx_v_first_and_kwargs():
    class FakeTensor:
        def __init__(self, name: str, device: str):
            self.name = name
            self.device = device
            self.moved_to: list[str] = []

        def to(self, dev):
            self.moved_to.append(dev)
            return FakeTensor(self.name, dev)

    attn_ctx = types.SimpleNamespace(v_first=FakeTensor("v_first", "cpu"))
    h = FakeTensor("h", "cpu")
    cos = FakeTensor("cos", "cpu")
    sin = FakeTensor("sin", "cpu")
    hook = console._make_block_pre_hook("cuda:0")
    new_args, new_kwargs = hook(None, (h,), {"cos": cos, "sin": sin, "attn_ctx": attn_ctx})
    assert new_args[0].device == "cuda:0"
    assert new_kwargs["cos"].device == "cuda:0"
    assert new_kwargs["sin"].device == "cuda:0"
    assert attn_ctx.v_first.device == "cuda:0"


def test_read_multiline_block_preserves_blank_lines():
    # Double blank line (PEP 8) must stay inside the pasted block until '.' or '/go'.
    inputs = iter(["", "", "class LRUCache:", "    pass", "/go"])
    lines = console.read_multiline_block("class Node:", lambda _prompt: next(inputs))
    assert lines == ["class Node:", "", "", "class LRUCache:", "    pass"]

    inputs_dot = iter(["    return 1", "", "."])
    assert console.read_multiline_block("def f():", lambda _prompt: next(inputs_dot)) == ["def f():", "    return 1", ""]

    inputs_clear = iter(["line2", "/clear"])
    assert console.read_multiline_block("line1", lambda _prompt: next(inputs_clear)) is None


def test_repetition_penalty_cli_and_forwarding():
    parser = console.build_parser()
    assert parser.parse_args([]).repetition_penalty == 1.0
    assert parser.parse_args(["--repetition-penalty", "1.15"]).repetition_penalty == 1.15

    with pytest.raises(SystemExit, match=">= 1.0"):
        console.main(["--device", "cpu", "--repetition-penalty", "0.9"])

    captured: dict = {}

    class FakeTokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def __call__(self, _prompt, **_kw):
            return {"input_ids": torch.tensor([[15, 4]], dtype=torch.long)}

        def decode(self, _ids, **_kw):
            return "ok"

    class FakeModel:
        def get_input_embeddings(self):
            return types.SimpleNamespace(weight=torch.zeros(4, 4))

        def generate(self, **kwargs):
            captured.update(kwargs)
            return torch.tensor([[15, 4, 7]], dtype=torch.long)

    console.run_completion(
        torch, FakeTokenizer(), FakeModel(), "x", max_new_tokens=4, temperature=0.0, repetition_penalty=1.0, stream=False
    )
    assert "repetition_penalty" not in captured

    console.run_completion(
        torch, FakeTokenizer(), FakeModel(), "x", max_new_tokens=4, temperature=0.0, repetition_penalty=1.15, stream=False
    )
    assert captured["repetition_penalty"] == 1.15


def test_resolve_eos_token_ids_includes_im_end_and_gen_config():
    class TokWithImEnd:
        eos_token_id = 2
        unk_token_id = 3

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 5 if tok == "<|im_end|>" else 3

    model = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=[5, 2]))
    assert console.resolve_eos_token_ids(TokWithImEnd(), model) == [2, 5]
    assert console.resolve_eos_token_ids(TokWithImEnd(), None) == [2, 5]

    class TokNoImEnd:
        eos_token_id = 2
        unk_token_id = 3

        def convert_tokens_to_ids(self, _tok: str) -> int:
            return 3

    assert console.resolve_eos_token_ids(TokNoImEnd(), None) == 2


def test_format_prompt_chat_mode_and_fim_raw_join():
    prompt = console.format_prompt(
        "Write add(a, b)\n",
        "main.py",
        False,
        chat_mode=True,
        system_prompt="Be concise.",
        history=[("hi", "hello")],
    )
    assert prompt == (
        "<|im_start|>system\nBe concise.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\nhello<|im_end|>\n"
        "<|im_start|>user\nWrite add(a, b)<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert console.join_interactive_lines(["<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>"], raw_mode=True) == (
        "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>"
    )
    assert console.join_interactive_lines(["def f():"], raw_mode=False) == "def f():\n"
    assert console.strip_stop_suffix("hello world<|im_end|><|im_end|>") == "hello world"



