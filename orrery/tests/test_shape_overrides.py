"""CPU-only tests for the command-line model shape / init overrides of ``train_lm`` (--hidden-size, ...).

Config tests use a fake tokenizer and the meta device; the resume tests reuse the micro-preset fixture of
test_training_fixes. Nothing here touches the GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: E402,F401  (run_env is a fixture)


class _FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __len__(self) -> int:
        return 256


def _cfg(*argv: str, preset: str = "tiny") -> OrreryConfig:
    args = train_lm.build_arg_parser().parse_args(["--preset", preset, *argv])
    return train_lm._build_config_from_args(args, _FakeTokenizer(), "off")


def _meta_params(cfg: OrreryConfig) -> int:
    with torch.device("meta"):
        return OrreryForCausalLM(cfg).parameter_summary()["total_params"]


def test_overrides_default_to_none():
    args = train_lm.build_arg_parser().parse_args([])
    for name in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "residual_init"):
        assert getattr(args, name) is None


def test_no_override_config_identical_to_preset_built_config():
    preset = dict(train_lm.PRESETS["tiny"])
    preset.update(vocab_size=256, mtp_steps=0, bos_token_id=1, eos_token_id=2, pad_token_id=0,
                  use_engram=False, engram_device="cpu")
    args = train_lm.build_arg_parser().parse_args(["--preset", "tiny"])
    preset["mtp_steps"] = args.mtp_steps
    expected = OrreryConfig(**preset)
    assert _cfg().to_dict() == expected.to_dict()


def test_shape_overrides_change_config_and_param_count():
    base = _cfg()
    cfg = _cfg("--hidden-size", "128", "--intermediate-size", "256",
               "--num-attention-heads", "8", "--num-key-value-heads", "2")
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads) == (128, 256, 8, 2)
    assert cfg.head_dim == 16  # derived: hidden_size // num_attention_heads
    assert _meta_params(cfg) != _meta_params(base)
    assert _meta_params(cfg) < _meta_params(base)  # 128 wide is smaller than the 576 wide preset


def test_single_override_leaves_the_rest_alone():
    base = _cfg()
    cfg = _cfg("--intermediate-size", "1024")
    assert cfg.intermediate_size == 1024
    assert cfg.hidden_size == base.hidden_size
    assert cfg.num_attention_heads == base.num_attention_heads


@pytest.mark.parametrize(
    "argv, match",
    [
        (("--hidden-size", "100"), "divisible"),  # 100 % 9 heads
        (("--num-attention-heads", "7"), "divisible"),  # 576 % 7
        (("--num-key-value-heads", "2"), "divisible"),  # 9 heads % 2
        (("--hidden-size", "0"), "positive"),
        (("--hidden-size", "-64"), "positive"),
        (("--intermediate-size", "0"), "positive"),
        (("--num-attention-heads", "0"), "positive"),
        (("--num-key-value-heads", "-1"), "positive"),
    ],
)
def test_invalid_shape_overrides_raise(argv, match):
    with pytest.raises(ValueError, match=match):
        _cfg(*argv)


def test_shape_overrides_refused_for_deltanet_presets():
    with pytest.raises(ValueError, match="deltanet"):
        _cfg("--hidden-size", "1024", preset="1b-long-core")
    with pytest.raises(ValueError, match="deltanet"):
        _cfg("--num-attention-heads", "8", preset="1b-long-core")
    # intermediate size and residual init do not touch the deltanet mixer geometry
    assert _cfg("--intermediate-size", "1024", "--residual-init", "uniform", preset="1b-long-core").intermediate_size == 1024
    # replacing every deltanet layer with gqa makes the shape flags legal again
    cfg = _cfg("--trunk-types", ",".join(["gqa"] * 16), "--hidden-size", "512", "--num-attention-heads", "8",
               "--num-key-value-heads", "2", preset="1b-long-core")
    assert cfg.hidden_size == 512


def test_trunk_layers_resizes_uniform_type_list():
    cfg = _cfg("--trunk-layers", "10", preset="1b-core")
    assert cfg.num_trunk_layers == 10
    assert cfg.trunk_layer_types == ["gqa"] * 10
    assert _cfg("--trunk-layers", "3").trunk_layer_types == ["gqa"] * 3
    # explicit types still win and must match
    assert _cfg("--trunk-layers", "2", "--trunk-types", "gqa,gqa").num_trunk_layers == 2


def test_trunk_layers_on_non_uniform_list_errors_clearly():
    with pytest.raises(ValueError, match="--trunk-types"):
        _cfg("--trunk-layers", "10", preset="1b-long-core")
    # same length is not a resize: the hybrid layout is kept
    cfg = _cfg("--trunk-layers", "16", preset="1b-long-core")
    assert cfg.trunk_layer_types == ["deltanet", "gqa"] * 8
    # explicit types make it legal
    cfg = _cfg("--trunk-layers", "4", "--trunk-types", "deltanet,gqa,deltanet,gqa", preset="1b-long-core")
    assert cfg.trunk_layer_types == ["deltanet", "gqa", "deltanet", "gqa"]


def test_residual_init_override_reaches_config_and_init():
    assert _cfg().residual_init == "scaled"
    assert _cfg("--residual-init", "uniform").residual_init == "uniform"
    with pytest.raises(SystemExit):
        train_lm.build_arg_parser().parse_args(["--residual-init", "bogus"])

    def residual_std(mode: str) -> tuple[float, float]:
        cfg = _cfg("--hidden-size", "256", "--intermediate-size", "512", "--num-attention-heads", "4",
                   "--num-key-value-heads", "2", "--trunk-layers", "4", "--residual-init", mode)
        torch.manual_seed(0)
        model = OrreryForCausalLM(cfg)
        o = [m.weight.std().item() for m in model.modules() if getattr(m, "_orrery_residual_out", False)
             and m.weight.shape[0] == cfg.hidden_size and m.weight.shape[1] == cfg.num_attention_heads * cfg.head_dim]
        d = [m.weight.std().item() for m in model.modules() if getattr(m, "_orrery_residual_out", False)
             and m.weight.shape[1] == cfg.intermediate_size]
        assert o and d
        return sum(o) / len(o), sum(d) / len(d)

    scaled_o, scaled_d = residual_std("scaled")
    uni_o, uni_d = residual_std("uniform")
    assert uni_o == pytest.approx(0.02, rel=0.1) and uni_d == pytest.approx(0.02, rel=0.1)
    assert scaled_o < 0.6 * uni_o and scaled_d < 0.6 * uni_d


@pytest.mark.parametrize(
    "flag, value, key",
    [
        ("--hidden-size", "96", "hidden_size"),
        ("--num-attention-heads", "6", "num_attention_heads"),
        ("--num-key-value-heads", "3", "num_key_value_heads"),
        ("--residual-init", "uniform", "residual_init"),
    ],
)
def test_resume_refuses_changed_shape_argument(run_env, flag, value, key):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0")
    train_lm.main(run_env["argv"](*base))
    state = run_env["out"] / "training_state.pt"
    arch = _load_state(state)["extra"]["run_config"]["architecture"]
    assert key in arch
    with pytest.raises(checkpointing.ResumeMismatchError, match=key):
        train_lm.main(run_env["argv"](*base, flag, value, "--resume-state", str(state)))


def test_resume_with_same_shape_overrides_is_accepted(run_env):
    shape = ("--hidden-size", "96", "--num-attention-heads", "6", "--num-key-value-heads", "2")
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0", *shape)
    train_lm.main(run_env["argv"](*base))
    state = run_env["out"] / "training_state.pt"
    saved = _load_state(state)["extra"]["run_config"]["architecture"]
    assert saved["hidden_size"] == 96 and saved["num_attention_heads"] == 6 and saved["num_key_value_heads"] == 2
    metrics = train_lm.main(run_env["argv"](*base, "--resume-state", str(state)))
    assert metrics["resumed_from_step"] == 2


def test_saved_model_config_reflects_overridden_shape(run_env):
    train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0", "--hidden-size", "96",
                                  "--intermediate-size", "192", "--residual-init", "uniform"))
    import json

    cfgs = list(run_env["out"].rglob("config.json"))
    assert cfgs, "the run must save a model config"
    saved = json.loads(cfgs[0].read_text(encoding="utf-8"))
    assert saved["hidden_size"] == 96 and saved["intermediate_size"] == 192 and saved["residual_init"] == "uniform"


def test_startup_line_lists_overrides_and_param_count(run_env, capsys):
    train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0", "--hidden-size", "96",
                                  "--num-attention-heads", "6"))
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("Model shape overrides:")]
    assert len(lines) == 1
    assert "hidden_size=96" in lines[0] and "num_attention_heads=6" in lines[0] and "params" in lines[0]


_NEW_ARCH_KEYS = ("num_attention_heads", "num_key_value_heads", "residual_init")


def test_state_saved_before_shape_keys_resumes_with_identical_args(run_env):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0")
    train_lm.main(run_env["argv"](*base))
    state = run_env["out"] / "training_state.pt"
    payload = _load_state(state)
    arch = payload["extra"]["run_config"]["architecture"]
    for key in _NEW_ARCH_KEYS:
        del arch[key]
    legacy = run_env["out"] / "legacy_state.pt"
    torch.save(payload, legacy)
    metrics = train_lm.main(run_env["argv"](*base, "--resume-state", str(legacy)))
    assert metrics["resumed_from_step"] == 2


def _legacy_state(run_env, base):
    train_lm.main(run_env["argv"](*base))
    payload = _load_state(run_env["out"] / "training_state.pt")
    arch = payload["extra"]["run_config"]["architecture"]
    for key in _NEW_ARCH_KEYS:
        del arch[key]
    legacy = run_env["out"] / "legacy_state2.pt"
    torch.save(payload, legacy)
    return legacy


def test_legacy_state_refuses_residual_init_override(run_env):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0")
    legacy = _legacy_state(run_env, base)
    with pytest.raises(checkpointing.ResumeMismatchError, match="residual_init"):
        train_lm.main(run_env["argv"](*base, "--residual-init", "uniform", "--resume-state", str(legacy)))


def test_legacy_state_refuses_changed_kv_heads_as_mismatch_not_runtime_error(run_env):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0")
    legacy = _legacy_state(run_env, base)
    other = "3"  # the micro preset has 3 heads and 1 kv head
    with pytest.raises(checkpointing.ResumeMismatchError, match="num_key_value_heads"):
        train_lm.main(run_env["argv"](*base, "--num-key-value-heads", other, "--resume-state", str(legacy)))


def test_state_with_other_architecture_values_is_still_refused_when_other_keys_are_missing(run_env):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0")
    train_lm.main(run_env["argv"](*base))
    payload = _load_state(run_env["out"] / "training_state.pt")
    arch = payload["extra"]["run_config"]["architecture"]
    for key in _NEW_ARCH_KEYS:
        del arch[key]
    arch["hidden_size"] += 16  # present on both sides, different
    bad = run_env["out"] / "bad_state.pt"
    torch.save(payload, bad)
    with pytest.raises(checkpointing.ResumeMismatchError, match="architecture.hidden_size"):
        train_lm.main(run_env["argv"](*base, "--resume-state", str(bad)))


def test_validate_resume_config_compares_nested_dicts_key_by_key():
    vrc = checkpointing.validate_resume_config
    assert vrc({"architecture": {"a": 1}}, {"architecture": {"a": 1, "b": 2}}) == []
    assert vrc({"architecture": {"a": 1, "c": 3}}, {"architecture": {"a": 1}}) == []
    with pytest.raises(checkpointing.ResumeMismatchError, match="architecture.a"):
        vrc({"architecture": {"a": 1}}, {"architecture": {"a": 2, "b": 2}})


def test_results_record_names_head_geometry_and_residual_init(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0", "--hidden-size", "96",
                                            "--num-attention-heads", "6", "--num-key-value-heads", "2",
                                            "--residual-init", "uniform"))
    arch = metrics["architecture"]
    assert (arch["num_attention_heads"], arch["num_key_value_heads"], arch["head_dim"], arch["residual_init"]) == (
        6, 2, 16, "uniform")


@pytest.mark.parametrize(
    "flags",
    [
        ("--hidden-size", "96"),
        ("--intermediate-size", "192"),
        ("--num-attention-heads", "6"),
        ("--num-key-value-heads", "3"),
        ("--residual-init", "uniform"),
        ("--trunk-layers", "2"),
        ("--trunk-types", "gqa,gqa"),
        ("--num-recursions", "2"),
        ("--logit-softcap", "0.0"),
        ("--prelude-layers", "1"),
        ("--coda-layers", "1"),
    ],
)
def test_resume_with_model_override_flags_is_an_error(flags):
    with pytest.raises(ValueError, match=flags[0] + ".*--resume"):
        train_lm.main(["--resume", "some_checkpoint_dir", *flags])


def test_resume_error_names_every_ignored_flag():
    with pytest.raises(ValueError) as exc:
        train_lm.main(["--resume", "ckpt", "--hidden-size", "96", "--residual-init", "uniform"])
    assert "--hidden-size" in str(exc.value) and "--residual-init" in str(exc.value)


@pytest.mark.parametrize(
    "argv",
    [
        ("--hidden-size", "90", "--num-attention-heads", "6"),  # head_dim 15, odd
        ("--hidden-size", "108", "--num-attention-heads", "6"),  # head_dim 18, even but not a multiple of 8
        ("--hidden-size", "72", "--num-attention-heads", "12"),  # head_dim 6
    ],
)
def test_head_dim_must_be_a_multiple_of_8(argv):
    with pytest.raises(ValueError, match="multiple of 8"):
        _cfg(*argv)


def test_every_preset_head_dim_is_a_multiple_of_8():
    for name, preset in train_lm.PRESETS.items():
        assert int(preset["hidden_size"]) // int(preset["num_attention_heads"]) % 8 == 0, name
