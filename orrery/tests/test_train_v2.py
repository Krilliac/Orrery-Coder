"""Wave-A trainer wiring: presets, data-order/FIM/model flags, --compile-mode, --profile-steps, backend receipt."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.tests.test_resume_fixes import _crash_at  # noqa: E402
from orrery.tests.test_training_fixes import (  # noqa: E402,F401  (run_env is a fixture)
    _load_state,
    _only_run_dir,
    _read_jsonl,
    run_env,
)

VOCAB = train_lm.DEFAULT_VOCAB_SIZE


class _FakeTok:
    """Just enough tokenizer for ``_loader_data_kwargs``: ids 10..12 are reserved specials or ordinary BPE tokens."""

    def __init__(self, bos_token_id, reserved=True):
        self.bos_token_id = bos_token_id
        self._reserved = reserved

    def convert_ids_to_tokens(self, ids):
        return [f"<|reserved_{i - 10}|>" if self._reserved else f"tok{i}" for i in ids]


@pytest.fixture()
def fim_sentinels_reserved(monkeypatch):
    """The fixture tokenizer is a legacy one whose ids 10..12 are ordinary tokens; present them as reserved specials."""
    from transformers import PreTrainedTokenizerFast

    orig = PreTrainedTokenizerFast.convert_ids_to_tokens

    def patched(self, ids, *a, **k):
        if isinstance(ids, list) and tuple(ids) == train_lm._FIM_DEFAULT_IDS:
            return [f"<|reserved_{i - 10}|>" for i in ids]
        return orig(self, ids, *a, **k)

    monkeypatch.setattr(PreTrainedTokenizerFast, "convert_ids_to_tokens", patched)


def _meta_params(preset: str) -> int:
    kw = dict(train_lm.PRESETS[preset])
    kw.update(vocab_size=VOCAB, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    with torch.device("meta"):
        return sum(p.numel() for p in OrreryForCausalLM(OrreryConfig(**kw)).parameters())


# --------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------
def test_62m_presets_match_parameter_counts_on_the_meta_device():
    gqa = _meta_params("zero-core-62m-gqa")
    assert abs(_meta_params("zero-core-62m-hybrid") - gqa) / gqa <= 0.005
    assert abs(_meta_params("zero-core-62m-deepthin") - gqa) / gqa <= 0.01
    assert 60e6 < gqa < 64e6


def test_1b_gqa_preset_is_about_a_billion_parameters():
    preset = train_lm.PRESETS["zero-core-1b-gqa"]
    assert (preset["num_trunk_layers"], preset["hidden_size"], preset["intermediate_size"]) == (20, 2048, 5632)
    assert (preset["num_attention_heads"], preset["num_key_value_heads"]) == (16, 4)
    assert preset["trunk_layer_types"] == ["gqa"] * 20 and preset["max_position_embeddings"] == 32768
    assert abs(_meta_params("zero-core-1b-gqa") - 968_973_312) / 968_973_312 <= 0.01
    for key, value in train_lm._ZERO_CORE_COMMON.items():
        assert preset[key] == value, key


def test_new_preset_shapes_and_sizes():
    gqa = train_lm.PRESETS["zero-core-62m-gqa"]
    assert (gqa["num_trunk_layers"], gqa["hidden_size"], gqa["intermediate_size"]) == (16, 512, 1408)
    assert (gqa["num_attention_heads"], gqa["num_key_value_heads"]) == (8, 2)
    hyb = train_lm.PRESETS["zero-core-62m-hybrid"]["trunk_layer_types"]
    assert hyb.count("deltanet") == 12 and hyb.count("gqa") == 4 and len(hyb) == 16
    deep = train_lm.PRESETS["zero-core-62m-deepthin"]
    assert deep["num_trunk_layers"] == 30 and deep["hidden_size"] in (384, 416)
    for name, (lo, hi) in {"zero-core-30m-gqa": (27e6, 33e6), "zero-core-125m-deepthin": (120e6, 130e6)}.items():
        assert lo < _meta_params(name) < hi, name
    for name in (
        "zero-core-30m-gqa", "zero-core-62m-gqa", "zero-core-62m-hybrid", "zero-core-62m-deepthin",
        "zero-core-125m-deepthin",
    ):
        preset = train_lm.PRESETS[name]
        assert len(preset["trunk_layer_types"]) == preset["num_trunk_layers"]
        for key, value in train_lm._ZERO_CORE_COMMON.items():
            assert preset[key] == value, (name, key)


# --------------------------------------------------------------------------------------
# Parser and helpers: defaults off
# --------------------------------------------------------------------------------------
def test_new_flags_default_off_and_loader_kwargs_are_empty():
    args = train_lm.build_arg_parser().parse_args([])
    assert (args.randomize_data_order, args.doc_shuffle, args.fim_rate, args.fim_spm_rate) == (False, False, 0.0, 0.5)
    assert (args.intra_doc_mask, args.attn_value_residual, args.resid_dropout, args.embed_dropout) == (
        False, False, None, None,
    )
    assert (args.compile_mode, args.profile_steps) == ("blocks", 0)
    tok = SimpleNamespace(bos_token_id=1)
    assert train_lm._loader_data_kwargs(args, tok) == {}
    assert train_lm._loader_data_kwargs(args, SimpleNamespace(bos_token_id=None)) == {}  # nothing asked: nothing needed


def test_loader_kwargs_carry_each_flag_and_the_tokenizer_bos():
    p = train_lm.build_arg_parser()
    args = p.parse_args(["--randomize-data-order", "--doc-shuffle", "--fim-rate", "0.5", "--fim-spm-rate", "0.25"])
    assert train_lm._loader_data_kwargs(args, _FakeTok(bos_token_id=7)) == {
        "randomize_first_epoch": True, "doc_shuffle": True, "fim_rate": 0.5, "fim_spm_rate": 0.25, "bos_id": 7,
    }


def test_doc_shuffle_and_fim_refuse_a_tokenizer_without_bos():
    p = train_lm.build_arg_parser()
    for flags in (["--doc-shuffle"], ["--fim-rate", "0.5"]):
        with pytest.raises(ValueError, match="bos_token_id"):
            train_lm._loader_data_kwargs(p.parse_args(flags), _FakeTok(bos_token_id=None))
    # --randomize-data-order alone needs no document boundaries
    assert train_lm._loader_data_kwargs(p.parse_args(["--randomize-data-order"]), _FakeTok(bos_token_id=None)) == {
        "randomize_first_epoch": True,
    }


def test_fim_refuses_sentinel_ids_that_are_ordinary_tokens():
    args = train_lm.build_arg_parser().parse_args(["--fim-rate", "0.5"])
    with pytest.raises(ValueError, match="reserved special tokens"):
        train_lm._loader_data_kwargs(args, _FakeTok(bos_token_id=1, reserved=False))


def test_flags_off_config_is_identical_to_before():
    class Tok:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

        def __len__(self):
            return 512

    args = train_lm.build_arg_parser().parse_args(["--preset", "zero-core-30m-gqa"])
    cfg = train_lm._build_config_from_args(args, Tok(), "off")
    ref = OrreryConfig(**{**train_lm.PRESETS["zero-core-30m-gqa"], "vocab_size": 512, "bos_token_id": 1,
                          "eos_token_id": 2, "pad_token_id": 0, "mtp_steps": 0, "use_engram": False,
                          "engram_device": "cpu"})
    assert cfg.to_dict() == ref.to_dict()
    on = train_lm.build_arg_parser().parse_args(
        ["--preset", "zero-core-30m-gqa", "--intra-doc-mask", "--attn-value-residual",
         "--resid-dropout", "0.1", "--embed-dropout", "0.2"]
    )
    cfg_on = train_lm._build_config_from_args(on, Tok(), "off")
    assert (cfg_on.intra_doc_mask, cfg_on.attn_value_residual, cfg_on.resid_dropout, cfg_on.embed_dropout) == (
        True, True, 0.1, 0.2,
    )


def test_file_sep_shards_open_documents_at_the_file_sep_id():
    from orrery.data_pipeline import resolve_doc_start

    class Tok:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

        def __len__(self):
            return 512

    ml = {"document_format": "<|file_sep|>{path}\n{code}<eos>", "file_sep_token_id": 15}
    start = resolve_doc_start(ml, Tok())
    assert start == (15, "file_sep")
    p = train_lm.build_arg_parser()
    args = p.parse_args(["--preset", "zero-core-30m-gqa", "--intra-doc-mask", "--doc-shuffle"])
    assert train_lm._build_config_from_args(args, Tok(), "off", start).bos_token_id == 15
    assert train_lm._loader_data_kwargs(args, Tok(), start)["bos_id"] == 15
    with pytest.raises(ValueError, match="document-start"):
        train_lm._build_config_from_args(args, Tok(), "off", (None, "file_sep-literal"))
    with pytest.raises(ValueError, match="file_sep-literal"):
        train_lm._loader_data_kwargs(args, Tok(), (None, "file_sep-literal"))
    # intra-doc-mask off: bos stays the tokenizer's
    off = p.parse_args(["--preset", "zero-core-30m-gqa"])
    assert train_lm._build_config_from_args(off, Tok(), "off", start).bos_token_id == 1
    # --resume: a checkpoint that masks at <bos> on file_sep shards is refused; a matching one passes
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="never open"):
        train_lm._refuse_intra_doc_start_mismatch(SimpleNamespace(intra_doc_mask=True, bos_token_id=1), start)
    train_lm._refuse_intra_doc_start_mismatch(SimpleNamespace(intra_doc_mask=True, bos_token_id=15), start)
    train_lm._refuse_intra_doc_start_mismatch(SimpleNamespace(intra_doc_mask=False, bos_token_id=1), start)
    # shards with no document-start token at all: a masking checkpoint is refused, not silently unmasked
    with pytest.raises(ValueError, match="no document-start token"):
        train_lm._refuse_intra_doc_start_mismatch(SimpleNamespace(intra_doc_mask=True, bos_token_id=1), (None, "file_sep-literal"))


def test_check_doc_start_present_catches_a_shard_without_the_id(tmp_path):
    import numpy as np

    from orrery.data_pipeline import check_doc_start_present

    shard = tmp_path / "train_000.bin"
    np.array([5, 6, 15, 7, 8], dtype="<u2").tofile(shard)
    check_doc_start_present(shard, 15, "file_sep")
    with pytest.raises(ValueError, match=r"id 1 \(bos\) does not occur"):
        check_doc_start_present(shard, 1, "bos")


def test_compile_blocks_uses_dynamic_false(monkeypatch):
    seen: list[dict] = []

    def fake_compile(module, **kw):
        seen.append(kw)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    model = OrreryForCausalLM(OrreryConfig(**{**train_lm.PRESETS["zero-core-30m-gqa"], "vocab_size": 128,
                                              "num_trunk_layers": 2, "trunk_layer_types": ["gqa", "gqa"],
                                              "hidden_size": 64, "intermediate_size": 128,
                                              "num_attention_heads": 2, "num_key_value_heads": 1,
                                              "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}))
    assert train_lm._compile_blocks(model) == 2
    assert seen == [{"dynamic": False}, {"dynamic": False}]


def test_invalid_flag_combinations_are_refused():
    base = ["--steps", "1"]
    p = train_lm.build_arg_parser()
    with pytest.raises(ValueError, match="--data-dir"):
        train_lm._validate_run_args(p.parse_args(base + ["--fim-rate", "0.5"]))
    with pytest.raises(ValueError, match=r"--fim-rate must be in \[0, 1\]"):
        train_lm._validate_run_args(p.parse_args(base + ["--data-dir", "x", "--fim-rate", "1.5"]))
    with pytest.raises(ValueError, match="--profile-steps"):
        train_lm._validate_run_args(p.parse_args(base + ["--profile-steps", "-1"]))
    with pytest.raises(ValueError, match="no effect without --compile"):
        train_lm._validate_run_args(p.parse_args(base + ["--compile-mode", "model"]))
    train_lm._validate_run_args(p.parse_args(base + ["--compile", "--compile-mode", "model"]))
    with pytest.raises(ValueError, match="new model"):
        train_lm._validate_run_args(p.parse_args(base + ["--resume", "ckpt", "--intra-doc-mask"]))


# --------------------------------------------------------------------------------------
# CPU smoke of main() with each new flag
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--randomize-data-order"],
        ["--doc-shuffle"],
        ["--fim-rate", "0.5", "--fim-spm-rate", "0.3"],
        ["--intra-doc-mask"],
        ["--attn-value-residual"],
        ["--resid-dropout", "0.1", "--embed-dropout", "0.1"],
        ["--compile", "--compile-mode", "model"],  # CPU: --compile applies to cuda only, so nothing is compiled
    ],
    ids=lambda f: "-".join(f) or "flags-off",
)
def test_main_runs_a_few_cpu_steps_with_each_flag(run_env, flags, fim_sentinels_reserved):
    metrics = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0", *flags))
    assert metrics["steps_completed"] == 3
    assert metrics["final_val"]["val_loss"] == metrics["final_val"]["val_loss"]  # finite, not NaN
    assert metrics["compile_mode"] == ("model" if "--compile" in flags else None)
    assert metrics["attn_backend"] == "auto"
    assert isinstance(metrics["resolved_deltanet_backends"], dict)
    assert metrics["profile"] is None
    expect = {
        "randomize_data_order": "--randomize-data-order" in flags,
        "doc_shuffle": "--doc-shuffle" in flags,
        "fim_rate": 0.5 if "--fim-rate" in flags else 0.0,
        "fim_spm_rate": 0.3 if "--fim-rate" in flags else 0.5,
    }
    assert metrics["data_order"] == expect
    run_end = [r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r.get("event") == "run_end"][-1]
    assert run_end["attn_backend"] == "auto" and "resolved_deltanet_backends" in run_end


def test_model_flags_reach_the_built_config(run_env):
    train_lm.main(
        run_env["argv"](
            "--steps", "1", "--save-state-every", "1", "--intra-doc-mask", "--attn-value-residual",
            "--resid-dropout", "0.1", "--embed-dropout", "0.2",
        )
    )
    cfg = _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]["model_config"]
    assert (cfg["intra_doc_mask"], cfg["attn_value_residual"], cfg["resid_dropout"], cfg["embed_dropout"]) == (
        True, True, 0.1, 0.2,
    )


def test_hybrid_backends_are_recorded_in_the_receipt(run_env, monkeypatch):
    hybrid = dict(train_lm.PRESETS["tiny"], trunk_layer_types=["deltanet", "gqa"])
    monkeypatch.setitem(train_lm.PRESETS, "tiny", hybrid)
    from orrery.modeling_orrery import reset_resolved_deltanet_backends

    reset_resolved_deltanet_backends()
    metrics = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0", "--deltanet-backend", "eager"))
    assert metrics["resolved_deltanet_backends"].get("eager", 0) >= 1
    again = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0", "--deltanet-backend", "eager",
                                          "--out", str(run_env["tmp"] / "again")))
    assert again["resolved_deltanet_backends"] == metrics["resolved_deltanet_backends"]  # reset per main() call
    assert metrics["deltanet_backend"] == "eager"


# --------------------------------------------------------------------------------------
# --profile-steps
# --------------------------------------------------------------------------------------
def test_profile_steps_writes_table_and_trace_into_the_run_dir(run_env):
    metrics = train_lm.main(
        run_env["argv"]("--steps", "5", "--save-state-every", "1", "--profile-steps", "2")
    )
    run_dir = _only_run_dir(run_env["out"])
    table = run_dir / "profile_key_averages.txt"
    trace = run_dir / "profile_trace.json"
    assert table.is_file() and "Name" in table.read_text(encoding="utf-8")
    assert "traceEvents" in json.loads(trace.read_text(encoding="utf-8"))
    assert metrics["profile"] == {
        "steps": 2, "files": {"key_averages": "profile_key_averages.txt", "chrome_trace": "profile_trace.json"},
    }


def test_profile_window_is_clamped_and_a_failed_write_does_not_abort_training(run_env, monkeypatch):
    from torch.profiler import profile as real_profile

    def boom(self, path):
        raise OSError("disk full")

    monkeypatch.setattr(real_profile, "export_chrome_trace", boom)
    metrics = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0", "--profile-steps", "10"))
    assert metrics["steps_completed"] == 3  # the OSError was reported, not raised
    assert metrics["profile"]["files"] is None and metrics["profile"]["steps"] == 3  # clamped from 10 to the 3 run


def test_profile_steps_off_writes_nothing(run_env):
    train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "1"))
    run_dir = _only_run_dir(run_env["out"])
    assert not (run_dir / "profile_key_averages.txt").exists() and not (run_dir / "profile_trace.json").exists()


# --------------------------------------------------------------------------------------
# Flags off: identical training; flags on: resume equivalence
# --------------------------------------------------------------------------------------
def _final_weights(out_dir: Path) -> dict[str, torch.Tensor]:
    return _load_state(out_dir / "training_state.pt")["model_state_dict"]


def test_explicit_default_flags_train_identically_to_omitted_flags(run_env):
    base = run_env["argv"]("--steps", "4", "--save-state-every", "0")
    train_lm.main(base + ["--out", str(run_env["tmp"] / "a")])
    train_lm.main(
        base + ["--out", str(run_env["tmp"] / "b"), "--fim-rate", "0.0", "--fim-spm-rate", "0.5",
                "--compile-mode", "blocks", "--profile-steps", "0"]
    )
    wa, wb = _final_weights(run_env["tmp"] / "a"), _final_weights(run_env["tmp"] / "b")
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)


def test_flags_off_main_uses_exactly_the_base_loader_kwargs_and_never_profiles(run_env, monkeypatch):
    """Pins the pre-change (base 242403e) behaviour inside main(): the loader gets only its original keyword set
    and the profiler is never constructed, so the default data path and trainer are untouched."""
    seen: list[dict] = []
    real = train_lm.PinnedShardLoader

    def spy(*a, **kw):
        seen.append(dict(kw))
        return real(*a, **kw)

    def no_profiler(*a, **kw):
        raise AssertionError("torch.profiler must not start with --profile-steps 0")

    monkeypatch.setattr(train_lm, "PinnedShardLoader", spy)
    monkeypatch.setattr("torch.profiler.profile", no_profiler)
    metrics = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0"))
    assert seen and all(
        set(kw) == {"seq_len", "batch_size", "worker_rank", "world_size", "pin_memory", "allow_epochs",
                    "epoch_seed", "known_sha256", "eos_id"}  # eos_id: the tokenizer's, added in F2 (FIM trailing <eos>)
        for kw in seen
    ), [sorted(kw) for kw in seen]
    assert metrics["profile"] is None and metrics["steps_completed"] == 3


def test_data_flags_change_the_trajectory(run_env):
    base = run_env["argv"]("--steps", "4", "--save-state-every", "0")
    train_lm.main(base + ["--out", str(run_env["tmp"] / "a")])
    train_lm.main(base + ["--out", str(run_env["tmp"] / "b"), "--randomize-data-order", "--doc-shuffle"])
    wa, wb = _final_weights(run_env["tmp"] / "a"), _final_weights(run_env["tmp"] / "b")
    assert any(not torch.equal(wa[k], wb[k]) for k in wa), "the flags must actually reorder the data"


def test_resume_is_equivalent_with_randomized_order_doc_shuffle_and_fim(run_env, monkeypatch, fim_sentinels_reserved):
    flags = ["--randomize-data-order", "--doc-shuffle", "--fim-rate", "0.5"]
    _assert_resume_equivalent(run_env, monkeypatch, flags, steps=6, every=1, crash=4)


@pytest.mark.parametrize(
    "flags, steps, every, crash",
    [
        # 6000 train tokens at 32 tokens/step is ~187 steps/epoch: crash at forward 181 resumes from the step-180 save (an on-save boundary, so no exception-time state is written) and the
        # resumed run crosses the epoch boundary.
        (["--doc-shuffle", "--fim-rate", "0.5", "--allow-epochs"], 200, 20, 181),
        (["--resid-dropout", "0.1", "--embed-dropout", "0.1"], 6, 1, 4),
        (["--doc-shuffle", "--fim-rate", "0.5", "--allow-epochs", "--resid-dropout", "0.1", "--embed-dropout", "0.1"],
         200, 20, 181),
    ],
    ids=["epoch-wrap", "dropout", "epoch-wrap-dropout"],
)
def test_resume_is_equivalent_across_an_epoch_wrap_and_with_dropout(
    run_env, monkeypatch, fim_sentinels_reserved, flags, steps, every, crash
):
    _assert_resume_equivalent(run_env, monkeypatch, flags, steps=steps, every=every, crash=crash)


def _assert_resume_equivalent(run_env, monkeypatch, flags, *, steps, every, crash):
    common = ["--steps", str(steps), "--save-state-every", str(every), *flags]
    ref_out = run_env["tmp"] / "ref"
    train_lm.main(run_env["argv"](*common, "--out", str(ref_out)))
    ref = _final_weights(ref_out)

    res_out = run_env["tmp"] / "res"
    counter = _crash_at(monkeypatch, crash)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"](*common, "--out", str(res_out)))
    counter["n"] = 100
    metrics = train_lm.main(
        run_env["argv"](*common, "--out", str(res_out), "--resume-state", str(res_out / "training_state.pt"))
    )
    assert metrics["steps_completed"] == steps
    got = _final_weights(res_out)
    assert got.keys() == ref.keys()
    for k in ref:
        assert torch.equal(ref[k], got[k]), k


@pytest.mark.parametrize(
    "first, second, key",
    [
        (["--doc-shuffle"], [], "data_order.doc_shuffle"),
        (["--randomize-data-order"], [], "data_order.randomize_data_order"),
        (["--fim-rate", "0.5", "--fim-spm-rate", "0.2"], ["--fim-rate", "0.5", "--fim-spm-rate", "0.7"],
         "data_order.fim_spm_rate"),
    ],
    ids=["doc-shuffle", "randomize", "fim-spm-rate"],
)
def test_resume_refuses_a_changed_data_order_setting(run_env, monkeypatch, fim_sentinels_reserved, first, second, key):
    from orrery.checkpointing import ResumeMismatchError

    common = ["--steps", "6", "--save-state-every", "1"]
    counter = _crash_at(monkeypatch, 3)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"](*common, *first))
    counter["n"] = 100
    with pytest.raises(ResumeMismatchError, match=key.replace(".", r"\.")):
        train_lm.main(run_env["argv"](*common, *second, "--resume-state", str(run_env["out"] / "training_state.pt")))
