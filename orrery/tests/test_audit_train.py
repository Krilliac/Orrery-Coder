"""Regression tests for the API-audit findings of the ``train`` lane (train_lm.py, checkpointing.py, configuration_orrery.py).

Each test names the finding id it covers. CPU-only; the end-to-end tests use the micro preset of ``run_env``.
"""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import signal
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.tests.test_followup_fixes import _no_links  # noqa: E402
from orrery.tests.test_review_fixes import _rotator_env  # noqa: E402
from orrery.tests.test_training_fixes import (  # noqa: E402,F401  (run_env is a fixture)
    _load_state,
    _patch_training_forward,
    _read_jsonl,
    _release_dir,
    run_env,
)


def _without(argv: list[str], flag: str) -> list[str]:
    """``argv`` minus ``flag`` and its value."""
    out = list(argv)
    i = out.index(flag)
    del out[i : i + 2]
    return out


def _events(out_dir: Path, name: str) -> list[dict]:
    return [r for r in _read_jsonl(out_dir / "metrics.jsonl") if r.get("event") == name]


# --------------------------------------------------------------------------------------
# #95 malformed wall-deadline file
# --------------------------------------------------------------------------------------
def _deadline_args(path: Path, epoch=None, margin=0.0) -> SimpleNamespace:
    return SimpleNamespace(wall_deadline_epoch=epoch, wall_margin_seconds=margin, wall_deadline_file=path)


@pytest.fixture()
def fresh_deadline_warning(monkeypatch):
    monkeypatch.setitem(train_lm._deadline_warn_state, "last", float("-inf"))


@pytest.mark.parametrize(
    "content",
    [
        '{"stop_before_epoch": true}',
        '{"stop_before_epoch": "soon"}',
        '{"other": 1}',
        '{"stop_before_epoch": 17000',  # truncated JSON
        "",
        "not a number",
        '{"stop_before_epoch": NaN}',
    ],
)
def test_malformed_deadline_file_warns_instead_of_silently_vanishing(tmp_path, capsys, fresh_deadline_warning, content):
    f = tmp_path / "deadline.json"
    f.write_text(content, encoding="utf-8")
    assert train_lm._read_wall_deadline_epoch(_deadline_args(f)) is None
    assert "--wall-deadline-file" in capsys.readouterr().out


def test_non_utf8_deadline_file_warns(tmp_path, capsys, fresh_deadline_warning):
    f = tmp_path / "deadline.json"
    f.write_bytes(b"\xff\xfe\x00bad")
    assert train_lm._read_wall_deadline_epoch(_deadline_args(f)) is None
    assert "cannot be read" in capsys.readouterr().out


def test_missing_deadline_file_is_silent_and_numeric_strings_are_accepted(tmp_path, capsys, fresh_deadline_warning):
    f = tmp_path / "deadline.json"
    assert train_lm._read_wall_deadline_epoch(_deadline_args(f)) is None
    assert capsys.readouterr().out == ""
    f.write_text('{"stop_before_epoch": "1700000000"}', encoding="utf-8")
    assert train_lm._read_wall_deadline_epoch(_deadline_args(f)) == 1_700_000_000.0
    f.write_text("1700000001.5\n", encoding="utf-8")
    assert train_lm._read_wall_deadline_epoch(_deadline_args(f, epoch=1_800_000_000.0, margin=10.0)) == 1_700_000_001.5
    assert capsys.readouterr().out == ""


def test_deadline_file_warning_is_rate_limited(tmp_path, capsys, fresh_deadline_warning):
    f = tmp_path / "deadline.json"
    f.write_text("garbage", encoding="utf-8")
    for _ in range(5):
        train_lm._read_wall_deadline_epoch(_deadline_args(f))
    assert capsys.readouterr().out.count("WARNING") == 1


# --------------------------------------------------------------------------------------
# #25 every DDP rank takes the same stop decision
# --------------------------------------------------------------------------------------
def test_sync_stop_flag_is_a_noop_without_ddp():
    assert train_lm._sync_stop_flag(True, ddp_active=False, device=torch.device("cpu")) is True
    assert train_lm._sync_stop_flag(False, ddp_active=False, device=torch.device("cpu")) is False
    assert train_lm._sync_stop_flag(True, ddp_active=True, device=torch.device("cpu")) is True  # no process group


def test_two_gloo_ranks_stop_at_the_same_step_when_only_one_crosses_the_cap(tmp_path, monkeypatch):
    """Rank 0 has crossed the clock cap, rank 1 has not (first call); both must come out True. Second call: only
    rank 1 asks to stop and rank 0 must follow."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    monkeypatch.syspath_prepend(str(ROOT))
    from _audit_train_rank import sync_stop_flag_rank

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    ctx = mp.get_context("spawn")
    last_error = ""
    for attempt in range(2):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        outs = [tmp_path / f"rank{r}_{attempt}.json" for r in range(2)]
        procs = [ctx.Process(target=sync_stop_flag_rank, args=(r, port, r == 0, str(outs[r]))) for r in range(2)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 150
        for p in procs:
            p.join(max(0.0, deadline - time.monotonic()))
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join()
        if all(o.is_file() for o in outs):
            results = [json.loads(o.read_text(encoding="utf-8")) for o in outs]
            assert results == [{"first": True, "second": True}, {"first": True, "second": True}]
            return
        last_error = "\n".join(
            Path(str(o) + ".error").read_text(encoding="utf-8") for o in outs if Path(str(o) + ".error").is_file()
        )
    pytest.fail(f"gloo ranks did not finish: {last_error}")


def test_loop_stops_when_a_peer_rank_asks_to_stop(run_env, monkeypatch):
    """A rank with no local reason to stop still stops when the cross-rank decision says so (before step 3)."""
    calls = {"n": 0}
    real = train_lm._sync_stop_flag

    def peer_stops_before_third_step(flag, *, ddp_active, device):
        calls["n"] += 1
        # calls come in pairs per step: pre-step (odd), post-step (even); the third pre-step call is call number 5
        return True if calls["n"] == 5 else real(flag, ddp_active=ddp_active, device=device)

    monkeypatch.setattr(train_lm, "_sync_stop_flag", peer_stops_before_third_step)
    metrics = train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0"))
    assert metrics["steps_completed"] == 2 and metrics["stopped_by_clock"] is True
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 2


# --------------------------------------------------------------------------------------
# #6 / #18 DDP states and timeout
# --------------------------------------------------------------------------------------
def test_ddp_run_with_state_saving_warns_that_states_cannot_resume_it():
    assert train_lm._ddp_state_warning(False, True) is None
    assert train_lm._ddp_state_warning(True, False) is None
    text = train_lm._ddp_state_warning(True, True)
    assert text is not None and "CANNOT resume" in text and "--resume-state" in text


def test_process_group_gets_an_explicit_generous_timeout(monkeypatch):
    seen: dict = {}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(train_lm.dist, "init_process_group", lambda **kw: seen.update(kw))
    monkeypatch.setattr(train_lm.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(train_lm, "_main_body", lambda *a, **kw: {"ok": True})
    assert train_lm.main(["--device", "cpu", "--ddp-timeout-minutes", "90"]) == {"ok": True}
    assert seen["backend"] == "gloo" and seen["timeout"].total_seconds() == 90 * 60
    seen.clear()
    train_lm.main(["--device", "cpu"])
    assert seen["timeout"].total_seconds() == 60 * 60, "the default must not be the 10 minute NCCL library default"


def test_nonpositive_ddp_timeout_is_refused():
    with pytest.raises(ValueError, match="--ddp-timeout-minutes"):
        train_lm._validate_run_args(train_lm.build_arg_parser().parse_args(["--ddp-timeout-minutes", "0"]))


@pytest.mark.parametrize("value", ["inf", "nan", "-1"])
def test_non_finite_ddp_timeout_is_refused_up_front(value):
    # timedelta(minutes=inf) raises OverflowError inside init_process_group, after the launch already started
    with pytest.raises(ValueError, match="--ddp-timeout-minutes"):
        train_lm._validate_run_args(train_lm.build_arg_parser().parse_args(["--ddp-timeout-minutes", value]))


# --------------------------------------------------------------------------------------
# #127 SparseLoCo workers need a data partition
# --------------------------------------------------------------------------------------
def test_coordinator_without_data_dir_is_refused_and_with_it_accepted(tmp_path):
    parser = train_lm.build_arg_parser()
    with pytest.raises(ValueError, match="--coordinator needs --data-dir"):
        train_lm._validate_run_args(parser.parse_args(["--coordinator", "http://127.0.0.1:1"]))
    train_lm._validate_run_args(
        parser.parse_args(["--coordinator", "http://127.0.0.1:1", "--data-dir", str(tmp_path), "--worker-rank", "0"])
    )


# --------------------------------------------------------------------------------------
# #103 / #104 / #3 model card
# --------------------------------------------------------------------------------------
def test_sample_with_backticks_cannot_close_the_card_fence():
    gen = "x ```\n[evil](http://example.invalid/x) ![i](http://example.invalid/i.png)\n```` more"
    md = train_lm._sample_markdown({"prompt": "p", "generation": gen})
    lines = md.splitlines()
    fence = lines[1][: len(lines[1]) - len("text")]
    assert set(fence) == {"`"} and len(fence) == 5, "the fence must be longer than the longest backtick run (4)"
    assert lines[-1] == fence
    assert not any(line.startswith(fence) for line in lines[2:-1]), "nothing inside may close the fence"
    plain = train_lm._sample_markdown({"prompt": "p", "generation": "no ticks"})
    assert plain.splitlines()[1] == "```text" and plain.splitlines()[-1] == "```"


def _card_metrics(**over) -> dict:
    base = {
        "preset": "tiny", "device": "NVIDIA H200", "tokens_seen": 900_000, "steps_completed": 90, "wall_seconds": 12.5,
        "session_tokens": 300_000, "resumed_from_step": 60, "run_parent": {"run_id": "r0", "step": 60},
        "param_summary": {"total_params": 1, "core_vram_params": 1, "effective_depth_layers": 2, "engram_table_params": 0},
        "optimizer": "adamw", "peak_vram_allocated_mb": None, "peak_vram_reserved_mb": None, "gpu_optimizer_state_mb": 0.0,
        "tokens_per_sec": 1.0, "warm_tokens_per_sec": 1.0, "unique_layers": 2, "final_val": {"val_loss": 1.0, "val_ppl": 2.0},
        "dataset": "orrery-multilang-code-v1", "dataset_config": "v4", "dataset_revision": None, "engram_mode": "off",
    }
    base.update(over)
    return base


def test_card_names_the_device_and_separates_session_from_cumulative_numbers():
    card = train_lm.build_model_card(_card_metrics(), {"trunk_layer_types": ["gqa"]}, samples=[])
    assert "consumer GPU" not in card.split("## What This Checkpoint Contains")[0].split("Scope note")[1]
    assert "NVIDIA H200" in card and "900,000" in card and "this session: `300,000` tokens" in card
    assert "resumed from step `60`" in card


def test_unrecorded_dataset_gets_no_fineweb_licence_language_or_datasets_entry():
    card = train_lm.build_model_card(
        _card_metrics(dataset=train_lm.UNRECORDED_DATASET, dataset_config=None), {"trunk_layer_types": ["gqa"]}, samples=[]
    )
    front = card.split("---")[1]
    assert "datasets:" not in front and "language:" not in front
    assert "ODC-By" not in card and "fineweb" not in card.lower()
    fw = train_lm.build_model_card(
        _card_metrics(dataset=train_lm.FINEWEB_EDU_DATASET), {"trunk_layer_types": ["gqa"]}, samples=[]
    )
    assert "language:\n- en" in fw.split("---")[1] and "ODC-By" in fw


def test_manifest_without_dataset_is_recorded_as_unrecorded_not_as_the_cli_default(run_env):
    manifest_path = run_env["data"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("dataset", "config", "dataset_revision"):
        manifest.pop(key, None)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        metrics = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    except ValueError as exc:  # the pipeline itself may refuse a manifest that omits them: then the fallback is moot
        pytest.skip(f"manifest without dataset refused upstream: {exc}")
    assert metrics["dataset"] == train_lm.UNRECORDED_DATASET
    assert metrics["dataset_config"] is None
    assert "fineweb" not in (_release_dir(run_env["out"]) / "README.md").read_text(encoding="utf-8").lower()


# --------------------------------------------------------------------------------------
# #51 intra_doc_mask and the copy heads
# --------------------------------------------------------------------------------------
def _gqa_cfg(**kw) -> dict:
    return dict(
        hidden_size=48, intermediate_size=96, num_prelude_layers=0, num_trunk_layers=2, num_coda_layers=0,
        num_attention_heads=3, num_key_value_heads=1, prelude_layer_types=[], trunk_layer_types=["gqa", "gqa"],
        coda_layer_types=[], use_engram=False, bos_token_id=1, **kw,
    )


@pytest.mark.parametrize("flag", ["use_delta_head", "use_span_delta"])
def test_intra_doc_mask_refuses_the_copy_heads(flag):
    with pytest.raises(ValueError, match="intra_doc_mask=True is incompatible with use_delta_head"):
        OrreryConfig(**_gqa_cfg(intra_doc_mask=True, **{flag: True}))
    OrreryConfig(**_gqa_cfg(intra_doc_mask=True))  # still fine without them
    OrreryConfig(**_gqa_cfg(**{flag: True}))  # and the heads alone are unaffected


# --------------------------------------------------------------------------------------
# #119 empty validation set
# --------------------------------------------------------------------------------------
def test_evaluate_val_refuses_an_empty_validation_set():
    model = train_lm.OrreryForCausalLM(OrreryConfig(**_gqa_cfg(vocab_size=64)))
    with pytest.raises(ValueError, match="validation set is empty"):
        train_lm.evaluate_val(model, [], torch.device("cpu"))
    with pytest.raises(ValueError, match="validation set is empty"):
        train_lm.evaluate_val(model, [torch.zeros(2, 1, dtype=torch.long)], torch.device("cpu"))  # rows of 1 token score nothing


def test_run_whose_validation_rows_have_no_next_token_target_fails_before_training(run_env):
    """data_pipeline's loaders already refuse a val.bin / --val-tokens below one row; rows of one token (seq_len 1)
    got through and scored nothing, which evaluate_val turned into a perfect val_loss 0.0."""
    with pytest.raises(ValueError, match="validation slice .* is empty"):
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0", "--seq-len", "1"))
    assert not (run_env["out"] / "training_state.pt").exists()


# --------------------------------------------------------------------------------------
# #87 --resume keeps the checkpoint's own preset / mtp settings
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("flags", [["--preset", "tiny"], ["--mtp-steps", "0"], ["--mtp-loss-weight", "0.5"]])
def test_resume_refuses_flags_it_would_silently_ignore(flags):
    with pytest.raises(ValueError, match="cannot be combined with --resume"):
        train_lm.main(["--resume", "some_checkpoint_dir", *flags])


def test_resume_from_hf_checkpoint_does_not_claim_the_default_preset(run_env, tmp_path):
    first = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    release = Path(first["release_dir"])
    argv = _without(run_env["argv"]("--steps", "2", "--save-state-every", "0"), "--preset")
    argv += ["--out", str(tmp_path / "out_resumed"), "--resume", str(release)]
    metrics = train_lm.main(argv)
    assert metrics["preset"] == train_lm.RESUME_PRESET_LABEL
    resumed_release = Path(metrics["release_dir"])
    assert "tiny" not in resumed_release.name and resumed_release.name.startswith(f"orrery-{train_lm.RESUME_PRESET_LABEL}-")
    assert f"Orrery (`{train_lm.RESUME_PRESET_LABEL}`)" in (resumed_release / "README.md").read_text(encoding="utf-8")
    run_start = _events(tmp_path / "out_resumed", "run_start")[0]["run_config"]
    assert run_start["preset"] == train_lm.RESUME_PRESET_LABEL and run_start["mtp_steps"] == 0


def test_state_written_by_an_hf_resume_run_resumes_with_and_without_the_hf_dir(run_env, tmp_path):
    """The label must be the same with and without --resume-state: a state saved by ``--resume <HF dir>`` records it,
    and the continuation must not need --allow-resume-mismatch (which would also hide real mismatches)."""
    first = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    release = Path(first["release_dir"])
    out2 = tmp_path / "out_resumed"
    base = _without(run_env["argv"]("--steps", "2", "--save-state-every", "1"), "--preset")
    base = _without(base, "--out") + ["--out", str(out2)]
    train_lm.main(base + ["--resume", str(release)])
    state = out2 / "training_state.pt"
    assert state.is_file()
    saved = _load_state(state)["extra"]["run_config"]
    assert saved["preset"] == train_lm.RESUME_PRESET_LABEL
    # (a) both flags: the checkpoint dir again plus the state it produced
    again = train_lm.main(base + ["--resume", str(release), "--resume-state", str(state)])
    assert again["preset"] == train_lm.RESUME_PRESET_LABEL
    # (b) the state alone, with --preset naming the architecture (no --resume): the label on the saved side is skipped
    alone = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1", "--out", str(out2), "--resume-state", str(state)))
    assert alone["preset"] == "tiny"


def test_resume_with_state_still_refuses_an_explicit_preset():
    with pytest.raises(ValueError, match="cannot be combined with --resume"):
        train_lm.main(["--resume", "some_checkpoint_dir", "--resume-state", "latest", "--preset", "tiny"])


def test_resume_refuses_an_explicit_mtp_steps_with_or_without_state():
    """#87: under --resume the model config (mtp_steps included) comes from the HF checkpoint and nothing compares the
    CLI value with it, so --mtp-steps would be silently ignored; it is refused with and without --resume-state."""
    for extra in ([], ["--resume-state", "latest"]):
        with pytest.raises(ValueError, match=r"--mtp-steps cannot be combined with --resume"):
            train_lm.main(["--resume", "some_checkpoint_dir", *extra, "--mtp-steps", "2"])


def test_a_real_mismatch_is_still_refused_next_to_the_label():
    saved = {"preset": train_lm.RESUME_PRESET_LABEL, "seed": 1}
    with pytest.raises(checkpointing.ResumeMismatchError, match="seed"):
        checkpointing.validate_resume_config(saved, {"preset": "tiny", "seed": 2})


# --------------------------------------------------------------------------------------
# #22 / #52 SparseLoCo: anchor after resume, sync is a critical section
# --------------------------------------------------------------------------------------
class _FakeWorker:
    events: list = []
    behaviour = {"push": None}

    def __init__(self, url, worker_id, density=0.05):
        self.pushes = 0

    def pull(self, model):
        _FakeWorker.events.append("pull")
        return 7

    def push_and_pull(self, model, local_steps):
        _FakeWorker.events.append("push")
        hook = _FakeWorker.behaviour["push"]
        if hook is not None:
            hook()
        _FakeWorker.events.append("push-done")
        return {"pulled_version": 8}


@pytest.fixture()
def fake_worker(monkeypatch):
    _FakeWorker.events = []
    _FakeWorker.behaviour = {"push": None}
    monkeypatch.setattr(train_lm, "SparseLoCoWorker", _FakeWorker)
    return _FakeWorker


def test_sparseloco_anchor_is_pulled_after_the_resumed_weights_are_loaded(run_env, monkeypatch, fake_worker):
    train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1"))
    real_load = train_lm.load_training_state

    def recording_load(*a, **kw):
        out = real_load(*a, **kw)
        fake_worker.events.append("load")
        return out

    monkeypatch.setattr(train_lm, "load_training_state", recording_load)
    train_lm.main(
        run_env["argv"](
            "--steps", "3", "--save-state-every", "0", "--coordinator", "http://127.0.0.1:9", "--sync-every", "100",
            "--resume-state", str(run_env["out"] / "training_state.pt"), "--allow-resume-mismatch",
        )
    )
    assert fake_worker.events == ["load", "pull"], "pull before load anchors the global weights under the checkpoint's"


def test_signal_during_sparseloco_sync_waits_for_the_sync_then_saves(run_env, fake_worker):
    state = {}

    def raise_sigterm_inside_sync():
        handler = signal.getsignal(signal.SIGTERM)
        handler(signal.SIGTERM, None)  # what the OS would do mid-copy: must NOT unwind out of the sync
        state["returned"] = True

    fake_worker.behaviour["push"] = raise_sigterm_inside_sync
    metrics = train_lm.main(
        run_env["argv"]("--steps", "5", "--save-state-every", "0", "--coordinator", "http://127.0.0.1:9", "--sync-every", "1")
    )
    assert state.get("returned") is True and fake_worker.events[-2:] == ["push", "push-done"]
    assert metrics["stopped_by_signal"] == "SIGTERM" and metrics["steps_completed"] == 1
    saved = _load_state(run_env["out"] / "training_state.pt")
    assert saved["step"] == 1 and saved["extra"]["save_reason"] == "signal-SIGTERM"


def test_error_inside_sparseloco_sync_saves_no_possibly_mixed_state(run_env, fake_worker):
    def fail():
        raise RuntimeError("network died mid-copy")

    fake_worker.behaviour["push"] = fail
    with pytest.raises(RuntimeError, match="network died"):
        train_lm.main(
            run_env["argv"](
                "--steps", "5", "--save-state-every", "0", "--coordinator", "http://127.0.0.1:9", "--sync-every", "1"
            )
        )
    assert not (run_env["out"] / "training_state.pt").exists(), "a state of a half-overwritten model was saved"
    assert _events(run_env["out"], "abort") and not _events(run_env["out"], "save")


# --------------------------------------------------------------------------------------
# #39 clock cap: state first, evaluation after
# --------------------------------------------------------------------------------------
def test_clock_cap_saves_the_state_before_any_evaluation(run_env, monkeypatch):
    order: list[str] = []
    real_eval, real_save = train_lm._timed_eval, train_lm.CheckpointRotator.save

    def spy_eval(*a, **kw):
        order.append("eval")
        return real_eval(*a, **kw)

    def spy_save(self, **kw):
        order.append("save")
        return real_save(self, **kw)

    monkeypatch.setattr(train_lm, "_timed_eval", spy_eval)
    monkeypatch.setattr(train_lm.CheckpointRotator, "save", spy_save)
    metrics = train_lm.main(run_env["argv"]("--steps", "6", "--max-seconds", "0.001"))
    assert metrics["stopped_by_clock"] is True and metrics["steps_completed"] >= 1
    assert order[0] == "save", f"the deadline state must be written before the evaluation: {order}"
    assert "eval" not in order, "the evaluation after the cap belongs after the loop (final_val is still measured)"
    assert _load_state(run_env["out"] / "training_state.pt")["extra"]["save_reason"] == "clock-cap"
    assert metrics["final_val"]["step"] == metrics["steps_completed"] and metrics["final_state_saved"] is True


def test_wall_deadline_with_zero_margin_and_saving_warns(run_env, capsys):
    train_lm.main(run_env["argv"]("--steps", "1", "--wall-deadline-epoch", str(time.time() + 3600)))
    assert "--wall-margin-seconds 0" in capsys.readouterr().out


# --------------------------------------------------------------------------------------
# #77 a failing periodic save does not end the run
# --------------------------------------------------------------------------------------
def _failing_save(monkeypatch, *, fail_first: int | None, only_reason: str | None = None):
    real = train_lm.CheckpointRotator.save
    seen = {"n": 0}

    def flaky(self, **kw):
        reason = (kw.get("extra") or {}).get("save_reason")
        if only_reason is None or str(reason).startswith(only_reason):
            seen["n"] += 1
            if fail_first is None or seen["n"] <= fail_first:
                raise OSError(28, "No space left on device")
        return real(self, **kw)

    monkeypatch.setattr(train_lm.CheckpointRotator, "save", flaky)
    return seen


def test_transient_periodic_save_failures_are_logged_and_training_continues(run_env, monkeypatch):
    _failing_save(monkeypatch, fail_first=2)
    metrics = train_lm.main(run_env["argv"]("--steps", "5", "--save-state-every", "1"))
    assert metrics["steps_completed"] == 5 and metrics["final_state_saved"] is True
    errors = _events(run_env["out"], "save_error")
    assert [e["step"] for e in errors] == [1, 2] and errors[-1]["consecutive"] == 2
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 5


def test_save_failures_beyond_the_tolerance_end_the_run(run_env, monkeypatch):
    _failing_save(monkeypatch, fail_first=None)
    with pytest.raises(OSError, match="No space left"):
        train_lm.main(run_env["argv"]("--steps", "9", "--save-state-every", "1"))
    assert len(_events(run_env["out"], "save_error")) == train_lm.MAX_TOLERATED_SAVE_FAILURES


# --------------------------------------------------------------------------------------
# #78 a failed save on SIGTERM is visible in the result
# --------------------------------------------------------------------------------------
def test_failed_state_save_on_sigterm_is_reported_not_just_printed(run_env, monkeypatch):
    def hook(n, out):
        if n == 3:
            raise train_lm._GracefulTermSignal(signal.SIGTERM)
        return out

    _patch_training_forward(monkeypatch, hook)
    _failing_save(monkeypatch, fail_first=None, only_reason="signal")
    metrics = train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0"))
    assert metrics["stopped_by_signal"] == "SIGTERM" and metrics["steps_completed"] == 2
    assert metrics["final_state_saved"] is False
    assert "OSError" in metrics["final_state_save_error"] and "No space left" in metrics["final_state_save_error"]
    stop = _events(run_env["out"], "signal_stop")[0]
    assert stop["final_state_saved"] is False and "No space left" in stop["final_state_save_error"]
    assert _events(run_env["out"], "run_end")[0]["final_state_saved"] is False


# --------------------------------------------------------------------------------------
# #110 work after a SIGTERM
# --------------------------------------------------------------------------------------
def test_sigterm_skips_release_packaging_samples_and_extra_evaluations(run_env, monkeypatch):
    def hook(n, out):
        if n == 3:
            raise train_lm._GracefulTermSignal(signal.SIGTERM)
        return out

    _patch_training_forward(monkeypatch, hook)
    evals = {"n": 0}
    real_eval = train_lm.evaluate_val

    def counting_eval(*a, **kw):
        evals["n"] += 1
        return real_eval(*a, **kw)

    monkeypatch.setattr(train_lm, "evaluate_val", counting_eval)
    argv = [a for a in run_env["argv"]("--steps", "6", "--save-state-every", "0") if a != "--skip-samples"]
    metrics = train_lm.main(argv)
    assert metrics["stopped_by_signal"] == "SIGTERM" and metrics["post_loop_work_skipped"] == "signal"
    assert metrics["final_state_saved"] is True and metrics["final_val_linear"] == "not_measured_after_signal"
    assert evals["n"] == 1, "only the start-up evaluation may run"
    assert metrics["final_val_step"] == metrics["final_val"]["step"], "final_val must say which step it measured"
    assert not list(run_env["out"].glob("orrery-*")), "no release is written after a signal"
    assert _events(run_env["out"], "run_end")[0]["release_skipped"] is True


def test_release_is_staged_and_a_failed_write_leaves_nothing_under_the_final_name(run_env, monkeypatch):
    def boom(_out_dir):
        raise OSError("disk full while writing the release")

    monkeypatch.setattr(train_lm, "scrub_release_files", boom)
    with pytest.raises(OSError, match="disk full"):
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    assert not list(run_env["out"].glob("orrery-*")), "a partial release (or its staging dir) was left behind"


def test_complete_release_replaces_an_existing_one_without_leftovers(run_env):
    run_env["out"].mkdir(parents=True)
    train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0", "--release-name", "rel"))
    release = run_env["out"] / "rel"
    assert (release / "model.safetensors").is_file() and (release / "training_metrics.json").is_file()
    names = sorted(p.name for p in run_env["out"].iterdir() if p.name.startswith("rel"))
    assert names == ["rel"]


def _fake_package(monkeypatch, files):
    """``package_hf_release`` that writes ``files`` (name -> text) into the directory it is given."""
    calls = []

    def fake(model, tokenizer, out_dir, metrics, samples, source_snapshot=None):
        calls.append(Path(out_dir))
        Path(out_dir).mkdir(parents=True)
        for name, text in files.items():
            (Path(out_dir) / name).write_text(text, encoding="utf-8")

    monkeypatch.setattr(train_lm, "package_hf_release", fake)
    return calls


def _old_release(path: Path, run_id: str) -> Path:
    path.mkdir(parents=True)
    (path / "training_metrics.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (path / "old.txt").write_text("old", encoding="utf-8")
    return path


def _siblings(path: Path) -> list[str]:
    return sorted(p.name for p in path.parent.iterdir())


def test_atomic_release_replaces_a_release_of_the_same_lineage(tmp_path, monkeypatch):
    rel = _old_release(tmp_path / "rel", "PARENT")
    _fake_package(monkeypatch, {"new.txt": "new", "training_metrics.json": "{}"})
    train_lm.package_hf_release_atomically(None, None, rel, {"run_id": "CHILD"}, [], parent_run_id="PARENT")
    assert (rel / "new.txt").is_file() and not (rel / "old.txt").exists()
    assert _siblings(rel) == ["rel"], "staging or aside directory left behind"


def test_atomic_release_into_an_empty_or_absent_directory(tmp_path, monkeypatch):
    _fake_package(monkeypatch, {"new.txt": "new"})
    (tmp_path / "empty").mkdir()
    train_lm.package_hf_release_atomically(None, None, tmp_path / "empty", {"run_id": "R"}, [])
    train_lm.package_hf_release_atomically(None, None, tmp_path / "absent", {"run_id": "R"}, [])
    assert (tmp_path / "empty" / "new.txt").is_file() and (tmp_path / "absent" / "new.txt").is_file()
    assert _siblings(tmp_path / "empty") == ["absent", "empty"]


def test_atomic_release_never_deletes_a_directory_that_is_not_a_release(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.bin").write_bytes(b"precious")
    calls = _fake_package(monkeypatch, {"new.txt": "new"})
    with pytest.raises(ValueError, match="not a release"):
        train_lm.package_hf_release_atomically(None, None, data, {"run_id": "R"}, [])
    assert (data / "train.bin").read_bytes() == b"precious" and not calls
    assert _siblings(data) == ["data"]
    other = _old_release(tmp_path / "other", "SOMEONE-ELSE")
    with pytest.raises(ValueError, match="another run"):
        train_lm.package_hf_release_atomically(None, None, other, {"run_id": "R"}, [], parent_run_id="P")
    assert (other / "old.txt").is_file() and not calls


def _run_dir(root: Path, run_id: str, parent: dict | None) -> Path:
    run = root / "runs" / run_id
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"run_id": run_id, "parent": parent}), encoding="utf-8")
    return run / "state.step00000002.pt"


def test_release_lineage_reaches_back_through_a_run_that_wrote_no_release(tmp_path, monkeypatch):
    """A -> B -> C where B was stopped by SIGTERM (state saved, no release): C may replace A's release (#110)."""
    state_a = _run_dir(tmp_path, "A", None)
    state_b = _run_dir(tmp_path, "B", {"run_id": "A", "step": 2, "file": str(state_a)})
    parent_of_c = {"run_id": "B", "step": 4, "file": str(state_b)}
    assert train_lm._lineage_run_ids(parent_of_c) == ("B", "A")
    rel = _old_release(tmp_path / "rel", "A")
    train_lm._check_release_dir_free(rel, "C", train_lm._lineage_run_ids(parent_of_c))
    _fake_package(monkeypatch, {"new.txt": "new", "training_metrics.json": "{}"})
    train_lm.package_hf_release_atomically(
        None, None, rel, {"run_id": "C"}, [], parent_run_id=train_lm._lineage_run_ids(parent_of_c)
    )
    assert (rel / "new.txt").is_file() and not (rel / "old.txt").exists()
    # a release of a run outside the chain is still a clash, and so is A's release without the chain
    with pytest.raises(ValueError, match="another run"):
        train_lm._check_release_dir_free(_old_release(tmp_path / "rel2", "STRANGER"), "C", ("B", "A"))
    with pytest.raises(ValueError, match="another run"):
        train_lm._check_release_dir_free(_old_release(tmp_path / "rel3", "A"), "C", ("B",))


def test_lineage_walk_stops_at_missing_unreadable_or_cyclic_links(tmp_path):
    state_a = _run_dir(tmp_path, "A", None)
    assert train_lm._lineage_run_ids({"run_id": "A", "file": str(state_a)}) == ("A",)
    assert train_lm._lineage_run_ids({"run_id": "X", "file": str(tmp_path / "nowhere" / "state.pt")}) == ("X",)
    assert train_lm._lineage_run_ids(None) == () and train_lm._lineage_run_ids({"run_id": None}) == ()
    (tmp_path / "runs" / "A" / "run.json").write_text("{ not json", encoding="utf-8")
    assert train_lm._lineage_run_ids({"run_id": "A", "file": str(state_a)}) == ("A",)
    cyc = _run_dir(tmp_path, "P", {"run_id": "Q", "file": str(tmp_path / "runs" / "Q" / "s.pt")})
    _run_dir(tmp_path, "Q", {"run_id": "P", "file": str(cyc)})
    assert train_lm._lineage_run_ids({"run_id": "P", "file": str(cyc)}) == ("P", "Q")


def test_main_refuses_an_explicit_release_name_that_is_a_non_release_directory(run_env):
    data = run_env["out"] / "mydata"
    data.mkdir(parents=True)
    (data / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="not a release"):
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0", "--release-name", "mydata"))
    assert (data / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (run_env["out"] / "runs").exists(), "no orphan run directory for a refused launch"


@pytest.mark.parametrize("failing", ["move_aside", "move_in"])
def test_failed_swap_restores_the_old_release_and_keeps_the_new_one_staged(tmp_path, monkeypatch, capsys, failing):
    rel = _old_release(tmp_path / "rel", "R")
    _fake_package(monkeypatch, {"new.txt": "new"})
    real_replace = os.replace

    def flaky(src, dst, *a, **kw):
        src_name = Path(src).name
        if (failing == "move_aside" and src_name == "rel") or (failing == "move_in" and ".partial-" in src_name):
            raise PermissionError("file of the old release is open in another process")
        return real_replace(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(PermissionError):
        train_lm.package_hf_release_atomically(None, None, rel, {"run_id": "R"}, [])
    assert (rel / "old.txt").read_text(encoding="utf-8") == "old" and not (rel / "new.txt").exists(), "old release not restored"
    staged = [p for p in tmp_path.iterdir() if ".partial-" in p.name]
    assert len(staged) == 1 and (staged[0] / "new.txt").read_text(encoding="utf-8") == "new", "the complete new release was thrown away"
    assert str(staged[0]) in capsys.readouterr().out, "the staging path must be printed"
    assert not [p for p in tmp_path.iterdir() if ".replaced-" in p.name]


def test_write_failure_still_removes_the_staging_directory_and_keeps_the_old_release(tmp_path, monkeypatch):
    rel = _old_release(tmp_path / "rel", "R")

    def boom(model, tokenizer, out_dir, metrics, samples, source_snapshot=None):
        Path(out_dir).mkdir(parents=True)
        (Path(out_dir) / "model.safetensors").write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(train_lm, "package_hf_release", boom)
    with pytest.raises(OSError, match="disk full"):
        train_lm.package_hf_release_atomically(None, None, rel, {"run_id": "R"}, [])
    assert _siblings(rel) == ["rel"] and (rel / "old.txt").is_file()


# --------------------------------------------------------------------------------------
# #111 one policy for every stop path
# --------------------------------------------------------------------------------------
def test_no_save_cadence_means_no_state_on_a_deadline_stop_either(run_env):
    metrics = train_lm.main(
        run_env["argv"]("--steps", "4", "--save-state-every", "0", "--save-every-minutes", "0", "--wall-deadline-epoch", "1")
    )
    assert metrics["stopped_by_clock"] is True and metrics["final_state_saved"] is None
    assert not (run_env["out"] / "training_state.pt").exists() and not (run_env["out"] / "runs").exists()


def test_with_a_cadence_the_deadline_stop_saves_a_state(run_env):
    def run():
        return train_lm.main(
            run_env["argv"]("--steps", "4", "--save-state-every", "0", "--wall-deadline-epoch", str(time.time() + 1.0),
                            "--wall-margin-seconds", "0.5", "--eval-every", "1")
        )

    metrics = run()
    assert metrics["final_state_saved"] is True
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == metrics["steps_completed"]


# --------------------------------------------------------------------------------------
# #71 unread-data guard under a time cap
# --------------------------------------------------------------------------------------
def test_time_capped_run_with_more_steps_than_data_warns_but_starts(run_env, capsys):
    metrics = train_lm.main(
        run_env["argv"]("--steps", "100000", "--save-state-every", "0", "--max-seconds", "0.001")
    )
    out = capsys.readouterr().out
    assert metrics["stopped_by_clock"] is True
    assert "WARNING: This run needs" in out and "unread" in out


def test_fixed_length_run_with_more_steps_than_data_is_still_refused(run_env):
    with pytest.raises(ValueError, match="This run needs"):
        train_lm.main(run_env["argv"]("--steps", "100000", "--save-state-every", "0"))


# --------------------------------------------------------------------------------------
# #50 provenance is taken at start-up
# --------------------------------------------------------------------------------------
def test_receipt_hashes_and_shipped_code_are_those_of_start_up(run_env, monkeypatch):
    calls = {"n": 0}

    def hashes(pkg_dir=None):
        calls["n"] += 1
        return {"modeling_orrery.py": "hash-at-start" if calls["n"] == 1 else "hash-edited-later"}

    monkeypatch.setattr(train_lm, "collect_source_hashes", hashes)
    monkeypatch.setattr(
        train_lm,
        "snapshot_release_sources",
        lambda pkg_dir=None: {"configuration_orrery.py": b"# CONFIG AT START\n", "modeling_orrery.py": b"# MODELING AT START\n"},
    )
    metrics = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    assert metrics["source_sha256"] == {"modeling_orrery.py": "hash-at-start"}
    assert metrics["source_changed_during_run"] == ["modeling_orrery.py"]
    release = _release_dir(run_env["out"])
    assert (release / "modeling_orrery.py").read_bytes() == b"# MODELING AT START\n"
    assert (release / "configuration_orrery.py").read_bytes() == b"# CONFIG AT START\n"
    published = json.loads((release / "training_metrics.json").read_text(encoding="utf-8"))
    assert published["source_sha256"] == {"modeling_orrery.py": "hash-at-start"}


def test_unchanged_sources_report_no_change(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0"))
    assert metrics["source_changed_during_run"] == []
    release = _release_dir(run_env["out"])
    assert (release / "modeling_orrery.py").read_bytes() == (Path(train_lm.__file__).parent / "modeling_orrery.py").read_bytes()


# --------------------------------------------------------------------------------------
# #75 mmap on resume, #96 pointer hashing in copy mode
# --------------------------------------------------------------------------------------
def test_load_training_state_maps_the_file_where_it_is_safe(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    info = rot.save(step=3, tokens_seen=3, **common)
    seen: list[bool] = []
    real = checkpointing.load_state_file

    def spy(path, **kw):
        seen.append(kw.get("mmap"))
        return real(path, **kw)

    monkeypatch.setattr(checkpointing, "load_state_file", spy)
    checkpointing.load_training_state(info["path"], model=nn.Linear(4, 4), tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"])
    assert seen == [checkpointing._default_mmap()], "default: mapped (also on Windows with the scoped torch loader: a mapped file can still be replaced)"
    checkpointing.load_training_state(info["path"], model=nn.Linear(4, 4), tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"], mmap=True)
    assert seen[-1] is True
    gc.collect()


def test_mmap_load_restores_the_same_weights_as_a_plain_load(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    src = nn.Linear(4, 4)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    info = rot.save(step=1, tokens_seen=1, **{**common, "model": src})
    a, b = nn.Linear(4, 4), nn.Linear(4, 4)
    checkpointing.load_training_state(info["path"], model=a, tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"], mmap=False)
    checkpointing.load_training_state(info["path"], model=b, tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"], mmap=True)
    gc.collect()
    for p, q, r in zip(a.parameters(), b.parameters(), src.parameters()):
        assert torch.equal(p, q) and torch.equal(p, r)


def test_copy_mode_pointer_update_does_not_rehash_the_multi_gb_state_every_save(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    _no_links(monkeypatch)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=3)
    rot.save(step=1, tokens_seen=1, **common)
    hashed: list[str] = []
    real = checkpointing.compute_file_sha256

    def spy(path, *a, **kw):
        hashed.append(Path(path).name)
        return real(path, *a, **kw)

    monkeypatch.setattr(checkpointing, "compute_file_sha256", spy)
    for step in (2, 3):
        rot.save(step=step, tokens_seen=step, **common)
    assert [n for n in hashed if n.endswith(".pt")] == [], f"state files were re-read for hashing: {hashed}"
    assert _load_state(state_path)["step"] == 3 and os.stat(state_path).st_nlink == 1, "the pointer must still be a copy of the newest state"


def test_copy_mode_pointer_still_detects_an_identical_standalone_copy(tmp_path, monkeypatch):
    """The cheap path applies only to a pointer this object copied itself: a foreign identical copy is still recognised."""
    state_path, common = _rotator_env(tmp_path)
    _no_links(monkeypatch)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=3)
    info = rot.save(step=1, tokens_seen=1, **common)
    twin = checkpointing.CheckpointRotator(state_path, keep_last=3)  # a new object: no stamp of its own
    assert twin.point_latest_at(info["path"], run_id=rot.run_id, step=1) is None
    assert _load_state(state_path)["step"] == 1
