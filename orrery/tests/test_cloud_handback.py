"""Cloud -> local hand-back: schedule position on resume, the converter, and the cloud-ahead guard.

CPU only, micro model (the 1B model is never built). Covers:
  1. ``--resume-global-tokens``: a weights-only or converted resume continues the LR schedule at global token N (the
     first resumed step runs at ``schedule(N)``), the WSD decay / pre-decay milestone start at the configured global
     token, a supervisor-style restart with the same flag does not rewind, ``--resume-rewarmup-steps`` ramps once, and a
     DiLoCo coordinator moves its ``global_tokens_seen``.
  2. ``python -m orrery.handback_cloud_to_local``: a real cloud-style ``train_lm`` state becomes a coordinator resume
     state (cloud weights and inner optimizer moments byte-identical, outer momentum zeroed, global tokens = hand-off
     + cloud, step = hand-off step + cloud step, local loader kept) that ``train_lm`` resumes; the HF-export path;
     refusals; ``--write-latest``.
  3. The guard: resuming a local state the cloud relay trained past is refused (exit 78 via ``cli_main``) unless
     ``--ignore-cloud-ahead``.
"""
from __future__ import annotations

import json
import secrets
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from orrery import handback_cloud_to_local as hb
from orrery import sparseloco as sl
from orrery import train_lm
from orrery.checkpointing import load_state_file, resolve_resume_target
from orrery.tests.test_asymmetric_diloco import _MICRO_PRESET, _make_mini_env, _tiny_train_argv

TPS = 32  # tokens per step of _tiny_train_argv: batch 2 x seq 16 x accum 1
TOTAL = 640  # 20 steps
WARMUP_STEPS = 5  # 160 tokens
DECAY_FRAC = 0.25  # stable_end = 640 - 160 = 480
SCHED = [
    "--total-tokens", str(TOTAL), "--schedule", "wsd", "--warmup", str(WARMUP_STEPS), "--decay-frac", str(DECAY_FRAC),
    "--log-every", "1",
]


def _schedule() -> train_lm.LRSchedule:
    return train_lm.make_lr_schedule("wsd", TOTAL, WARMUP_STEPS * TPS, decay_frac=DECAY_FRAC, unit=TPS)


def _events(out_dir: Path, name: str) -> list[dict[str, Any]]:
    path = out_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("event") == name]


def _without(argv: list[str], flag: str) -> list[str]:
    out = list(argv)
    i = out.index(flag)
    del out[i : i + 2]
    return out


@pytest.fixture(autouse=True)
def _micro_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One local DiLoCo coordinator run (solo), one cloud-style single-GPU run, and a weights-only release."""
    root = tmp_path_factory.mktemp("handback")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
        data_local, tok_dir = _make_mini_env(root, "local", n_tokens=8192)
        data_cloud, _ = _make_mini_env(root, "cloudfam", n_tokens=8192)
        key = root / "pp.key"
        key.write_bytes(secrets.token_bytes(32))

        def coord_argv(out: Path, *extra: str) -> list[str]:
            return _tiny_train_argv(
                data_local, tok_dir, out, *SCHED,
                "--world-size", "2", "--worker-rank", "0", "--worker-weights", "0.7,0.3",
                "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", "0",
                "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key),
                "--diloco-streams", "2", "--diloco-sync-timeout", "0.2", "--sync-every", "2",
                "--save-state-every", "2", "--keep-last", "50", *extra,
            )

        local = root / "local_run"
        m_local = train_lm.main(coord_argv(local))
        assert m_local["diloco_v2"]["global_tokens_seen"] >= TOTAL
        parent_file = next((local / "runs").glob("*/state.step000000004.pt"))
        parent_header = hb.read_state_header(parent_file)
        parent_global, _ = hb.state_schedule_position(parent_header)
        assert parent_global == 4 * TPS  # solo coordinator: global == own tokens

        # The cloud: another data family (other manifest), batch 4 (64 tok/step), its own token budget.
        cloud = root / "cloud_run"
        cloud_argv = _without(
            _tiny_train_argv(data_cloud, tok_dir, cloud, "--total-tokens", "6400", "--schedule", "wsd",
                             "--warmup", "2", "--decay-frac", "0.0", "--steps", "6", "--save-state-every", "6"),
            "--batch-size",
        ) + ["--batch-size", "4"]
        m_cloud = train_lm.main(cloud_argv)
        cloud_state = cloud / "training_state.pt"
        assert cloud_state.is_file()
        # A cloud run whose optimizer differs (NorMuon off): its moments cannot be carried.
        cloud_b = root / "cloud_run_plain_muon"
        argv_b = [a for a in cloud_argv if a != "--normuon"]
        argv_b[argv_b.index("--out") + 1] = str(cloud_b)
        train_lm.main(argv_b)
    return {
        "root": root,
        "tok": tok_dir,
        "data_local": data_local,
        "key": key,
        "coord_argv": coord_argv,
        "local": local,
        "parent_file": parent_file,
        "parent_global": parent_global,
        "cloud_state": cloud_state,
        "cloud_release": Path(m_cloud["release_dir"]),
        "cloud_state_plain": cloud_b / "training_state.pt",
    }


def _relay_dir(world: dict[str, Any], name: str, *, chain: list[dict[str, Any]] | None = None, fingerprint: bool = True) -> Path:
    """A copy of the local run directory with a cloud_relay/ hand-off record at the step-4 state."""
    run = world["root"] / name
    if run.exists():
        shutil.rmtree(run)
    shutil.copytree(world["local"], run)
    relay = run / "cloud_relay"
    relay.mkdir()
    (relay / "handoff_receipt.json").write_text(
        json.dumps({"schema": "orrery-stage1-cloud-relay-handoff-v1", "state_file": "state.step000000004.pt",
                    "step": 4, "global_tokens": world["parent_global"]}),
        encoding="utf-8",
    )
    if fingerprint:
        (relay / "_chain_meta").mkdir()
        (relay / "_chain_meta" / "latest.json").write_text(
            json.dumps({"step": 6, "run_fingerprint": {"batch_size": 4, "grad_accum": 1, "seq_len": 16}}), encoding="utf-8"
        )
    if chain is not None:
        (relay / "chain_log.jsonl").write_text("\n".join(json.dumps(r) for r in chain) + "\n", encoding="utf-8")
    return run


# ----------------------------------------------------------------------------------------------------------------
# 1. --resume-global-tokens / --resume-rewarmup-steps
# ----------------------------------------------------------------------------------------------------------------


def _single_argv(world: dict[str, Any], out: Path, *extra: str) -> list[str]:
    argv = _tiny_train_argv(world["data_local"], world["tok"], out, *SCHED, *extra)
    return _without(argv, "--preset")  # --resume takes the architecture from the checkpoint


def test_weights_only_resume_without_the_flag_restarts_the_warmup(world, tmp_path):
    out = tmp_path / "control"
    train_lm.main(_single_argv(world, out, "--resume", str(world["cloud_release"]), "--steps", "1"))
    first = _events(out, "train")[0]
    assert first["lr_mult"] == pytest.approx(_schedule()(0))  # the old behaviour: warmup again at 0.2
    assert first["lr_mult"] == pytest.approx(0.2)


def test_resume_global_tokens_continues_the_schedule_and_decays_at_the_configured_global_token(world, tmp_path):
    out = tmp_path / "flag"
    n = 448  # one step before the WSD decay starts at 480
    m = train_lm.main(_single_argv(
        world, out, "--resume", str(world["cloud_release"]), "--resume-global-tokens", str(n), "--save-state-every", "1",
        "--keep-last", "50",
    ))
    sched = _schedule()
    trains = _events(out, "train")
    assert trains[0]["step"] == 1 and trains[0]["lr_mult"] == pytest.approx(round(sched(n), 6))
    # Every step runs at the schedule value of its global position; the run ends at --total-tokens.
    assert [t["lr_mult"] for t in trains] == pytest.approx([round(sched(n + i * TPS), 6) for i in range(len(trains))])
    assert m["steps_completed"] == (TOTAL - n) // TPS and trains[-1]["tokens"] == TOTAL
    # The decay starts at global token 480: the pre-decay milestone holds exactly that position.
    milestone = next((out / "runs").glob("*/milestone-pre-decay.pt"))
    assert load_state_file(milestone)["tokens_seen"] == sched.stable_end == 480
    rs = _events(out, "resume_schedule")[0]
    assert rs["position"] == n and rs["position_source"] == "--resume-global-tokens"
    assert rs["decay_start"] == 480 and rs["remaining"] == TOTAL - n and rs["phase"] == "stable"
    assert rs["lr_mult"] == pytest.approx(sched(n))
    saved = load_state_file(out / "training_state.pt")["extra"]["resume_global_tokens"]
    assert saved["tokens"] == n and saved["previous_position"] == 0

    # A supervisor restart repeats the launch flags plus --resume-state: the position is NOT moved back to N.
    step2 = next((out / "runs").glob("*/state.step000000002.pt"))
    out2 = tmp_path / "restart"
    train_lm.main(_single_argv(
        world, out2, "--resume", str(world["cloud_release"]), "--resume-global-tokens", str(n),
        "--resume-state", str(step2), "--save-state-every", "1", "--keep-last", "50",
    ))
    first = _events(out2, "train")[0]
    assert first["lr_mult"] == pytest.approx(round(sched(n + 2 * TPS), 6)) == pytest.approx(0.8)
    assert _events(out2, "resume_schedule")[0]["position"] == n + 2 * TPS


def test_resume_rewarmup_ramps_once_and_a_restart_continues_the_ramp(world, tmp_path):
    out = tmp_path / "ramp"
    n = 192  # stable phase: schedule value 1.0
    train_lm.main(_single_argv(
        world, out, "--resume", str(world["cloud_release"]), "--resume-global-tokens", str(n),
        "--resume-rewarmup-steps", "4", "--save-state-every", "1", "--keep-last", "50", "--steps", "6",
    ))
    assert [t["lr_mult"] for t in _events(out, "train")] == pytest.approx([0.25, 0.5, 0.75, 1.0, 1.0, 1.0])
    step2 = next((out / "runs").glob("*/state.step000000002.pt"))
    out2 = tmp_path / "ramp_restart"
    train_lm.main(_single_argv(
        world, out2, "--resume", str(world["cloud_release"]), "--resume-global-tokens", str(n),
        "--resume-rewarmup-steps", "4", "--resume-state", str(step2), "--save-state-every", "1", "--steps", "6",
    ))
    assert [t["lr_mult"] for t in _events(out2, "train")] == pytest.approx([0.75, 1.0, 1.0, 1.0])


def test_coordinator_resume_global_tokens_moves_the_global_position(world, tmp_path):
    out = tmp_path / "coord_flag"
    n = 512
    argv = _without(world["coord_argv"](out), "--preset") + [
        "--resume", str(world["cloud_release"]), "--resume-global-tokens", str(n),
    ]
    m = train_lm.main(argv)
    sched = _schedule()
    trains = _events(out, "train")
    assert trains[0]["lr_mult"] == pytest.approx(round(sched(n), 6)) == pytest.approx(0.8)
    rs = _events(out, "resume_schedule")[0]
    assert rs["role"] == "diloco_coordinator" and rs["position"] == n and rs["decay_start"] == 480
    assert m["diloco_v2"]["global_tokens_seen"] >= TOTAL
    # Local step numbering and tokens restart for a weights-only resume; only the global position moved.
    assert m["steps_completed"] == (TOTAL - n) // TPS
    final = load_state_file(out / "training_state.pt")["extra"]
    assert final["resume_global_tokens"]["tokens"] == n


def test_resume_global_tokens_argument_validation(world, tmp_path):
    with pytest.raises(ValueError, match="needs a resume"):
        train_lm.main(_tiny_train_argv(world["data_local"], world["tok"], tmp_path / "a", *SCHED, "--resume-global-tokens", "64"))
    with pytest.raises(ValueError, match=r"must be in \[0, --total-tokens\)"):
        train_lm.main(_single_argv(world, tmp_path / "b", "--resume", str(world["cloud_release"]), "--resume-global-tokens", str(TOTAL)))
    with pytest.raises(ValueError, match="is for the coordinator"):
        train_lm.main(_single_argv(
            world, tmp_path / "c", "--resume", str(world["cloud_release"]), "--resume-global-tokens", "64",
            "--diloco-role", "worker", "--diloco-secret-file", str(world["key"]),
        ))


def test_coordinator_reset_global_position_recomputes_fp8_switch_and_completion():
    model = torch.nn.Linear(4, 4)
    coord = sl.AsymmetricDiLoCoCoordinator(model, fp8_decay_to_bf16_frac=0.15, total_tokens=1000, global_tokens_seen=0)
    assert not coord.fp8_decay_active
    assert coord.reset_global_position(900) == 0
    assert coord.global_tokens_seen == 900 and coord.fp8_decay_active and not coord.training_complete
    assert coord.reset_global_position(849) == 900 and not coord.fp8_decay_active  # floor(0.85 * 1000) = 850
    coord.reset_global_position(850)
    assert coord.fp8_decay_active
    coord.reset_global_position(1000)
    assert coord.training_complete
    with pytest.raises(ValueError):
        coord.reset_global_position(-1)


# ----------------------------------------------------------------------------------------------------------------
# 2. Converter
# ----------------------------------------------------------------------------------------------------------------


def test_header_reader_matches_torch_load_without_reading_tensors(world):
    header = hb.read_state_header(world["cloud_state"])
    full = load_state_file(world["cloud_state"])
    assert header["step"] == full["step"] and header["tokens_seen"] == full["tokens_seen"]
    for k, t in full["model_state_dict"].items():
        stub = header["model_state_dict"][k]
        assert stub.shape == tuple(t.shape) and stub.dtype == str(t.dtype).replace("torch.", "")
    assert header["extra"]["run_config"] == full["extra"]["run_config"]
    # A truncated file (a download in progress) still yields its header.
    part = world["root"] / "partial.pt"
    data = world["cloud_state"].read_bytes()
    part.write_bytes(data[: len(data) // 2])
    assert hb.read_state_header(part, allow_partial=True)["step"] == full["step"]
    with pytest.raises(ValueError):
        hb.read_state_header(part)


def test_header_reader_never_imports_pickled_globals(tmp_path):
    import pickle
    import zipfile

    class Boom:
        def __reduce__(self):
            return (exec, ("raise SystemExit('executed')",))

    payload = pickle.dumps({"step": 1, "evil": Boom()}, protocol=2)
    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("evil/data.pkl", payload)
    header = hb.read_state_header(path)
    assert isinstance(header["evil"], hb.OpaqueGlobal) and header["evil"].qualname.endswith(".exec")


def test_convert_cloud_state_and_resume_the_coordinator(world, tmp_path):
    run = _relay_dir(world, "conv_run")
    latest_before = (run / "latest.json").read_bytes()
    out = tmp_path / "handback"
    receipt = hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=out)
    cloud = load_state_file(world["cloud_state"])
    parent = load_state_file(world["parent_file"])
    new = load_state_file(out / hb.HANDBACK_STATE_NAME)
    # The written file is itself readable by the header reader (a second hand-back, the guard and the trainer use it).
    new_header = hb.read_state_header(out / hb.HANDBACK_STATE_NAME)
    assert all(new_header["model_state_dict"][k].shape == tuple(t.shape) for k, t in new["model_state_dict"].items())
    cloud_tokens, cloud_step = int(cloud["tokens_seen"]), int(cloud["step"])
    assert cloud_tokens == 6 * 64 and cloud_step == 6
    new_global = world["parent_global"] + cloud_tokens

    # Weights and inner optimizer moments: the cloud's, exactly.
    assert set(new["model_state_dict"]) == set(cloud["model_state_dict"])
    for k, t in cloud["model_state_dict"].items():
        assert torch.equal(new["model_state_dict"][k], t), k
    assert set(new["optimizer_state_dict"]["state"]) == set(cloud["optimizer_state_dict"]["state"])
    for pid, st in cloud["optimizer_state_dict"]["state"].items():
        for name, v in st.items():
            got = new["optimizer_state_dict"]["state"][pid][name]
            assert torch.equal(got, v) if isinstance(v, torch.Tensor) else got == v
    assert new["optimizer_state_dict"]["param_groups"] == parent["optimizer_state_dict"]["param_groups"]
    assert receipt["reset"]["inner_optimizer"].startswith("carried")
    # Coordinator: new global position, outer momentum zeroed, EF cleared, version bumped, counters kept.
    coord, p_coord = new["extra"]["diloco_coordinator_state"], parent["extra"]["diloco_coordinator_state"]
    assert coord["global_tokens_seen"] == new_global and coord["version"] == p_coord["version"] + 1
    assert set(coord["momentum"]) == set(p_coord["momentum"])
    assert all(float(t.abs().max()) == 0.0 and t.shape == p_coord["momentum"][k].shape for k, t in coord["momentum"].items())
    assert coord["outer_ef"] == {} and "round_anchor" not in coord and coord["training_complete"] is False
    assert not {"main_ps_last", "main_ps_tensor_last", "delta_gate_reject_streak"} & set(coord)
    assert receipt["reset"]["diloco_delta_gate_reference"].startswith("cleared")
    assert coord["sync_rounds"] == p_coord["sync_rounds"]
    # Step / token mapping, local data position, the local run's identity checks.
    assert new["step"] == 4 + cloud_step and new["tokens_seen"] == 4 * TPS + cloud_tokens
    assert new["loader_state_dict"] == parent["loader_state_dict"]
    assert new["manifest_sha256"] == parent["manifest_sha256"] != cloud["manifest_sha256"]
    assert new["extra"]["run_config"] == parent["extra"]["run_config"]
    assert new["extra"]["diloco_round_steps"] == 0 and new["extra"]["diloco_pre_decay_saved"] is True  # 512 >= 480
    # Receipt.
    assert receipt["tokens"]["global_tokens_seen"] == new_global
    assert receipt["step_mapping"]["new_step"] == 4 + cloud_step
    assert receipt["schedule_at_resume"]["lr_mult"] == pytest.approx(_schedule()(new_global))
    assert receipt["sources"]["cloud"]["sha256"] and receipt["sources"]["local_parent"]["sha256"]
    assert receipt["output"]["sha256"] and receipt["checks"]["model_finite"] is True
    assert json.loads((out / hb.HANDBACK_RECEIPT_NAME).read_text(encoding="utf-8"))["run_id"] == receipt["run_id"]
    assert receipt["latest_json"] is None and (run / "latest.json").read_bytes() == latest_before
    assert not list(run.glob("latest.json.pre-handback-*"))

    # The local coordinator resumes it with its unchanged launch flags; the first step runs at schedule(new_global).
    resumed_out = run  # same run dir: the guard sees the relay records and the converted state is not behind them
    chain = [{"event": "burst_verified", "burst": 1, "new_step": cloud_step}]
    (run / "cloud_relay" / "chain_log.jsonl").write_text(json.dumps(chain) + "\n", encoding="utf-8")
    m = train_lm.main(world["coord_argv"](resumed_out, "--resume-state", str(out / hb.HANDBACK_STATE_NAME)))
    rs = _events(resumed_out, "resume_schedule")[-1]  # metrics.jsonl was copied with the run: pick this run's records
    trains = [t for t in _events(resumed_out, "train") if t["run_id"] == rs["run_id"]]
    assert trains[0]["step"] == 4 + cloud_step + 1
    assert trains[0]["lr_mult"] == pytest.approx(round(_schedule()(new_global), 6)) == pytest.approx(0.8)
    # The phase record predicted exactly this: first resumed step, its LR, the decay boundary, the parent identity.
    phase = receipt["phase"]
    assert phase["step_mapping"]["first_resumed_local_step"] == trains[0]["step"]
    assert phase["lr_origin"]["lr_mult_first_resumed_step"] == pytest.approx(trains[0]["lr_mult"], abs=1e-6)
    assert phase["lr_origin"]["decay_start_global_tokens"] == rs["decay_start"] == 480
    assert phase["progress"]["global_committed_tokens"] == rs["position"] == new_global
    assert phase["parent_checkpoint"]["sha256"] == hb._sha256(world["cloud_state"])
    assert phase["lineage_parent_state"]["sha256"] == hb._sha256(world["parent_file"])
    assert phase["step_mapping"]["local_tokens_per_optimizer_step"] == TPS
    assert phase["step_mapping"]["cloud_tokens_per_optimizer_step"] == 64
    assert phase["data"]["local_loader_start"]["cursor"] == parent["loader_state_dict"]["cursor"]
    assert phase["data"]["cloud_manifest_sha256"] == cloud["manifest_sha256"]
    assert [p["phase_type"] for p in receipt["phases"]] == ["local_diloco", "cloud_single", "handback"]
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["phase"]["phase_id"] == phase["phase_id"]
    assert rs["position"] == new_global and rs["position_source"] == "diloco coordinator state"
    assert m["diloco_v2"]["global_tokens_seen"] >= TOTAL


def test_convert_with_a_different_optimizer_starts_the_inner_optimizer_fresh(world, tmp_path):
    run = _relay_dir(world, "conv_plain")
    receipt = hb.convert(run_dir=run, cloud_state=world["cloud_state_plain"], out_dir=tmp_path / "auto")
    assert receipt["reset"]["inner_optimizer"].startswith("fresh") and "optimizer_options differ" in receipt["reset"]["inner_optimizer"]
    assert load_state_file(tmp_path / "auto" / hb.HANDBACK_STATE_NAME)["optimizer_state_dict"]["state"] == {}
    with pytest.raises(hb.HandbackError, match="carry"):
        hb.convert(run_dir=run, cloud_state=world["cloud_state_plain"], out_dir=tmp_path / "carry", inner_optimizer="carry")
    fresh = hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=tmp_path / "fresh", inner_optimizer="fresh")
    assert fresh["reset"]["inner_optimizer"].startswith("fresh")


def test_convert_from_an_hf_export_is_weights_only(world, tmp_path):
    run = _relay_dir(world, "conv_hf")
    cloud = load_state_file(world["cloud_state"])
    receipt = hb.convert(run_dir=run, cloud_hf_dir=world["cloud_release"], cloud_tokens=6 * 64, out_dir=tmp_path / "hf")
    assert receipt["step_mapping"]["cloud_step"] == 6  # derived from the relay fingerprint's 64 tokens per step
    new = load_state_file(tmp_path / "hf" / hb.HANDBACK_STATE_NAME)
    for k, t in cloud["model_state_dict"].items():
        assert new["model_state_dict"][k].dtype == t.dtype
        torch.testing.assert_close(new["model_state_dict"][k].float(), t.float(), rtol=0, atol=float(t.float().abs().max()) * 2 ** -7)
    assert new["optimizer_state_dict"]["state"] == {}
    assert new["extra"]["diloco_coordinator_state"]["global_tokens_seen"] == world["parent_global"] + 6 * 64
    with pytest.raises(hb.HandbackError, match="--cloud-tokens"):
        hb.convert(run_dir=run, cloud_hf_dir=world["cloud_release"], out_dir=tmp_path / "hf2")


def test_convert_refusals(world, tmp_path):
    run = _relay_dir(world, "conv_refuse")
    with pytest.raises(hb.HandbackError, match="not empty"):
        (tmp_path / "busy").mkdir()
        (tmp_path / "busy" / "x").write_text("x")
        hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=tmp_path / "busy")
    receipt_path = run / "cloud_relay" / "handoff_receipt.json"
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    rec["global_tokens"] += 1
    receipt_path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(hb.HandbackError, match="expected exactly one"):
        hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=tmp_path / "o1")
    with pytest.raises(hb.HandbackError, match="is not the hand-off state"):
        hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=tmp_path / "o2", local_state=world["parent_file"])
    with pytest.raises(hb.HandbackError, match="--write-latest needs --out-dir"):
        hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=tmp_path / "o3", write_latest=True)
    with pytest.raises(hb.HandbackError, match="no cloud hand-off"):
        hb.convert(run_dir=world["local"], cloud_state=world["cloud_state"], out_dir=tmp_path / "o4")
    assert hb.main(["--run-dir", str(world["local"]), "--cloud-state", str(world["cloud_state"]), "--out-dir", str(tmp_path / "o5")]) == 2


def test_write_latest_backs_up_and_repoints_latest(world, tmp_path):
    run = _relay_dir(world, "conv_latest")
    before = (run / "latest.json").read_text(encoding="utf-8")
    run_id = "20991231T000000-hb01"
    receipt = hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=run / "runs" / run_id, run_id=run_id,
                         write_latest=True, hash_sources=False)
    backup = Path(receipt["latest_json"]["backup"])
    assert backup.read_text(encoding="utf-8") == before
    assert resolve_resume_target("latest", run / "training_state.pt") == run / "runs" / run_id / hb.HANDBACK_STATE_NAME
    assert json.loads((run / "runs" / run_id / "run.json").read_text(encoding="utf-8"))["parent"]["step"] == 4


# ----------------------------------------------------------------------------------------------------------------
# 3. Guard
# ----------------------------------------------------------------------------------------------------------------


def test_cloud_relay_evidence_from_fixture_records(world):
    chain = [
        {"event": "launching_burst", "burst": 1},
        {"event": "burst_verified", "burst": 1, "prev_step": 0, "new_step": 3},
        {"event": "burst_verified", "burst": 2, "prev_step": 3, "new_step": 6},
    ]
    run = _relay_dir(world, "ev_fp", chain=chain)
    (run / "cloud_relay" / "chain_log.jsonl").open("a", encoding="utf-8").write("{not json\n")
    ev = hb.cloud_relay_evidence(run)
    assert ev["cloud_tokens_per_step"] == 64 and ev["unreadable_chain_log_lines"] == 1
    assert ev["max_cloud_global_tokens"] == world["parent_global"] + 6 * 64
    assert hb.cloud_ahead_refusal(run, world["parent_global"] + 6 * 64, resume_label="x") is None
    assert "Refusing to resume x" in hb.cloud_ahead_refusal(run, world["parent_global"], resume_label="x")
    # Without a fingerprint the estimate is a lower bound (one token per cloud step), still ahead of the hand-off.
    run2 = _relay_dir(world, "ev_nofp", chain=chain, fingerprint=False)
    assert hb.cloud_relay_evidence(run2)["max_cloud_global_tokens"] == world["parent_global"] + 6
    # A mirrored checkpoint's meta.json counts as evidence too.
    run3 = _relay_dir(world, "ev_meta")
    meta = run3 / "cloud_relay" / "checkpoints" / "hf_step_0000009"
    meta.mkdir(parents=True)
    (meta / "meta.json").write_text(json.dumps({"cloud_step": 5, "global_tokens": 999}), encoding="utf-8")
    assert hb.cloud_relay_evidence(run3)["max_cloud_global_tokens"] == 999
    # No hand-off receipt: no evidence. An unreadable one: refuse rather than pass.
    assert hb.cloud_relay_evidence(world["local"]) is None
    (run3 / "cloud_relay" / "handoff_receipt.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be read"):
        hb.cloud_relay_evidence(run3)


def test_guard_refuses_resuming_a_state_the_cloud_trained_past(world, tmp_path):
    chain = [{"event": "burst_verified", "burst": 2, "prev_step": 3, "new_step": 6}]
    run = _relay_dir(world, "guard_run", chain=chain)
    parent_in_run = next((run / "runs").glob("*/state.step000000004.pt"))
    argv = world["coord_argv"](run, "--resume-state", str(parent_in_run))
    with pytest.raises(ValueError, match="Refusing to resume .* cloud relay") as exc:
        train_lm.main(argv)
    assert getattr(exc.value, "lineage_refused", False) is True
    assert train_lm.cli_main(argv) == train_lm.LINEAGE_REFUSED_EXIT_CODE
    # 'latest' names the final local state (global 640 >= the cloud's 512): nothing to lose, no refusal path taken.
    assert hb.cloud_ahead_refusal(run, TOTAL, resume_label="latest") is None
    # A weights-only resume at N below the cloud is refused too.
    with pytest.raises(ValueError, match="weights only"):
        train_lm.main(_without(world["coord_argv"](run), "--preset")
                      + ["--resume", str(world["cloud_release"]), "--new-run", "--resume-global-tokens", "64"])
    # --ignore-cloud-ahead accepts the loss and resumes.
    m = train_lm.main(argv + ["--ignore-cloud-ahead"])
    assert m["diloco_v2"]["global_tokens_seen"] >= TOTAL


def test_cpu_resume_check_loads_the_converted_state_through_the_trainer_loaders(world, tmp_path):
    run = _relay_dir(world, "conv_check")
    out = tmp_path / "chk"
    receipt = hb.convert(run_dir=run, cloud_state=world["cloud_state"], out_dir=out, hash_sources=False)
    state = out / hb.HANDBACK_STATE_NAME
    summary = hb.cpu_resume_check(state, tokenizer_dir=world["tok"], data_dir=world["data_local"],
                                  expect_global_tokens=receipt["tokens"]["global_tokens_seen"])
    assert summary["global_tokens_seen"] == world["parent_global"] + 6 * 64 and summary["step"] == 10
    assert summary["optimizer_state_entries"] > 0 and summary["outer_momentum_entries"] > 0
    assert summary["lr_mult"] == pytest.approx(_schedule()(summary["global_tokens_seen"]))
    assert hb.main(["check-resume", str(state), "--tokenizer-dir", str(world["tok"]),
                    "--data-dir", str(world["data_local"])]) == 0
    with pytest.raises(hb.HandbackError, match="expected"):
        hb.cpu_resume_check(state, tokenizer_dir=world["tok"], data_dir=world["data_local"], expect_global_tokens=1)
    # Another corpus (manifest SHA-256 differs): the trainer's loader refuses, the check fails closed.
    other = world["root"] / "cloudfam"
    with pytest.raises(hb.HandbackError, match="load_training_state refused"):
        hb.cpu_resume_check(state, tokenizer_dir=world["tok"], data_dir=other)
    assert hb.main(["check-resume", str(state), "--tokenizer-dir", str(world["tok"]), "--data-dir", str(other)]) == 3
    # point_latest only names states under <run_dir>/runs/.
    with pytest.raises(hb.HandbackError, match="not under"):
        hb.point_latest(run, state, run_id=receipt["run_id"], step=10)


# ----------------------------------------------------------------------------------------------------------------
# 4. Phase records (review F01): local_diloco -> cloud_single -> handback, deterministic fixtures
# ----------------------------------------------------------------------------------------------------------------


def _phase_fixture(*, local_rc, cloud_rc, handoff_global, handoff_step, cloud_step, cloud_tps, main_tokens, cursor):
    cloud_tokens = cloud_step * cloud_tps
    return hb.build_phase_records(
        new_run_id="20991231T000000-beef",
        parent={"run_id": "local-run", "path": "runs/local-run/state.pt", "step": handoff_step, "tokens_seen": main_tokens,
                "global_tokens": handoff_global, "run_config": local_rc, "sha256": "a" * 64, "manifest_sha256": "m" * 64,
                "loader": {"cursor": cursor, "epoch": 0, "epoch_seed": 1337, "shard_len": 10**9, "worker_rank": 0,
                           "world_size": 2, "worker_weights": [0.7, 0.3]}, "parent": {"run_id": "older"}},
        cloud={"kind": "training_state", "run_id": "cloud-run", "parent": {"run_id": "burst-1"}, "path": "dl/state.pt",
               "step": cloud_step, "tokens_seen": cloud_tokens, "sha256": "c" * 64, "hf_repo": "owner/ckpt",
               "hf_revision": "f" * 40, "run_config": cloud_rc, "loader": {"cursor": 123, "epoch": 1},
               "manifest_sha256": "n" * 64},
        handoff={"step": handoff_step, "global_tokens": handoff_global, "state_file": "state.pt", "sha256": "h" * 64},
        relay_fingerprint={"staging_family": "pretrain_v4_fim", "batch_size": cloud_rc["batch_size"],
                           "grad_accum": cloud_rc["grad_accum"], "seq_len": cloud_rc["seq_len"]},
        reset={"inner_optimizer": "carried: ...", "diloco_outer_momentum": "zeroed", "diloco_outer_ef": "cleared",
               "diloco_round_anchor": "none saved", "diloco_version": "252 -> 253", "diloco_counters_kept": {"sync_rounds": 252}},
        inner_carried=True,
        new_global=handoff_global + cloud_tokens,
        new_step=handoff_step + cloud_step,
        new_tokens_seen=main_tokens + cloud_tokens,
        source_commit={"commit": "0" * 40, "dirty": False},
    )


_LOCAL_1B = {"batch_size": 2, "grad_accum": 32, "seq_len": 2048, "total_tokens": 15_000_000_000, "warmup": 500,
             "warmup_tokens": 65_536_000, "schedule": "wsd", "decay_frac": 0.15, "min_lr_ratio": 0.0,
             "muon_lr": 1e-3, "adam_lr": 6e-4,
             "lowprec_opts": {"ocp_fp8_linear": True, "ocp_fp8_recipe": "tensorwise", "fp8_decay_to_bf16_frac": 0.15,
                              "sr_bf16_weights": True}}
_CLOUD_1B = {"batch_size": 32, "grad_accum": 4, "seq_len": 2048, "total_tokens": 6_000_000_000, "warmup": 20,
             "warmup_tokens": 20 * 262_144, "schedule": "wsd", "decay_frac": 0.0, "min_lr_ratio": 0.0,
             "muon_lr": 1e-3, "adam_lr": 6e-4,
             "lowprec_opts": {"ocp_fp8_linear": True, "ocp_fp8_recipe": "tensorwise", "fp8_decay_to_bf16_frac": 0.0,
                              "sr_bf16_weights": True}}


def test_phase_records_for_the_1b_relay_geometry():
    rec = _phase_fixture(local_rc=_LOCAL_1B, cloud_rc=_CLOUD_1B, handoff_global=2_224_160_768, handoff_step=12_600,
                         cloud_step=4_032, cloud_tps=262_144, main_tokens=1_651_507_200, cursor=1_651_507_200)
    local, cloud, back = rec["lineage"]
    assert [p["phase_type"] for p in rec["lineage"]] == ["local_diloco", "cloud_single", "handback"]
    assert rec["phase"] is back and back["parent_phase_id"] == cloud["phase_id"] and cloud["parent_phase_id"] == local["phase_id"]
    assert len({p["phase_id"] for p in rec["lineage"]}) == 3
    # Token offsets: the cloud's 4,032 steps are 262,144 tokens each, the local steps 131,072.
    assert local["tokens_per_optimizer_step"] == 131_072 and cloud["tokens_per_optimizer_step"] == 262_144
    assert cloud["phase_local_tokens"] == 1_056_964_608
    assert back["progress"] == {"accepted_parent_global_tokens": 2_224_160_768, "cloud_phase_tokens": 1_056_964_608,
                                "phase_local_tokens": 0, "global_committed_tokens": 3_281_125_376,
                                "tokens_seen": 1_651_507_200 + 1_056_964_608}
    assert back["step_mapping"]["first_resumed_local_step"] == 16_633
    # LR: the local plan continues at the global position (stable, 1.0); decay starts at global 12.75 B.
    lr = back["lr_origin"]
    assert lr["decay_start_global_tokens"] == 12_750_000_000 and lr["target_horizon_global_tokens"] == 15_000_000_000
    assert lr["warmup_end_global_tokens"] == 65_536_000 and lr["lr_mult_first_resumed_step"] == 1.0
    assert lr["phase_at_position"] == "stable" and lr["position_tokens"] == 3_281_125_376
    # The cloud phase re-warmed over 20 of its own steps from the hand-off, in global tokens; no decay in its horizon.
    clr = cloud["lr_origin"]
    assert clr["warmup_end_global_tokens"] == 2_224_160_768 + 5_242_880
    assert clr["lr_mult_first_resumed_step"] == pytest.approx(1 / 20)
    assert clr["decay_start_global_tokens"] == 2_224_160_768 + 6_000_000_000
    # Precision: FP8 tensorwise until floor(0.85 x 15 B) = 12.75 B global; the cloud never switched.
    assert back["precision"]["fp8_to_bf16_switch_global_tokens"] == 12_750_000_000
    assert back["precision"]["mode_at_position"] == "fp8 tensorwise"
    assert cloud["precision"]["fp8_to_bf16_switch_tokens"] is None and cloud["precision"]["mode_at_position"] == "fp8 tensorwise"
    # Parent identity and data position.
    assert back["parent_checkpoint"] == {"kind": "training_state", "path": "dl/state.pt", "sha256": "c" * 64,
                                         "hf_repo": "owner/ckpt", "hf_revision": "f" * 40, "run_id": "cloud-run", "step": 4_032}
    assert back["lineage_parent_state"]["sha256"] == "a" * 64 and local["end_checkpoint"]["step"] == 12_600
    assert back["data"]["local_loader_start"]["cursor"] == 1_651_507_200 and back["data"]["local_loader_start"]["epoch_seed"] == 1337
    assert back["data"]["cloud_tokens_consumed"] == 1_056_964_608 and back["data"]["cloud_family"] == "pretrain_v4_fim"
    assert back["data"]["cloud_loader_carried"] is False and cloud["data"]["loader_at_end"]["cursor"] == 123
    assert back["optimizer_policy"]["inner"]["policy"] == "preserve"
    assert {k: v["policy"] for k, v in back["optimizer_policy"].items() if k != "inner"} == {
        "outer_momentum": "reset", "outer_error_feedback": "reset", "diloco_round_anchor": "reset",
        "diloco_version": "bump", "diloco_counters": "preserve"}
    assert back["source_commit"]["commit"] == "0" * 40


def test_phase_records_when_the_cloud_carries_the_run_past_the_decay_and_fp8_switch():
    tiny_local = {"batch_size": 2, "grad_accum": 1, "seq_len": 16, "total_tokens": 640, "warmup": 5, "warmup_tokens": 160,
                  "schedule": "wsd", "decay_frac": 0.25, "min_lr_ratio": 0.0,
                  "lowprec_opts": {"ocp_fp8_linear": True, "ocp_fp8_recipe": "tensorwise", "fp8_decay_to_bf16_frac": 0.25}}
    tiny_cloud = {"batch_size": 4, "grad_accum": 1, "seq_len": 16, "total_tokens": 6400, "warmup": 2, "warmup_tokens": 128,
                  "schedule": "wsd", "decay_frac": 0.0, "min_lr_ratio": 0.0, "lowprec_opts": {}}
    rec = _phase_fixture(local_rc=tiny_local, cloud_rc=tiny_cloud, handoff_global=448, handoff_step=14, cloud_step=1,
                         cloud_tps=64, main_tokens=448, cursor=448)
    back = rec["phase"]
    assert back["progress"]["global_committed_tokens"] == 512 and back["step_mapping"]["first_resumed_local_step"] == 16
    assert back["lr_origin"]["decay_start_global_tokens"] == 480 and back["lr_origin"]["phase_at_position"] == "decay"
    assert back["lr_origin"]["lr_mult_first_resumed_step"] == pytest.approx(_schedule()(512))
    assert back["precision"]["fp8_to_bf16_switch_global_tokens"] == 480
    assert back["precision"]["mode_at_position"].startswith("bf16")
    assert rec["lineage"][1]["precision"]["mode_at_position"].startswith("bf16 (no FP8")


# ----------------------------------------------------------------------------------------------------------------
# 5. Review fixes: parameter order (S1), --resume-check-only (S5), malformed header position
# ----------------------------------------------------------------------------------------------------------------


def test_optimizer_carry_check_refuses_a_permutation_of_same_shape_parameters():
    from collections import OrderedDict

    def stub(key):
        return hb.TensorStub(hb.StorageStub("FloatStorage", 16, key), 0, (4, 4), (4, 1))

    local = OrderedDict([("a.weight", stub("0")), ("b.weight", stub("1"))])
    swapped = OrderedDict([("b.weight", stub("1")), ("a.weight", stub("0"))])
    opt = {"optimizer_options": {}, "param_groups": [{"params": [0, 1], "use_muon": True}],
           "state": {0: {"m": stub("2")}, 1: {"m": stub("3")}}}
    assert hb.optimizer_carry_check(opt, opt, local, local) == []
    reasons = hb.optimizer_carry_check(opt, opt, local, swapped)
    assert reasons and "parameter order differs from index 0" in reasons[0]


def test_convert_does_not_carry_moments_across_a_reordered_cloud_model(world, tmp_path):
    from collections import OrderedDict

    cloud = load_state_file(world["cloud_state"])
    keys = list(cloud["model_state_dict"])
    same = [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys))
            if cloud["model_state_dict"][keys[i]].shape == cloud["model_state_dict"][keys[j]].shape
            and cloud["model_state_dict"][keys[i]].data_ptr() != cloud["model_state_dict"][keys[j]].data_ptr()]
    i, j = same[0]
    keys[i], keys[j] = keys[j], keys[i]
    cloud["model_state_dict"] = OrderedDict((k, cloud["model_state_dict"][k]) for k in keys)
    permuted = tmp_path / "permuted.pt"
    torch.save(cloud, permuted)
    run = _relay_dir(world, "conv_perm")
    receipt = hb.convert(run_dir=run, cloud_state=permuted, out_dir=tmp_path / "auto", hash_sources=False)
    assert receipt["reset"]["inner_optimizer"].startswith("fresh") and "parameter order differs" in receipt["reset"]["inner_optimizer"]
    assert receipt["checks"]["inner_optimizer_carry_refused"]
    assert load_state_file(tmp_path / "auto" / hb.HANDBACK_STATE_NAME)["optimizer_state_dict"]["state"] == {}
    with pytest.raises(hb.HandbackError, match="parameter order differs"):
        hb.convert(run_dir=run, cloud_state=permuted, out_dir=tmp_path / "carry", inner_optimizer="carry", hash_sources=False)


def test_resume_check_only_runs_the_resume_checks_and_writes_nothing(world, tmp_path):
    run = world["root"] / "check_only_run"
    if run.exists():
        shutil.rmtree(run)
    shutil.copytree(world["local"], run)
    state = next((run / "runs").glob("*/state.step000000004.pt"))
    before = sorted((p.relative_to(run), p.stat().st_size) for p in run.rglob("*") if p.is_file())
    dirs_before = sorted(p.relative_to(run) for p in run.rglob("*") if p.is_dir())
    out = train_lm.main(world["coord_argv"](run, "--resume-state", str(state), "--resume-check-only"))
    assert out["resume_check_only"] is True and out["step"] == 4 and out["resume_lr_changes"] == []
    assert sorted((p.relative_to(run), p.stat().st_size) for p in run.rglob("*") if p.is_file()) == before
    assert sorted(p.relative_to(run) for p in run.rglob("*") if p.is_dir()) == dirs_before
    with pytest.raises(ValueError, match="seed"):
        train_lm.main(world["coord_argv"](run, "--seed", "99", "--resume-state", str(state), "--resume-check-only"))
    with pytest.raises(ValueError, match="needs --resume-state"):
        train_lm.main(world["coord_argv"](run, "--resume-check-only"))


def test_a_malformed_header_position_is_a_value_error():
    with pytest.raises(ValueError, match="schedule position"):
        hb.state_schedule_position({"extra": {"diloco_coordinator_state": {"global_tokens_seen": None}}})
