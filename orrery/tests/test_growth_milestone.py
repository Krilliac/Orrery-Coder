"""The pre-decay milestone of a paid cloud run must reach the Hub with its optimizer state, and the release receipt must
carry the architecture and tokenizer facts needed to grow the trained model later.

CPU-only. No Hub or network call: the commit API is an in-memory fake, and nothing here trains a real model.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.tests.test_hf_pro_stream import (  # noqa: E402,F401  (_isolated_hf_state is an autouse fixture)
    _HF_CLOUD_DIR,
    _isolated_hf_state,
    _load_module_from_path,
)
from orrery.tests.test_review_fixes import _rotator_env  # noqa: E402


@pytest.fixture()
def ct():
    return _load_module_from_path("_test_growth_milestone_ct", _HF_CLOUD_DIR / "orrery_cloud_train.py")


class _FakeCommitApi:
    """Records the files each ``create_commit`` adds (path in repo -> bytes) and never touches the network."""

    def __init__(self) -> None:
        self.commits: list[dict[str, bytes]] = []

    def create_commit(self, **kw):
        files = {}
        for op in kw["operations"]:
            files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        self.commits.append(files)
        return types_commit_info()

    def uploaded(self) -> dict[str, bytes]:
        merged: dict[str, bytes] = {}
        for c in self.commits:
            merged.update(c)
        return merged


def types_commit_info():
    return type("CommitInfo", (), {"commit_url": "memory://commit"})()


def _pre_decay_milestone(tmp_path: Path) -> tuple[Path, Path, str]:
    """Save a real run state with the real rotator and mark it as the pre-decay milestone.

    Returns (train_out dir, milestone file, run_id)."""
    state_path, common = _rotator_env(tmp_path)
    model = common["model"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.ones(2, 4)).sum().backward()
    optimizer.step()  # AdamW holds exp_avg / exp_avg_sq only after a step
    common = {**common, "optimizer": optimizer}
    rotator = checkpointing.CheckpointRotator(state_path, keep_last=1)
    info = rotator.save(step=7, tokens_seen=700, milestone="pre-decay", **common)
    for step in (8, 9, 10):  # rotation must not remove the milestone
        rotator.save(step=step, tokens_seen=step * 100, **common)
    return state_path.parent, Path(info["milestone_path"]), rotator.run_id


def _uploader(ct, train_out: Path, tmp_path: Path, api) -> object:
    return ct._BackgroundCheckpointUploader(
        train_out_dir=train_out,
        work_dir=tmp_path / "stage",
        deadline_file=tmp_path / "deadline.json",
        api_obj=api,
        checkpoint_repo="u/c",
        token=None,
        launch_epoch=time.time(),
        total_budget_s=3600.0,
        base_margin_s=1.0,
        upload_interval_s=60.0,
    )


def test_pre_decay_milestone_has_optimizer_state_and_survives_rotation(ct, tmp_path):
    train_out, milestone, run_id = _pre_decay_milestone(tmp_path)
    assert milestone.name == ct.PRE_DECAY_MILESTONE_NAME
    assert milestone.is_file() and milestone.parent == train_out / "runs" / run_id
    payload = torch.load(milestone, map_location="cpu", weights_only=False)
    assert payload["step"] == 7 and payload["tokens_seen"] == 700
    assert payload["model_state_dict"]
    opt = payload["optimizer_state_dict"]
    assert opt is not None and opt["state"], "the pre-decay milestone must hold the optimizer moments"
    assert any("exp_avg" in per_param for per_param in opt["state"].values())


def test_pre_decay_milestone_is_in_the_upload_set_and_uploaded_once(ct, tmp_path):
    train_out, milestone, run_id = _pre_decay_milestone(tmp_path)
    api = _FakeCommitApi()
    up = _uploader(ct, train_out, tmp_path, api)

    assert up.sync_milestones() == 1
    remote = f"milestones/{run_id}/milestone-pre-decay.pt"
    assert api.uploaded()[remote] == milestone.read_bytes()
    record = up.milestone_records[0]
    assert record["path"] == remote and record["run_id"] == run_id
    assert record["sha256"] == hashlib.sha256(milestone.read_bytes()).hexdigest()
    assert record["already_on_hub"] is False
    # Write-once: a second pass uploads nothing, and no staging copy was ever made.
    assert up.sync_milestones() == 0
    assert len(api.commits) == 1
    assert not (tmp_path / "stage").exists() or not list((tmp_path / "stage").iterdir())
    assert up.milestones_seen == [f"runs/{run_id}/milestone-pre-decay.pt"] and up.milestone_upload_error() is None


def test_final_flush_uploads_a_milestone_the_background_thread_missed(ct, tmp_path):
    train_out, milestone, run_id = _pre_decay_milestone(tmp_path)
    api = _FakeCommitApi()
    up = _uploader(ct, train_out, tmp_path, api)
    up.stop_and_flush(final_metrics=None)  # the SIGTERM / deadline / normal-end path
    assert f"milestones/{run_id}/milestone-pre-decay.pt" in api.uploaded()
    assert [r["run_id"] for r in up.milestone_records] == [run_id]


def test_a_failed_milestone_upload_does_not_block_or_fail_the_final_state_flush(ct, tmp_path, monkeypatch):
    train_out, _milestone, run_id = _pre_decay_milestone(tmp_path)
    api = _FakeCommitApi()
    up = _uploader(ct, train_out, tmp_path, api)

    def _boom(**_kw):
        raise ValueError("hub rejected it")

    monkeypatch.setattr(ct, "_upload_pre_decay_milestone", _boom)
    info = up.stop_and_flush(final_metrics=None)  # not raised: a milestone failure is not a state-flush failure
    # The rolling state still went up (state file, then the latest.json pointer), and its result is kept.
    assert info is not None and info["remote_state_path"].startswith("state/step_")
    assert any(p.startswith("state/step_") for p in api.uploaded())
    assert "latest.json" in api.uploaded()
    assert not up.milestone_records and up.errors == []
    assert up.milestones_seen == [f"runs/{run_id}/milestone-pre-decay.pt"]
    assert "hub rejected it" in up.milestone_upload_error()


def test_the_remote_pruner_never_matches_milestone_paths(ct):
    assert ct._REMOTE_STATE_RE.match("state/step_000010/training_state.pt")
    assert not ct._REMOTE_STATE_RE.match("milestones/run-1/milestone-pre-decay.pt")


def test_growth_config_fields_are_real_model_config_fields():
    real = OrreryConfig().to_dict()

    ct_mod = _load_module_from_path("_test_growth_milestone_fields", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    missing = [k for k in ct_mod.GROWTH_CONFIG_FIELDS if k not in real]
    assert not missing, f"fields the model config does not have: {missing}"
    for extra in ("intermediate_size", "num_experts", "tie_word_embeddings", "max_position_embeddings", "rope_theta"):
        assert extra in ct_mod.GROWTH_CONFIG_FIELDS


def test_growth_facts_carry_tokenizer_identity_and_layer_pattern(ct, tmp_path):
    cfg = OrreryConfig(
        vocab_size=1234,
        hidden_size=64,
        num_trunk_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        trunk_layer_types=["gqa", "gqa", "gqa", "gqa"],
    ).to_dict()
    release = tmp_path / "release"
    release.mkdir()
    (release / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tok_bytes = b'{"version": "1.0", "model": {"type": "BPE"}}'
    (release / "tokenizer.json").write_bytes(tok_bytes)

    record = {"run_id": "r1", "path": "milestones/r1/milestone-pre-decay.pt", "sha256": "ab" * 32, "size_bytes": 9,
              "already_on_hub": False, "upload_seconds": 0.1}
    facts = ct.build_growth_facts(release, training_tokenizer_sha256="cd" * 32, milestone_records=[record])
    assert facts is not None and facts["source"] == "release_config"
    assert facts["tokenizer"] == {
        "vocab_size": 1234,
        "tokenizer_json_sha256": hashlib.sha256(tok_bytes).hexdigest(),
        "training_tokenizer_json_sha256": "cd" * 32,
    }
    assert facts["milestones"] == [
        {"run_id": "r1", "path": "milestones/r1/milestone-pre-decay.pt", "sha256": "ab" * 32, "size_bytes": 9}
    ]
    config = facts["config"]
    assert config["hidden_size"] == 64 and config["num_hidden_layers"] == cfg["num_hidden_layers"]
    assert config["num_attention_heads"] == 4 and config["head_dim"] == cfg["head_dim"]
    assert config["trunk_layer_types"] == ["gqa", "gqa", "gqa", "gqa"]
    assert "prelude_layer_types" in config and "coda_layer_types" in config
    assert config["rope_theta"] == cfg["rope_theta"] and config["tie_word_embeddings"] == cfg["tie_word_embeddings"]
    assert set(config) <= set(ct.GROWTH_CONFIG_FIELDS)


def test_growth_facts_are_none_without_a_release_config(ct, tmp_path):
    assert ct.build_growth_facts(tmp_path) is None
    (tmp_path / "config.json").write_text("not json", encoding="utf-8")
    assert ct.build_growth_facts(tmp_path) is None


# ---------------------------------------------------------------- review cycle 2: isolation, ordering, concurrency


def _fake_run_dir(train_out: Path, run_id: str = "r1", *, state_step: int | None = 3) -> Path:
    """A run directory holding a rolling state and a pre-decay milestone (opaque bytes: the uploader never parses them)."""
    run_dir = train_out / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if state_step is not None:
        (run_dir / f"state.step{state_step:06d}.pt").write_bytes(b"rolling-state" * 4)
    (run_dir / "milestone-pre-decay.pt").write_bytes(b"milestone-bytes" * 4)
    return run_dir


class _OrderedApi:
    """Commit fake that logs each commit's paths in order and can fail or block milestone commits."""

    def __init__(self, *, fail_milestone: BaseException | None = None) -> None:
        self.log: list[list[str]] = []
        self.sources: dict[str, str] = {}
        self.fail_milestone = fail_milestone
        self.milestone_attempts = 0
        self.first_milestone_attempt = threading.Event()

    def create_commit(self, **kw):
        paths = [op.path_in_repo for op in kw["operations"]]
        if any(p.startswith("milestones/") for p in paths):
            self.milestone_attempts += 1
            self.first_milestone_attempt.set()
            if self.fail_milestone is not None:
                raise self.fail_milestone
        for op in kw["operations"]:
            self.sources[op.path_in_repo] = str(op.path_or_fileobj)
        self.log.append(paths)
        return types_commit_info()


def _wait_for(predicate, timeout_s: float = 5.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_b1_a_failing_milestone_does_not_stop_background_state_uploads(ct, tmp_path, monkeypatch):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out)
    monkeypatch.setattr(ct, "_UPLOAD_RETRY_ATTEMPTS", 1)  # fail fast: every cycle's milestone attempt raises
    api = _OrderedApi(fail_milestone=RuntimeError("503 milestone quota"))
    up = _uploader(ct, train_out, tmp_path, api)
    up.upload_interval_s = 0.05
    up.start()
    try:
        assert _wait_for(lambda: api.milestone_attempts >= 2 and up.upload_records), (
            "the rolling state must still reach the Hub while the milestone fails every cycle"
        )
    finally:
        up._stop_evt.set()
        up._thread.join(timeout=5.0)
    assert [r["step"] for r in up.upload_records] == [3]
    assert not up.milestone_records


class _ObservedLock:
    """A real lock that reports when a second caller starts waiting for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mu = threading.Lock()
        self._entries = 0
        self.second_waiter = threading.Event()

    def __enter__(self):
        with self._mu:
            self._entries += 1
            if self._entries >= 2:
                self.second_waiter.set()
        self._lock.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self._lock.release()


def test_b2_concurrent_background_and_flush_passes_upload_a_milestone_once(ct, tmp_path):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out, state_step=None)
    in_commit = threading.Event()
    release = threading.Event()

    class BlockingApi(_OrderedApi):
        def create_commit(self, **kw):
            in_commit.set()
            assert release.wait(timeout=10.0)
            return super().create_commit(**kw)

    api = BlockingApi()
    up = _uploader(ct, train_out, tmp_path, api)
    lock = _ObservedLock()
    up._lock = lock
    first = threading.Thread(target=up.sync_milestones)  # the background pass, mid-upload
    first.start()
    assert in_commit.wait(timeout=5.0)
    second = threading.Thread(target=up.sync_milestones)  # the flush pass, after join(timeout) gave up
    second.start()
    assert lock.second_waiter.wait(timeout=5.0)
    release.set()
    first.join(timeout=10.0)
    second.join(timeout=10.0)
    assert len(up.milestone_records) == 1
    assert sum(1 for paths in api.log if any(p.startswith("milestones/") for p in paths)) == 1


def test_b3_final_flush_commits_the_state_before_the_milestone(ct, tmp_path):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out)
    api = _OrderedApi()
    up = _uploader(ct, train_out, tmp_path, api)
    info = up.stop_and_flush(final_metrics=None)
    assert info is not None and info["step"] == 3
    flat = [p for paths in api.log for p in paths]
    assert "latest.json" in flat and "milestones/r1/milestone-pre-decay.pt" in flat
    assert flat.index("latest.json") < flat.index("milestones/r1/milestone-pre-decay.pt")


def test_b3_a_background_milestone_retry_gives_up_when_stop_is_set(ct, tmp_path):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out, state_step=None)
    api = _OrderedApi(fail_milestone=RuntimeError("503 Service Unavailable"))  # transient: retried with 2 s backoff
    up = _uploader(ct, train_out, tmp_path, api)
    up.upload_interval_s = 0.05
    up.start()
    assert api.first_milestone_attempt.wait(timeout=5.0)
    up._stop_evt.set()
    up._thread.join(timeout=1.5)
    alive = up._thread.is_alive()
    assert not alive, "the background milestone retry must wake on stop instead of sleeping through its backoff"
    assert api.milestone_attempts == 1 and not up.milestone_records


def test_b4_default_pull_skips_milestones_and_include_state_fetches_them(ct, tmp_path):
    calls: list[dict] = []

    def downloader(**kw):
        calls.append(kw)
        return str(kw["local_dir"])

    ct.pull_cloud_checkpoint(checkpoint_repo="u/c", out_root=tmp_path, downloader=downloader)
    ct.pull_cloud_checkpoint(
        checkpoint_repo="u/c", run_name="with-state", out_root=tmp_path, downloader=downloader, include_state=True
    )
    assert "milestones/*" in calls[0]["ignore_patterns"] and "state/*" in calls[0]["ignore_patterns"]
    assert "ignore_patterns" not in calls[1]


def _slow_state_measurement(ct, monkeypatch, *, upload_bps: float) -> None:
    """Make every state upload report ``upload_bps`` (the measurement the final-flush budget reads)."""
    real = ct._upload_training_state_snapshot

    def _measured(**kw):
        return {**real(**kw), "upload_bps": float(upload_bps)}

    monkeypatch.setattr(ct, "_upload_training_state_snapshot", _measured)


def test_b3_final_flush_skips_a_milestone_that_cannot_fit_before_the_deadline(ct, tmp_path, monkeypatch, capsys):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out)  # state 52 bytes, milestone 60 bytes
    _slow_state_measurement(ct, monkeypatch, upload_bps=1.0)  # milestone ~60 s + ~52 s reserved for the release
    api = _OrderedApi()
    up = _uploader(ct, train_out, tmp_path, api)
    up.total_budget_s = 60.0
    info = up.stop_and_flush(final_metrics=None)
    assert info is not None and info["step"] == 3
    assert api.milestone_attempts == 0 and not up.milestone_records
    assert "does not fit" in up.milestone_upload_error()
    assert up.milestones_seen == ["runs/r1/milestone-pre-decay.pt"]
    assert "pre-decay milestone not uploaded" in capsys.readouterr().err


def test_b3_final_flush_attempts_the_milestone_when_it_fits_or_throughput_is_unknown(ct, tmp_path, monkeypatch):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out)
    _slow_state_measurement(ct, monkeypatch, upload_bps=1.0)  # ~112 s needed, 3600 s left
    api = _OrderedApi()
    up = _uploader(ct, train_out, tmp_path, api)
    up.stop_and_flush(final_metrics=None)
    assert [r["run_id"] for r in up.milestone_records] == ["r1"] and up.milestone_upload_error() is None

    # No state was ever uploaded (no measurement): attempted once nothing else is pending.
    train_out2 = tmp_path / "train_out2"
    _fake_run_dir(train_out2, state_step=None)
    api2 = _OrderedApi()
    up2 = _uploader(ct, train_out2, tmp_path / "second", api2)
    assert up2.stop_and_flush(final_metrics=None) is None
    assert [r["run_id"] for r in up2.milestone_records] == ["r1"]


def test_b3_final_flush_after_sigterm_uploads_the_state_but_not_the_milestone(ct, tmp_path, monkeypatch):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out)
    monkeypatch.setattr(ct, "_WORKER_STOP", True)
    api = _OrderedApi()
    up = _uploader(ct, train_out, tmp_path, api)
    info = up.stop_and_flush(final_metrics=None)
    assert info is not None and "latest.json" in [p for paths in api.log for p in paths]
    assert api.milestone_attempts == 0 and "SIGTERM" in up.milestone_upload_error()


def test_b3_a_failed_final_state_flush_starts_no_milestone_upload(ct, tmp_path):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out)

    class StateFails(_OrderedApi):
        def create_commit(self, **kw):
            if any(op.path_in_repo.startswith("state/") for op in kw["operations"]):
                raise ValueError("state commit rejected")
            return super().create_commit(**kw)

    api = StateFails()
    up = _uploader(ct, train_out, tmp_path, api)
    with pytest.raises(ValueError, match="state commit rejected"):
        up.stop_and_flush(final_metrics=None)
    assert api.milestone_attempts == 0
    assert "final state flush failed" in up.milestone_upload_error()


def test_s6_milestone_is_uploaded_straight_from_the_run_directory(ct, tmp_path):
    train_out = tmp_path / "train_out"
    run_dir = _fake_run_dir(train_out, state_step=None)
    api = _OrderedApi()
    up = _uploader(ct, train_out, tmp_path, api)
    assert up.sync_milestones() == 1
    assert api.sources["milestones/r1/milestone-pre-decay.pt"] == str(run_dir / "milestone-pre-decay.pt")
    assert not (tmp_path / "stage").exists(), "no staging copy (and so no partial staging file) is ever made"


class _PathsInfoApi(_OrderedApi):
    """Adds ``get_paths_info`` (the HfApi call: list of RepoFile with ``path``, ``size``, ``lfs.sha256``)."""

    def __init__(self, remote: dict[str, tuple[int, str]]) -> None:
        super().__init__()
        self.remote = remote
        self.lookups: list[list[str]] = []

    def get_paths_info(self, repo_id, paths, *, repo_type=None, token=None):
        self.lookups.append(list(paths))
        out = []
        for p in paths:
            if p in self.remote:
                size, sha = self.remote[p]
                out.append(type("RepoFile", (), {"path": p, "size": size, "lfs": type("Lfs", (), {"sha256": sha})()})())
        return out


def test_nit10_a_milestone_already_on_the_hub_with_the_same_bytes_is_not_uploaded_again(ct, tmp_path):
    train_out = tmp_path / "train_out"
    run_dir = _fake_run_dir(train_out, state_step=None)
    data = (run_dir / "milestone-pre-decay.pt").read_bytes()
    remote = "milestones/r1/milestone-pre-decay.pt"
    api = _PathsInfoApi({remote: (len(data), hashlib.sha256(data).hexdigest())})
    up = _uploader(ct, train_out, tmp_path, api)
    assert up.sync_milestones() == 1
    assert api.lookups == [[remote]] and api.milestone_attempts == 0
    assert up.milestone_records[0]["already_on_hub"] is True

    # Same path, other bytes: uploaded.
    api2 = _PathsInfoApi({remote: (len(data), "0" * 64)})
    up2 = _uploader(ct, train_out, tmp_path / "second", api2)
    assert up2.sync_milestones() == 1
    assert api2.milestone_attempts == 1 and up2.milestone_records[0]["already_on_hub"] is False


def _write_run_json(train_out: Path, run_id: str, cfg: OrreryConfig) -> None:
    from orrery.train_lm import computation_config

    run_dir = train_out / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": run_id, "run_config": {"model_config": computation_config(cfg)}}), encoding="utf-8"
    )


def _failure_receipt(ct, tmp_path, train_out: Path | None, uploader=None) -> dict:
    return ct._emit_failure_receipt(
        exc=RuntimeError("training exploded"),
        uploader=uploader,
        api_obj=None,
        checkpoint_repo="u/c",
        token=None,
        work_dir=tmp_path / "w",
        commit=False,
        calibrate=False,
        launch_epoch=time.time(),
        deadline_epoch=time.time() + 60.0,
        preset="tiny",
        recipe=None,
        train_out_dir=train_out,
        training_tokenizer_sha256="ef" * 32,
    )


def test_s8_failure_receipt_carries_growth_facts_from_the_run_json_or_the_release(ct, tmp_path):
    train_out = tmp_path / "train_out"
    cfg = OrreryConfig(vocab_size=777, hidden_size=32, num_attention_heads=2, num_key_value_heads=1)
    _write_run_json(train_out, "r1", cfg)
    receipt = _failure_receipt(ct, tmp_path, train_out)
    facts = receipt["growth_facts"]
    assert facts["source"] == "run.json:run_config.model_config"
    assert facts["config"]["vocab_size"] == 777 and facts["config"]["hidden_size"] == 32
    assert facts["tokenizer"]["training_tokenizer_json_sha256"] == "ef" * 32
    assert receipt["milestones_seen"] == [] and receipt["milestone_upload_error"] is None

    release = train_out / "orrery-tiny-r1"
    release.mkdir()
    (release / "config.json").write_text(json.dumps(OrreryConfig(vocab_size=999).to_dict()), encoding="utf-8")
    facts = _failure_receipt(ct, tmp_path, train_out)["growth_facts"]
    assert facts["source"] == "release_config" and facts["config"]["vocab_size"] == 999

    assert _failure_receipt(ct, tmp_path, tmp_path / "nothing-here")["growth_facts"] is None
    assert _failure_receipt(ct, tmp_path, None)["growth_facts"] is None


def test_s8_failure_receipt_records_a_milestone_seen_but_not_uploaded(ct, tmp_path, monkeypatch):
    train_out = tmp_path / "train_out"
    _fake_run_dir(train_out, state_step=None)
    monkeypatch.setattr(ct, "_UPLOAD_RETRY_ATTEMPTS", 1)
    up = _uploader(ct, train_out, tmp_path, _OrderedApi(fail_milestone=RuntimeError("503 quota")))
    up.stop_and_flush(final_metrics=None)
    receipt = _failure_receipt(ct, tmp_path, train_out, uploader=up)
    assert receipt["milestones_seen"] == ["runs/r1/milestone-pre-decay.pt"] and receipt["milestone_uploads"] == []
    assert "503 quota" in receipt["milestone_upload_error"]


# ---------------------------------------------------------------- the worker tail: receipt fields and exit status


def _milestone_train_main(*, tokenizer_sha: str):
    """train_lm.main stand-in leaving a release, a final state and a pre-decay milestone (no real training)."""

    def _main(argv):
        out = Path(argv[argv.index("--out") + 1])
        run_dir = out / "runs" / "run-m1"
        run_dir.mkdir(parents=True, exist_ok=True)
        # Atomically, as CheckpointRotator does (temp file + os.replace): the background uploader is already
        # scanning runs/ and must never see a half-written milestone.
        tmp = run_dir / "milestone-pre-decay.pt.tmp"
        tmp.write_bytes(b"pre-decay-full-state" * 8)
        os.replace(tmp, run_dir / "milestone-pre-decay.pt")
        rel = out / "release"
        rel.mkdir(parents=True, exist_ok=True)
        (rel / "model.safetensors").write_bytes(b"weights" * 8)
        (rel / "config.json").write_text(json.dumps(OrreryConfig(vocab_size=512).to_dict()), encoding="utf-8")
        (rel / "tokenizer.json").write_text('{"model": {"type": "BPE"}}', encoding="utf-8")
        state_path = out / "final_state.pt"
        state_path.write_bytes(b"state-bytes" * 8)
        return {
            "release_dir": str(rel), "steps_completed": 3, "steps": 3, "tokens_per_sec": 1000.0, "tokens_seen": 1000,
            "device": "cpu", "world_size": 1, "run_id": "run-m1", "state_path": str(state_path),
            "data_manifest": {"tokenizer_json_sha256": tokenizer_sha},
        }

    return _main


def _milestone_worker(ct, tmp_path, monkeypatch, *, fail_milestone: bool):
    from orrery import train_lm
    from orrery.tests.test_hf_cloud_calibration import _make_downloader, _worker_kw
    from orrery.tests.test_hf_pro_stream import _MICRO_PRESET_TEST, _build_fake_hub_state, _make_cloud_shard_bundle

    monkeypatch.setattr(ct, "_retry_sleep", lambda seconds: None)
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))
    monkeypatch.setattr(train_lm, "main", _milestone_train_main(tokenizer_sha="12" * 32))
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    repos, _log, FakeHubApi, file_dl = _build_fake_hub_state()

    class Api(FakeHubApi):
        def create_commit(self, **kw):
            if fail_milestone and any(op.path_in_repo.startswith("milestones/") for op in kw["operations"]):
                raise ConnectionError("503 Service Unavailable")
            return super().create_commit(**kw)

    kw = _worker_kw(
        tmp_path, Api, file_dl, _make_downloader(tok_dir, data_dir),
        calibrate_minutes=None, total_tokens=None, min_tokens_per_usd=None,
    )
    return repos, kw


def test_s5_a_milestone_failure_alone_leaves_the_job_successful_and_says_so(ct, tmp_path, monkeypatch, capsys):
    repos, kw = _milestone_worker(ct, tmp_path, monkeypatch, fail_milestone=True)
    res = ct.run_remote_worker(**kw)  # no exception: exit 0
    committed = json.loads(repos["u/cal"]["CLOUD-TRAIN-RECEIPT.json"].decode("utf-8"))
    for receipt in (res, committed):
        assert receipt["final_state_flush_error"] is None and receipt["state_uploaded"] is True
        assert receipt["release_uploaded"] is True
        assert receipt["milestone_uploads"] == []
        assert receipt["milestones_seen"] == ["runs/run-m1/milestone-pre-decay.pt"]
        assert "ConnectionError" in receipt["milestone_upload_error"]
        assert not any("milestone" in e for e in receipt["upload_errors"])
    assert not any(p.startswith("milestones/") for p in repos["u/cal"])
    assert "WARNING: the pre-decay milestone did not reach the Hub" in capsys.readouterr().err


def test_s7_receipt_growth_facts_carry_the_training_tokenizer_and_milestone_hash(ct, tmp_path, monkeypatch):
    repos, kw = _milestone_worker(ct, tmp_path, monkeypatch, fail_milestone=False)
    res = ct.run_remote_worker(**kw)
    remote = "milestones/run-m1/milestone-pre-decay.pt"
    milestone_sha = hashlib.sha256(repos["u/cal"][remote]).hexdigest()
    assert res["milestone_upload_error"] is None
    facts = res["growth_facts"]
    assert facts["tokenizer"]["training_tokenizer_json_sha256"] == "12" * 32
    assert facts["config"]["vocab_size"] == 512
    assert facts["milestones"] == [
        {"run_id": "run-m1", "path": remote, "sha256": milestone_sha, "size_bytes": len(repos["u/cal"][remote])}
    ]
    assert [r["sha256"] for r in res["milestone_uploads"]] == [milestone_sha]
