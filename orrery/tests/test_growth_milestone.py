"""The pre-decay milestone of a paid cloud run must reach the Hub with its optimizer state, and the release receipt must
carry the architecture and tokenizer facts needed to grow the trained model later.

CPU-only. No Hub or network call: the commit API is an in-memory fake, and nothing here trains a real model.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.tests.test_hf_pro_stream import _HF_CLOUD_DIR, _load_module_from_path  # noqa: E402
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
    # Write-once: a second pass uploads nothing, and the staging copy is gone.
    assert up.sync_milestones() == 0
    assert len(api.commits) == 1
    assert not list((tmp_path / "stage").glob("staging_milestone_*"))


def test_final_flush_uploads_a_milestone_the_background_thread_missed(ct, tmp_path):
    train_out, milestone, run_id = _pre_decay_milestone(tmp_path)
    api = _FakeCommitApi()
    up = _uploader(ct, train_out, tmp_path, api)
    up.stop_and_flush(final_metrics=None)  # the SIGTERM / deadline / normal-end path
    assert f"milestones/{run_id}/milestone-pre-decay.pt" in api.uploaded()
    assert [r["run_id"] for r in up.milestone_records] == [run_id]


def test_a_failed_milestone_upload_does_not_block_the_final_state_flush(ct, tmp_path, monkeypatch):
    train_out, _milestone, _run_id = _pre_decay_milestone(tmp_path)
    api = _FakeCommitApi()
    up = _uploader(ct, train_out, tmp_path, api)
    monkeypatch.setattr(up, "sync_milestones", lambda: (_ for _ in ()).throw(ValueError("hub rejected it")))
    with pytest.raises(ValueError, match="hub rejected it"):
        up.stop_and_flush(final_metrics=None)
    # The rolling state still went up (state file, then the latest.json pointer).
    assert any(p.startswith("state/step_") for p in api.uploaded())
    assert "latest.json" in api.uploaded()


def test_the_remote_pruner_never_matches_milestone_paths(ct):
    assert ct._REMOTE_STATE_RE.match("state/step_000010/training_state.pt")
    assert not ct._REMOTE_STATE_RE.match("milestones/run-1/milestone-pre-decay.pt")


def test_growth_config_fields_are_real_model_config_fields():
    real = OrreryConfig().to_dict()

    ct_mod = _load_module_from_path("_test_growth_milestone_fields", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    missing = [k for k in ct_mod.GROWTH_CONFIG_FIELDS if k not in real]
    assert not missing, f"fields the model config does not have: {missing}"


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

    facts = ct.build_growth_facts(release)
    assert facts is not None
    assert facts["tokenizer"] == {"vocab_size": 1234, "tokenizer_json_sha256": hashlib.sha256(tok_bytes).hexdigest()}
    config = facts["config"]
    assert config["hidden_size"] == 64 and config["num_hidden_layers"] == cfg["num_hidden_layers"]
    assert config["num_attention_heads"] == 4 and config["head_dim"] == cfg["head_dim"]
    assert config["trunk_layer_types"] == ["gqa", "gqa", "gqa", "gqa"]
    assert "prelude_layer_types" in config and "coda_layer_types" in config
    assert set(config) <= set(ct.GROWTH_CONFIG_FIELDS)


def test_growth_facts_are_none_without_a_release_config(ct, tmp_path):
    assert ct.build_growth_facts(tmp_path) is None
    (tmp_path / "config.json").write_text("not json", encoding="utf-8")
    assert ct.build_growth_facts(tmp_path) is None
