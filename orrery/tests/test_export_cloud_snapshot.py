"""export_cloud_snapshot.py: token arithmetic, label and work-dir refusals, and one tiny end-to-end export."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from orrery.tests.test_checkpoint_pipeline_precision import mixed_training_state

OPS = Path(__file__).resolve().parents[2] / "orrery-zero" / "ops" / "gcp"
_spec = importlib.util.spec_from_file_location("export_cloud_snapshot_under_test", OPS / "export_cloud_snapshot.py")
ecs = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ecs
_spec.loader.exec_module(ecs)

RELAY = {"handoff_tokens": 2224160768, "tokens_per_step": 262144, "checkpoint_repo": "ns/repo"}


def make_run(tmp_path: Path, cloud_step: int = 3, global_tokens: int | None = None) -> Path:
    run = tmp_path / "run"
    snap = run / "cloud_relay" / "checkpoints" / "hf_step_0000003"
    snap.mkdir(parents=True)
    (run / "cloud_relay" / "active_relay.json").write_text(json.dumps(RELAY), encoding="utf-8")
    gt = ecs.global_tokens_for(RELAY, cloud_step) if global_tokens is None else global_tokens
    (snap / "meta.json").write_text(json.dumps({"cloud_step": cloud_step, "step": 99, "global_tokens": gt, "cloud_tokens":
                                                cloud_step * 262144, "val_loss": 1.0, "val_bpb": 0.5}), encoding="utf-8")
    return run


def test_global_token_arithmetic():
    assert ecs.global_tokens_for(RELAY, 2560) == 2895249408  # the 2.90B snapshot
    assert ecs.global_tokens_for(RELAY, 7841) == 4279631872  # the 4.28B snapshot
    assert ecs.global_tokens_for(RELAY, 0) == 2224160768


def test_meta_that_disagrees_with_the_formula_is_refused(tmp_path):
    run = make_run(tmp_path, global_tokens=123)
    with pytest.raises(SystemExit, match="global_tokens"):
        ecs.main(["--run-dir", str(run), "--tok-dir", str(tmp_path), "--snapshot", "hf_step_0000003"])


@pytest.mark.parametrize("label", ["../x", "a/b", "a\\b", ".hidden", "", "a..b/c"])
def test_unsafe_labels_are_refused(tmp_path, label):
    run = make_run(tmp_path)
    with pytest.raises(SystemExit):
        ecs.main(["--run-dir", str(run), "--tok-dir", str(tmp_path), "--snapshot", "hf_step_0000003", "--label", label])
    assert not (run / "exports").exists() or not any((run / "exports").iterdir())


def test_work_dir_inside_the_run_dir_is_refused(tmp_path):
    run = make_run(tmp_path)
    with pytest.raises(SystemExit, match="inside the run directory"):
        ecs.main(["--run-dir", str(run), "--tok-dir", str(tmp_path), "--snapshot", "hf_step_0000003",
                  "--work-dir", str(run / "scratch")])


def test_existing_export_is_refused_and_a_tiny_export_writes_a_receipt(tmp_path):
    state, _e, tok_dir = mixed_training_state(tmp_path / "state")
    run = make_run(tmp_path)
    args = ["--run-dir", str(run), "--tok-dir", str(tok_dir), "--snapshot", "hf_step_0000003", "--state", str(state),
            "--skip-smoke"]
    assert ecs.main(args) == 0
    export = run / "exports" / f"1b-stage-{ecs.global_tokens_for(RELAY, 3) / 1e9:.2f}B-cloud"
    receipt = json.loads((export / "stage_receipt.json").read_text(encoding="utf-8"))
    assert receipt["global_tokens"] == ecs.global_tokens_for(RELAY, 3) and receipt["cloud_step"] == 3
    assert receipt["safetensors_sha256"] == ecs.sha256_file(export / "hf" / "model.safetensors")
    assert not list(export.glob("*.gguf"))
    with pytest.raises(SystemExit, match="exists"):
        ecs.main(args)
