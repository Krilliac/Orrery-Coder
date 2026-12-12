"""Snapshot measurements must describe the saved checkpoint's lineage and past."""
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def ext():
    source = Path(__file__).resolve().parents[2] / "orrery-zero/ops/neural_map/extractor.py"
    spec = importlib.util.spec_from_file_location("snapshot_time_extractor", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sync(step, count, run="a", version=1):
    return {"event": "diloco_sync", "step": step, "global_tokens_seen": count, "run_id": run, "version": version}


def evaluation(step, loss, run="a"):
    return {"event": "eval", "step": step, "val_loss": loss, "val_bpb": loss / 2, "run_id": run}


def test_committed_counter_never_uses_a_later_sync_or_extrapolates(ext):
    rows = [sync(29931, 6825443328), sync(29956, 6834356224)]
    got = ext.lookup_step_telemetry(29954, rows, [evaluation(29950, 1.5), evaluation(29960, 1.0)], run_id="a")
    assert got == {"global_tokens": 6825443328, "val_loss": 1.5, "val_bpb": 0.75, "diloco_version": 1}


def test_restart_with_duplicate_steps_stays_in_its_own_lineage(ext):
    rows = [sync(90, 100, "a"), sync(100, 150, "a"), sync(90, 300, "b"), sync(100, 350, "b")]
    vals = [evaluation(90, 1.5, "a"), evaluation(90, 0.8, "b")]
    assert ext.lookup_step_telemetry(95, rows, vals, run_id="a")["global_tokens"] == 100
    assert ext.lookup_step_telemetry(95, rows, vals, run_id="b")["global_tokens"] == 300
    assert ext.lookup_step_telemetry(95, rows, vals)["global_tokens"] is None
    assert ext.lookup_step_telemetry(95, rows, vals, run_id="missing")["val_loss"] is None


def test_only_known_valid_measurements_are_returned(ext):
    rows = [sync(50, 100), sync(80, "guessed"), sync(True, 500), sync(60, -1)]
    got = ext.lookup_step_telemetry(80, rows, [evaluation(70, float("nan")), evaluation(90, 1.0)], run_id="a")
    assert got["global_tokens"] == 100 and got["val_loss"] is None
    assert ext.lookup_step_telemetry(10, rows, [], run_id="a")["global_tokens"] is None
    assert ext.format_snapshot_label(None, 10) == "tokens unknown (s10)"
    assert ext.lookup_step_telemetry(50, [sync(50, 0)], [], run_id="a")["global_tokens"] == 0


def test_unidentified_legacy_series_is_usable_only_when_unambiguous(ext):
    row = sync(20, 500, None)
    assert ext.lookup_step_telemetry(25, [row], [])["global_tokens"] == 500
    assert ext.lookup_step_telemetry(25, [row], [], run_id="a")["global_tokens"] is None


def checkpoint(root, run, step):
    p = root / "runs" / run / f"state.step{step:09d}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.truncate(1_000_000_000)
    os.utime(p, (time.time() - 30, time.time() - 30))
    return p


def test_discovery_keeps_pinned_exports_and_cloud_counts(ext, tmp_path):
    for parent in [tmp_path / "exports" / "stage-9.00B", tmp_path / "cloud_relay/checkpoints/cloud"]:
        (parent / "hf" if "exports" in parent.parts else parent).mkdir(parents=True)
    export = tmp_path / "exports/stage-9.00B"
    (export / "hf/model.safetensors").touch()
    (export / "stage_receipt.json").write_text(json.dumps({"step": 10, "global_tokens": 123, "last_eval": {"val_loss": 0.5}}))
    cloud = tmp_path / "cloud_relay/checkpoints/cloud"
    (cloud / "model.safetensors").touch()
    (cloud / "meta.json").write_text(json.dumps({"id": "cloud", "step": 15, "global_tokens": 456}))
    (tmp_path / "metrics.jsonl").write_text(json.dumps(sync(5, 999)))
    rows = ext.discover_sources(tmp_path)
    assert {r["kind"]: r["global_tokens"] for r in rows} == {"export": 123, "hf_cloud": 456}


def test_discovery_distinguishes_restarted_checkpoint_and_unknown_tokens(ext, tmp_path):
    checkpoint(tmp_path, "a", 100)
    checkpoint(tmp_path, "b", 100)
    checkpoint(tmp_path, "c", 110)
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(x) for x in [sync(90, 150), sync(90, 350, "b"), evaluation(110, 0.5)]))
    rows = ext.discover_sources(tmp_path)
    assert len({r["id"] for r in rows}) == 3
    counts = {r["run_id"]: r["global_tokens"] for r in rows}
    assert counts == {"a": 150, "b": 350, "c": None}
    assert next(r for r in rows if r["run_id"] == "c")["label"] == "tokens unknown (s110)"


def test_rescan_corrects_cached_live_metadata_without_reextracting_weights(ext, tmp_path, monkeypatch):
    import numpy as np
    checkpoint = tmp_path / "state.pt"
    checkpoint.touch()
    snap = tmp_path / "neural_map/snapshots"
    snap.mkdir(parents=True)
    row = {"id": "saved", "label": "wrong future count", "tag": "step-100", "kind": "live_pt",
           "path": checkpoint, "step": 100, "global_tokens": 150, "val_loss": None, "val_bpb": None,
           "diloco_version": 1, "timestamp_utc": "2026-01-01T00:00:00Z", "mtime": 1}
    cached = {**{k: v for k, v in row.items() if k not in ("path", "mtime")}, "global_tokens": 999,
              "val_loss": 0.01, "val_bpb": 0.02, "diloco_version": 3, "circuits": [], "global_stats": {}}
    row["run_id"] = "a"
    (snap / "saved.json").write_text(json.dumps(cached))
    (snap / "saved.bin").write_bytes(b"unchanged weights display")
    monkeypatch.setattr(ext, "discover_sources", lambda run: [row])
    monkeypatch.setattr(ext, "load_or_build_semantic_basis", lambda *a, **kw: np.zeros((3, 3)))
    monkeypatch.setattr(ext, "select_embedding_tokens", lambda *a: [])
    monkeypatch.setattr(ext, "extract_snapshot", lambda *a, **kw: pytest.fail("weights must not be re-read"))
    index = ext.sync_all(tmp_path)
    got = json.loads((snap / "saved.json").read_text())
    assert got["run_id"] == "a"
    assert got["global_tokens"] == index["snapshots"][0]["global_tokens"] == 150
    assert got["val_loss"] is None and got["val_bpb"] is None and got["diloco_version"] == 1
    assert (snap / "saved.bin").read_bytes() == b"unchanged weights display"


def test_rotation_does_not_change_a_restarted_snapshots_id(ext, tmp_path):
    checkpoint(tmp_path, "first", 100)
    checkpoint(tmp_path, "second", 100)
    rows = [sync(90, 150, "first"), {"event": "save", "step": 100, "run_id": "first"},
            sync(90, 350, "second"), {"event": "save", "step": 100, "run_id": "second"}]
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    both = {r["run_id"]: r for r in ext.discover_sources(tmp_path)}
    assert both["first"]["id"] == "pt_step_0000100"
    assert both["second"]["id"] != both["first"]["id"]
    both["first"]["path"].unlink()
    remaining, = ext.discover_sources(tmp_path)
    assert remaining["id"] == both["second"]["id"]
    assert remaining["global_tokens"] == 350


def test_legacy_cache_must_match_the_checkpoint_before_upgrade(ext):
    first = {"step": 100, "timestamp_utc": "2026-12-11T08:00:00Z"}
    repeat = {**first, "run_id": "restart", "timestamp_utc": "2026-12-11T10:00:00Z"}
    assert not ext._matches_saved_run(first, repeat)
    assert not ext._matches_saved_run({**repeat, "run_id": "previous"}, repeat)
    assert ext._matches_saved_run({k: v for k, v in repeat.items() if k != "run_id"}, repeat)


def test_measurement_steps_match_the_selected_records(ext):
    rows = [sync(50, 500), sync(89, 890, "b"), sync(100, 1000)]
    evals = [dict(evaluation(35, 1.5), val_tokens=999), evaluation(79, float("nan")), evaluation(92, 0.7)]
    got = ext.lookup_step_telemetry(90, rows, evals, run_id="a", include_steps=True)
    assert got["sync_step"] == 50 and got["eval_step"] == 35 and got["eval_targets"] == 999
    assert got["val_bpb"] == 0.75 and got["global_tokens"] == 500
    for invalid in (False, -1, 0, "5"):
        got = ext.lookup_step_telemetry(35, rows, [dict(evals[0], val_tokens=invalid)], run_id="a", include_steps=True)
        assert got["eval_step"] == 35 and "eval_targets" not in got and "sync_step" not in got
