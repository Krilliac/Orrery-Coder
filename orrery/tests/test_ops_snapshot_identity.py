"""CPU tests: a pulled HF cloud snapshot is one bundle bound to one immutable Hub revision.

The Hub is a fake held in memory (no network): a list of commits, each a full file tree. Every read that
does not name a revision is served from the branch head and then MOVES the head to the next commit, which
is the worst case for an importer that reads the pointer and the weights in separate unpinned calls.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
OPS_ROOT = REPO_ROOT / "orrery-zero" / "ops"
BRIDGE_PY = OPS_ROOT / "dashboard" / "hf_cloud_bridge.py"
EXTRACTOR_PY = OPS_ROOT / "neural_map" / "extractor.py"

HANDOFF_STEP = 12600
HANDOFF_TOKENS = 2_224_160_768
TOKENS_PER_STEP = 262_144


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _state_path(step: int) -> str:
    return f"state/step_{step:06d}/training_state.pt"


def _weights(step: int) -> bytes:
    return f"training-state-of-step-{step}".encode() * 8


def _pointer(step: int, *, path: str | None = None, data: bytes | None = None, **extra: Any) -> bytes:
    body = _weights(step) if data is None else data
    doc: dict[str, Any] = {
        "step": step,
        "run_id": "run-test",
        "path": _state_path(step) if path is None else path,
        "sha256": _sha(body),
        "size_bytes": len(body),
        "updated_utc": "2026-01-02T03:04:05+00:00",
    }
    doc.update(extra)
    return json.dumps(doc).encode()


class FakeHub:
    """An in-memory model repo. ``commits`` is a list of (sha, {path: bytes}); the head moves on unpinned reads."""

    def __init__(
        self, commits: list[dict[str, bytes]], *, advance_on_unpinned_read: bool = True, lfs_metadata: bool = True
    ) -> None:
        self.lfs_metadata = lfs_metadata
        self.commits = [(f"{i + 1:040x}", dict(tree)) for i, tree in enumerate(commits)]
        self.head = 0
        self.advance = advance_on_unpinned_read
        self.downloads: list[tuple[str, str | None]] = []
        self.listings: list[str | None] = []

    def sha(self, i: int) -> str:
        return self.commits[i][0]

    def _tree(self, revision: str | None) -> dict[str, bytes]:
        if revision is None:
            tree = self.commits[self.head][1]
            if self.advance and self.head < len(self.commits) - 1:
                self.head += 1
            return tree
        for sha, tree in self.commits:
            if sha == revision:
                return tree
        raise RuntimeError(f"unknown revision {revision}")

    def module(self) -> types.ModuleType:
        hub = self

        class _Api:
            def model_info(self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False, **_kw: Any):
                hub.listings.append(revision)
                if revision is None:
                    sha = hub.commits[hub.head][0]
                    tree = hub._tree(None)
                else:
                    sha, tree = revision, hub._tree(revision)
                siblings = [
                    types.SimpleNamespace(
                        rfilename=name,
                        size=len(data) if files_metadata else None,
                        blob_id=None,
                        lfs=(
                            {"sha256": _sha(data), "size": len(data), "pointer_size": 134}
                            if files_metadata and hub.lfs_metadata
                            else None
                        ),
                    )
                    for name, data in sorted(tree.items())
                ]
                return types.SimpleNamespace(sha=sha, siblings=siblings)

            def list_repo_files(self, repo_id: str, *, revision: str | None = None, repo_type: str | None = None, **_kw: Any):
                hub.listings.append(revision)
                return sorted(hub._tree(revision))

        def _download(
            repo_id: str,
            filename: str,
            *,
            repo_type: str | None = None,
            revision: str | None = None,
            local_dir: str | None = None,
            force_download: bool = False,
            **_kw: Any,
        ) -> str:
            hub.downloads.append((filename, revision))
            tree = hub._tree(revision)
            if filename not in tree:
                raise FileNotFoundError(f"404 {filename}")
            dest = Path(str(local_dir)) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tree[filename])
            return str(dest)

        mod = types.ModuleType("huggingface_hub")
        mod.HfApi = _Api  # type: ignore[attr-defined]
        mod.hf_hub_download = _download  # type: ignore[attr-defined]
        return mod


class Pulled:
    """What the extractor subprocess would have seen: the meta and the bytes of the weight file it names."""

    def __init__(self) -> None:
        self.bundles: list[tuple[dict[str, Any], bytes]] = []
        self.write_snapshot = True  # False: the extractor exits 0 without producing the snapshot


def _make_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hub: FakeHub, tag: str):
    mod = _load_module(f"ops_hf_cloud_bridge_identity_{tag}", BRIDGE_PY)
    bridge = mod.HFCloudBridge(tmp_path, start_poller=False)
    bridge.relay_dir.mkdir(parents=True, exist_ok=True)
    bridge.config_path.write_text(
        json.dumps(
            {
                "checkpoint_repo": "example/fake-ckpt-repo",
                "handoff_step": HANDOFF_STEP,
                "handoff_tokens": HANDOFF_TOKENS,
                "tokens_per_step": TOKENS_PER_STEP,
                "job_id": "job-test",
                "flavor": "test-flavor",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub.module())
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda p: types.SimpleNamespace(total=1 << 40, used=0, free=1 << 40))
    pulled = Pulled()

    def _fake_extractor(cmd, **_kw):
        for meta_p in sorted(bridge.ckpt_dir.glob("*/meta.json")):
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            wf = meta_p.parent / str(meta.get("weight_file") or "model.safetensors")
            pulled.bundles.append((meta, wf.read_bytes() if wf.is_file() else b""))
            if pulled.write_snapshot:
                snap = bridge.run_dir / "neural_map" / "snapshots" / f"{meta['id']}.json"
                snap.parent.mkdir(parents=True, exist_ok=True)
                snap.write_text(json.dumps({"id": meta["id"]}), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="EXTRACTOR_OK", stderr="")

    monkeypatch.setattr(mod, "subprocess", types.SimpleNamespace(run=_fake_extractor))
    return mod, bridge, pulled


def _assert_consistent(meta: dict[str, Any], data: bytes) -> None:
    """The weights the extractor reads are the weights of the step the snapshot is labelled with."""
    cloud_step = int(meta["cloud_step"])
    assert data == _weights(cloud_step), f"snapshot labelled cloud step {cloud_step} holds other weights"
    assert meta["step"] == HANDOFF_STEP + cloud_step
    assert meta["global_tokens"] == HANDOFF_TOKENS + cloud_step * TOKENS_PER_STEP


def test_stale_root_export_is_never_labelled_with_the_pointer_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The root model.safetensors is an export of an older step; latest.json names step 800.
    stale_root = b"export-of-an-older-step" * 4
    hub = FakeHub([
        {"latest.json": _pointer(800), _state_path(800): _weights(800), "model.safetensors": stale_root},
    ])
    _mod, bridge, pulled = _make_bridge(tmp_path, monkeypatch, hub, "stale_root")

    bridge._pull_snapshot_worker(prefer_safetensors=True)

    assert pulled.bundles, bridge._last_snapshot_pull_msg
    meta, data = pulled.bundles[-1]
    assert data != stale_root
    _assert_consistent(meta, data)
    assert meta["weight_sha256"] == _sha(_weights(800))
    assert meta["weight_repo_path"] == _state_path(800)


def test_pointer_moving_between_reads_yields_one_consistent_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Every unpinned read sees a newer commit: step 600 -> 700 -> 800 -> 900. Older states are pruned as it goes and
    # the root export is, at every single commit, exactly the state the pointer names (the best case for the repo).
    hub = FakeHub([
        {"latest.json": _pointer(step), _state_path(step): _weights(step), "model.safetensors": _weights(step)}
        for step in (600, 700, 800, 900)
    ])
    _mod, bridge, pulled = _make_bridge(tmp_path, monkeypatch, hub, "moving")

    bridge._pull_snapshot_worker(prefer_safetensors=True)

    metas = sorted(bridge.ckpt_dir.glob("*/meta.json"))
    if not metas:  # a rejection is an acceptable outcome; a mislabelled bundle is not
        assert not pulled.bundles
        return
    assert len(metas) == 1 and len(pulled.bundles) == 1
    meta, data = pulled.bundles[0]
    _assert_consistent(meta, data)
    # One revision for the whole bundle, and it is recorded.
    revisions = {rev for _name, rev in hub.downloads}
    assert len(revisions) == 1 and None not in revisions, hub.downloads
    assert meta["hub_revision"] in revisions
    assert meta["hub_revision"] == hub.sha(0)  # resolved once, at the first read
    assert meta["cloud_step"] == 600
    assert meta["weight_sha256"] == _sha(data)
    assert meta["identity_status"] == "bound"
    assert bridge.ckpt_dir.joinpath("hf_step_0013200", "meta.json").is_file()


@pytest.mark.parametrize("lfs_metadata", [True, False], ids=["caught-from-the-listing", "caught-after-download"])
def test_weights_that_do_not_match_the_pointer_hash_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lfs_metadata: bool
) -> None:
    # latest.json says the step-800 state has the hash of the real weights, but the file at that path is different.
    hub = FakeHub(
        [{"latest.json": _pointer(800), _state_path(800): b"not-the-bytes-the-pointer-hashed"}],
        lfs_metadata=lfs_metadata,
    )
    _mod, bridge, pulled = _make_bridge(tmp_path, monkeypatch, hub, f"bad_hash_{int(lfs_metadata)}")

    bridge._pull_snapshot_worker(prefer_safetensors=False)

    assert not pulled.bundles
    assert not list(bridge.ckpt_dir.glob("*/meta.json")), "a rejected pull must not leave a labelled snapshot behind"
    assert not [p for p in bridge.ckpt_dir.rglob("training_state.pt")], "the rejected weights must be removed"
    assert "sha256" in str(bridge._last_snapshot_pull_msg)
    assert bridge._last_failed_pull_step == 800
    # With no hash in the listing the file has to be fetched to find out; with one it is never downloaded.
    assert (_state_path(800) in [name for name, _rev in hub.downloads]) is (not lfs_metadata)
    assert not bridge.ckpt_dir.joinpath("_incoming").exists()


def test_root_weights_are_used_only_when_they_are_the_pointer_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    same = _weights(800)
    # (a) the root file has the very hash the pointer records for its state: same artifact, root is allowed.
    hub = FakeHub([{"latest.json": _pointer(800), _state_path(800): same, "model.safetensors": same}])
    _mod, bridge, pulled = _make_bridge(tmp_path / "a", monkeypatch, hub, "root_same")
    bridge._pull_snapshot_worker(prefer_safetensors=True)
    meta, data = pulled.bundles[-1]
    assert meta["weight_repo_path"] == "model.safetensors" and meta["weight_file"] == "model.safetensors"
    _assert_consistent(meta, data)

    # (b) the pointer itself names the root file.
    hub = FakeHub([{"latest.json": _pointer(800, path="model.safetensors"), "model.safetensors": same}])
    _mod, bridge, pulled = _make_bridge(tmp_path / "b", monkeypatch, hub, "root_named")
    bridge._pull_snapshot_worker(prefer_safetensors=True)
    meta, data = pulled.bundles[-1]
    assert meta["weight_repo_path"] == "model.safetensors"
    _assert_consistent(meta, data)

    # (c) an old pointer that names no path: nothing ties the root file to step 800, so the pull is refused.
    legacy = json.dumps({"step": 800, "tokens_seen": 800 * TOKENS_PER_STEP}).encode()
    hub = FakeHub([{"latest.json": legacy, "model.safetensors": same}])
    _mod, bridge, pulled = _make_bridge(tmp_path / "c", monkeypatch, hub, "root_unbound")
    bridge._pull_snapshot_worker(prefer_safetensors=True)
    assert not pulled.bundles and not list(bridge.ckpt_dir.glob("*/meta.json"))
    assert "pointer" in str(bridge._last_snapshot_pull_msg).lower()


def test_pointer_path_must_stay_inside_the_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for i, bad in enumerate(("../outside.pt", "/abs/state.pt", "state\\..\\..\\x.pt", "C:/x.pt", "")):
        hub = FakeHub([{"latest.json": _pointer(800, path=bad), bad: _weights(800)}])
        _mod, bridge, pulled = _make_bridge(tmp_path / f"p{i}", monkeypatch, hub, f"badpath{i}")
        bridge._pull_snapshot_worker(prefer_safetensors=False)
        assert not pulled.bundles, bad
        assert all(name == "latest.json" for name, _rev in hub.downloads), (bad, hub.downloads)


def test_the_live_training_step_never_labels_a_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The pointer carries no step. The live job is at cloud step 950; that number says nothing about the file.
    hub = FakeHub([{"latest.json": json.dumps({"path": _state_path(800)}).encode(), _state_path(800): _weights(800)}])
    _mod, bridge, pulled = _make_bridge(tmp_path, monkeypatch, hub, "no_step")
    bridge._status["cloud_step"] = 950
    bridge._pull_snapshot_worker(prefer_safetensors=False)
    assert not pulled.bundles and not list(bridge.ckpt_dir.glob("*/meta.json"))


def test_snapshot_identity_status_reads_old_metas_without_rewriting_them(tmp_path: Path) -> None:
    pytest.importorskip("safetensors")
    ext = _load_module("ops_neural_map_extractor_identity", EXTRACTOR_PY)

    assert ext.snapshot_identity({"hub_revision": "a" * 40, "weight_sha256": "b" * 64, "step": 13400})["status"] == "bound"
    for partial in (
        {},
        {"step": 13400},
        {"hub_revision": "a" * 40, "step": 13400},
        {"hub_revision": "main", "weight_sha256": "b" * 64, "step": 13400},      # a branch name is not immutable
        {"hub_revision": "a" * 40, "weight_sha256": "b" * 63, "step": 13400},
        {"hub_revision": "a" * 40, "weight_sha256": "b" * 64},
    ):
        got = ext.snapshot_identity(partial)
        assert got["status"] == "incomplete", partial
        assert got["missing"], partial

    run = tmp_path / "run"
    ckpts = run / "cloud_relay" / "checkpoints"
    old_dir, new_dir = ckpts / "hf_step_0013200", ckpts / "hf_step_0013400"
    for d in (old_dir, new_dir):
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"stub")
    old_meta = {"id": "hf_step_0013200", "source": "hf_cloud", "cloud_step": 600, "step": 13200,
                "global_tokens": 2_381_447_168, "weight_file": "model.safetensors"}
    old_text = json.dumps(old_meta, indent=2) + "\n"
    (old_dir / "meta.json").write_text(old_text, encoding="utf-8")
    new_meta = dict(old_meta, id="hf_step_0013400", cloud_step=800, step=13400, global_tokens=2_433_875_968,
                    hub_revision="c" * 40, weight_sha256="d" * 64, weight_repo_path="state/step_000800/training_state.pt")
    (new_dir / "meta.json").write_text(json.dumps(new_meta), encoding="utf-8")

    found = {s["id"]: s for s in ext.discover_sources(run)}
    assert found["hf_step_0013200"]["identity"]["status"] == "incomplete"
    assert set(found["hf_step_0013200"]["identity"]["missing"]) == {"hub_revision", "weight_sha256"}
    assert found["hf_step_0013400"]["identity"] == {
        "status": "bound",
        "hub_revision": "c" * 40,
        "weight_sha256": "d" * 64,
        "weight_repo_path": "state/step_000800/training_state.pt",
        "step": 13400,
        "missing": [],
    }
    assert (old_dir / "meta.json").read_text(encoding="utf-8") == old_text  # never rewritten

    # An already-extracted snapshot JSON of the old format (no identity block) is reported, not patched.
    assert ext.snapshot_identity_of_doc({"kind": "hf_cloud", "step": 13200})["status"] == "incomplete"
    assert ext.snapshot_identity_of_doc({"kind": "hf_cloud", "identity": found["hf_step_0013400"]["identity"]})["status"] == "bound"
    assert ext.snapshot_identity_of_doc({"kind": "export", "step": 1})["status"] == "local"


def test_leftovers_of_a_killed_pull_are_removed_before_the_disk_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub([{"latest.json": _pointer(800), _state_path(800): _weights(800)}])
    mod, bridge, pulled = _make_bridge(tmp_path, monkeypatch, hub, "leftovers")
    # A pull that was killed mid-download, and an extraction that was killed before its state file was removed.
    stale_incoming = bridge.ckpt_dir / "_incoming" / "weights" / "state" / "step_000700" / "training_state.pt"
    stale_incoming.parent.mkdir(parents=True)
    stale_incoming.write_bytes(b"half a download")
    orphan = bridge.ckpt_dir / "hf_step_0013300" / "state" / "step_000700" / "training_state.pt"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"left by a killed extraction")
    (bridge.ckpt_dir / "hf_step_0013300" / "meta.json").write_text(json.dumps({"id": "hf_step_0013300", "cloud_step": 700}), encoding="utf-8")
    kept = bridge.ckpt_dir / "hf_step_0013100" / "model.safetensors"   # a kept export is not a leftover
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"export")

    seen_at_gate: list[bool] = []

    def _gate(_p):
        seen_at_gate.append(stale_incoming.exists() or orphan.exists())
        return types.SimpleNamespace(total=1 << 40, used=0, free=1 << 20)   # nearly full: the pull is skipped

    monkeypatch.setattr(mod.shutil, "disk_usage", _gate)
    bridge._pull_snapshot_worker(prefer_safetensors=False)
    assert seen_at_gate == [False], "the leftovers must be gone before free space is measured"
    assert "free disk" in str(bridge._last_snapshot_pull_msg)
    assert not (bridge.ckpt_dir / "_incoming").exists() and not orphan.exists()
    assert kept.is_file() and (bridge.ckpt_dir / "hf_step_0013300" / "meta.json").is_file()

    # A bridge that starts up (after the first one is gone) finds them too.
    stale_incoming.parent.mkdir(parents=True)
    stale_incoming.write_bytes(b"x")
    orphan.write_bytes(b"x")
    bridge.close()
    successor = mod.HFCloudBridge(tmp_path, start_poller=False)
    assert successor.owns_checkpoints() is True
    assert not (bridge.ckpt_dir / "_incoming").exists() and not orphan.exists() and kept.is_file()
    successor.close()


def test_failed_pulls_back_off_longer_each_time_and_reset_on_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub([{"latest.json": _pointer(800), _state_path(800): b"wrong bytes"}], lfs_metadata=False)
    mod, bridge, pulled = _make_bridge(tmp_path, monkeypatch, hub, "backoff")
    assert [mod.pull_backoff_seconds(n) for n in (1, 2, 3, 4, 5, 6, 50)] == [600, 1200, 2400, 4800, 7200, 7200, 7200]
    assert mod.pull_backoff_seconds(0) == 0

    wall = [1_000_000.0]
    monkeypatch.setattr(mod.time, "time", lambda: wall[0])
    waits = []
    for n in (1, 2, 3):
        bridge._pull_snapshot_worker(prefer_safetensors=False)      # each try downloads the file, then rejects it
        assert bridge._pull_failures == n
        waits.append(bridge._pull_retry_after_ts - wall[0])
        assert bridge.auto_pull_allowed() is False
        assert f"auto-retry in {int(waits[-1] // 60)} min" in bridge._last_snapshot_pull_msg
        wall[0] = bridge._pull_retry_after_ts - 1
        assert bridge.auto_pull_allowed() is False
        wall[0] += 2
        assert bridge.auto_pull_allowed() is True
    assert waits == [600, 1200, 2400]
    assert len([1 for name, _rev in hub.downloads if name == _state_path(800)]) == 3

    hub.commits[0][1][_state_path(800)] = _weights(800)
    bridge._pull_snapshot_worker(prefer_safetensors=False)
    assert pulled.bundles and bridge._pull_failures == 0 and bridge.auto_pull_allowed() is True


def test_a_second_bridge_on_the_same_run_dir_is_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    hub = FakeHub([{"latest.json": _pointer(800), _state_path(800): _weights(800)}])
    mod, first, pulled = _make_bridge(tmp_path, monkeypatch, hub, "lock_first")
    first.ckpt_dir.mkdir(parents=True, exist_ok=True)
    assert first.owns_checkpoints() is True       # takes the lock for its lifetime

    # The first bridge is mid-pull: its staging folder and a training state under extraction are live data.
    incoming = first.ckpt_dir / "_incoming" / "weights" / "state" / "step_000800" / "training_state.pt"
    incoming.parent.mkdir(parents=True)
    incoming.write_bytes(b"being downloaded by the first bridge")
    in_use = first.ckpt_dir / "hf_step_0013400" / "state" / "step_000800" / "training_state.pt"
    in_use.parent.mkdir(parents=True)
    in_use.write_bytes(b"being read by the first bridge's extractor")

    capsys.readouterr()
    second = mod.HFCloudBridge(tmp_path, start_poller=False)      # e.g. a second dashboard on another port
    assert second.owns_checkpoints() is False
    assert incoming.read_bytes() == b"being downloaded by the first bridge" and in_use.is_file()
    assert "read-only" in capsys.readouterr().err

    n_downloads = len(hub.downloads)
    assert second.pull_snapshot_async()["ok"] is False
    second._pull_snapshot_worker(prefer_safetensors=False)
    assert len(hub.downloads) == n_downloads and not pulled.bundles
    assert incoming.is_file() and in_use.is_file()
    assert "another" in str(second._last_snapshot_pull_msg).lower()
    assert second.get_status().get("snapshot_pulls_read_only") is True
    assert second._pull_failures == 0             # being second is not a failed pull

    # Once the first bridge is gone, the second can take over on its next attempt, and only then cleans up.
    first.close()
    second._pull_snapshot_worker(prefer_safetensors=False)
    assert second.owns_checkpoints() is True
    assert pulled.bundles and not (first.ckpt_dir / "_incoming").exists() and not in_use.exists()
    second.close()


def test_extractor_exit_0_without_a_snapshot_is_a_failed_pull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub([{"latest.json": _pointer(800), _state_path(800): _weights(800)}])
    _mod, bridge, pulled = _make_bridge(tmp_path, monkeypatch, hub, "no_snapshot")
    pulled.write_snapshot = False
    bridge._pull_snapshot_worker(prefer_safetensors=False)
    assert pulled.bundles, "the extractor ran"
    assert bridge._last_extracted_cloud_step < 800, "a step with no snapshot must not be recorded as extracted"
    assert bridge._pull_failures == 1 and bridge.auto_pull_allowed() is False
    assert "hf_step_0013400.json" in bridge._last_snapshot_pull_msg and "auto-retry" in bridge._last_snapshot_pull_msg

    pulled.write_snapshot = True
    bridge._pull_snapshot_worker(prefer_safetensors=False)
    assert bridge._last_extracted_cloud_step == 800 and bridge._pull_failures == 0
    assert "Extracted" in bridge._last_snapshot_pull_msg
