"""Linked, hardlinked, reparse-point, outside-root and swapped files must refuse an upload before any network call."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

import pytest

from orrery import hf_pro_stream, push_to_hf, safe_upload
from orrery.tests.test_hf_pro_stream import _make_factory_fixture, _write_minimal_model_release, _write_valid_gguf

REFUSED = "link|reparse|outside|hardlink|identity|changed"


class _RecordingHub:
    """Stands in for huggingface_hub.HfApi; any call at all is recorded."""

    calls: list = []
    uploads: dict = {}
    modes: dict = {}

    def __init__(self, *args, **kwargs):
        pass

    def create_repo(self, **kw):
        type(self).calls.append(("create_repo", kw))

    def list_repo_files(self, **kw):
        return []

    def create_commit(self, **kw):
        type(self).calls.append(("create_commit", kw))
        for op in kw["operations"]:
            src = op.path_or_fileobj
            type(self).uploads[op.path_in_repo] = (src, src if isinstance(src, bytes) else Path(src).read_bytes())
            if not isinstance(src, bytes):
                type(self).modes[op.path_in_repo] = (
                    stat.S_IMODE(os.stat(src).st_mode), stat.S_IMODE(os.stat(Path(src).parent).st_mode)
                )
        return type("Commit", (), {"commit_url": "https://example.invalid/commit/abc"})()


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub

    _RecordingHub.calls = []
    _RecordingHub.uploads = {}
    _RecordingHub.modes = {}
    monkeypatch.setattr(huggingface_hub, "HfApi", _RecordingHub)
    return _RecordingHub


def _make_junction_or_dir_link(link: Path, target: Path) -> None:
    if os.name == "nt":
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
        if proc.returncode != 0:
            pytest.skip(f"directory junctions unavailable: {proc.stdout.strip()} {proc.stderr.strip()}")
    else:
        try:
            os.symlink(target, link, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlinks unavailable: {type(exc).__name__}")


def _make_file_symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link)
    except OSError as exc:
        pytest.skip(f"file symlinks need privileges or Developer Mode here: {type(exc).__name__}")


def _make_hardlink(alias: Path, target: Path) -> None:
    try:
        os.link(target, alias)
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable: {type(exc).__name__}")


class _SwappedStat:
    """The opened file's real stat with a different inode, as if the path was swapped after the check."""

    def __init__(self, real):
        self._real = real

    @property
    def st_ino(self):
        return self._real.st_ino + 1

    def __getattr__(self, name):
        return getattr(self._real, name)


def _publish(data_dir, proof, manifest, *, dry_run=False):
    return hf_pro_stream.publish_factory_dataset_to_hf(
        data_dir, "user/orrery-zero-private", proof_path=proof, manifest_path=manifest, dry_run=dry_run
    )


def _push_model(rel, *extra):
    return push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", *extra])


def _outside(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text('{"outside":true}', encoding="utf-8")
    return outside


# ---------------------------------------------------------------- dataset (hf_pro_stream)


@pytest.mark.parametrize("dry_run", [False, True])
def test_dataset_refuses_hardlink(tmp_path, hub, dry_run):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    secret = _outside(tmp_path) / "secret.json"
    _make_hardlink(data_dir / "leak.json", secret)
    with pytest.raises(ValueError, match="hardlink"):
        _publish(data_dir, proof, manifest, dry_run=dry_run)
    assert hub.calls == []


def test_dataset_refuses_directory_junction(tmp_path, hub):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    _make_junction_or_dir_link(data_dir / "sub", _outside(tmp_path))
    with pytest.raises(ValueError, match=REFUSED):
        _publish(data_dir, proof, manifest)
    assert hub.calls == []


def test_dataset_refuses_file_symlink(tmp_path, hub):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    _make_file_symlink(data_dir / "leak.json", _outside(tmp_path) / "secret.json")
    with pytest.raises(ValueError, match=REFUSED):
        _publish(data_dir, proof, manifest)
    assert hub.calls == []


def test_dataset_refuses_fstat_identity_swap(tmp_path, hub, monkeypatch):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    real_fstat = os.fstat
    # Patched only around the call: pytest's own fstat users never see the fake.
    with monkeypatch.context() as mp:
        mp.setattr(os, "fstat", lambda fd: _SwappedStat(real_fstat(fd)))
        with pytest.raises(ValueError, match="identity|changed"):
            _publish(data_dir, proof, manifest)
    assert hub.calls == []


def test_dataset_upload_sends_verified_snapshot_not_original_path(tmp_path, hub):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    original = data_dir / "train.jsonl"
    expected = original.read_bytes()
    result = _publish(data_dir, proof, manifest)
    assert result["uploaded"] is True
    source, content = hub.uploads["train.jsonl"]
    assert content == expected
    assert Path(source).resolve() != original.resolve()
    assert data_dir.resolve() not in Path(source).resolve().parents
    assert not Path(source).exists()  # the snapshot directory is removed after the commit


# ---------------------------------------------------------------- model release (push_to_hf)


def _release_with_replaced(tmp_path, name="tokenizer.json"):
    rel = _write_minimal_model_release(tmp_path / "rel")
    (rel / name).unlink()
    return rel, _outside(tmp_path) / "secret.json"


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_model_refuses_hardlink(tmp_path, hub, extra):
    rel, secret = _release_with_replaced(tmp_path)
    _make_hardlink(rel / "tokenizer.json", secret)
    with pytest.raises(ValueError, match="hardlink"):
        _push_model(rel, *extra)
    assert hub.calls == []


def test_model_refuses_file_symlink(tmp_path, hub):
    rel, secret = _release_with_replaced(tmp_path)
    _make_file_symlink(rel / "tokenizer.json", secret)
    with pytest.raises(ValueError, match=REFUSED):
        _push_model(rel)
    assert hub.calls == []


def test_model_refuses_release_dir_reached_through_junction(tmp_path, hub):
    real = _write_minimal_model_release(tmp_path / "real_rel")
    linked = tmp_path / "linked_rel"
    _make_junction_or_dir_link(linked, real)
    with pytest.raises(ValueError, match=REFUSED):
        _push_model(linked)
    assert hub.calls == []


def test_model_refuses_fstat_identity_swap(tmp_path, hub, monkeypatch):
    rel = _write_minimal_model_release(tmp_path / "rel")
    real_fstat = os.fstat
    with monkeypatch.context() as mp:
        mp.setattr(os, "fstat", lambda fd: _SwappedStat(real_fstat(fd)))
        with pytest.raises(ValueError, match="identity|changed"):
            _push_model(rel)
    assert hub.calls == []


def test_model_upload_sends_verified_snapshot_not_original_path(tmp_path, hub):
    rel = _write_minimal_model_release(tmp_path / "rel")
    _push_model(rel)
    source, content = hub.uploads["config.json"]
    assert content == (rel / "config.json").read_bytes()
    assert Path(source).resolve() != (rel / "config.json").resolve()
    assert rel.resolve() not in Path(source).resolve().parents


# ---------------------------------------------------------------- shared module


def test_safe_upload_refuses_path_outside_root_and_returns_snapshot(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        safe_upload.check_and_snapshot(outside, root=root)
    with pytest.raises(ValueError, match="outside"):
        safe_upload.snapshot_files({"x": (outside, root)}, None)

    inside = root / "ok.json"
    inside.write_text('{"ok":1}', encoding="utf-8")
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    result = safe_upload.snapshot_files({"ok.json": (inside, root)}, snap_dir)
    assert result["ok.json"].read_bytes() == b'{"ok":1}'
    assert result["ok.json"].parent == snap_dir


def test_iter_contained_files_refuses_linked_directory(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.txt").write_text("a", encoding="utf-8")
    assert [p.name for p in safe_upload.iter_contained_files(root)] == ["a.txt"]
    _make_junction_or_dir_link(root / "linked", _outside(tmp_path))
    with pytest.raises(ValueError, match="link|reparse"):
        list(safe_upload.iter_contained_files(root))


def test_cloud_standalone_fallback_matches_shared_module(tmp_path):
    """orrery_cloud_train ships alone to the remote worker, so it keeps a local copy of the checks."""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "orrery-zero" / "hf_cloud" / "orrery_cloud_train.py"
    spec = importlib.util.spec_from_file_location("cloud_fallback_parity", path)
    cloud = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cloud)

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    inside = root / "ok.json"
    inside.write_text('{"ok":1}', encoding="utf-8")
    alias = root / "alias.json"
    _make_hardlink(alias, outside)

    for impl in (safe_upload.check_and_snapshot, cloud._local_check_and_snapshot):
        with pytest.raises(ValueError) as outside_err:
            impl(outside, root=root)
        with pytest.raises(ValueError) as hard_err:
            impl(alias, root=root)
        assert str(outside_err.value) == "Refusing to stage a file outside its selected root"
        assert str(hard_err.value) == "Refusing to stage a hardlinked file"
        snap = tmp_path / f"snap_{impl.__module__.rsplit('.', 1)[-1]}"
        impl(inside, snap, root=root)
        assert snap.read_bytes() == b'{"ok":1}'


# ---------------------------------------------------------------- --include-gguf


def _push_with_gguf(rel, gguf, *extra):
    return _push_model(rel, "--include-gguf", str(gguf), *extra)


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_gguf_refuses_hardlink(tmp_path, hub, extra):
    rel = _write_minimal_model_release(tmp_path / "rel")
    gguf = _write_valid_gguf(tmp_path / "model.gguf")
    _make_hardlink(tmp_path / "alias.gguf", gguf)
    with pytest.raises(ValueError, match="hardlink"):
        _push_with_gguf(rel, gguf, *extra)
    assert hub.calls == []


def test_gguf_refuses_file_symlink(tmp_path, hub):
    rel = _write_minimal_model_release(tmp_path / "rel")
    real = _write_valid_gguf(tmp_path / "real.gguf")
    link = tmp_path / "link.gguf"
    _make_file_symlink(link, real)
    with pytest.raises(ValueError, match=REFUSED):
        _push_with_gguf(rel, link)
    assert hub.calls == []


def test_gguf_refuses_fstat_identity_swap(tmp_path, hub, monkeypatch):
    rel = _write_minimal_model_release(tmp_path / "rel")
    gguf = _write_valid_gguf(tmp_path / "model.gguf")
    real_fstat = os.fstat
    gguf_ino = gguf.stat().st_ino

    def swap_only_the_gguf(fd):
        real = real_fstat(fd)
        return _SwappedStat(real) if real.st_ino == gguf_ino else real

    # The release files verify normally, so only the gguf check can refuse.
    with monkeypatch.context() as mp:
        mp.setattr(os, "fstat", swap_only_the_gguf)
        with pytest.raises(ValueError, match="identity|changed"):
            _push_with_gguf(rel, gguf)
    assert hub.calls == []


def test_gguf_upload_sends_verified_snapshot_not_original_path(tmp_path, hub):
    rel = _write_minimal_model_release(tmp_path / "rel")
    gguf = _write_valid_gguf(tmp_path / "model.gguf")
    _push_with_gguf(rel, gguf)
    source, content = hub.uploads["model.gguf"]
    assert content == gguf.read_bytes()
    assert Path(source).resolve() != gguf.resolve()
    assert not Path(source).exists()


# ---------------------------------------------------------------- proof and manifest are uploaded as verified


@pytest.mark.parametrize(
    ("hook", "name"),
    [
        ("_verify_decontamination_proof", "DECONTAMINATION-PROOF-ZERO.json"),
        ("_load_factory_manifest", "FACTORY-MANIFEST.json"),
    ],
)
def test_dataset_uploads_the_bytes_that_were_verified(tmp_path, hub, monkeypatch, hook, name):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    target = proof if name.startswith("DECON") else manifest
    verified = target.read_bytes()
    real = getattr(hf_pro_stream, hook)

    def verify_then_swap(*args, **kwargs):
        result = real(*args, **kwargs)
        target.write_text('{"blocked_hits": 0, "swapped": true}', encoding="utf-8")  # swap after the check
        return result

    monkeypatch.setattr(hf_pro_stream, hook, verify_then_swap)
    _publish(data_dir, proof, manifest)
    assert target.read_bytes() != verified  # the swap really happened
    assert hub.uploads[name][1] == verified


# ---------------------------------------------------------------- snapshot location, cleanup and free space


def _tree(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_model_snapshot_is_a_fresh_sibling_and_removed(tmp_path, hub):
    rel = _write_minimal_model_release(tmp_path / "work" / "rel")
    _push_model(rel)
    source, _ = hub.uploads["config.json"]
    assert Path(source).parent.parent == rel.parent
    assert Path(source).parent.name.startswith(".orrery-upload-")
    assert [p.name for p in rel.parent.iterdir()] == ["rel"]


def test_dataset_snapshot_is_a_fresh_sibling_and_removed(tmp_path, hub):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    before = _tree(data_dir.parent)
    _publish(data_dir, proof, manifest)
    source, _ = hub.uploads["train.jsonl"]
    assert Path(source).parent.parent == data_dir.parent
    assert Path(source).parent.name.startswith(".orrery-upload-")
    assert _tree(data_dir.parent) == before


def test_dry_run_writes_nothing(tmp_path, hub):
    rel = _write_minimal_model_release(tmp_path / "work" / "rel")
    before = _tree(tmp_path)
    _push_model(rel, "--dry-run")
    assert _tree(tmp_path) == before
    data_dir, proof, manifest = _make_factory_fixture(tmp_path / "ds", separate_factory_dir=True)
    before = _tree(tmp_path)
    _publish(data_dir, proof, manifest, dry_run=True)
    assert _tree(tmp_path) == before


def test_free_space_shortfall_refuses_before_network_and_cleans_up(tmp_path, hub, monkeypatch):
    import shutil
    from collections import namedtuple

    rel = _write_minimal_model_release(tmp_path / "work" / "rel")
    before = _tree(tmp_path)
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as mp:
        mp.setattr(shutil, "disk_usage", lambda _p: usage(10, 10, 0))
        with pytest.raises(ValueError, match="bytes free"):
            _push_model(rel)
    assert hub.calls == []
    assert _tree(tmp_path) == before


def test_explicit_snapshot_dir_must_be_new_and_is_removed(tmp_path, hub):
    rel = _write_minimal_model_release(tmp_path / "rel")
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        _push_model(rel, "--snapshot-dir", str(existing))
    assert hub.calls == []
    chosen = tmp_path / "chosen"
    _push_model(rel, "--snapshot-dir", str(chosen))
    source, _ = hub.uploads["config.json"]
    assert Path(source).parent == chosen
    assert not chosen.exists()


def test_snapshot_directory_refuses_a_link(tmp_path):
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "linked"
    _make_junction_or_dir_link(link, target)
    with pytest.raises(ValueError, match="already exists or is a link"):
        with safe_upload.snapshot_directory(tmp_path / "rel", link):
            pass
    assert target.exists()


# ---------------------------------------------------------------- B1: a link to the proof or manifest is not the proof


@pytest.mark.parametrize("which", ["proof", "manifest"])
def test_dataset_refuses_symlink_to_proof_or_manifest(tmp_path, hub, which):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    _make_file_symlink(data_dir / "alias.json", proof if which == "proof" else manifest)
    with pytest.raises(ValueError, match=REFUSED):
        _publish(data_dir, proof, manifest)
    assert hub.calls == []


# ---------------------------------------------------------------- S1: private snapshot permissions (POSIX)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_snapshot_dir_and_files_are_owner_only_whatever_the_umask(tmp_path, hub):
    rel = _write_minimal_model_release(tmp_path / "rel")
    old = os.umask(0)
    try:
        _push_model(rel)
    finally:
        os.umask(old)
    file_mode, dir_mode = hub.modes["config.json"]
    assert file_mode == 0o600
    assert dir_mode == 0o700


# ---------------------------------------------------------------- S2: cleanup failure is loud but never masks the error


def test_failed_cleanup_warns_naming_the_path_and_keeps_the_original_error(tmp_path, monkeypatch, caplog):
    import logging

    leftover = []
    with monkeypatch.context() as mp:
        mp.setattr(safe_upload.shutil, "rmtree", lambda *a, **k: None)
        with caplog.at_level(logging.WARNING, logger=safe_upload.__name__):
            with pytest.raises(RuntimeError, match="original"):
                with safe_upload.snapshot_directory(tmp_path / "rel") as snap:
                    leftover.append(snap)
                    raise RuntimeError("original")
    assert leftover[0].exists()
    assert any(str(leftover[0]) in record.getMessage() for record in caplog.records)
    safe_upload.shutil.rmtree(leftover[0])


# ---------------------------------------------------------------- S3: content audits run on the uploaded bytes


_EVIL_CONFIG = '{"auto_map": {"AutoConfig": "someone--else--configuration_orrery.Cfg"}}'


def test_model_audit_runs_on_the_snapshot_not_only_the_original(tmp_path, hub, monkeypatch):
    rel = _write_minimal_model_release(tmp_path / "rel")
    real = push_to_hf.audit_release_json
    state = {"calls": 0}

    def audit_then_swap(directory):
        result = real(directory)
        state["calls"] += 1
        if state["calls"] == 1:
            (rel / "config.json").write_text(_EVIL_CONFIG, encoding="utf-8")  # swap after the first audit
        return result

    monkeypatch.setattr(push_to_hf, "audit_release_json", audit_then_swap)
    with pytest.raises(ValueError, match="remote-code pointers"):
        _push_model(rel, "--skip-card-check")
    assert hub.calls == []


def test_dataset_audit_runs_on_the_snapshot_not_only_the_original(tmp_path, hub, monkeypatch):
    """Swap a JSON file for remote-code pointers AFTER the source audit and the proof binding have passed.

    Only the audit of the snapshot copies (the bytes about to be uploaded) can still see it.
    """
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    meta = data_dir / "meta.json"
    meta.write_text('{"ok": true}', encoding="utf-8")
    proof_obj = json.loads(proof.read_text(encoding="utf-8"))
    proof_obj["files"]["meta.json"] = {"rows": 1, "sha256": hashlib.sha256(meta.read_bytes()).hexdigest(), "blocked_hits": 0}
    proof.write_text(json.dumps(proof_obj), encoding="utf-8")
    real_bind = hf_pro_stream._verify_payload_bound_to_proof
    state = {"bound": 0}

    def bind_then_swap(*args, **kwargs):
        result = real_bind(*args, **kwargs)
        state["bound"] += 1
        meta.write_text(_EVIL_CONFIG, encoding="utf-8")
        return result

    monkeypatch.setattr(hf_pro_stream, "_verify_payload_bound_to_proof", bind_then_swap)
    with pytest.raises(ValueError, match="remote-code pointers"):
        _publish(data_dir, proof, manifest)
    assert state["bound"] == 1
    assert hub.calls == []


# ---------------------------------------------------------------- S5: the standalone cloud file keeps the same refusals


def test_standalone_cloud_file_uses_local_fallback_and_refuses_everything(tmp_path):
    import importlib.util
    import shutil

    standalone = tmp_path / "standalone"
    standalone.mkdir()
    source = Path(__file__).resolve().parents[2] / "orrery-zero" / "hf_cloud" / "orrery_cloud_train.py"
    shutil.copy2(source, standalone / "orrery_cloud_train.py")
    spec = importlib.util.spec_from_file_location("cloud_standalone_copy", standalone / "orrery_cloud_train.py")
    cloud = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cloud)
    assert cloud._find_repo_root(standalone) is None
    cloud._SAFE_UPLOAD_CACHE = None
    cloud.REPO_ROOT = None
    cloud._find_repo_root = lambda start=None: None  # no checkout above a standalone copy
    assert cloud._safe_upload().check_and_snapshot is cloud._local_check_and_snapshot

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.json"
    secret.write_text("{}", encoding="utf-8")

    home = root / "home.json"
    home.write_text("/".join(("", "root", "private_fixture", "log")), encoding="utf-8")
    with pytest.raises(ValueError, match="home path"):
        cloud._check_staging_file(home, root=root)

    _make_hardlink(root / "hard.json", secret)
    with pytest.raises(ValueError, match="hardlink"):
        cloud._check_staging_file(root / "hard.json", root=root)

    _make_file_symlink(root / "sym.json", secret)
    with pytest.raises(ValueError, match=REFUSED):
        cloud._check_staging_file(root / "sym.json", root=root)

    _make_junction_or_dir_link(root / "linkdir", outside)
    with pytest.raises(ValueError, match=REFUSED):
        cloud._check_staging_file(root / "linkdir" / "secret.json", root=root)
    with pytest.raises(ValueError, match=REFUSED):
        list(cloud._local_iter_contained_files(root))

    fine = root / "fine.json"
    fine.write_text("{}", encoding="utf-8")
    real_fstat = os.fstat
    fine_ino = fine.stat().st_ino

    def swap_fine(fd):
        real = real_fstat(fd)
        return _SwappedStat(real) if real.st_ino == fine_ino else real

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "fstat", swap_fine)
        with pytest.raises(ValueError, match="identity|changed"):
            cloud._check_staging_file(fine, root=root)


# ---------------------------------------------------------------- S6: links in never-uploaded directories do not abort the publish


@pytest.mark.parametrize("dirname", [".cache", "tmp_scratch", "__pycache__", "work-1"])
def test_dataset_ignores_a_link_inside_an_always_excluded_directory(tmp_path, hub, dirname):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    _make_junction_or_dir_link(data_dir / dirname, _outside(tmp_path))
    plan = _publish(data_dir, proof, manifest)
    assert plan["uploaded"] is True
    assert not any("secret" in name for name in hub.uploads)
    assert not any("secret" in name for name in plan["files"] + plan["skipped_files"])


# ---------------------------------------------------------------- round 3: companions, privacy, excluded dirs, names

PROOF = "DECONTAMINATION-PROOF-ZERO.json"
MANIFEST = "FACTORY-MANIFEST.json"


def _extended_spelling(target: Path) -> Path:
    resolved = str(target.resolve())
    prefix = chr(92) * 2 + "?" + chr(92)
    return Path(resolved if resolved.startswith(prefix) else prefix + resolved)


@pytest.mark.skipif(os.name != "nt", reason="the extended-length path prefix is Windows-only")
@pytest.mark.parametrize(("hook", "name"), [("_verify_decontamination_proof", PROOF), ("_load_factory_manifest", MANIFEST)])
def test_f1_in_folder_companion_swapped_after_verification_refuses(tmp_path, hub, monkeypatch, hook, name):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)  # proof and manifest live inside data_dir
    target = proof if name == PROOF else manifest
    alias = _extended_spelling(target)
    real = getattr(hf_pro_stream, hook)

    def verify_then_swap(*args, **kwargs):
        result = real(*args, **kwargs)
        target.write_text('{"blocked_hits": 0, "swapped": true}', encoding="utf-8")
        return result

    monkeypatch.setattr(hf_pro_stream, hook, verify_then_swap)
    with pytest.raises(ValueError, match="differs from the verified"):
        _publish(data_dir, alias if name == PROOF else proof, alias if name == MANIFEST else manifest)
    assert hub.calls == []


@pytest.mark.skipif(os.name != "nt", reason="the extended-length path prefix is Windows-only")
@pytest.mark.parametrize("name", [PROOF, MANIFEST])
def test_f1_in_folder_companion_given_by_another_spelling_uploads_the_verified_bytes(tmp_path, hub, name):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    target = proof if name == PROOF else manifest
    verified = target.read_bytes()
    alias = _extended_spelling(target)
    _publish(data_dir, alias if name == PROOF else proof, alias if name == MANIFEST else manifest)
    source, sent = hub.uploads[name]
    assert isinstance(source, bytes) and sent == verified


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("name", [PROOF, MANIFEST])
def test_f2_refuses_a_different_in_folder_file_with_a_canonical_name(tmp_path, hub, name, dry_run):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    (data_dir / name).write_text('{"blocked_hits": 0, "schema": "unverified"}', encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the verified"):
        _publish(data_dir, proof, manifest, dry_run=dry_run)
    assert hub.calls == []


def test_f4_link_nested_under_a_real_excluded_directory_does_not_abort(tmp_path, hub):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    (data_dir / ".venv").mkdir()
    _make_junction_or_dir_link(data_dir / ".venv" / "lib64", _outside(tmp_path))
    plan = _publish(data_dir, proof, manifest)
    assert plan["uploaded"] is True
    assert not any("secret" in n for n in list(hub.uploads) + plan["files"] + plan["skipped_files"])


@pytest.mark.parametrize("bad", ["a:b.json", "a" + chr(92) + "b.json", "../x.json", "/abs.json", "a//b.json", "a/./b.json", "a/", ""])
def test_f5_upload_names_are_validated_without_a_snapshot_dir(tmp_path, bad):
    f = tmp_path / "ok.json"
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe upload name"):
        safe_upload.snapshot_files({bad: (f, tmp_path)}, None)


def test_f2_identical_in_folder_copy_is_uploaded_once_from_the_verified_bytes(tmp_path, hub):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    (data_dir / PROOF).write_bytes(proof.read_bytes())
    plan = _publish(data_dir, proof, manifest)
    assert plan["files"].count(PROOF) == 1
    source, sent = hub.uploads[PROOF]
    assert isinstance(source, bytes) and sent == proof.read_bytes()


def test_f1_in_folder_companions_are_uploaded_as_bytes_never_from_a_path(tmp_path, hub):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    _publish(data_dir, None, None)
    assert isinstance(hub.uploads[PROOF][0], bytes) and isinstance(hub.uploads[MANIFEST][0], bytes)


def _require_inheriting_parent(tmp_path):
    """Several tests below assume a plain new directory inherits its parent's access entries on Windows. A hosted runner's
    temp folder does not hand any down, so a 'loose' directory there looks private and the premise is absent."""
    import subprocess

    probe = tmp_path / "inherit-probe"
    os.mkdir(probe)
    listing = subprocess.run(["icacls", str(probe)], capture_output=True, text=True).stdout
    if "(I)" not in listing:
        pytest.skip("this host's temp folder hands no inherited access entries to new directories (hosted CI runner), so "
                    "the test's premise that a plain mkdir is loose does not hold")


def test_f3_snapshot_directory_must_be_private_or_is_refused_and_removed(tmp_path, monkeypatch):
    if os.name == "nt":
        _require_inheriting_parent(tmp_path)
    # Simulate a runtime whose mkdir ignores the owner-only mode (Windows before Python 3.12.4, or a loose POSIX mode).
    def loose_mkdir(target):
        os.mkdir(target)
        if os.name != "nt":
            os.chmod(target, 0o777)

    monkeypatch.setattr(safe_upload, "_mkdir_owner_only", loose_mkdir)
    chosen = tmp_path / "snap"
    with pytest.raises(ValueError, match="not private|other users"):
        with safe_upload.snapshot_directory(tmp_path / "rel", chosen):
            pytest.fail("the snapshot directory must not be handed out")
    assert not chosen.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows access lists")
def test_f3_snapshot_directory_has_no_inherited_access_entries_on_windows(tmp_path):
    import subprocess

    _require_inheriting_parent(tmp_path)

    parent = tmp_path / "shared"
    os.mkdir(parent)  # a plain directory: it takes its access entries from above and hands them down
    with safe_upload.snapshot_directory(parent / "rel") as snap:
        (snap / "sub").mkdir()
        safe_upload.write_private(snap / "sub" / "f.bin", b"x")
        top = subprocess.run(["icacls", str(snap)], capture_output=True, text=True).stdout.replace(str(snap), "")
        plain = parent / "plain"
        os.mkdir(plain)
        inherited = subprocess.run(["icacls", str(plain)], capture_output=True, text=True).stdout
    assert "(I)" in inherited  # the parent does hand its entries down, so the next line means something
    assert "(I)" not in top


# ---------------------------------------------------------------- final-review items


@pytest.mark.skipif(os.name != "nt", reason="Windows access lists")
def test_relative_snapshot_dir_named_like_the_inherit_marker_is_still_refused(tmp_path, monkeypatch):
    _require_inheriting_parent(tmp_path)
    parent = tmp_path / "shared"
    os.mkdir(parent)  # a plain directory: it hands its access entries down to children
    monkeypatch.chdir(parent)
    monkeypatch.setattr(safe_upload, "_mkdir_owner_only", lambda target: os.mkdir(target))  # inherits
    with pytest.raises(ValueError, match="not private"):
        with safe_upload.snapshot_directory(parent / "rel", Path("I")):
            pytest.fail("the snapshot directory must not be handed out")
    assert not (parent / "I").exists()


def test_dataset_refuses_a_payload_that_grows_between_sizing_and_snapshot(tmp_path, hub, monkeypatch):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path, separate_factory_dir=True)
    train = data_dir / "train.jsonl"
    real_card = hf_pro_stream.build_factory_dataset_card
    state = {"grown": False}

    def card_then_grow(**kwargs):
        card = real_card(**kwargs)  # runs after the file sizes were taken
        if not state["grown"]:
            state["grown"] = True
            with train.open("ab") as handle:
                handle.write(b'{"id": "late"}' + bytes([10]))
        return card

    monkeypatch.setattr(hf_pro_stream, "build_factory_dataset_card", card_then_grow)
    with pytest.raises(ValueError, match="changed size during the publish"):
        _publish(data_dir, proof, manifest)
    assert state["grown"] and hub.calls == []


def test_staged_names_with_alternate_stream_syntax_are_refused(tmp_path):
    import importlib.util
    import shutil

    src = Path(__file__).resolve().parents[2] / "orrery-zero" / "hf_cloud" / "orrery_cloud_train.py"
    root = tmp_path / "root"
    root.mkdir()
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    shutil.copy2(src, standalone / "orrery_cloud_train.py")
    loaded = []
    for label, path in (("repo", src), ("standalone", standalone / "orrery_cloud_train.py")):
        spec = importlib.util.spec_from_file_location(f"cloud_names_{label}", path)
        cloud = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cloud)
        if label == "standalone":
            cloud._find_repo_root = lambda start=None: None
            cloud._SAFE_UPLOAD_CACHE = None
            assert cloud._safe_upload().validate_upload_name is cloud._local_validate_upload_name
        loaded.append(cloud)
    for cloud in loaded:
        for bad in ("tokenizer/tokenizer.json:hidden", "a" + chr(92) + "b", "../x", "/abs", "a//b"):
            with pytest.raises(ValueError, match="unsafe upload name"):
                cloud._checked_files({bad: (root / "tokenizer.json", root)}, None)
        assert cloud._checked_files({"tokenizer/tokenizer.json": (root / "tokenizer.json", root)}, None)
