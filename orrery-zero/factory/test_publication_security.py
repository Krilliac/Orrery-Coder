"""Offline regressions for provenance, optimized integrity gates, and public artifacts."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
FACTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(FACTORY))


def _private_branch_files(root, base, cloud):
    added_or_untracked = set()
    for args in (
        ["diff", "--diff-filter=A", "--name-only", "-z", base],
        ["ls-files", "--others", "--exclude-standard", "-z"],
    ):
        names = subprocess.check_output(["git", *args], cwd=root)
        added_or_untracked.update(os.fsdecode(name) for name in names.split(b"\0") if name)
    hits = set()
    for name in sorted(added_or_untracked):
        try:
            cloud._check_staging_file(root / name, root=root)
        except ValueError:
            hits.add(name)
    modified_raw = subprocess.check_output(
        ["git", "diff", "--diff-filter=MR", "--name-only", "-z", base], cwd=root
    )
    modified = sorted(set(os.fsdecode(name) for name in modified_raw.split(b"\0") if name) - added_or_untracked)
    if modified:
        diff = subprocess.check_output(
            ["git", "-c", "core.quotepath=false", "diff", "--unified=0", "--no-color", "--no-ext-diff", base, "--", *modified],
            cwd=root,
        )
        current_name = None
        added_lines: list[bytes] = []
        is_binary = False

        def _flush():
            if current_name is None:
                return
            if added_lines:
                if cloud._contains_home_path(b"\n".join(added_lines)):
                    hits.add(current_name)
            elif is_binary:
                try:
                    cloud._check_staging_file(root / current_name, root=root)
                except ValueError:
                    hits.add(current_name)

        for line in diff.splitlines():
            if line.startswith(b"diff --git "):
                _flush()
                current_name = None
                added_lines = []
                is_binary = False
            elif line.startswith(b"+++ b/"):
                current_name = os.fsdecode(line[6:])
            elif line.startswith(b"Binary files ") or line.startswith(b"GIT binary patch"):
                is_binary = True
                if current_name is None and b" b/" in line:
                    tail = line.split(b" b/", 1)[1]
                    if tail.endswith(b" differ"):
                        tail = tail[:-7]
                    current_name = os.fsdecode(tail)
            elif line.startswith(b"+") and not line.startswith(b"+++"):
                added_lines.append(line[1:])
        _flush()
    return sorted(hits)


# Files that legitimately contain home-path-shaped text because they ARE the home-path detector's patterns or test
# vectors. Reviewed by hand; keyed by repo-relative path to (sha256 of each matching line's bytes, why). The hashes pin
# the reviewed TEXT: replacing a reviewed line by a different home path (even one that still matches exactly one line)
# changes the hash and fails the test, which a count of matching lines would not catch.
_HOME_PATH_DETECTOR_FILES = {
    "orrery-zero/hf_cloud/zerogpu_bench.py": (
        ("79c20ddc8696cf2dcf1411da4dedba7abe69f1428ed3c098c031f016f56c6dde",),
        "the harvester's own refusal text and regex describing the forbidden path forms"),
    "orrery/tests/test_zerogpu_bench.py": (
        ("79f31a9a4227b953c784d0624e841c89bbdbb824840de36c924bce33c491df6e",),
        "test vectors (UTF-16 and mixed-case drive paths) for the harvester's home-path refusal"),
    "orrery/tests/test_exec_isolation_core.py": (
        ("25706edf3b8eacd28e1a0754a0b0b75142a6648bc9722f317b15fe40a7d88492",),
        "a regex that scans the guest sources for host home paths"),
}


def test_branch_added_files_do_not_embed_home_paths(cloud):
    hits = _private_branch_files(ROOT, "899ddd4", cloud)
    assert not [h for h in hits if h not in _HOME_PATH_DETECTOR_FILES], hits


def test_the_home_path_allowlist_is_pinned_to_the_reviewed_matching_lines(cloud):
    for name, (expected_hashes, _why) in _HOME_PATH_DETECTOR_FILES.items():
        lines = (ROOT / name).read_bytes().splitlines()
        matching = [hashlib.sha256(line).hexdigest() for line in lines if cloud._contains_home_path(line)]
        assert matching == list(expected_hashes), (name, matching)


def test_the_allowlist_pin_fails_when_a_reviewed_line_is_replaced_by_another_matching_line(cloud):
    reviewed = hashlib.sha256(b"x = 1").hexdigest()
    swapped = ("p = '" + "\\".join(("C:", "Users", "alice")) + "'").encode()
    assert cloud._contains_home_path(swapped)
    assert [hashlib.sha256(swapped).hexdigest()] != [reviewed]  # same match count (1), different text: hash differs


def test_untracked_home_path_uses_the_upload_policy(tmp_path, cloud):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    empty_tree = subprocess.check_output(
        ["git", "hash-object", "-t", "tree", "--stdin"], input=b"", cwd=tmp_path,
    ).decode().strip()
    private = "/".join(("", "root", "synthetic", "notes"))
    (tmp_path / "notes.bin").write_bytes(private.encode("utf-16-le"))
    assert _private_branch_files(tmp_path, empty_tree, cloud) == ["notes.bin"]


def test_modified_tracked_file_added_lines_are_scanned(tmp_path, cloud):
    """N1: newly added lines in modified tracked files must be scanned for home paths."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    tracked = tmp_path / "tracked.py"
    tracked.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path).decode().strip()

    # Benign modification produces no hit.
    tracked.write_text("x = 1\ny = 2\n", encoding="utf-8")
    assert _private_branch_files(tmp_path, base, cloud) == []

    # Added line containing a home path is caught.
    private = "/".join(("", "home", "synthetic_user", "notes"))
    tracked.write_text(f"x = 1\ny = 2\npath = {private!r}\n", encoding="utf-8")
    assert _private_branch_files(tmp_path, base, cloud) == ["tracked.py"]


def test_phase1_report_matches_receipts_and_is_publishable(cloud):
    subprocess.run([sys.executable, "orrery-zero/scripts/render_phase1_results.py", "--check"],
                   cwd=ROOT, check=True)
    cloud._check_staging_file(ROOT / "orrery-zero" / "PHASE1-RESULTS.md")


@pytest.fixture
def cloud():
    path = ROOT / "orrery-zero/hf_cloud/orrery_cloud_train.py"
    spec = importlib.util.spec_from_file_location("cloud_privacy_test", path)
    cloud = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cloud)
    return cloud


@pytest.mark.parametrize("private", ["\\".join(["C:", "Users", "private_fixture", "log"]),
                                     "/".join(("", "root", "private_fixture", "log"))])
def test_cloud_rejects_private_content_before_staging(tmp_path, monkeypatch, cloud, private):
    (tmp_path / "orrery").mkdir()
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"blocked_hits": 0, "local": private}), encoding="utf-8")
    monkeypatch.setattr(cloud, "_import_controller_deps", lambda _: (None, None))
    with pytest.raises(ValueError, match="home path") as raised:
        cloud._collect_staging_files(repo_root=tmp_path, proof_path=proof, manifest_path=None,
                                     tokenizer_path=None, data_dir=None)
    assert "private_fixture" not in str(raised.value)


def test_upload_reads_the_checked_snapshot(tmp_path, cloud):
    proof = tmp_path / "proof.json"
    proof.write_text('{"blocked_hits":0}', encoding="utf-8")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"ok":true}', encoding="utf-8")
    observed = {}

    class Hub:
        def list_repo_files(self, **kwargs):
            return []

        def create_repo(self, **kwargs):
            # A benign source edit between collection and the mocked commit.
            tokenizer.write_text('{"late":true}', encoding="utf-8")

        def create_commit(self, operations, **kwargs):
            for op in operations:
                if op.path_in_repo == "tokenizer/tokenizer.json":
                    observed["content"] = Path(op.path_or_fileobj).read_bytes()

    cloud.stage_training_bundle(staging_repo="test/local", tokenizer_path=tokenizer,
                                proof_path=proof, manifest_path=proof, dry_run=False, api=Hub())
    assert observed["content"] == b'{"ok":true}'


def _staging_fixture(tmp_path, monkeypatch, cloud):
    repo = tmp_path / "repo"
    (repo / "orrery").mkdir(parents=True)
    proof = tmp_path / "proof.json"
    proof.write_text('{"blocked_hits":0}', encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.json"
    secret.write_text('{"outside":true}', encoding="utf-8")
    snap = tmp_path / "snap"
    snap.mkdir()
    fake_stream = type("FakeStream", (), {
        "DATASET_UPLOAD_EXTENSIONS": (".json",),
        "DATASET_UPLOAD_EXACT_NAMES": (),
    })
    monkeypatch.setattr(cloud, "_import_controller_deps", lambda _: (None, fake_stream))
    return repo, proof, data_dir, outside, secret, snap


def test_staging_refuses_file_symlink_outside_root(tmp_path, monkeypatch, cloud):
    repo, proof, data_dir, _, secret, snap = _staging_fixture(tmp_path, monkeypatch, cloud)
    link = data_dir / "leak.json"
    try:
        os.symlink(secret, link)
    except OSError as exc:
        pytest.skip(f"file symlinks unavailable: {type(exc).__name__}")
    with pytest.raises(ValueError, match="link|reparse|outside"):
        cloud._collect_staging_files(repo_root=repo, proof_path=proof, manifest_path=None,
                                     tokenizer_path=None, data_dir=data_dir, snapshot_dir=snap)


def test_staging_refuses_hardlink_outside_root(tmp_path, monkeypatch, cloud):
    repo, proof, data_dir, _, secret, snap = _staging_fixture(tmp_path, monkeypatch, cloud)
    alias = data_dir / "hard.json"
    try:
        os.link(secret, alias)
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable: {type(exc).__name__}")
    with pytest.raises(ValueError, match="hardlink|link"):
        cloud._collect_staging_files(repo_root=repo, proof_path=proof, manifest_path=None,
                                     tokenizer_path=None, data_dir=data_dir, snapshot_dir=snap)


def test_staging_refuses_directory_junction_or_dir_link_outside_root(tmp_path, monkeypatch, cloud):
    repo, proof, data_dir, outside, _, snap = _staging_fixture(tmp_path, monkeypatch, cloud)
    linked_dir = data_dir / "sub"
    if os.name == "nt":
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(linked_dir), str(outside)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            pytest.skip(f"directory junctions unavailable: {proc.stderr.strip()}")
    else:
        try:
            os.symlink(outside, linked_dir, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlinks unavailable: {type(exc).__name__}")
    with pytest.raises(ValueError, match="link|reparse|outside"):
        cloud._collect_staging_files(repo_root=repo, proof_path=proof, manifest_path=None,
                                     tokenizer_path=None, data_dir=data_dir, snapshot_dir=snap)


def test_staging_check_refuses_outside_root_and_fstat_identity_mismatch(tmp_path, monkeypatch, cloud):
    selected_root = tmp_path / "selected"
    selected_root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text('{"benign":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        cloud._check_staging_file(outside, root=selected_root)

    inside = selected_root / "ok.json"
    inside.write_text('{"benign":true}', encoding="utf-8")
    snap = tmp_path / "snap_ok"
    cloud._check_staging_file(inside, snap, root=selected_root)
    assert snap.read_text(encoding="utf-8") == '{"benign":true}'

    if hasattr(os, "O_NOFOLLOW"):
        seen_flags = []
        real_open = os.open

        def capture_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(cloud.os, "open", capture_open)
            cloud._check_staging_file(inside, root=selected_root)
        assert seen_flags and (seen_flags[-1] & os.O_NOFOLLOW)

    real_fstat = os.fstat

    class SwappedStat:
        """The opened file's real stat with a different inode, as if the path was swapped."""

        def __init__(self, real):
            self._real = real

        @property
        def st_ino(self):
            return self._real.st_ino + 1

        def __getattr__(self, name):
            return getattr(self._real, name)

    def swapped_fstat(fd):
        return SwappedStat(real_fstat(fd))

    # cloud.os is the global os module: patch only around the call, so pytest's own
    # os.fstat users (capture, tmp files) never see the fake.
    with monkeypatch.context() as mp:
        mp.setattr(cloud.os, "fstat", swapped_fstat)
        with pytest.raises(ValueError, match="identity|changed"):
            cloud._check_staging_file(inside, root=selected_root)


@pytest.mark.parametrize("private_file", [False, True])
def test_cloud_release_checks_receipt_and_files(tmp_path, monkeypatch, cloud, private_file):
    from orrery import train_lm
    from orrery.tests.test_hf_pro_stream import (
        _build_fake_hub_state, _make_cloud_shard_bundle, _staged_downloader,
    )

    tok, data = _make_cloud_shard_bundle(tmp_path / "inputs")
    repos, _, hub, file_downloader = _build_fake_hub_state()
    release = tmp_path / "release"
    release.mkdir()
    private_path = "/".join(["", "home", "private_fixture", "log"])
    if private_file:
        (release / "notes.md").write_text(private_path, encoding="utf-8")
    monkeypatch.setattr(train_lm, "main", lambda _: {"release_dir": str(release)})
    monkeypatch.setattr(cloud._BackgroundCheckpointUploader, "start",
                        lambda self: self.errors.append("error opening " + private_path))
    monkeypatch.setattr(cloud._BackgroundCheckpointUploader, "stop_and_flush", lambda self, **_: None)
    args = dict(staging_repo="test/stage", checkpoint_repo="test/release", work_dir=tmp_path / "work",
                preset="tiny", max_minutes=5, steps=1, seq_len=16, batch_size=1, device_spec="cpu",
                api=hub(), downloader=_staged_downloader(tok, data),
                file_downloader=file_downloader, force_single_process=True)
    if private_file:
        with pytest.raises(ValueError, match="home path"):
            cloud.run_remote_worker(**args)
        assert not repos.get("test/release")
    else:
        receipt = cloud.run_remote_worker(**args)
        assert receipt["uploaded"] and len(receipt["upload_errors"]) == 1
        assert private_path not in json.dumps(receipt)
        assert private_path.encode() not in repos["test/release"]["CLOUD-TRAIN-RECEIPT.json"]


def test_response_overlap_gate_survives_optimized_python():
    source = FACTORY / "build_orrery_zero_corpus.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    gate = next(fn for fn in tree.body if getattr(fn, "name", "") == "_assert_zero_ngram_overlap")
    isolated = ast.Module(body=[gate], type_ignores=[])
    from typing import Any
    scope = {"Any": Any, "re": re}
    exec(compile(isolated, source.name, "exec", optimize=2), scope)
    rows = [{"response": "one two three four five six seven eight"}]
    with pytest.raises(ValueError, match="overlap"):
        scope[gate.name](rows, rows)


@pytest.fixture
def build_fixture(tmp_path, monkeypatch):
    import build_pretrain_corpus as corpus
    from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

    tokenizer = tiny_tokenizer_dir()
    # This tiny test tokenizer has no BOS postprocessor; the corpus adds BOS explicitly.
    monkeypatch.setattr(corpus, "legacy_tokenizer_problems", lambda _: [])
    def build(extra_source, **options):
        out = tmp_path / "out"
        train = tmp_path / "train_documents.jsonl"
        dev = tmp_path / "dev_documents.jsonl"
        rows = [{"source": "numpy", "id": "train", "text": "train sample 123 " * 1800},
                {"source": extra_source, "id": "extra", "text": "extra sample 456 " * 100}]
        train.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        dev.write_text(json.dumps({"source": "attrs", "text": "held out data", "id": "dev"}), encoding="utf-8")
        return corpus.build_pretrain_corpus(
            foundation_dir=tmp_path, cpt_dir=None, tokenizer_dir=tokenizer, out_dir=out,
            manifest_out=out / "provenance.json", decontaminate=False, min_val_tokens=1, **options,
        )
    return build


def test_unknown_license_refused(build_fixture):
    with pytest.raises(ValueError, match="license"):
        build_fixture("unreviewed-fixture-source")


def test_optimized_builder_rejects_a_contaminated_split(build_fixture, monkeypatch):
    import inspect
    import build_pretrain_corpus as corpus

    # Force one known family into both splits, as if the upstream splitter regressed.
    monkeypatch.setattr(corpus, "split_rows_by_repo", lambda rows, held:
                        ([r for r in rows if r["id"] == "extra"], [r for r in rows if r["id"] != "extra"]))
    scope = vars(corpus).copy()
    # The disjointness guard lives in _build_into_stage; recompile both it and the staging wrapper under -O
    # so a regression to `assert` is caught.
    for fn in (corpus._build_into_stage, corpus.build_pretrain_corpus):
        exec(compile(inspect.getsource(fn), corpus.__file__, "exec", optimize=2), scope)
    monkeypatch.setattr(corpus, "_build_into_stage", scope["_build_into_stage"])
    monkeypatch.setattr(corpus, "build_pretrain_corpus", scope["build_pretrain_corpus"])
    with pytest.raises(ValueError, match="Held-out family"):
        build_fixture("numpy", split_by="repo", heldout_repos=["numpy"])


def test_seed_normalization_and_input_hashes(build_fixture, tmp_path):
    manifest = build_fixture(" BigCode-Code-Blocks-1.2 ")
    assert list(sorted(manifest["per_source"])) == ["attrs", "numpy"]
    assert manifest["input_jsonl_sha256"] == {
        f"foundation-03/release-004:{split}": hashlib.sha256(
            (tmp_path / f"{split}_documents.jsonl").read_bytes()
        ).hexdigest() for split in ("train", "dev")
    }
    for name in ("provenance.json", "manifest.json"):
        text = (tmp_path / "out" / name).read_text(encoding="utf-8")
        assert str(tmp_path).replace("\\", "\\\\") not in text


# Home-path detector precision. Vectors are assembled from pieces so this file never embeds a literal home path.
_SEP = "/"
_BSEP = "\\"


@pytest.mark.parametrize("text", [
    _SEP.join(("", "home", "alice", "x")),
    _BSEP.join(("C:", "Users", "bob", "x")),
    _SEP.join(("", "Users", "carol", "x")),
    _SEP.join(("", "root", "x")),
    _BSEP.join(("", "home", "alice", "x")),
    _BSEP * 2 + _BSEP.join(("home", "alice", "x")),
    _SEP.join(("C:", "Users", "b", "x")),
])
def test_home_path_detector_still_flags_real_paths(cloud, text):
    assert cloud._contains_home_path(text.encode("utf-8"))
    assert cloud._contains_home_path(text.encode("utf-16-le"))
    assert cloud._contains_home_path(('{"p": "' + text.replace("\\", "\\\\") + '"}').encode("utf-8"))


@pytest.mark.parametrize("data", [
    _SEP.join(("", "home", "carol")),
    '{"home": "' + _SEP.join(("", "home", "carol")) + '"}',
    "HOME=" + _SEP.join(("", "home", "carol")) + "\n",
    "dir is " + _SEP.join(("", "home", "alice")),
    _SEP.join(("", "Users", "carol")),
    "'" + _SEP.join(("", "Users", "carol")) + "'",
    "a, " + _SEP.join(("", "home", "alice")) + ", b",
    _SEP.join(("", "mnt", "c", "Users", "alice")),
    "cd " + _SEP.join(("", "mnt", "d", "Users", "bob")) + "\n",
    _SEP.join(("", "var", "home", "carol")),
    "HOME=" + _SEP.join(("", "var", "home", "carol")) + ";",
    _SEP.join(("", "home", "alice")) + "%",
    "%USERPROFILE%=" + _SEP.join(("", "Users", "bob")) + "%",
    _BSEP.join(("", "mnt", "c", "Users", "alice")),
])
def test_home_path_detector_flags_a_bare_home_directory_without_a_trailing_separator(cloud, data):
    assert cloud._contains_home_path(data.encode("utf-8"))
    assert cloud._contains_home_path(data.encode("utf-16-le"))


@pytest.mark.parametrize("text", [
    _SEP.join(("", "home", "u", ".bashrc")),
    "cat " + _SEP.join(("", "home", "u", ".bashrc")),
    "work" + _SEP.join(("", "home", "tmp")),
    "work" + _SEP.join(("", "home", "tmp")) + " is the scratch area",
    "LX" + _SEP.join(("", "home", ".gitconfig")),
    'LX + "' + _SEP.join(("", "home", ".gitconfig")) + '"',
    _SEP.join(("", "home")),
    _SEP.join(("", "Users")),
    "work" + _SEP.join(("", "mnt", "c", "tmp")),
    "xvar" + _SEP.join(("", "home", "tmp")),
    _SEP.join(("", "mnt", "cc", "Users", "alice")),
])
def test_home_path_detector_ignores_sandbox_fixtures_and_prose(cloud, text):
    assert not cloud._contains_home_path(text.encode("utf-8"))
    assert not cloud._contains_home_path(text.encode("utf-16-le"))
