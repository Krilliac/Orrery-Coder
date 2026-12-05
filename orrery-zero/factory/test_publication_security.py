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
    paths = set()
    for args in (
        ["diff", "--diff-filter=A", "--name-only", "-z", base],
        ["ls-files", "--others", "--exclude-standard", "-z"],
    ):
        names = subprocess.check_output(["git", *args], cwd=root)
        paths.update(os.fsdecode(name) for name in names.split(b"\0") if name)
    hits = []
    for name in sorted(paths):
        try:
            cloud._check_staging_file(root / name)
        except ValueError:
            hits.append(name)
    return hits


def test_branch_added_files_do_not_embed_home_paths(cloud):
    hits = _private_branch_files(ROOT, "899ddd4", cloud)
    assert not hits, hits


def test_untracked_home_path_uses_the_upload_policy(tmp_path, cloud):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    empty_tree = subprocess.check_output(
        ["git", "hash-object", "-t", "tree", "--stdin"], input=b"", cwd=tmp_path,
    ).decode().strip()
    private = "/".join(("", "root", "synthetic", "notes"))
    (tmp_path / "notes.bin").write_bytes(private.encode("utf-16-le"))
    assert _private_branch_files(tmp_path, empty_tree, cloud) == ["notes.bin"]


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
    source = inspect.getsource(corpus.build_pretrain_corpus)
    scope = vars(corpus).copy()
    exec(compile(source, corpus.__file__, "exec", optimize=2), scope)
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
