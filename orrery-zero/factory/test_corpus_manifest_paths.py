"""Offline path-contract checks for the corpus factories and training launcher."""
from __future__ import annotations

import argparse
import json
import posixpath
import stat
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

import build_multilang_shards as shards
import build_pretrain_corpus as pretrain
import corpus_paths
import fetch_multilang_corpus as fetch
from orrery import data_pipeline, train_lm
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir


def test_path_checks_directory_components_before_parent_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "directory"
    original_lstat = Path.lstat

    def fixture_lstat(path):
        if path == directory:
            return SimpleNamespace(st_mode=stat.S_IFLNK)
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", fixture_lstat)
    with pytest.raises(ValueError, match="link or reparse point"):
        corpus_paths.checked_path(Path("directory") / ".." / "corpus.jsonl")


def test_checked_path_preserves_safe_parent_step(tmp_path, monkeypatch):
    directory = tmp_path / "directory"
    directory.mkdir()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(directory)
    path = Path("..") / corpus.name
    assert corpus_paths.checked_path(path) == path
    assert path.read_text(encoding="utf-8") == "{}\n"


@pytest.mark.parametrize("blocked", ["raw/python.jsonl", "split/train/python.jsonl", "split/heldout/python.jsonl",
                                      "split/heldout/heldout_clean.jsonl", "split/split_manifest.json"])
def test_split_honors_path_check(tmp_path, monkeypatch, blocked):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "python.jsonl").write_text('{"text":"def example(): pass", "repo":"example"}\n', encoding="utf-8")
    original = shards.checked_path

    def check(path, *, for_write=False):
        if path == tmp_path / blocked and for_write == blocked.startswith("split/"):
            raise ValueError("path refused by fixture")
        return original(path, for_write=for_write)

    monkeypatch.setattr(shards, "checked_path", check)
    monkeypatch.setattr(corpus_paths, "checked_path", check)
    with pytest.raises(ValueError, match="path refused by fixture"):
        shards.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1)


def test_split_validates_requested_language(tmp_path):
    with pytest.raises(ValueError, match="invalid corpus language key"):
        shards.run_split(raw_dir=tmp_path / "raw", split_dir=tmp_path / "split", langs=[""], workers=1)


def test_multilang_cli_defaults_share_external_corpus(tmp_path, monkeypatch):
    from orrery import artifact_paths

    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    work = tmp_path / "work"
    monkeypatch.setattr(artifact_paths, "__file__", str(work / "publish-orrery" / "orrery" / "artifact_paths.py"))
    fetch_args = fetch.parse_args(["--status"])
    shard_args = shards._parse_args(["--stage", "split"])
    assert fetch_args.out_dir == shard_args.raw_dir
    assert fetch_args.tmp_dir.parent == shard_args.split_dir.parent
    assert fetch_args.out_dir == work / "orrery-zero" / "corpus_ml" / "raw"
    assert not fetch_args.tmp_dir.is_relative_to(shards.REPO_ROOT)


def test_multilang_cli_refuses_inferred_work_root_outside_known_layout(tmp_path, monkeypatch):
    from orrery import artifact_paths

    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    monkeypatch.setattr(artifact_paths, "__file__", str(tmp_path / "standalone" / "orrery" / "artifact_paths.py"))
    with pytest.raises(ValueError, match="ORRERY_WORK_ROOT|work root"):
        fetch.parse_args(["--status"])
    with pytest.raises(ValueError, match="ORRERY_WORK_ROOT|work root"):
        shards._parse_args(["--stage", "split"])
    explicit_work = tmp_path / "explicit"
    assert shards._parse_args(["--stage", "split", "--work-root", str(explicit_work)]).raw_dir == (
        explicit_work.absolute() / "orrery-zero" / "corpus_ml" / "raw"
    )


def test_corpus_work_root_override(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(tmp_path))
    assert fetch.parse_args(["--status"]).out_dir == tmp_path / "orrery-zero" / "corpus_ml" / "raw"
    assert shards._parse_args(["--stage", "split"]).split_dir == tmp_path / "orrery-zero" / "corpus_ml" / "split"


def test_prepare_manifest_tokenizer_path_from_different_cwd(tmp_path, monkeypatch):
    tok = tiny_tokenizer_dir()
    data = tmp_path / "nested" / "data"
    data_pipeline.prepare_shards(
        out_dir=data, tokenizer_dir=tok, skip_tokenizer_docs=0, val_docs=1, train_tokens=20,
        dataset_iter=[{"text": f"A tiny synthetic document with distinct index {i}."} for i in range(5)],
    )
    manifest = data_pipeline.load_manifest(data / "manifest.json")
    assert not Path(manifest["tokenizer_dir"]).is_absolute()
    assert (data / manifest["tokenizer_dir"]).resolve() == tok.resolve()
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(tokenizer_dir=None, data_dir=data, out=tmp_path / "run")
    assert train_lm._resolve_tokenizer_dir(args).resolve() == tok.resolve()


def test_training_refuses_public_tokenizer_label_before_build(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"tokenizer_dir": "<WORK>/external/id/tokenizer"}), encoding="utf-8")

    def unexpected_build(*args, **kwargs):
        pytest.fail("tokenizer build reached despite unresolved manifest label")

    monkeypatch.setattr(train_lm, "build_or_load_tokenizer", unexpected_build)
    with pytest.raises(ValueError, match="--tokenizer-dir"):
        train_lm.main(["--build-tokenizer-only", "--data-dir", str(data), "--out", str(tmp_path / "run")])


def test_training_refuses_missing_relative_manifest_tokenizer_before_build(tmp_path, monkeypatch):
    """S3: an explicit relative tokenizer_dir that does not exist must refuse before tokenizer construction/download."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"tokenizer_dir": "../missing_tokenizer"}), encoding="utf-8")

    def unexpected_build(*args, **kwargs):
        pytest.fail("tokenizer build reached despite missing explicit manifest tokenizer_dir")

    monkeypatch.setattr(train_lm, "build_or_load_tokenizer", unexpected_build)
    with pytest.raises(ValueError, match="--tokenizer-dir"):
        train_lm.main(["--build-tokenizer-only", "--data-dir", str(data), "--out", str(tmp_path / "run")])


def test_training_resolves_legacy_absolute_tokenizer_path(tmp_path, monkeypatch):
    tok = tiny_tokenizer_dir()
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"tokenizer_dir": str(tok)}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(tokenizer_dir=None, data_dir=data, out=tmp_path / "run")
    assert train_lm._resolve_tokenizer_dir(args) == tok


def test_prepare_refuses_cross_volume_tokenizer_before_writing(tmp_path, monkeypatch):
    def incompatible_volumes(*args):
        raise ValueError("fixture: different volumes")

    out = tmp_path / "shards"
    with monkeypatch.context() as patch:
        patch.setattr(data_pipeline.os.path, "relpath", incompatible_volumes)
        with pytest.raises(ValueError, match="same volume"):
            data_pipeline.prepare_shards(out_dir=out, tokenizer_dir=tmp_path / "tokenizer")
    assert not out.exists()


def test_relative_tokenizer_refuses_paths_exposing_account_name(tmp_path):
    with pytest.raises(ValueError, match="account path") as caught:
        data_pipeline.relative_tokenizer_dir(
            tmp_path / "Users" / "another-account" / "tokenizer", tmp_path / "Users" / "local-account" / "shards",
        )
    assert "another-account" not in str(caught.value)


def test_relative_tokenizer_refuses_exposing_posix_root_home(monkeypatch):
    monkeypatch.setattr(data_pipeline, "os", SimpleNamespace(path=posixpath))
    monkeypatch.setattr(data_pipeline, "Path", PurePosixPath)
    home = PurePosixPath("/", "root")
    tokenizer = str(home / "tokenizer")
    with pytest.raises(ValueError, match="account path"):
        data_pipeline.relative_tokenizer_dir(tokenizer, str(PurePosixPath("/", "work", "shards")))
    assert data_pipeline.relative_tokenizer_dir(tokenizer, str(home / "work" / "shards")) == "../../tokenizer"


def test_multilang_runtime_manifest_uses_relative_tokenizer(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [
        {"text": f"def sample_{i}():\n    return {i}", "repo": f"example/repo{i}", "sha1": str(i)}
        for i in range(8)
    ]
    (raw / "python.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    split = tmp_path / "split"
    shards.run_split(raw_dir=raw, split_dir=split, workers=1, heldout_min_bytes=30)
    out = tmp_path / "shards"
    tok = tiny_tokenizer_dir()
    shards.run_shards(split_dir=split, tokenizer_dir=tok, out_dir=out, workers=1, val_tokens=2)
    entry = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["tokenizer_dir"]
    assert not Path(entry).is_absolute()
    assert (out / entry).resolve() == tok.resolve()


def test_pretrain_manifests_rebase_tokenizer_for_subsets(tmp_path, monkeypatch):
    source = tmp_path / "foundation"
    source.mkdir()
    for repo in ("example", "heldout"):
        monkeypatch.setitem(pretrain._LICENSE_BY_REPO, repo, "permissive-retained")

    def document(i, repo):
        text = "\n".join(f"{repo}_{i}_{j} = {i + j}" for j in range(24))
        return {"id": f"{repo}/m{i}.py", "source": repo, "group": f"{repo}/m{i}", "text": text}

    for filename, repo, n in (("train_documents.jsonl", "example", 24), ("dev_documents.jsonl", "heldout", 2)):
        (source / filename).write_text("\n".join(json.dumps(document(i, repo)) for i in range(n)) + "\n", encoding="utf-8")
    tok = tmp_path / "tokenizer"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tiny_tokenizer_dir(), local_files_only=True)
    tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", tokenizer.bos_token_id)],
    )
    tokenizer.save_pretrained(tok)
    out = tmp_path / "shards"
    pretrain.build_pretrain_corpus(
        foundation_dir=source, cpt_dir=None, tokenizer_dir=tok, out_dir=out, manifest_out=out / "receipt.json",
        min_val_tokens=1, split_by="repo", heldout_repos=["heldout"], decontaminate=False, subset_fractions=(0.5,),
    )
    for manifest_path in (out / "manifest.json", out / "subset_0p5" / "manifest.json"):
        entry = json.loads(manifest_path.read_text(encoding="utf-8"))["tokenizer_dir"]
        assert not Path(entry).is_absolute()
        assert (manifest_path.parent / entry).resolve() == tok.resolve()
