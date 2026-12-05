"""Offline tests for external work-root refusal (S7) and manifest tokenizer_dir refusal (S3)."""
from __future__ import annotations

import argparse
import ast
import functools
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
FACTORY = ROOT / "orrery-zero" / "factory"
for _p in (str(ROOT), str(FACTORY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import artifact_paths as ap  # noqa: E402
import fetch_multilang_corpus as fm  # noqa: E402


# --------------------------------------------------------------------------- S7: work-root fallback

def test_default_work_root_refuses_outside_known_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    fake_file = tmp_path / "other" / "repo" / "orrery" / "artifact_paths.py"
    monkeypatch.setattr(ap, "__file__", str(fake_file))
    with pytest.raises(ValueError, match="ORRERY_WORK_ROOT|work root"):
        ap.default_work_root()


@pytest.mark.parametrize(
    "fake_file",
    [
        Path("D:/orrery/orrery/artifact_paths.py") if sys.platform == "win32" else Path("/srv/orrery/orrery/artifact_paths.py"),
        Path("D:/publish-orrery/orrery/artifact_paths.py") if sys.platform == "win32" else Path("/publish-orrery/orrery/artifact_paths.py"),
    ],
)
def test_default_work_root_never_returns_filesystem_or_drive_root(monkeypatch, fake_file):
    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    monkeypatch.setattr(ap, "__file__", str(fake_file))
    with pytest.raises(ValueError, match="root"):
        ap.default_work_root()


def test_default_work_root_refuses_explicit_filesystem_root(monkeypatch):
    fs_root = Path(ROOT.anchor)
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(fs_root))
    with pytest.raises(ValueError, match="root"):
        ap.default_work_root()
    with pytest.raises(ValueError, match="root"):
        ap.default_work_root(fs_root)


def test_default_work_root_accepts_known_layout_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    work = tmp_path / "workspace"
    fake_file = work / "publish-orrery" / "orrery" / "artifact_paths.py"
    monkeypatch.setattr(ap, "__file__", str(fake_file))
    assert ap.default_work_root() == work

    outside = tmp_path / "standalone" / "orrery" / "artifact_paths.py"
    monkeypatch.setattr(ap, "__file__", str(outside))
    explicit = tmp_path / "explicit-work"
    assert ap.default_work_root(explicit) == explicit.absolute()
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(explicit))
    assert ap.default_work_root() == explicit.absolute()


def test_fetch_cli_supports_work_root_flag_and_explicit_dirs_outside_known_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    monkeypatch.setattr(ap, "__file__", str(tmp_path / "standalone" / "orrery" / "artifact_paths.py"))
    with pytest.raises(ValueError, match="ORRERY_WORK_ROOT|work root"):
        fm.parse_args(["--status"])
    explicit_work = tmp_path / "custom_work"
    args_flag = fm.parse_args(["--status", "--work-root", str(explicit_work)])
    assert args_flag.out_dir == explicit_work.absolute() / "orrery-zero" / "corpus_ml" / "raw"
    assert args_flag.tmp_dir == explicit_work.absolute() / "orrery-zero" / "corpus_ml" / "_dl"
    explicit_out = tmp_path / "raw_only"
    explicit_tmp = tmp_path / "tmp_only"
    args_dirs = fm.parse_args([
        "--source", "github-code-clean", "--revision", "a" * 40,
        "--out-dir", str(explicit_out), "--tmp-dir", str(explicit_tmp),
    ])
    assert args_dirs.out_dir == explicit_out and args_dirs.tmp_dir == explicit_tmp


# --------------------------------------------------------------------------- S3: manifest tokenizer_dir

@functools.lru_cache(maxsize=None)
def _load_tokenizer_resolution_helpers():
    """Load real data_pipeline/train_lm helpers directly when torch is installed, else extract from source AST."""
    try:
        from orrery import data_pipeline, train_lm
        return data_pipeline.resolve_manifest_tokenizer_dir, train_lm._resolve_tokenizer_dir, train_lm
    except ModuleNotFoundError:
        dp_src = (ROOT / "orrery" / "data_pipeline.py").read_text(encoding="utf-8")
        dp_tree = ast.parse(dp_src)
        dp_nodes = [
            node for node in dp_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"is_network_or_device_path", "resolve_manifest_tokenizer_dir"}
        ]
        dp_ns: dict[str, Any] = {"Any": Any, "Path": Path, "os": os}
        exec(compile(ast.Module(body=dp_nodes, type_ignores=[]), "data_pipeline.py", "exec"), dp_ns)

        tl_src = (ROOT / "orrery" / "train_lm.py").read_text(encoding="utf-8")
        tl_tree = ast.parse(tl_src)
        tl_nodes = [
            node for node in tl_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_resolve_tokenizer_dir"
        ]
        tl_ns: dict[str, Any] = {
            "argparse": argparse,
            "Path": Path,
            "ROOT": ROOT,
            "load_manifest": lambda p: json.loads(Path(p).read_text(encoding="utf-8")),
            "resolve_manifest_tokenizer_dir": dp_ns["resolve_manifest_tokenizer_dir"],
        }
        exec(compile(ast.Module(body=tl_nodes, type_ignores=[]), "train_lm.py", "exec"), tl_ns)
        return dp_ns["resolve_manifest_tokenizer_dir"], tl_ns["_resolve_tokenizer_dir"], None


@pytest.mark.parametrize("bad_entry", ["../missing_tokenizer", "missing_dir", "", "   ", 123])
def test_explicit_missing_or_invalid_manifest_tokenizer_dir_refuses(tmp_path, bad_entry):
    _, resolve_tok_dir, _ = _load_tokenizer_resolution_helpers()
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"tokenizer_dir": bad_entry}), encoding="utf-8")
    args = argparse.Namespace(tokenizer_dir=None, data_dir=data, out=tmp_path / "out")
    with pytest.raises(ValueError, match="--tokenizer-dir"):
        resolve_tok_dir(args)


def test_absent_manifest_tokenizer_dir_still_falls_back(tmp_path):
    _, resolve_tok_dir, _ = _load_tokenizer_resolution_helpers()
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"format": 2}), encoding="utf-8")
    out = tmp_path / "out"
    args = argparse.Namespace(tokenizer_dir=None, data_dir=data, out=out)
    resolved = resolve_tok_dir(args)
    assert resolved == out / "_tokenizer_cache" or resolved == ROOT / "orrery" / "hf_release" / "_tokenizer_cache"


# --------------------------------------------------------------------------- F24: shared work-root resolver

@pytest.mark.parametrize(
    "nesting",
    [("repository",), ("lanes", "wt"), ("lanes", "deep", "er", "wt")],
    ids=["direct-child", "lanes", "deeper"],
)
def test_resolve_work_root_walks_up_to_publish_orrery(tmp_path, monkeypatch, nesting):
    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    work = tmp_path / "workspace"
    repo = work.joinpath("publish-orrery", *nesting)
    assert ap.resolve_work_root(repo) == work
    assert ap.resolve_work_root(repo, outside=tmp_path / "ignored") == work


def test_resolve_work_root_outside_layout_keeps_old_fallbacks(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    repo = tmp_path / "clone" / "orrery-repo"
    assert ap.resolve_work_root(repo) == repo.parent
    assert ap.resolve_work_root(repo, outside=repo.parent.parent) == repo.parent.parent


def test_resolve_work_root_env_override_valid_and_invalid(tmp_path, monkeypatch):
    repo = tmp_path / "workspace" / "publish-orrery" / "lanes" / "wt"
    data = tmp_path / "data-root"
    data.mkdir()
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(data))
    assert ap.resolve_work_root(repo) == data.absolute()
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="ORRERY_WORK_ROOT"):
        ap.resolve_work_root(repo)
    plain_file = tmp_path / "a-file"
    plain_file.write_text("x", encoding="utf-8")
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(plain_file))
    with pytest.raises(ValueError, match="ORRERY_WORK_ROOT"):
        ap.resolve_work_root(repo)
