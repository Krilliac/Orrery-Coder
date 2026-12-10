"""Offline tests for external work-root refusal (S7) and manifest tokenizer_dir refusal (S3)."""
from __future__ import annotations

import argparse
import ast
import functools
import json
import os
from pathlib import Path
import re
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


def test_work_root_env_rejects_filesystem_root_in_both_resolvers(monkeypatch):
    fs_root = Path(ROOT.anchor)
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(fs_root))
    with pytest.raises(ValueError, match="root"):
        ap.resolve_work_root(ROOT)
    with pytest.raises(ValueError, match="root"):
        ap.default_work_root()


def test_nonexistent_env_work_root_refused_by_resolve_but_accepted_by_default(tmp_path, monkeypatch):
    missing = tmp_path / "not-created-yet"
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(missing))
    with pytest.raises(ValueError, match="existing directory"):
        ap.resolve_work_root(ROOT)
    assert ap.default_work_root() == missing.absolute()  # callers create output folders under it (F19)


_OUTSIDE_SITES = [
    ("orrery/wasi_factory.py", "REPO_ROOT"),
    ("orrery/code_tokenizer.py", "repo_default"),
    ("orrery-zero/factory/split_heldout_by_overlap.py", "REPO_ROOT"),
    ("orrery-zero/factory/train_multilang_tokenizer.py", "REPO_ROOT"),
    ("orrery-zero/factory/build_orrery_zero_corpus.py", "REPO"),
    ("orrery-zero/node1/run_node1_zero_ablation.py", "REPO"),
]


@pytest.mark.parametrize("rel,var", _OUTSIDE_SITES, ids=[s[0] for s in _OUTSIDE_SITES])
def test_site_keeps_two_levels_up_outside_publish_orrery(tmp_path, monkeypatch, rel, var):
    """Each site passes outside=<repo>.parent.parent, so a checkout outside publish-orrery behaves as before."""
    monkeypatch.delenv("ORRERY_WORK_ROOT", raising=False)
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "resolve_work_root"
    ]
    assert len(calls) == 1, f"{rel}: expected exactly one resolve_work_root call"
    call = calls[0]
    assert isinstance(call.args[0], ast.Name) and call.args[0].id == var
    outside = {kw.arg: kw.value for kw in call.keywords}.get("outside")
    assert outside is not None, f"{rel}: outside= missing"
    fake = tmp_path / "standalone" / "clone" / "repo"
    expr = compile(ast.Expression(outside), rel, "eval")
    outside_value = eval(expr, {var: fake})  # noqa: S307 - a literal Path expression from our own source
    assert ap.resolve_work_root(fake, outside=outside_value) == fake.parent.parent


# --------------------------------------------------------------------------- portable_value: paths inside free text

@pytest.mark.parametrize("text,kept", [
    ('Traceback:\n  File "C:\\Users\\me\\AppData\\Local\\Temp\\x\\main.py", line 3\nAssertionError: assert f(1) == 2',
     ["Traceback:", ", line 3\nAssertionError: assert f(1) == 2", "/main.py"]),
    ("C:\\Temp\\orrery_ml_cpp_ab\\main.cpp:3:5: error: expected ';'", [":3:5: error: expected ';'", "/main.cpp"]),
    ("/tmp/orrery_ml_cpp_ab/main.cpp:3:5: error: x", [":3:5: error: x", "/main.cpp"]),
    ("cannot open /var/lib/app/data.json: denied", ["cannot open ", ": denied", "/data.json"]),
    ("see /srv/a/b.txt and /opt/tool/bin/t and /mnt/d/x", ["see ", " and "]),
    ("No such file or directory: '/home/me/proj/reg.json'", ["No such file or directory: '", "/reg.json'"]),
    ("No such file or directory: 'C:\\\\Users\\\\me\\\\reg.json'", ["No such file or directory: '", "/reg.json'"]),
    ('cd "/data/some dir/x" && ls', ['cd "', '" && ls']),
    ("see \\\\server\\share\\dir\\f.txt now", ["see ", " now"]),
])
def test_portable_value_replaces_only_the_path_inside_text(text, kept):
    """Cycle 2 #6: the path segment becomes a label and the message around it (an assertion, a compiler error)
    survives; no absolute local path is left."""
    out = ap.portable_value(text, Path("/nonexistent-root") if os.name != "nt" else Path("Z:/nonexistent-root"))
    assert "redacted" not in out and "<WORK>/external/" in out
    for piece in kept:
        assert piece in out
    for local in ("C:\\", "C:/", "/tmp/", "/var/", "/srv/", "/opt/", "/mnt/", "/home/", "/data/some", "\\\\server",
                  "Users"):
        assert local not in out, (local, out)


def test_portable_value_covers_the_temp_dir_and_home(monkeypatch):
    monkeypatch.setenv("HOME", "/data/users/me")
    monkeypatch.setattr(ap.tempfile, "gettempdir", lambda: "/scratch/tmp-me")
    out = ap.portable_value("failed: /data/users/me/proj/x.py and /scratch/tmp-me/run1/y.log (exit 1)", Path("/w"))
    assert out.startswith("failed: <WORK>/external/") and out.endswith("/y.log (exit 1)")
    assert "/data/users" not in out and "/scratch/" not in out


def test_portable_value_leaves_text_without_local_paths_alone():
    for text in ("x/tmp/y and https://h/tmp/z", "a / b", "echo $HOME", "ratio 3/4", "path.split('.')"):
        assert ap.portable_value(text, Path("/w")) == text
    root = Path("Z:/w") if os.name == "nt" else Path("/w")
    assert ap.portable_value({"p": str(root / "sub" / "f.json")}, root) == {"p": "<WORK>/sub/f.json"}


# Inputs the segment-only redaction alone used to leak (each one fails without the fixes and the backstop): the
# forbidden pieces are the parts of the local path that must not survive.
LEAKY_TEXTS = [
    pytest.param("run failed: C:\\Program Files\\Orrery Tools\\bin\\run.py: exit 1",
                 ["Program Files", "Orrery Tools", "Tools\\bin", "bin\\run"], id="windows-path-with-spaces"),
    pytest.param("loaded file:///C:/Users/me/proj/x.py and file:///tmp/build/y.py",
                 ["file:", "C:/", "Users", "/tmp/"], id="file-url"),
    pytest.param("copy to \\\\fs01\\team share\\proj\\a.py failed", ["fs01", "team share", "share\\proj"], id="unc"),
    pytest.param("open failed: //home/x/proj/a.py (joined twice) at line 3", ["/home/", "home/x"], id="home-mid-line"),
    pytest.param('Traceback (most recent call last):\n  File "/tmp/pytest-7/t/main.py", line 3, in <module>\n'
                 "OSError: cannot read /tmp/orrery run/data.json: denied",
                 ["/tmp/", "orrery run", "run/data.json"], id="tmp-path-in-traceback"),
]


def _absolute_path_left(out: str) -> bool:
    return ap._local_path_left(out) or re.search(r"[A-Za-z]:[\\/]|\\\\|(?<![\w.~<>-])/(?:tmp|home|Users)\b", out) is not None


@pytest.mark.parametrize("text,forbidden", LEAKY_TEXTS)
def test_no_absolute_path_survives_portable_value(text, forbidden):
    """Security review of cycle 2 #6: unquoted Windows paths with spaces, file:// URLs, UNC paths, /home in the middle
    of a line and temp paths in a traceback are replaced (or the string is blanked); no absolute path survives."""
    out = ap.portable_value(text, Path("Z:/nonexistent-root") if os.name == "nt" else Path("/nonexistent-root"))
    assert not _absolute_path_left(out), out
    for piece in forbidden:
        assert piece not in out, (piece, out)


@pytest.mark.parametrize("text,forbidden", LEAKY_TEXTS)
def test_the_backstop_blanks_what_the_segment_redaction_misses(monkeypatch, text, forbidden):
    """Fail closed: with the segment redaction disabled, the old detector still blanks the whole string."""
    monkeypatch.setattr(ap, "redact_embedded_paths", lambda t, root: t)
    assert ap.portable_value(text, Path("/w")) == ap.REDACTED_DIAGNOSTIC


def test_quoted_slash_and_relative_home_paths_are_blanked_as_before():
    for text in ("path.split('/') and '/a'", "cp build/home/me/out.txt failed"):
        assert ap.portable_value(text, Path("/w")) == ap.REDACTED_DIAGNOSTIC
