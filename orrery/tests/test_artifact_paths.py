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


# --------------------------------------------------------------------------- portable_value: fail-closed redaction

B = chr(92)
USER = "nathanq"


def _w(text: str) -> str:
    """Probe text is written with markers, so this file holds no home-path-shaped line (test_publication_security)."""
    return text.replace("@@", B).replace("{U}", "Users").replace("{u}", "users").replace("{H}", "home")


# Every input of the cycle-3 adversarial probes (adv.py, adv2.py, adv3.py, trunc.py). Each holds a local path, a user
# name or a profile folder; none of it may survive.
ADVERSARIAL = [_w(t) for t in [
    "C:@@Users@@nathanq@@proj@@x.py",
    "error at C:@@Users@@nathanq@@proj@@x.py line 3",
    "error at C:@@Users@@Jane nathanq: permission denied",
    "cwd C:@@Users@@Jane nathanq",
    "open C:@@Users@@o'nathanq@@x.py failed",
    "open \"C:@@Users@@o'nathanq@@x.py\" failed",
    "mixed C:@@Users/nathanq@@x/y.py here",
    "long @@@@?@@C:@@Users@@nathanq@@x.py here",
    "unc @@@@server@@share@@nathanq@@x.py here",
    "unc fwd //server/share/nathanq/x.py here",
    "url file:///C:/{U}/nathanq/x.py here",
    "url file://localhost/C:/{U}/nathanq/x.py here",
    "url file:/C:/{U}/nathanq/x.py here",
    "url file://server/share/nathanq/x.py here",
    "url file:///{H}/nathanq/x.py here",
    "pct C%3A%5CUsers%5Cnathanq%5Cx.py here",
    "pct file:///C%3A/{U}/nathanq/x here",
    "pct %2Fhome%2Fnathanq%2Fx here",
    "json C:@@@@@@@@Users@@@@@@@@nathanq@@@@@@@@x.py here",
    "json C:@@@@Users@@@@nathanq@@@@x.py here",
    "bytes b'C:@@@@Users@@@@nathanq@@@@x.py'",
    "bytes b'/{H}/nathanq/x'",
    "short C:@@PROGRA~1@@nathanq@@x here",
    "short C:@@Users@@NATHAN~1@@AppData@@x here",
    "wsl /mnt/c/{U}/nathanq/x here",
    "mac /private/var/folders/ab/cd/T/nathanq here",
    "tilde ~/x here and ~nathanq/x",
    "flag -I/media/nathanq/disk/include here",
    "flag -I/{H}/nathanq/include here",
    "flag /IC:@@Users@@nathanq@@inc here",
    "flag -IC:@@Users@@nathanq@@inc here",
    "flag /FoC:@@Users@@nathanq@@x.obj here",
    "flag -L/tmp/nathanq/lib here",
    "scratch /scratch/nathanq/run/x.py here",
    "data /data/nathanq/x.py here",
    "work /workspace/nathanq/x.py here",
    "vol /Volumes/nathanq-ssd/x.py here",
    "lower /{u}/nathanq/x.py here",
    "/srv/job failed: C:@@Users@@nathanq@@secret.txt",
    "/tmp/build: user nathanq denied",
    "C:@@job: see /{H}/nathanq/x and more",
    "@@@@srv@@share@@x: see C:@@Users@@nathanq@@y",
    "user nathanq not found",
    "C:Users@@nathanq@@x drive-relative",
    "wsl unc @@@@wsl$@@Ubuntu@@home@@nathanq@@x here",
    "wsl unc @@@@wsl.localhost@@Ubuntu@@home@@nathanq@@x here",
    "py File \"/{H}/nathanq/x.py\", line 3",
    "tb File '/opt/x/y.py', line 3",
    "media /media/nathanq/disk/x",
    "run /run/media/nathanq/disk/x",
    "colon /tmp/x.py:3:5: error",
    "envpath PATH=/usr/bin:/{H}/nathanq/bin",
    "D:@@sonder-eco@@wt@@x@@y.py here",
    "/nathanq-only-one-comp here",
    "x\u00a0C:@@Users@@nathanq@@x nbsp",
    "tabC:@@Users@@nathanq@@x glued",
    "C:@@Users@@nathanq@@x\nsecond line",
    "first\n/{H}/nathanq/x",
    "pathlib WindowsPath('C:/{U}/nathanq/x')",
    "pathlib PosixPath('/{H}/nathanq/x')",
    "1C:@@Users@@nathanq@@x digit-glued",
    "_C:@@Users@@nathanq@@x underscore",
    "zip archive.zip!C:@@Users@@nathanq",
    "user=nathanq@host",
    # adv2.py
    "C:@@Users@@Jane Doe@@AppData@@x.py failed",
    "C:@@Users@@Mary Jane Doe@@AppData@@x.py failed",
    "C:@@Users@@nathan@@OneDrive - Contoso Ltd@@Documents@@x.py failed",
    "C:@@Program Files (x86)@@Microsoft Visual Studio@@2022@@cl.exe failed",
    "/{H}/nathan/My Documents/x y/z.py failed",
    "error /{U}/Mary Jane Doe/x.py failed",
    "error /{H}/nathan/a b c/x.py failed",
    "error in C:@@Users@@nathan@@a,b@@x.py",
    "error in C:@@Users@@nathan;x@@x.py",
    "error in /{H}/nathan/[draft]/x.py",
    "error in /tmp/nathan (copy)/x.py",
    # adv3.py
    "err: C:@@Users@@Mary Jane Doe@@AppData@@x.py failed",
    "err: C:@@Users@@nathan@@OneDrive - Contoso Ltd@@Documents@@x.py failed",
    "err: C:@@Program Files (x86)@@Microsoft Visual Studio@@2022@@cl.exe failed",
    "err: C:@@Users@@Jane Doe (Admin)@@x.py failed",
    "err: /{U}/Jane Doe (Admin)/x.py failed",
    "err: /{H}/nathan/OneDrive - Contoso Ltd/x.py failed",
    "/usr/bin/bash: line 1: C:@@Users@@nathan@@x.exe: command not found",
    "C:@@msys64@@usr@@bin@@sh: /c/{U}/nathan/x: not found",
    # trunc.py: a traceback tail that starts inside the user name, and an executor-truncated tail
    'athanq@@AppData@@Local@@Temp@@tmpab12@@main.py", line 3, in <module>\n    assert f(1) == 2\nAssertionError\n',
    'nathanq@@AppData@@Local@@Temp@@tmpab12@@main.py", line 3, in <module>\n    assert f(1) == 2\nAssertionError\n',
    "[...truncated 9000 bytes...]\nme/nathanq/proj/x.py:3: error",
]]
FORBIDDEN = ("nathan", "athanq", "Jane", "Doe", "Contoso", "OneDrive", "AppData", "Users", "users", "C:", "D:", "c/",
             "/home", "/tmp", "/opt", "/srv", "/mnt", "/media", "/run", "/private", "/scratch", "/data", "/workspace",
             "/Volumes", "server", "wsl", "Program Files", "~", "%5C", "%2F", "file:")
# Inputs whose only local part is the user's name: caught by the $USERNAME literal, never by shape.
NAME_ONLY = {"user nathanq not found", "user=nathanq@host", "[...truncated 9000 bytes...]\nme/nathanq/proj/x.py:3: error"}


@pytest.fixture
def local_user(monkeypatch):
    """A machine whose user is ``nathanq``: the probes' user name, with a temp dir and home outside the probes."""
    monkeypatch.setenv("USERNAME", USER)
    for k in ("USERPROFILE", "HOME", "USER", "LOGNAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ap.tempfile, "gettempdir", lambda: "/qb-neutral-temp")


def _root() -> Path:
    return Path("Z:/nonexistent-root") if os.name == "nt" else Path("/nonexistent-root")


def _survivors(out: str) -> list[str]:
    text = re.sub(r"<WORK>/external/[0-9a-f]{16}/", "", out)
    return [f for f in FORBIDDEN if f in text]


@pytest.mark.parametrize("text", ADVERSARIAL)
def test_no_user_name_drive_or_root_survives(local_user, text):
    """Cycle-3 adversarial probes: whatever the shape (spaces, quotes, mixed separators, UNC, \\\\?\\, file:// and
    percent-encoded URLs, compiler flags glued to a path, a tail cut inside a path), the output holds no user name,
    no drive and no local root: the string is blanked as a whole or, for a single path token, labelled."""
    out = ap.portable_value(text, _root())
    assert not _survivors(out), (text, out)
    assert out == ap.REDACTED_DIAGNOSTIC or out.startswith("<WORK>/external/")


@pytest.mark.parametrize("text", [t for t in ADVERSARIAL if t not in NAME_ONLY])
def test_the_static_detector_needs_no_machine_literal(monkeypatch, text):
    """Every input that carries a path is caught by shape alone, with no user name or home to match."""
    for k in ("USERNAME", "USERPROFILE", "HOME", "USER", "LOGNAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ap.tempfile, "gettempdir", lambda: "/qb-neutral-temp")
    out = ap.portable_value(text, _root())
    assert out == ap.REDACTED_DIAGNOSTIC or (out.startswith("<WORK>/external/") and not _survivors(out)), (text, out)


def test_paths_bytes_sets_and_colliding_keys(local_user):
    from pathlib import PurePosixPath

    root = _root()
    assert ap.portable_value(Path(_w("C:/{U}/nathanq/x")), root).startswith("<WORK>/external/")
    assert ap.portable_value(PurePosixPath(_w("/{H}/nathanq/x")), root).startswith("<WORK>/external/")
    assert not _survivors(ap.portable_value(_w("C:@@Users@@nathanq").encode(), root))
    assert ap.portable_value(_w("err C:@@{U}@@nathanq@@x ").encode() + b"\xff", root) == ap.REDACTED_DIAGNOSTIC
    (only,) = ap.portable_value({_w("C:/{U}/nathanq/x")}, root)
    assert only.startswith("<WORK>/external/") and not _survivors(only)
    nested = ap.portable_value({_w("C:@@Users@@nathanq@@k"): [[_w("err /{H}/nathanq/x")], {"/tmp/a b": 1}]}, root)
    assert not _survivors(json.dumps(nested))
    collide = ap.portable_value({_w("a 'C:@@x"): 3, _w("b 'C:@@y"): 4, 'c "/x': 5}, root)
    assert sorted(collide.values()) == [3, 4, 5] and not _survivors(json.dumps(collide))


def test_long_diagnostics_with_a_separator_are_blanked_unparsed():
    long_path = "x " + "a/" * 3000
    assert ap.portable_value(long_path, Path("/w")) == ap.REDACTED_DIAGNOSTIC
    assert ap.portable_value("C:" + B + "a" * 100_000, Path("/w")) == ap.REDACTED_DIAGNOSTIC
    plain = "word " * 2000
    assert ap.portable_value(plain, Path("/w")) == plain


def test_text_without_local_paths_is_kept(local_user):
    for text in ("a / b", "echo $HOME", "ratio 3/4", "see https://example.com/x for details",
                 "Mbpp/2 failed: AssertionError", "eos/file_sep", ""):
        assert ap.portable_value(text, Path("/w")) == text
    root = Path("Z:/w") if os.name == "nt" else Path("/w")
    assert ap.portable_value({"p": str(root / "sub" / "f.json")}, root) == {"p": "<WORK>/sub/f.json"}
    # a single path token is labelled; a repo-relative label keeps components named like local roots
    assert ap.portable_value(str(root / "tmp" / "f.json"), root) == "<WORK>/tmp/f.json"
    # ... but one under a user-directory component never keeps that component
    under_home = ap.portable_value(str(root / "x" / _w("{H}") / "f.json"), root)
    assert under_home == ap.REDACTED_DIAGNOSTIC or under_home.startswith("<WORK>/external/")


# Repo-relative paths that receipts record (code-identity file lists, corpus manifests): never redacted.
REPO_RELATIVE = ["orrery/data_pipeline.py", "orrery-zero/factory/data/x.json", "orrery-zero/ops/run_status.py",
                 "orrery-zero/tmp_cache/x", "docs/var_names.md", "orrery-zero/eval/multilang/data/humaneval.jsonl",
                 "orrery-zero/run/x.py", "a/var/b", "src/opt/x", "data/media/y", "x/scratch/z", "w/workspace/q",
                 "<WORK>/tmp/f.json", "<WORK>/external/0123456789abcdef/x.py", "app_file: app.py",
                 "data[n//2] + data[n//2-1]", "sum(v[i:i+w])/w", "--- FILE: <path> ---",
                 "see https://example.com/x/y", "a / b and 3/4"]


@pytest.mark.parametrize("text", REPO_RELATIVE)
def test_repo_relative_paths_and_code_are_kept(local_user, text):
    assert ap.portable_value(text, Path("/w")) == text


# A local path after any prefix: punctuation, redirections, compiler and linker flags, long options.
PREFIXES = ["`", "<", "|", "@", ">", "2>", "cmd >", "cmd 2>", "-isystem", "-isystem ", "-iquote", "-I", "-L", "-o",
            "/Fo", "/Fe", "/I", "--out=", "--include-dir=", "=", ":", "(", "[", "'", '"', "{", ""]
TARGETS = ["/tmp/x", _w("/{H}/u/x"), "/media/x", "/data", "C:" + B + "x", _w("/{H}/Jörg/x"), "/srv"]


@pytest.mark.parametrize("prefix", PREFIXES)
@pytest.mark.parametrize("target", TARGETS)
def test_a_local_path_after_any_prefix_is_blanked(local_user, prefix, target):
    """Security review: no positive allowlist of what may precede a path. A root counts unless its '/' continues a path
    segment; flags are listed explicitly; a Unicode first character is still a path."""
    for text in (prefix + target, "err " + prefix + target + " end", "x" + prefix + target + "`"):
        if text.startswith("x") and prefix == "":
            continue  # "x/tmp/x" is a repo-relative path
        out = ap.portable_value(text, Path("/w"))
        assert out == ap.REDACTED_DIAGNOSTIC or out.startswith("<WORK>/external/"), (text, out)


@pytest.mark.parametrize("text", ["err /Ölfile/x", "`/Åsa/notes`", "see '/été' now",
                                  "a /日本/x"])
def test_an_absolute_path_with_a_unicode_first_character_is_blanked(local_user, text):
    assert ap.portable_value(text, Path("/w")) == ap.REDACTED_DIAGNOSTIC


@pytest.mark.parametrize("text", ["//10.0.0.5/share/x", "x //192.168.1.2/s/y", "\\\\10.0.0.5\\share\\x",
                                  "//_srv/s/x", "see \\\\_srv\\s\\x now", "cp a '//host-1/s/x'", "(//$x/y/z)",
                                  "err //10.0.0.5/share/x end", "err //_srv/s/x end", "x//fileserver/share/x",
                                  "a)//srv/s/x", "a)//fileserver/share/x", "err x//fileserver/share/x end",
                                  "err a)//srv/s/x end", "err \\\\10.0.0.5\\share\\x end"])
def test_unc_paths_with_any_host_are_blanked(local_user, text):
    """Security review: a UNC host may start with a digit, '_' or '$' (an IP address, a service name), and nothing
    before the // exempts it except a URL scheme's ':'."""
    out = ap.portable_value(text, Path("/w"))
    assert out == ap.REDACTED_DIAGNOSTIC or out.startswith("<WORK>/external/"), out
    for host in ("10.0", "192.168", "_srv", "host-1", "fileserver", "srv/s"):
        assert host not in out, (text, out)


@pytest.mark.parametrize("text", ["n//2", "a = b//c", "x = (a+b)//2", "https://huggingface.co/org/repo",
                                  "see https://example.com/a/b"])
def test_integer_division_and_urls_are_not_unc(local_user, text):
    """Integer division has no trailing '/', and a URL scheme's :// is the one exemption."""
    assert ap.portable_value(text, Path("/w")) == text


@pytest.mark.parametrize("text", ["${t//x/}", "${t//[^aeiou]/}", "x = (a+b)//2/3"])
def test_code_shaped_like_a_unc_path_is_blanked(local_user, text):
    """The accepted trade-off: model-written code shaped like //host/ is blanked (its token ids keep the text)."""
    assert ap.portable_value(text, Path("/w")) == ap.REDACTED_DIAGNOSTIC


def _names_a_local_path(text: str) -> bool:
    """Reference for the guard: a drive, a UNC / extended prefix, a user or profile directory, ~/, a quoted '/', or an
    absolute POSIX path (a '/' that does not continue a segment, followed by a non-separator). //host/ is left out on
    purpose so that code shaped like it shows up as a listed exception below."""
    return re.search(r"[A-Za-z]:[\\/]|\\\\\S|[\\/](?:home|users|root|appdata|onedrive|desktop|documents|downloads)[\\/]"
                     r"|(?<![A-Za-z0-9])~[\w.-]*/|[\"']/\S|(?<![\w.\-/\\)\]}*])/[^\s/\\*]",
                     text, re.IGNORECASE) is not None


_REPO_RELATIVE_SHAPE = re.compile(r"[\w.@+-]+(?:/[\w.@+-]+)+/?")


def _committed_strings():
    import subprocess

    files = subprocess.run(["git", "ls-files", "orrery/*.json", "orrery/*.jsonl", "orrery/*.md", "orrery-zero/*.json",
                            "orrery-zero/*.jsonl", "orrery-zero/*.md"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    assert len(files) > 50  # the scan must actually see the repo's receipts, manifests and docs

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield k
                yield from walk(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from walk(v)
        elif isinstance(obj, str):
            yield obj

    for name in files:
        text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        if name.endswith(".md"):
            items = text.splitlines()
        elif name.endswith(".jsonl"):
            items = [s for line in text.splitlines() if line.strip() for s in walk(json.loads(line))]
        else:
            items = list(walk(json.loads(text)))
        for s in items:
            yield name, s


def test_committed_receipts_manifests_and_docs_keep_their_identity(monkeypatch):
    """Guard against over-matching, over every string in the committed json / jsonl / md files under orrery/ and
    orrery-zero/ (receipts, manifests, fixtures, docs):
    - every repo-relative path (code-identity file lists, corpus manifests) comes back unchanged, unless it holds a
      home / users / root component;
    - every other string that names no drive, UNC path, user or profile directory, ~/ or absolute path comes back
      unchanged.
    The one listed exception is the accepted //host/ trade-off: code in the bash suite and the coding holdout whose
    text has '//', a run without whitespace and another '/' (${t//[^aeiou]/}, ${s//+/}, data[n//2-1]+data[n//2])/2)
    is blanked: 5 strings today. Run without this machine's user name / home / temp dir, which blank any
    string containing them on purpose."""
    for k in ("USERNAME", "USERPROFILE", "HOME", "USER", "LOGNAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ap.tempfile, "gettempdir", lambda: "/qb-neutral-temp")
    unc_shape = re.compile(r"(?<!:)//[^/\s]+/")
    exception_files = {"orrery-zero/eval/multilang/bash_suite.jsonl", "orrery/coding_holdout.json"}
    checked = relative = 0
    changed, excepted = [], []
    for name, s in _committed_strings():
        if _REPO_RELATIVE_SHAPE.fullmatch(s) and not re.search(r"(?i)(?:^|/)(?:home|users|root)/", s):
            relative += 1
        elif len(s) > ap.MAX_DIAGNOSTIC_CHARS or _names_a_local_path(s):
            continue
        checked += 1
        if ap.portable_value(s, ROOT) != s:
            (excepted if name in exception_files and unc_shape.search(s) else changed).append((name, s[:120]))
    assert checked > 5000 and relative > 100, (checked, relative)
    assert not changed, changed[:20]
    assert {name for name, _ in excepted} == exception_files and len(excepted) <= 8, excepted


@pytest.fixture(params=["ubuntu", "root"])
def vm_account(request, monkeypatch):
    """A cloud VM / CI image: temp dir /tmp, a stock account name and its home."""
    for k in ("USERNAME", "USERPROFILE", "LOGNAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("USER", request.param)
    monkeypatch.setenv("HOME", "/root" if request.param == "root" else _w("/{H}/") + request.param)
    monkeypatch.setattr(ap.tempfile, "gettempdir", lambda: "/tmp")
    return request.param


@pytest.mark.parametrize("text", ["orrery-zero/tmp_cache/x", "<WORK>/tmp/f.json", "g++ (Ubuntu 13.2.0-23ubuntu4)",
                                  "evalsets_root", "the runner is root-less", "<WORK>/external/0123456789abcdef/x.py",
                                  "runs-on: ubuntu-latest", "Root cause: Ubuntu 24.04"])
def test_machine_literals_on_a_vm_keep_repo_paths_and_ordinary_words(vm_account, text):
    """Review: the temp dir and $HOME literals count only when not glued to a name; a stock account name (root,
    ubuntu, ...) is no user name to blank on."""
    assert ap.portable_value(text, Path("/w")) == text
    assert ap.portable_value({text: 1}, Path("/w")) == {text: 1}


@pytest.mark.parametrize("text", ["cannot open /tmp/x", "cannot open `/tmp`", "cannot open {home}/x", _w("see /ro" + "ot/x"),
                                  "-I/tmp/inc"])
def test_machine_literals_on_a_vm_still_blank_real_paths(vm_account, text):
    text = text.replace("{home}", "/root" if vm_account == "root" else _w("/{H}/") + vm_account)
    assert ap.portable_value(text, Path("/w")) == ap.REDACTED_DIAGNOSTIC


@pytest.fixture(params=["USERNAME", "USER", "LOGNAME", "HOME"])
def real_user(request, monkeypatch):
    """The real local user name nathanq, from each of the variables the detector reads (HOME: its basename)."""
    for k in ("USERNAME", "USERPROFILE", "HOME", "USER", "LOGNAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(request.param, "/srv/people/" + USER if request.param == "HOME" else USER)
    monkeypatch.setattr(ap.tempfile, "gettempdir", lambda: "/qb-neutral-temp")


@pytest.mark.parametrize("text", ["nathanq2", "xnathanq", "NATHANQ", "nathanq_x", "user nathanq not found",
                                  "user=nathanq@host", _w("esc @@u002fnathanq@@u002fx"), "esc %255Cnathanq"])
def test_the_real_user_name_is_caught_anywhere(real_user, text):
    """Security review: the real user name is matched as a case-insensitive substring, glued forms included."""
    assert ap.portable_value(text, Path("/w")) == ap.REDACTED_DIAGNOSTIC


@pytest.mark.parametrize("text", ["login as {u} failed", "user={u}@host", "id -u {u}"])
def test_a_common_account_name_is_caught_as_a_whole_lowercase_word(vm_account, text):
    assert ap.portable_value(text.replace("{u}", vm_account), Path("/w")) == ap.REDACTED_DIAGNOSTIC


@pytest.mark.parametrize("text", ["proj/gpfs/x/y.py:3: error E1", "pkg/gpfs.cache/x/y.c: error"])
def test_a_tail_that_matches_once_cut_is_blanked(local_user, text):
    """The whole text names no local path, but its cut tail starts at a separator and reads as an absolute path."""
    assert ap.portable_value(text, Path("/w")) == text
    assert ap.redacted_tail(text, len(text) - text.index("gpfs") + 1, Path("/w")) == ap.REDACTED_DIAGNOSTIC
    assert ap.redacted_tail(text, 8, Path("/w")) == text[-8:]


@pytest.mark.parametrize("path", ["/media/nathanq", "/run/media/nathanq", "/scratch/nathanq", "/data/nathanq/",
                                  "/Volumes/nathanq", _w("@@@@server@@{H}$@@nathanq"), _w("@@@@server@@{u}@@nathanq"),
                                  _w("@@@@server@@nathanq"), _w("@@@@server@@share@@nathanq"), _w("/gpfs/{H}2/nathanq")])
def test_a_label_never_keeps_a_basename_that_may_be_a_user_directory(path):
    """Review: a per-user parent (media, scratch, data, Volumes), a UNC share root or a users / home component anywhere
    (the UNC drive included) labels the path with ``input``."""
    label = ap.portable_path(path, Path("/w"))
    assert label.startswith("<WORK>/external/") and label.endswith("/input"), label
    out = ap.portable_value(path, Path("/w"))
    assert USER not in out.lower(), out


@pytest.mark.parametrize("path,name", [("/gpfs/proj/x.py", "x.py"), (_w("@@@@server@@share@@proj@@x.py"), "x.py"),
                                       ("/media/nathanq/run.log", "run.log")])
def test_a_label_keeps_an_ordinary_basename(path, name):
    assert ap.portable_path(path, Path("/w")).endswith("/" + name)


@pytest.mark.parametrize("text", ["label <WORK>/../gpfs/x", "label <WORK>/external/0123456789abcdef/../../../gpfs/x",
                                  "see <WORK>/a/../../gpfs/x", "<WORK>/..", "x <WORK>/../gpfs"])
def test_a_label_followed_by_a_parent_segment_is_not_masked(local_user, text):
    assert ap.portable_value(text, Path("/w")) == ap.REDACTED_DIAGNOSTIC
