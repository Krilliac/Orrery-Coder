"""qb_gcp.py (operator side of the GCP quality baseline): object names, signing and the printed launch command.

Nothing here talks to GCP: signing is a fake runner and ``launch`` prints its command without ``--execute``."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

MOD_PATH = Path(__file__).resolve().parents[2] / "orrery-zero" / "ops" / "gcp" / "qb_gcp.py"
_spec = importlib.util.spec_from_file_location("qb_gcp_under_test", MOD_PATH)
qb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = qb
_spec.loader.exec_module(qb)


def test_single_commit_bundle_keeps_the_exact_tree_and_no_history(tmp_path, monkeypatch):
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@invalid", "GIT_COMMITTER_NAME": "t",
                 "GIT_COMMITTER_EMAIL": "t@invalid"}.items():
        monkeypatch.setenv(k, v)
    src = tmp_path / "src"

    def git(cwd, *args):
        return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()

    git(tmp_path, "init", "-q", str(src))
    (src / "old.txt").write_bytes(b"history\n")
    git(src, "add", "old.txt")
    git(src, "commit", "-q", "-m", "first (must not ship)")
    (src / "run.sh").write_bytes(b"#!/bin/sh\necho hi\n")
    (src / "crlf.txt").write_bytes(b"a\r\nb\r\n")
    git(src, "add", "run.sh", "crlf.txt")
    git(src, "update-index", "--chmod=+x", "run.sh")  # executable in the tree even where the filesystem has no x bit
    git(src, "commit", "-q", "-m", "second")
    before = git(src, "for-each-ref")
    out = tmp_path / "repo.bundle"
    sid = qb.single_commit_bundle(out, "HEAD", repo=src)
    assert sid == git(src, "rev-parse", "HEAD")
    assert git(src, "for-each-ref") == before  # the source repository got no ref
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(out), str(clone))
    assert git(clone, "rev-list", "--count", "HEAD") == "1"
    assert git(clone, "log", "-1", "--format=%s %P") == f"qb source {sid}"  # parentless, names the source
    assert git(clone, "rev-parse", "HEAD^{tree}") == git(src, "rev-parse", "HEAD^{tree}")
    assert "100755" in git(clone, "ls-tree", "HEAD", "run.sh")


def test_part_and_output_names():
    assert qb.part_names(["a", "b"]) == ["repo.bundle", "common.tar", "ckpt-a.tar", "ckpt-b.tar"]
    names = qb.output_names(["a", "b"], ["a"], "quick")
    assert {"vm.log", "DONE", "FAILED", "quick.a.out.tgz", "quick.b.status", "full.a.log", "undertrained.b.json"} <= set(names)
    assert not any(n.startswith("full.b") for n in names)
    assert not any(n.startswith("quick.") for n in qb.output_names(["a"], ["a"], "full"))
    assert len(names) == len(set(names))


def test_sign_urls_maps_resources_and_enforces_limits():
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        rows = [{"resource": u, "signed_url": "https://signed/" + u.split("/")[-1]} for u in cmd[3:5]]
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(rows), stderr="")

    got = qb.sign_urls(["gs://b/r/x", "gs://b/r/y"], "PUT", 3600, "sa@example.iam", "us-central1",
                       headers=dict(qb.SIGNED_HEADERS), runner=runner)
    assert got == {"gs://b/r/x": "https://signed/x", "gs://b/r/y": "https://signed/y"}
    assert "--http-verb=PUT" in calls[0] and "--impersonate-service-account=sa@example.iam" in calls[0]
    assert "--region=us-central1" in calls[0] and "--headers=x-goog-resumable=start,x-goog-if-generation-match=0" in calls[0]
    with pytest.raises(SystemExit, match="cmd.exe-safe"):  # a comma or caret would need gcloud's ^:^ escape, which cmd eats
        qb.sign_urls(["gs://b/r/x"], "PUT", 60, "sa@example.iam", "us-central1", headers={"x-goog-content-length-range": "0,5"},
                     runner=runner)
    with pytest.raises(SystemExit, match="12 h"):
        qb.sign_urls(["gs://b/r/x"], "GET", 13 * 3600, "sa@example.iam", "us-central1", runner=runner)

    def denied(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="PERMISSION_DENIED")

    with pytest.raises(SystemExit, match="PERMISSION_DENIED"):  # gcloud's own stderr is shown
        qb.sign_urls(["gs://b/r/x"], "GET", 60, "sa@example.iam", "us-central1", runner=denied)


def test_launch_prints_credential_free_command(tmp_path, monkeypatch, capsys):
    labels = ["ck-a", "ck-b"]
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({n: "0" * 64 for n in qb.part_names(labels)}), encoding="utf-8")

    seen = {}

    def fake_sign(urls, verb, duration, signer, region, headers=None, runner=None):
        seen[verb] = (duration, region, headers, urls[0])
        return {u: f"https://signed.example/{verb}/" + u.split("/")[-1] for u in urls}

    monkeypatch.setattr(qb, "sign_urls", fake_sign)
    monkeypatch.setattr(qb, "bucket_region", lambda b: "us-central1")
    monkeypatch.setattr(qb, "out_prefix_has_objects", lambda base: False)
    rc = qb.main(["launch", "--bucket", "bkt", "--run", "run1", "--bundle-dir", str(tmp_path), "--project", "proj-123",
                  "--instance", "qb-1", "--signer", "qb-signer@proj-123.iam.gserviceaccount.com", "--checkpoints", *labels, "--full-checkpoints", "ck-b"])
    assert rc == 0
    cmd = capsys.readouterr().out
    assert "--no-service-account" in cmd and "--no-scopes" in cmd and "--max-run-duration=41h" in cmd
    assert "enable-oslogin=FALSE" in cmd and "startup-script=" in cmd
    meta = next(p for p in tmp_path.iterdir() if p.is_dir())
    put = json.loads((meta / "qb-put-urls.txt").read_text(encoding="utf-8"))
    assert "full.ck-b.out.tgz" in put and "full.ck-a.out.tgz" not in put
    assert all(u.startswith("https://signed.example/POST/") for u in put.values())
    assert seen["POST"][0] == 2 * 3600 and seen["GET"][0] == 2 * 3600  # short-lived by default
    assert seen["POST"][3].startswith("gs://bkt/qb/run1/out/")
    assert seen["POST"][2]["x-goog-resumable"] == "start" and seen["POST"][2]["x-goog-if-generation-match"] == "0"
    assert seen["POST"][2] == qb.SIGNED_HEADERS and seen["GET"][2] is None  # no length range: GCS ignores it on POST
    assert "progress.00.txt" in put and "vm.log" in put
    assert (meta / "qb-checkpoints.txt").read_text(encoding="utf-8") == "ck-a ck-b"
    assert (meta / "qb-label-mb.txt").read_text(encoding="utf-8") == "4096"
    # the operator is told how to drop the URLs from the metadata once the VM has opened its sessions
    assert "gcloud storage ls gs://bkt/qb/run1/out/progress.00.txt" in cmd
    assert "remove-metadata qb-1 --keys=qb-get-urls,qb-put-urls --zone=us-central1-a --project=proj-123" in cmd


def test_launch_refuses_a_checkpoint_missing_from_the_bundle(tmp_path):
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({"repo.bundle": "0", "common.tar": "0"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="ckpt-x.tar"):
        qb.main(["launch", "--bucket", "bkt", "--run", "r", "--bundle-dir", str(tmp_path), "--project", "proj-123",
                 "--instance", "qb-1", "--signer", "qb-signer@proj-123.iam.gserviceaccount.com", "--checkpoints", "x"])


@pytest.mark.parametrize("bad", ["a/b", "../x", "x..y/z", "", ".x", "a b"])
def test_run_and_label_names_are_validated(bad, tmp_path):
    with pytest.raises(SystemExit):
        qb.run_base("bkt", bad)
    (tmp_path / "bundle.sha256.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        qb.main(["launch", "--bucket", "bkt", "--run", "ok", "--bundle-dir", str(tmp_path), "--project", "proj-123", "--instance", "qb-1",
                 "--signer", "qb-signer@proj-123.iam.gserviceaccount.com", "--checkpoints", bad])


def test_launch_refuses_a_used_out_prefix_and_bad_hours(tmp_path, monkeypatch):
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({n: "0" for n in qb.part_names(["a"])}), encoding="utf-8")
    base = ["launch", "--bucket", "bkt", "--run", "r", "--bundle-dir", str(tmp_path), "--project", "proj-123", "--instance", "qb-1",
            "--signer", "qb-signer@proj-123.iam.gserviceaccount.com", "--checkpoints", "a"]
    monkeypatch.setattr(qb, "out_prefix_has_objects", lambda b: True)
    with pytest.raises(SystemExit, match="already holds objects"):
        qb.main(base)
    with pytest.raises(SystemExit, match="url-hours"):
        qb.main(base + ["--url-hours", "13"])
    with pytest.raises(SystemExit, match="label-mb"):  # the label file systems must fit on the disk
        qb.main(base + ["--label-mb", "40000"])
    with pytest.raises(SystemExit, match="label-mb"):
        qb.main(base + ["--label-mb", "16"])


def _bundle_dir(d: Path, labels=("a",)) -> list[Path]:
    names = qb.part_names(list(labels))
    for n in names:
        (d / n).write_bytes(b"x")
    (d / "bundle.sha256.json").write_text(json.dumps({n: "0" * 64 for n in names}), encoding="utf-8")
    return [d / n for n in [*names, "bundle.sha256.json"]]


def test_upload_and_fetch_print_commands_under_the_qb_prefix(tmp_path, capsys, monkeypatch):
    listed = []
    monkeypatch.setattr(qb, "prefix_has_objects", lambda prefix: listed.append(prefix) or False)
    _bundle_dir(tmp_path)
    (tmp_path / ".hidden").write_bytes(b"x")
    (tmp_path / "stray.txt").write_bytes(b"x")
    (tmp_path / "launch-qb-1-x").mkdir()
    (tmp_path / "launch-qb-1-x" / "qb-put-urls.txt").write_text("{}")
    assert qb.main(["upload", "--bucket", "bkt", "--run", "r1", "--bundle-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "gs://bkt/qb/r1/bundle/" in out and "--no-clobber" in out and ".hidden" not in out
    assert "stray.txt" not in out and "qb-put-urls" not in out and "ckpt-a.tar" in out
    assert listed == ["gs://bkt/qb/r1/"]  # the whole run prefix must be empty before the first upload
    assert qb.main(["fetch", "--bucket", "bkt", "--run", "r1", "--dest", str(tmp_path / "d"), "--instance", "qb-1",
                    "--zone", "us-central1-a", "--project", "proj-123"]) == 0
    out = capsys.readouterr().out
    assert "gs://bkt/qb/r1/out/*" in out and "NOT deleted" in out
    assert "compute instances delete qb-1 --zone us-central1-a --project proj-123" in out
    assert not (tmp_path / "d").exists()  # printing creates nothing


def test_prefix_listing_fails_closed():
    def runner(rc, out="", err=""):
        return lambda cmd, **kw: subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)

    assert qb.prefix_has_objects("gs://b/qb/r/", runner(0, "gs://b/qb/r/bundle/\n")) is True
    assert qb.prefix_has_objects("gs://b/qb/r/", runner(1, err="ERROR: (gcloud.storage.ls) One or more URLs matched no objects.")) is False
    with pytest.raises(SystemExit, match="PERMISSION_DENIED"):  # an auth error is not "empty"
        qb.prefix_has_objects("gs://b/qb/r/", runner(1, err="ERROR: 403 PERMISSION_DENIED"))
    assert qb.out_prefix_has_objects("gs://b/qb/r", runner(0, "gs://b/qb/r/out/DONE\n")) is True


def test_upload_refuses_a_used_prefix_and_executes_cp(tmp_path, monkeypatch, capsys):
    files = _bundle_dir(tmp_path)
    (tmp_path / "extra.bin").write_bytes(b"x")
    monkeypatch.setattr(qb, "prefix_has_objects", lambda prefix: True)
    with pytest.raises(SystemExit, match="already holds objects"):
        qb.main(["upload", "--bucket", "bkt", "--run", "r1", "--bundle-dir", str(tmp_path), "--execute"])
    monkeypatch.setattr(qb, "prefix_has_objects", lambda prefix: False)
    ran = []
    monkeypatch.setattr(qb.subprocess, "run", lambda cmd, **kw: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    assert qb.main(["upload", "--bucket", "bkt", "--run", "r1", "--bundle-dir", str(tmp_path), "--execute"]) == 0
    assert ran == [[qb.GCLOUD, "storage", "cp", "--no-clobber", *map(str, files), "gs://bkt/qb/r1/bundle/"]]


def test_upload_refuses_an_incomplete_or_inconsistent_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(qb, "prefix_has_objects", lambda prefix: False)
    files = _bundle_dir(tmp_path, ("a", "b"))
    files[2].unlink()  # ckpt-a.tar
    with pytest.raises(SystemExit, match="missing bundle files"):
        qb.main(["upload", "--bucket", "bkt", "--run", "r1", "--bundle-dir", str(tmp_path)])
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({"repo.bundle": "0", "x.tar": "0"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="bundle.sha256.json names"):
        qb.main(["upload", "--bucket", "bkt", "--run", "r1", "--bundle-dir", str(tmp_path)])
    bad = tmp_path / "a&b"
    bad.mkdir()
    _bundle_dir(bad)
    with pytest.raises(SystemExit, match="cmd.exe would interpret"):
        qb.main(["upload", "--bucket", "bkt", "--run", "r1", "--bundle-dir", str(bad)])
    with pytest.raises(SystemExit, match="cmd.exe would interpret"):
        qb.main(["fetch", "--bucket", "bkt", "--run", "r1", "--dest", str(tmp_path / "d%x")])


def test_fetch_refuses_a_run_with_both_markers(tmp_path, monkeypatch):
    def both(cmd, **kw):
        raw = Path(cmd[-1])
        _tgz(raw / "quick.ck-a.out.tgz", {"ck-a/result.json": b"{}"})
        (raw / "DONE").write_text("{}")
        (raw / "FAILED").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(qb.subprocess, "run", both)
    with pytest.raises(SystemExit, match="both DONE and FAILED"):
        qb.main(["fetch", "--bucket", "bkt", "--run", "r1", "--dest", str(tmp_path / "d"), "--execute"])
    assert not (tmp_path / "d" / "extracted").exists()


def _tgz(path: Path, members: dict[str, bytes]) -> None:
    import io
    import tarfile
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def test_fetch_execute_unpacks_each_archive_safely(tmp_path, monkeypatch, capsys):
    dest = tmp_path / "d"

    def fake_cp(cmd, **kw):  # stands in for `gcloud storage cp --recursive .../out/* <raw>`
        raw = Path(cmd[-1])
        _tgz(raw / "quick.ck-a.out.tgz", {"ck-a/result.json": b"{}"})
        (raw / "DONE").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(qb.subprocess, "run", fake_cp)
    assert qb.main(["fetch", "--bucket", "bkt", "--run", "r1", "--dest", str(dest), "--execute"]) == 0
    assert (dest / "extracted" / "quick.ck-a" / "ck-a" / "result.json").read_text() == "{}"
    with pytest.raises(SystemExit, match="not empty"):  # a second fetch into the same --dest is refused
        qb.main(["fetch", "--bucket", "bkt", "--run", "r1", "--dest", str(dest), "--execute"])

    dest2 = tmp_path / "d2"

    def evil_cp(cmd, **kw):
        _tgz(Path(cmd[-1]) / "quick.x.out.tgz", {"../../escape.txt": b"x"})
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(qb.subprocess, "run", evil_cp)
    with pytest.raises(SystemExit, match="refusing member"):
        qb.main(["fetch", "--bucket", "bkt", "--run", "r1", "--dest", str(dest2), "--execute"])
    assert not (tmp_path / "escape.txt").exists() and not (dest2 / "escape.txt").exists()


def test_bucket_region_reads_the_location_and_shows_gcloud_stderr():
    seen = []

    def ok(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="US-CENTRAL1\n", stderr="")

    assert qb.bucket_region("bkt", runner=ok) == "us-central1"
    with pytest.raises(SystemExit, match="not a plain region"):
        qb.bucket_region("bkt", runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="us&calc\n", stderr=""))
    assert seen[0][1:] == ["storage", "buckets", "describe", "gs://bkt", "--format=value(location)"]
    with pytest.raises(SystemExit, match="storage.buckets.get"):
        qb.bucket_region("bkt", runner=lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="ERROR: does not have storage.buckets.get access"))


def test_safe_extract_blocks_traversal_links_and_non_empty_targets(tmp_path):
    import io
    import tarfile

    evil = tmp_path / "evil.tgz"
    with tarfile.open(evil, "w:gz") as tf:
        data = b"x"
        ti = tarfile.TarInfo("../escape.txt")
        ti.size = 1
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(SystemExit, match="refusing member"):
        qb.safe_extract(evil, tmp_path / "out1")
    assert not (tmp_path / "escape.txt").exists()
    good = tmp_path / "good.tgz"
    with tarfile.open(good, "w:gz") as tf:
        ti = tarfile.TarInfo("lbl/r.json")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"{}"))
    dest = qb.safe_extract(good, tmp_path / "out2")
    assert (dest / "lbl" / "r.json").read_text() == "{}"
    with pytest.raises(SystemExit, match="not empty"):
        qb.safe_extract(good, dest)


def _load_fresh(name: str):
    spec = importlib.util.spec_from_file_location(name, MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gcloud_resolves_through_the_environment_then_which(monkeypatch):
    import shutil
    monkeypatch.setenv("GCLOUD", "C:/x/gcloud.cmd")
    assert _load_fresh("qb_gcp_env").GCLOUD == "C:/x/gcloud.cmd"
    monkeypatch.delenv("GCLOUD")
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: "/opt/sdk/bin/gcloud" if name == "gcloud" else None)
    assert _load_fresh("qb_gcp_which").GCLOUD == "/opt/sdk/bin/gcloud"
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    assert _load_fresh("qb_gcp_bare").GCLOUD == "gcloud"


FAKE_GCLOUD = r'''
import json, os, sys
argv = sys.argv[1:]
with open(os.environ["FAKE_GCLOUD_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps(argv) + "\n")
if argv[:3] == ["storage", "buckets", "describe"]:
    print("US-CENTRAL1")
elif argv[:2] == ["storage", "ls"]:
    sys.stderr.write("ERROR: (gcloud.storage.ls) One or more URLs matched no objects.\n")
    sys.exit(1)
elif argv[:2] == ["storage", "sign-url"]:
    urls = [a for a in argv[2:] if not a.startswith("--")]
    print(json.dumps([{"resource": u, "signed_url": "https://signed.example/" + u.rsplit("/", 1)[1]} for u in urls]))
'''


@pytest.mark.skipif(sys.platform != "win32", reason="the .cmd shim needs cmd.exe")
def test_arguments_survive_a_cmd_shim_exactly(tmp_path, monkeypatch, capsys):
    """gcloud on Windows is gcloud.cmd: cmd.exe expands %* unquoted (it eats ^ and acts on & | < >). The shim mirrors the
    real wrapper's `"python" "gcloud.py" %* & goto ...` line and records the argv python receives."""
    shim_dir = tmp_path / "sdk"
    shim_dir.mkdir()
    (shim_dir / "fake_gcloud.py").write_text(FAKE_GCLOUD, encoding="utf-8")
    (shim_dir / "gcloud.cmd").write_text(
        f'@echo off\r\n"{sys.executable}" "%~dp0fake_gcloud.py" %* & goto lastline\r\n:lastline\r\n'
        '"%COMSPEC%" /C exit %ERRORLEVEL%\r\n', encoding="utf-8")
    log = tmp_path / "argv.jsonl"
    monkeypatch.setenv("FAKE_GCLOUD_LOG", str(log))
    monkeypatch.setattr(qb, "GCLOUD", str(shim_dir / "gcloud.cmd"))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "bundle.sha256.json").write_text(json.dumps({n: "0" * 64 for n in qb.part_names(["ck-a"])}), encoding="utf-8")
    argv = ["launch", "--bucket", "bkt", "--run", "run1", "--bundle-dir", str(bundle), "--project", "proj-123",
            "--instance", "qb-1", "--signer", "qb-signer@proj-123.iam.gserviceaccount.com", "--checkpoints", "ck-a",
            "--max-hours", "2"]
    assert qb.main(argv) == 0
    assert "LIVE signed URLs" in capsys.readouterr().out
    meta = next(p for p in bundle.iterdir() if p.is_dir())
    files = {p.stem: p for p in sorted(meta.iterdir())}
    create = qb.instance_create_command(qb.build_parser().parse_args(argv), files)
    assert subprocess.run(create, check=False).returncode == 0
    calls = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    sa = "--impersonate-service-account=qb-signer@proj-123.iam.gserviceaccount.com"
    assert calls[0] == ["storage", "ls", "gs://bkt/qb/run1/out/"]
    assert calls[1] == ["storage", "buckets", "describe", "gs://bkt", "--format=value(location)"]
    assert calls[2] == [*["storage", "sign-url"], *[f"gs://bkt/qb/run1/bundle/{n}" for n in qb.part_names(["ck-a"])],
                        "--duration=7200s", "--http-verb=GET", "--region=us-central1", sa, "--format=json"]
    outs = [f"gs://bkt/qb/run1/out/{n}" for n in qb.output_names(["ck-a"], [], "quick", 2)]
    assert calls[3] == ["storage", "sign-url", *outs, "--duration=7200s", "--http-verb=POST", "--region=us-central1", sa,
                        "--format=json", "--headers=x-goog-resumable=start,x-goog-if-generation-match=0"]
    assert calls[4] == create[1:]  # every argument of the instance create arrives unchanged
    assert "--no-restart-on-failure" in calls[4] and "--max-run-duration=3h" in calls[4]


def _tar_with(path: Path, add) -> Path:
    import io
    import tarfile
    with tarfile.open(path, "w:gz") as tf:
        add(tf, tarfile, io)
    return path


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "chardev", "abs", "dotdot", "dot", "backslash", "drive"])
def test_safe_extract_refuses_every_non_plain_member(tmp_path, kind):
    def add(tf, tarfile, io):
        ti = tarfile.TarInfo("lbl/ok.txt"); ti.size = 1; tf.addfile(ti, io.BytesIO(b"x"))
        name = {"abs": "/etc/x", "dotdot": "lbl/../../x", "dot": "lbl/./x", "backslash": "lbl\\..\\x", "drive": "C:x"}.get(kind, "lbl/l")
        ti = tarfile.TarInfo(name)
        if kind == "symlink":
            ti.type, ti.linkname = tarfile.SYMTYPE, "lbl/ok.txt"
        elif kind == "hardlink":
            ti.type, ti.linkname = tarfile.LNKTYPE, "lbl/ok.txt"
        elif kind == "fifo":
            ti.type = tarfile.FIFOTYPE
        elif kind == "chardev":
            ti.type = tarfile.CHRTYPE
        else:
            ti.size = 1
        tf.addfile(ti, io.BytesIO(b"x") if ti.size else None)
    tgz = _tar_with(tmp_path / "a.tgz", add)
    with pytest.raises(SystemExit, match="refusing member"):
        qb.safe_extract(tgz, tmp_path / "out")
    assert not (tmp_path / "out").exists()  # nothing is written before every member passed


def test_safe_extract_caps_members_and_bytes(tmp_path):
    def many(tf, tarfile, io):
        for i in range(5):
            ti = tarfile.TarInfo(f"lbl/{i}"); ti.size = 4; tf.addfile(ti, io.BytesIO(b"abcd"))
    tgz = _tar_with(tmp_path / "m.tgz", many)
    with pytest.raises(SystemExit, match="more than 3 members"):
        qb.safe_extract(tgz, tmp_path / "o1", max_members=3)
    with pytest.raises(SystemExit, match="more than 10 bytes"):
        qb.safe_extract(tgz, tmp_path / "o2", max_bytes=10)
    assert (qb.safe_extract(tgz, tmp_path / "o3") / "lbl" / "4").read_bytes() == b"abcd"


@pytest.mark.parametrize("flag,value", [("--instance", "qb-1&calc"), ("--zone", "us-central1-a|x"), ("--project", "p^q"),
                                        ("--machine-type", "n2>x"), ("--signer", "a@b.com")])
def test_launch_refuses_names_that_cmd_would_interpret(tmp_path, flag, value):
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({n: "0" for n in qb.part_names(["a"])}), encoding="utf-8")
    argv = ["launch", "--bucket", "bkt", "--run", "r", "--bundle-dir", str(tmp_path), "--project", "proj-123",
            "--instance", "qb-1", "--signer", "qb-signer@proj-123.iam.gserviceaccount.com", "--checkpoints", "a", flag, value]
    with pytest.raises(SystemExit, match="must match"):
        qb.main(argv)


@pytest.mark.parametrize("name", ["NUL", "x/nul.txt", "COM1.log", "lpt9", "CONIN$", "conout$.x", "aux .c",
                                  "x/trailing.", "x/trailing ", "dir./f", "com\u00b9"])
def test_safe_extract_refuses_windows_device_names_and_trailing_dots(tmp_path, name):
    tgz = tmp_path / "w.out.tgz"
    _tgz(tgz, {name: b"x"})
    with pytest.raises(SystemExit, match="refusing member"):
        qb.safe_extract(tgz, tmp_path / "out")
    ok = tmp_path / "ok.out.tgz"
    _tgz(ok, {"console/COM10.txt": b"x", "nullable.py": b"x"})  # near misses are ordinary names
    assert (qb.safe_extract(ok, tmp_path / "ok") / "console" / "COM10.txt").exists()
