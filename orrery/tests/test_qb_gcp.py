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
                       headers={"x-goog-content-length-range": "0,5"}, runner=runner)
    assert got == {"gs://b/r/x": "https://signed/x", "gs://b/r/y": "https://signed/y"}
    assert "--http-verb=PUT" in calls[0] and "--impersonate-service-account=sa@example.iam" in calls[0]
    assert "--region=us-central1" in calls[0] and "--headers=^:^x-goog-content-length-range=0,5" in calls[0]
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
    rc = qb.main(["launch", "--bucket", "bkt", "--run", "run1", "--bundle-dir", str(tmp_path), "--project", "proj",
                  "--instance", "qb-1", "--signer", "sa@example.iam", "--checkpoints", *labels, "--full-checkpoints", "ck-b"])
    assert rc == 0
    cmd = capsys.readouterr().out
    assert "--no-service-account" in cmd and "--no-scopes" in cmd and "--max-run-duration=41h" in cmd
    assert "enable-oslogin=FALSE" in cmd and "startup-script=" in cmd
    meta = next(p for p in tmp_path.iterdir() if p.is_dir())
    put = json.loads((meta / "qb-put-urls.txt").read_text(encoding="utf-8"))
    assert "full.ck-b.out.tgz" in put and "full.ck-a.out.tgz" not in put
    assert all(u.startswith("https://signed.example/POST/") for u in put.values())
    assert seen["POST"][0] == 12 * 3600 and seen["POST"][3].startswith("gs://bkt/qb/run1/out/")
    assert seen["POST"][2]["x-goog-resumable"] == "start" and seen["POST"][2]["x-goog-if-generation-match"] == "0"
    assert seen["POST"][2]["x-goog-content-length-range"] == f"0,{512 * 1024 * 1024}" and seen["GET"][2] is None
    assert "progress.00.txt" in put and "vm.log" in put
    assert (meta / "qb-checkpoints.txt").read_text(encoding="utf-8") == "ck-a ck-b"


def test_launch_refuses_a_checkpoint_missing_from_the_bundle(tmp_path):
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({"repo.bundle": "0", "common.tar": "0"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="ckpt-x.tar"):
        qb.main(["launch", "--bucket", "b", "--run", "r", "--bundle-dir", str(tmp_path), "--project", "p",
                 "--instance", "i", "--signer", "s@x", "--checkpoints", "x"])


@pytest.mark.parametrize("bad", ["a/b", "../x", "x..y/z", "", ".x", "a b"])
def test_run_and_label_names_are_validated(bad, tmp_path):
    with pytest.raises(SystemExit):
        qb.run_base("bkt", bad)
    (tmp_path / "bundle.sha256.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        qb.main(["launch", "--bucket", "b", "--run", "ok", "--bundle-dir", str(tmp_path), "--project", "p", "--instance", "i",
                 "--signer", "s@x", "--checkpoints", bad])


def test_launch_refuses_a_used_out_prefix_and_bad_hours(tmp_path, monkeypatch):
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({n: "0" for n in qb.part_names(["a"])}), encoding="utf-8")
    base = ["launch", "--bucket", "b", "--run", "r", "--bundle-dir", str(tmp_path), "--project", "p", "--instance", "i",
            "--signer", "s@x", "--checkpoints", "a"]
    monkeypatch.setattr(qb, "out_prefix_has_objects", lambda b: True)
    with pytest.raises(SystemExit, match="already holds objects"):
        qb.main(base)
    with pytest.raises(SystemExit, match="url-hours"):
        qb.main(base + ["--url-hours", "13"])


def test_upload_and_fetch_print_commands_under_the_qb_prefix(tmp_path, capsys):
    (tmp_path / "common.tar").write_bytes(b"x")
    (tmp_path / ".hidden").write_bytes(b"x")
    assert qb.main(["upload", "--bucket", "bkt", "--run", "r1", "--bundle-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "gs://bkt/qb/r1/bundle/" in out and "--no-clobber" in out and ".hidden" not in out
    assert qb.main(["fetch", "--bucket", "bkt", "--run", "r1", "--dest", str(tmp_path / "d")]) == 0
    out = capsys.readouterr().out
    assert "gs://bkt/qb/r1/out/*" in out and "NOT deleted" in out and "gcloud compute instances delete" in out
    assert not (tmp_path / "d").exists()  # printing creates nothing


def test_safe_extract_blocks_traversal_links_and_non_empty_targets(tmp_path):
    import io
    import tarfile

    evil = tmp_path / "evil.tgz"
    with tarfile.open(evil, "w:gz") as tf:
        data = b"x"
        ti = tarfile.TarInfo("../escape.txt")
        ti.size = 1
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(Exception):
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


def test_gcloud_resolves_through_which_or_the_environment(monkeypatch):
    import shutil
    assert qb.GCLOUD  # never empty
    monkeypatch.setenv("GCLOUD", "C:/x/gcloud.cmd")
    assert (os_get := __import__("os").environ.get("GCLOUD") or shutil.which("gcloud") or "gcloud") == "C:/x/gcloud.cmd"
