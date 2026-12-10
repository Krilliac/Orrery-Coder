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

    got = qb.sign_urls(["gs://b/r/x", "gs://b/r/y"], "PUT", 3600, "sa@example.iam", runner=runner)
    assert got == {"gs://b/r/x": "https://signed/x", "gs://b/r/y": "https://signed/y"}
    assert "--http-verb=PUT" in calls[0] and "--impersonate-service-account=sa@example.iam" in calls[0]
    with pytest.raises(SystemExit):
        qb.sign_urls(["gs://b/r/x"], "GET", 8 * 24 * 3600, "sa@example.iam", runner=runner)

    def denied(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="PERMISSION_DENIED")

    with pytest.raises(SystemExit, match="TokenCreator"):
        qb.sign_urls(["gs://b/r/x"], "GET", 60, "sa@example.iam", runner=denied)


def test_launch_prints_credential_free_command(tmp_path, monkeypatch, capsys):
    labels = ["ck-a", "ck-b"]
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({n: "0" * 64 for n in qb.part_names(labels)}), encoding="utf-8")

    def fake_sign(urls, verb, duration, signer, runner=None):
        return {u: f"https://signed.example/{verb}/" + u.split("/")[-1] for u in urls}

    monkeypatch.setattr(qb, "sign_urls", fake_sign)
    rc = qb.main(["launch", "--bucket", "bkt", "--run", "run1", "--bundle-dir", str(tmp_path), "--project", "proj",
                  "--instance", "qb-1", "--signer", "sa@example.iam", "--checkpoints", *labels, "--full-checkpoints", "ck-b"])
    assert rc == 0
    cmd = capsys.readouterr().out
    assert "--no-service-account" in cmd and "--no-scopes" in cmd and "--max-run-duration=40h" in cmd
    assert "enable-oslogin=FALSE" in cmd and "startup-script=" in cmd
    meta = next(p for p in tmp_path.iterdir() if p.is_dir())
    put = json.loads((meta / "qb-put-urls.txt").read_text(encoding="utf-8"))
    assert "full.ck-b.out.tgz" in put and "full.ck-a.out.tgz" not in put
    assert all(u.startswith("https://signed.example/PUT/") for u in put.values())
    assert (meta / "qb-checkpoints.txt").read_text(encoding="utf-8") == "ck-a ck-b"


def test_launch_refuses_a_checkpoint_missing_from_the_bundle(tmp_path):
    (tmp_path / "bundle.sha256.json").write_text(json.dumps({"repo.bundle": "0", "common.tar": "0"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="ckpt-x.tar"):
        qb.main(["launch", "--bucket", "b", "--run", "r", "--bundle-dir", str(tmp_path), "--project", "p",
                 "--instance", "i", "--signer", "s@x", "--checkpoints", "x"])
