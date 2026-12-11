"""CPU unit tests for orrery-zero/ops web viewers, HF cloud bridge, security, and path hygiene."""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import re
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
OPS_ROOT = REPO_ROOT / "orrery-zero" / "ops"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_hf_cloud_bridge_parses_steps_evals_scrubs_secrets_and_uses_actual_usd(tmp_path: Path) -> None:
    bridge = _load_module("ops_hf_cloud_bridge", OPS_ROOT / "dashboard" / "hf_cloud_bridge.py")

    for secret_sample, leaked_fragment in (
        ("token=hf_AbCdEfGhIjKlMnOpQrStUvWxYz", "hf_AbCdEf"),
        ("--diloco-psk supersecretkey123", "supersecretkey123"),
        ("--psk=anothersecret999", "anothersecret999"),
        ("ORRERY_DILOCO_PSK=mytopsecretvalue", "mytopsecretvalue"),
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload", "eyJhbGci"),
    ):
        scrubbed = bridge.scrub_secrets(secret_sample)
        assert "[REDACTED]" in scrubbed
        assert leaked_fragment not in scrubbed

    sample = [
        "Device: cuda (NVIDIA RTX PRO 6000 Blackwell Server Edition) | rank=0/1 ddp=False",
        "step     1/20000 | seq=2048 | loss=1.5200 | ce=1.5200 | lr_mult=0.0500 | ep=0 | tok=262,144 | 5,200 tok/s | wall=50.4s",
        "step     2/20000 | seq=2048 | loss=1.4810 | ce=1.4810 | lr_mult=0.1000 | ep=0 | tok=524,288 | 9,412 tok/s | wall=55.6s",
        "step     3/20000 | seq=2048 | loss=1.4520 | ce=1.4520 | lr_mult=0.1500 | ep=0 | tok=786,432 | 12,934 tok/s | wall=60.8s",
        "  EVAL step 3 (wall=64.0s): {'val_loss': 1.5421, 'val_bpb': 0.7036, 'val_ppl': 4.67}",
    ]
    parsed = bridge.parse_hf_job_logs(
        sample,
        job_id="job-test-1",
        burst_index=1,
        handoff_tokens=2_224_160_768,
        handoff_step=12600,
    )
    assert parsed["device_name"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert len(parsed["trains"]) == 3
    last = parsed["trains"][-1]
    assert last["step"] == 12603
    assert last["cloud_step"] == 3
    assert last["tokens"] == 2_224_160_768 + 786_432
    assert last["recent_tok_s"] > 49_000.0
    assert len(parsed["evals"]) == 1
    assert parsed["evals"][0]["val_loss"] == 1.5421
    assert parsed["evals"][0]["val_bpb"] == 0.7036

    # Spend ledger must honor actual_usd on finalized_from_evidence entries
    ledger = tmp_path / "spend.json"
    ledger.write_text(
        json.dumps(
            {
                "entries": [
                    {"job_id": "j1", "status": "finalized_from_evidence", "estimated_usd": 10.0, "actual_usd": 1.25},
                    {"job_id": "j2", "status": "pending", "estimated_usd": 2.50},
                    {"job_id": "j3", "status": "submitted", "estimated_usd": 0.75},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert bridge._read_spend_ledger_usd(ledger) == pytest.approx(4.50, abs=1e-4)
    assert bridge._read_spend_ledger_usd(tmp_path / "missing.json") is None


def test_dashboard_server_path_confinement_and_secret_scrubbing(tmp_path: Path) -> None:
    dash_dir = str(OPS_ROOT / "dashboard")
    if dash_dir not in sys.path:
        sys.path.insert(0, dash_dir)
    srv_mod = _load_module("ops_dashboard_server", OPS_ROOT / "dashboard" / "server.py")

    root = tmp_path / "run_a"
    sibling = tmp_path / "run_a_sibling"
    root.mkdir()
    sibling.mkdir()
    inside = root / "exports" / "stage1"
    inside.mkdir(parents=True)
    outside = sibling / "secret.bin"
    outside.write_bytes(b"x")

    assert srv_mod._is_confined_path(root, "exports/stage1") == inside.resolve()
    assert srv_mod._is_confined_path(root, ".") == root.resolve()
    assert srv_mod._is_confined_path(root, str(outside)) is None
    assert srv_mod._is_confined_path(root, "../run_a_sibling/secret.bin") is None
    assert srv_mod._is_confined_path(root, "exports/\x00bad") is None

    scrubbed = srv_mod.scrub_secrets("cmd --diloco-psk=abc123456789 HF_TOKEN=hf_SecretToken99999")
    assert "abc123456789" not in scrubbed
    assert "hf_SecretToken99999" not in scrubbed


def test_neural_map_discover_format_reader_and_confined_sync(tmp_path: Path) -> None:
    ext = _load_module("ops_neural_extractor", OPS_ROOT / "neural_map" / "extractor.py")
    ckpt_dir = tmp_path / "cloud_relay" / "checkpoints" / "hf_step_0014000"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "model.safetensors").write_bytes(b"stub")
    (ckpt_dir / "meta.json").write_text(
        json.dumps(
            {
                "id": "hf_step_0014000",
                "source": "hf_cloud",
                "step": 14000,
                "global_tokens": 3_120_000_000,
                "val_loss": 1.4912,
                "val_bpb": 0.6801,
                "weight_file": "model.safetensors",
            }
        ),
        encoding="utf-8",
    )
    found = ext.discover_sources(tmp_path)
    assert len(found) == 1
    assert found[0]["id"] == "hf_step_0014000"
    assert found[0]["kind"] == "hf_cloud"
    assert " · HF" in found[0]["label"]
    assert ext.format_snapshot_label(3_120_000_000, 14000, kind="hf_cloud") == "3.120B · HF (s14000)"
    assert ext.format_snapshot_label(3_120_000_000, 14000, kind="export") == "3.120B (s14000)"

    # CheckpointReader strips _orig_mod. prefixes and uses weights_only=True
    pt_path = tmp_path / "compiled.pt"
    torch.save(
        {
            "step": 7,
            "tokens_seen": 1024,
            "model_state_dict": {
                "_orig_mod.model.embed_tokens.weight": torch.ones((4, 4), dtype=torch.bfloat16),
                "model.trunk.0._orig_mod.mixer.o_proj.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
            },
        },
        pt_path,
    )
    with ext.CheckpointReader(pt_path) as rdr:
        ks = rdr.keys()
        assert "model.embed_tokens.weight" in ks
        assert "model.trunk.0.mixer.o_proj.weight" in ks
        assert rdr.get("model.embed_tokens.weight").dtype == torch.float32

    # Empty run_dir sync creates neural_map/snapshots strictly inside tmp_path, NEVER in OPS_ROOT
    empty_run = tmp_path / "empty_run"
    empty_run.mkdir()
    res = ext.sync_all(empty_run)
    assert res["snapshots"] == []
    assert (empty_run / "neural_map" / "snapshots").is_dir()
    assert not (OPS_ROOT / "neural_map" / "snapshots").exists()


def test_neural_map_server_csrf_and_loopback_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nm_dir = str(OPS_ROOT / "neural_map")
    if nm_dir not in sys.path:
        sys.path.insert(0, nm_dir)
    nm_srv = _load_module("ops_neural_map_server", OPS_ROOT / "neural_map" / "server.py")
    nm_srv.configure_paths(tmp_path)
    assert nm_srv.avail_ram_gb() > 0.0

    # Prevent background extractor thread from actually touching disk during HTTP test
    monkeypatch.setattr(nm_srv, "maybe_sync_checkpoints", lambda force=False: {"status": "ok"})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), nm_srv.NeuralMapHandler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        # GET /api/rescan must be rejected with 405
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)  # fresh socket: server may close after a rejection
        conn.request("GET", "/api/rescan")
        r = conn.getresponse()
        r.read()
        assert r.status == 405

        # POST /api/rescan without token -> 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)  # fresh socket: server may close after a rejection
        conn.request("POST", "/api/rescan", body=b"{}")
        r = conn.getresponse()
        r.read()
        assert r.status == 403

        # POST /api/rescan with evil Origin (including localhost prefix spoofing) -> 403 even with valid token
        for evil_origin in ("https://evil.example", "http://localhost.evil.com", "http://127.0.0.1.evil.com"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)  # fresh socket: server may close after a rejection
            conn.request(
                "POST",
                "/api/rescan",
                body=b"{}",
                headers={"X-Orrery-Token": nm_srv.CSRF_TOKEN, "Origin": evil_origin},
            )
            r = conn.getresponse()
            r.read()
            assert r.status == 403, f"Origin {evil_origin!r} must be rejected"

        # GET /api/snapshots with spoofed Host header ([::1].evil.com / localhost.evil.com) -> 403
        for evil_host in ("[::1].evil.com:8789", "localhost.evil.com:8789", "evil.example:8789"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)  # fresh socket: server may close after a rejection
            conn.request("GET", "/api/snapshots", headers={"Host": evil_host})
            r = conn.getresponse()
            r.read()
            assert r.status == 403, f"Host {evil_host!r} must be rejected"

        # POST /api/rescan with valid CSRF token -> 200
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)  # fresh socket: server may close after a rejection
        conn.request(
            "POST",
            "/api/rescan",
            body=b"{}",
            headers={"X-Orrery-Token": nm_srv.CSRF_TOKEN, "Origin": f"http://127.0.0.1:{port}"},
        )
        r = conn.getresponse()
        body = json.loads(r.read().decode("utf-8"))
        assert r.status == 200
        assert body["queued"] is True
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_neural_map_rejection_drains_unread_post_body_without_reset(tmp_path: Path) -> None:
    """A rejected POST carrying an unread body must get a clean 403, never a Windows RST (WSAECONNABORTED)."""
    nm_dir = str(OPS_ROOT / "neural_map")
    if nm_dir not in sys.path:
        sys.path.insert(0, nm_dir)
    nm_srv = _load_module("ops_neural_map_server_drain", OPS_ROOT / "neural_map" / "server.py")
    nm_srv.configure_paths(tmp_path)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), nm_srv.NeuralMapHandler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        payload = b"x" * (32 * 1024)
        for _ in range(50):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("POST", "/api/rescan", body=payload)
                r = conn.getresponse()
                r.read()
                assert r.status == 403
            finally:
                conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_neural_map_rejections_never_wait_for_a_declared_but_unsent_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A client that declares a Content-Length and sends nothing must still get the 403 / 404 / 413 promptly."""
    import socket
    import time

    nm_dir = str(OPS_ROOT / "neural_map")
    if nm_dir not in sys.path:
        sys.path.insert(0, nm_dir)
    nm_srv = _load_module("ops_neural_map_server_nobody", OPS_ROOT / "neural_map" / "server.py")
    nm_srv.configure_paths(tmp_path)
    monkeypatch.setattr(nm_srv, "prompt_engine", lambda: object())

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), nm_srv.NeuralMapHandler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    tok = nm_srv.CSRF_TOKEN
    cases = (
        ("/api/rescan", "", 100, 403),  # no token
        ("/api/nope", f"X-Orrery-Token: {tok}\r\n", 100, 404),
        ("/api/prompt/generate", f"X-Orrery-Token: {tok}\r\n", nm_srv.PROMPT_MAX_BODY + 1, 413),
    )
    try:
        for route, extra, declared, want in cases:
            req = f"POST {route} HTTP/1.1\r\nHost: 127.0.0.1\r\n{extra}Content-Length: {declared}\r\n\r\n".encode("ascii")
            with socket.create_connection(("127.0.0.1", port), timeout=8) as s:
                s.sendall(req)
                t0 = time.monotonic()
                first = s.recv(4096)
                assert time.monotonic() - t0 < 6.0, route
                assert f" {want} ".encode("ascii") in first.split(b"\r\n", 1)[0], (route, first[:80])
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_stage1_cloud_relay_validates_minutes_and_checkpoint_pipeline_gates_upload(tmp_path: Path) -> None:
    relay = _load_module("ops_stage1_cloud_relay", OPS_ROOT / "stage1_cloud_relay.py")
    bad_args = argparse.Namespace(max_minutes=0, flavor="rtx-pro-6000")
    with pytest.raises(ValueError, match="max-minutes"):
        relay.launch_single_burst(bad_args)

    cp = _load_module("ops_checkpoint_pipeline", OPS_ROOT / "checkpoint_pipeline.py")
    with pytest.raises(ValueError, match="non-empty"):
        cp.upload_stage_to_private_hf("", {}, {"ok": True}, {}, {})
    with pytest.raises(RuntimeError, match="smoke test failed"):
        cp.upload_stage_to_private_hf("u/private-repo", {}, {"ok": False}, {}, {})


def test_ops_tree_has_no_hardcoded_user_paths_or_secrets() -> None:
    bad_patterns = [
        re.compile(r"[A-Za-z]:\\(?:Users|OrreryRuns|OrreryData|sonder-eco|stress9060)", re.IGNORECASE),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"10\.77\.0\.\d+"),
        re.compile(r"node1-link", re.IGNORECASE),
        re.compile(r"\bdisk_d_(?:free|total)_gib\b"),
    ]
    checked = 0
    for fp in sorted(OPS_ROOT.rglob("*")):
        if not fp.is_file() or fp.suffix not in (".py", ".html", ".js", ".css", ".md"):
            continue
        checked += 1
        txt = fp.read_text(encoding="utf-8")
        for pat in bad_patterns:
            m = pat.search(txt)
            assert m is None, f"Disallowed machine-specific/secret pattern {pat.pattern!r} matched in {fp}: {m.group(0)!r}"
    assert checked >= 10


def test_playground_never_swaps_an_explicit_model_for_another_stages_gguf(tmp_path: Path, monkeypatch) -> None:
    dash_dir = str(OPS_ROOT / "dashboard")
    if dash_dir not in sys.path:
        sys.path.insert(0, dash_dir)
    srv_mod = _load_module("ops_dashboard_server_pg", OPS_ROOT / "dashboard" / "server.py")

    run = tmp_path / "run"
    (run / "exports" / "stage-new" / "hf").mkdir(parents=True)  # HF export without a GGUF
    old_gguf = run / "exports" / "stage-old" / "old-f16.gguf"
    old_gguf.parent.mkdir(parents=True)
    old_gguf.write_bytes(b"gguf")
    (run / "runs").mkdir()
    state_pt = run / "runs" / "state.step1.pt"
    state_pt.write_bytes(b"pt")

    fake_bin = tmp_path / "sonder-infer.exe"
    fake_bin.write_bytes(b"")
    monkeypatch.setattr(srv_mod, "find_value_residual_sonder_infer", lambda: fake_bin)
    calls: list[list[str]] = []

    class _Done:
        returncode, stdout, stderr = 0, "generated text", ""

    def _fake_run(cmd, **_kw):
        calls.append([str(c) for c in cmd])
        return _Done()

    monkeypatch.setattr(srv_mod.subprocess, "run", _fake_run)
    st = srv_mod.CommandCenterState(run, 0)
    orig_list = st.list_checkpoints

    def _list():
        d = orig_list()
        d["states"] = [{"rel_path": "runs/state.step1.pt"}]
        d["exports"] = [{"id": "stage-new", "gguf_rel": None}, {"id": "stage-old", "gguf_rel": "exports/stage-old/old-f16.gguf"}]
        return d

    monkeypatch.setattr(st, "list_checkpoints", _list)
    base = {"prompt": "def f():", "max_new_tokens": 4, "engine": "sonder_infer_cpu"}

    r = st.run_playground_cpu({**base, "source": "exports/stage-new/hf"})
    assert r["ok"] is False and "no exported GGUF" in r["error"]
    assert calls == []  # nothing ran, so nothing can be misattributed

    r = st.run_playground_cpu({**base, "source": "exports/stage-old/old-f16.gguf"})
    assert r["ok"] is True and r["model_file"] == "old-f16.gguf" and r["fallback_note"] is None

    r = st.run_playground_cpu({**base, "source": "latest_pt"})
    assert r["ok"] is True and r["model_file"] == "old-f16.gguf"
    assert "stage-old" in (r["fallback_note"] or "")

def test_pulled_snapshot_is_labelled_with_the_eval_at_its_own_step() -> None:
    bridge = _load_module("ops_hf_cloud_bridge_eval", OPS_ROOT / "dashboard" / "hf_cloud_bridge.py")
    evals = [  # step = handoff 12600 + cloud_step
        {"step": 13200, "cloud_step": 600, "val_bpb": 0.765},
        {"step": 13400, "cloud_step": 800, "val_bpb": 0.808},
        {"step": 13600, "cloud_step": 1000, "val_bpb": 0.758},  # newer than the checkpoint: must not be used
    ]
    assert bridge.eval_at_or_before(evals, 13426)["val_bpb"] == 0.808
    assert bridge.eval_at_or_before(evals, 13400)["val_bpb"] == 0.808
    assert bridge.eval_at_or_before(evals, 14100)["val_bpb"] == 0.758
    assert bridge.eval_at_or_before(evals, 12742) == {}
    assert bridge.eval_at_or_before([], 13426) == {}


def test_pull_snapshot_worker_writes_meta_with_eval_at_checkpoint_global_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    bridge_mod = _load_module("ops_hf_cloud_bridge_pull_e2e", OPS_ROOT / "dashboard" / "hf_cloud_bridge.py")
    bridge = bridge_mod.HFCloudBridge(tmp_path, start_poller=False)
    bridge.relay_dir.mkdir(parents=True, exist_ok=True)
    bridge.config_path.write_text(
        json.dumps(
            {
                "checkpoint_repo": "example/fake-ckpt-repo",
                "handoff_step": 12600,
                "handoff_tokens": 2224160768,
                "tokens_per_step": 262144,
                "job_id": "job-test",
                "flavor": "test-flavor",
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {"event": "eval", "step": 13200, "cloud_step": 600, "val_loss": 1.61, "val_bpb": 0.765},
        {"event": "eval", "step": 13400, "cloud_step": 800, "val_loss": 1.70, "val_bpb": 0.808},
        {"event": "eval", "step": 13600, "cloud_step": 1000, "val_loss": 1.58, "val_bpb": 0.758},
    ]
    bridge.metrics_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    # The newest eval is NOT the one that belongs to the (lagging) uploaded checkpoint.
    bridge._status["last_eval"] = rows[-1]

    import hashlib

    weights = b"stub-weights"
    head = "1" * 40
    # The pointer names its weight file and hash; its tokens_seen runs ahead of its step, as observed.
    pointer = {
        "step": 826,
        "tokens_seen": 891 * 262144,
        "path": "model.safetensors",
        "sha256": hashlib.sha256(weights).hexdigest(),
        "size_bytes": len(weights),
    }
    tree = {"model.safetensors": weights, "latest.json": json.dumps(pointer).encode()}
    seen_revisions: list[str | None] = []

    class _FakeApi:
        def model_info(self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False):
            return types.SimpleNamespace(
                sha=revision or head,
                siblings=[
                    types.SimpleNamespace(rfilename=name, size=len(data), blob_id=None, lfs=None)
                    for name, data in tree.items()
                ],
            )

    def _fake_download(
        *, repo_id: str, repo_type: str, filename: str, local_dir: str, revision: str | None = None, force_download: bool = False
    ) -> str:
        seen_revisions.append(revision)
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(tree[filename])
        return str(dest)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = _FakeApi  # type: ignore[attr-defined]
    fake_hub.hf_hub_download = _fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    monkeypatch.setattr(
        bridge_mod.shutil, "disk_usage", lambda p: types.SimpleNamespace(total=1 << 40, used=0, free=1 << 40)
    )
    monkeypatch.setattr(
        bridge_mod,
        "subprocess",
        types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr="")),
    )

    bridge._pull_snapshot_worker()

    meta_path = bridge.ckpt_dir / "hf_step_0013426" / "meta.json"
    assert meta_path.is_file(), bridge._last_snapshot_pull_msg
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["step"] == 13426 and meta["cloud_step"] == 826
    assert meta["cloud_tokens"] == 826 * 262144 and meta["global_tokens"] == 2224160768 + 826 * 262144
    assert meta["val_bpb"] == 0.808 and meta["val_loss"] == 1.70
    assert meta["val_bpb"] != 0.758  # the newest eval (step 13600) is later than this checkpoint
    assert meta["eval_step"] == 13400  # the eval is an association (at or before), and says which step it is from
    assert seen_revisions == [head, head]  # pointer and weights, both from the one resolved commit
    assert meta["hub_revision"] == head and meta["weight_sha256"] == hashlib.sha256(weights).hexdigest()
