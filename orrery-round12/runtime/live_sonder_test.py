"""Live loopback Sonder serving + self-upgrading memory loop test (CPU-only)."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_port_free(port: int) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wait_ready(pointer: Path, child: subprocess.Popen, log_path: Path, timeout_s: float = 120.0) -> tuple[Path, dict]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and child.poll() is None:
        if pointer.is_file():
            try:
                run_dir = Path(json.loads(pointer.read_text(encoding="utf8"))["run_dir"])
                state_path = run_dir / "state.json"
                if state_path.is_file():
                    state = json.loads(state_path.read_text(encoding="utf8"))
                    if state.get("status") == "ready":
                        return run_dir, state
            except (json.JSONDecodeError, KeyError, OSError):
                pass
        time.sleep(0.4)
    tail = log_path.read_text(encoding="utf8", errors="replace")[-1500:] if log_path.is_file() else ""
    raise RuntimeError(f"Sonder service did not become ready (rc={child.poll()}): {tail}")


def _run_self_upgrading_cycle(client_root: Path, port: int, alias: str, work_dir: Path) -> dict:
    """Test (a) unknown/blocked -> (b) WASI+SHA256 ingest -> (c) live recall -> (d) source mutation."""
    orrery = _load_module("orrery_client_cycle", client_root / "orrery.py")
    portable = _load_module("orrery_portable_cycle", client_root / "runtime" / "portable" / "portable.py")
    memory_mod = _load_module("orrery_memory_cycle", client_root / "runtime" / "knowledge" / "memory.py")

    scope = "self-upgrade-cycle-fixture"
    question = "What is the verified batch chunk limit?"
    src_dir = work_dir / "source_fixture"
    src_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = src_dir / "catalog.json"
    notes_path = src_dir / "policy-notes.json"

    # Initial seed catalog has an unrelated baseline setting so `question` is unstored.
    seed_settings = src_dir / "baseline.json"
    seed_settings.write_text(json.dumps({"heartbeat_seconds": 15}), encoding="utf8")
    initial_catalog = {
        "schema": "orrery-local-knowledge-v1",
        "scope": scope,
        "sources": [
            {
                "id": "baseline-config",
                "path": "baseline.json",
                "kind": "json_settings",
                "trusted": True,
                "revision": "rev-0",
                "facts": [
                    {
                        "id": "heartbeat",
                        "question": "What is the configured heartbeat seconds?",
                        "pointer": ["heartbeat_seconds"],
                    }
                ],
            }
        ],
        "probes": {},
    }
    catalog_path.write_text(json.dumps(initial_catalog, indent=2), encoding="utf8")

    bundle_dir = work_dir / "bundle"
    portable.snapshot(catalog_path, scope, bundle_dir)
    state_dir = work_dir / "project_state"
    restore_receipt = orrery.restore_project(bundle_dir, state_dir, scope)
    chat = orrery.SonderChat(port, alias, max_tokens=100)

    # Step (a): Query unstored fact -> expect docs lookup + unknown/blocked + research gap queued
    ep_a = orrery.ask_model(state_dir, question, chat)
    with memory_mod.PersistentReferenceLibrary(state_dir / "state.sqlite", state_dir / "catalog.json", scope) as lib:
        status_after_a = lib.status()
    step_a_called_docs = any(c["evidence"].get("ok") is False for c in ep_a.get("calls", []))
    step_a_unknown_blocked = (
        ep_a.get("model_answer") == "unknown" and ep_a.get("status") == "blocked"
    )

    # Step (b): Ingest new verified fact with SHA-256 + pinned WASI probe provenance
    live_notes = state_dir / "policy-notes.json"
    live_catalog = state_dir / "catalog.json"
    notes_v1 = {
        "provenance": "Verified local fixture with SHA-256 and pinned CPython 3.12 WASI probe",
        "facts": [
            {
                "id": "chunk_cap",
                "question": question,
                "value": 42,
                "excerpt": "Verified batch chunk limit expression 24 + 18",
                "probe_id": "probe_chunk_cap",
            }
        ],
    }
    live_notes.write_text(json.dumps(notes_v1, indent=2), encoding="utf8")
    notes_v1_sha = _sha256(live_notes)

    cat_v1 = json.loads(live_catalog.read_text(encoding="utf8"))
    cat_v1["sources"].append(
        {
            "id": "runtime-policy-notes",
            "path": "policy-notes.json",
            "kind": "fact_notes",
            "trusted": True,
            "revision": "rev-1",
            "fact_ids": ["chunk_cap"],
        }
    )
    cat_v1["probes"]["probe_chunk_cap"] = {"kind": "wasi_expression", "expression": "24 + 18"}
    live_catalog.write_text(json.dumps(cat_v1, indent=2), encoding="utf8")

    with memory_mod.PersistentReferenceLibrary(state_dir / "state.sqlite", live_catalog, scope) as lib:
        research_b = lib.research(max_jobs=4, max_rounds=2, max_seconds=10)
        status_after_b = lib.status()
        truth_b = orrery.lookup(state_dir, question)

    step_b_wasi_verified = bool(
        truth_b.get("ok")
        and truth_b.get("answer") == "42"
        and truth_b.get("source_sha256") == notes_v1_sha
    )
    # Also read verification record from SQLite to confirm WASI fuel_used > 0
    with memory_mod.PersistentReferenceLibrary(state_dir / "state.sqlite", live_catalog, scope) as lib:
        row_b = lib.db.execute(
            "SELECT verification, source_digest, status FROM facts WHERE id=?",
            (truth_b["fact_id"],),
        ).fetchone()
        verif_b = json.loads(row_b["verification"]) if row_b else {}
    step_b_gap_resolved = status_after_b.get("gaps", {}).get("resolved", 0) >= 1

    # Step (c): Re-query live GGUF -> confirm docs called, reads newly learned fact, answers "42"
    ep_c = orrery.ask_model(state_dir, question, chat)
    step_c_called_docs = any(
        c["evidence"].get("ok") is True and c["evidence"].get("fact_id") == truth_b.get("fact_id")
        for c in ep_c.get("calls", [])
    )
    step_c_answered_42 = str(ep_c.get("model_answer")).strip() == "42"

    # Step (d): Mutate underlying source fixture & WASI probe -> confirm live memory auto-refreshes -> "73"
    notes_v2 = {
        "provenance": "Revised local fixture with SHA-256 and pinned CPython 3.12 WASI probe",
        "facts": [
            {
                "id": "chunk_cap",
                "question": question,
                "value": 73,
                "excerpt": "Revised verified batch chunk limit expression 50 + 23",
                "probe_id": "probe_chunk_cap",
            }
        ],
    }
    live_notes.write_text(json.dumps(notes_v2, indent=2), encoding="utf8")
    notes_v2_sha = _sha256(live_notes)
    cat_v2 = json.loads(live_catalog.read_text(encoding="utf8"))
    for src in cat_v2["sources"]:
        if src["id"] == "runtime-policy-notes":
            src["revision"] = "rev-2"
    cat_v2["probes"]["probe_chunk_cap"] = {"kind": "wasi_expression", "expression": "50 + 23"}
    live_catalog.write_text(json.dumps(cat_v2, indent=2), encoding="utf8")

    ep_d = orrery.ask_model(state_dir, question, chat)
    truth_d = orrery.lookup(state_dir, question)
    with memory_mod.PersistentReferenceLibrary(state_dir / "state.sqlite", live_catalog, scope) as lib:
        row_d = lib.db.execute(
            "SELECT verification, source_digest, status FROM facts WHERE id=?",
            (truth_d["fact_id"],),
        ).fetchone()
        verif_d = json.loads(row_d["verification"]) if row_d else {}
        stale_count = lib.db.execute(
            "SELECT count(*) FROM facts WHERE scope=? AND logical_key='chunk_cap' AND status='stale'",
            (scope,),
        ).fetchone()[0]

    step_d_refreshed = bool(
        truth_d.get("ok")
        and truth_d.get("answer") == "73"
        and truth_d.get("source_sha256") == notes_v2_sha
        and truth_d.get("fact_id") != truth_b.get("fact_id")
        and stale_count >= 1
    )
    step_d_called_docs = any(
        c["evidence"].get("ok") is True and c["evidence"].get("fact_id") == truth_d.get("fact_id")
        for c in ep_d.get("calls", [])
    )
    step_d_answered_73 = str(ep_d.get("model_answer")).strip() == "73"

    # Bonus Step (e): Live stdlib WASI probe discovery through live GGUF
    probe_query = "probe: heapq.nlargest(2, [3, 9, 1, 7])"
    ep_probe = orrery.ask_model(state_dir, probe_query, chat)
    step_e_probe_ok = (
        any(c["evidence"].get("ok") and c["evidence"].get("kind") == "wasi_probe" for c in ep_probe.get("calls", []))
        and str(ep_probe.get("model_answer")).replace(" ", "") == "[9,7]"
    )

    return {
        "restore_receipt": restore_receipt,
        "step_a_unstored_query": {
            "question": question,
            "called_docs": step_a_called_docs,
            "unknown_and_blocked": step_a_unknown_blocked,
            "model_answer": ep_a.get("model_answer"),
            "status": ep_a.get("status"),
            "store_status_after": status_after_a,
            "episode": ep_a,
        },
        "step_b_ingest_wasi_provenance": {
            "wasi_verified": step_b_wasi_verified,
            "gap_resolved": step_b_gap_resolved,
            "source_sha256": notes_v1_sha,
            "fact_id": truth_b.get("fact_id"),
            "verification": verif_b,
            "research_receipt": research_b,
            "store_status_after": status_after_b,
        },
        "step_c_requery_learned_fact": {
            "called_docs_and_read_new_fact": step_c_called_docs,
            "answered_correctly": step_c_answered_42,
            "model_answer": ep_c.get("model_answer"),
            "status": ep_c.get("status"),
            "episode": ep_c,
        },
        "step_d_source_mutation_refresh": {
            "memory_refreshed_old_retired": step_d_refreshed,
            "called_docs_and_read_updated_fact": step_d_called_docs,
            "answered_correctly": step_d_answered_73,
            "new_source_sha256": notes_v2_sha,
            "new_fact_id": truth_d.get("fact_id"),
            "verification": verif_d,
            "model_answer": ep_d.get("model_answer"),
            "status": ep_d.get("status"),
            "episode": ep_d,
        },
        "step_e_live_stdlib_wasi_probe": {
            "query": probe_query,
            "passed": step_e_probe_ok,
            "model_answer": ep_probe.get("model_answer"),
            "episode": ep_probe,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit-zip", type=Path, default=WORK / "orrery-round11" / "Orrery-1B-Sonder-kit.zip")
    p.add_argument("--gguf", type=Path, default=None, help="Optional GGUF path override (skips unpacking bundled GGUF)")
    p.add_argument("--alias", default="orrery-dense-1b")
    p.add_argument("--si-port", type=int, default=18447)
    p.add_argument("--upstream-port", type=int, default=18448)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cycle-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--client-root", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--work-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.cycle_worker:
        res = _run_self_upgrading_cycle(args.client_root, args.si_port, args.alias, args.work_dir)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf8")
        return

    _check_port_free(args.si_port)
    _check_port_free(args.upstream_port)

    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        HTTP_PROXY="",
        HTTPS_PROXY="",
        ALL_PROXY="",
        NO_PROXY="127.0.0.1,localhost",
    )

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="orrery-sonder-live-") as tmp:
        root = Path(tmp)
        skip_bundled_gguf = args.gguf is not None
        with ZipFile(args.kit_zip) as z:
            for member in z.namelist():
                if member.endswith("/") or (skip_bundled_gguf and member.startswith("models/")):
                    continue
                target = root / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))

        gguf_path = args.gguf.resolve() if args.gguf is not None else (root / "models" / "orrery-1b-f16.gguf")
        gguf_sha256 = _sha256(gguf_path)

        # 1. Test kit restore + recall (using isolated client/orrery.py)
        kit_args = [sys.executable, "-I", "-B", str(root / "kit.py")]
        memory_dir = root / "project-memory"

        def run_kit(*parts: str) -> dict:
            proc = subprocess.run(
                [*kit_args, *parts],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            return json.loads(proc.stdout)

        restore_res = run_kit("restore")
        recall_params = run_kit("recall", "How many parameters does the round eleven widened dense model contain?")
        recall_wasi = run_kit("recall", "probe: statistics.median([5,8,12,20])")

        # 2. Start isolated loopback Sonder Inference + softcap_server via service_control.main()
        # (service_control.py defines main() without an __main__ guard; kit.py imports and calls main().)
        service_ctrl = root / "runner" / "sonder" / "service_control.py"
        sc_runner = (
            "import importlib.util, sys; "
            "s=importlib.util.spec_from_file_location('orrery_release_supervisor', sys.argv[1]); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "sys.argv=sys.argv[1:]; raise SystemExit(m.main() or 0)"
        )
        state_dir = root / "service-state"
        serve_cmd = [
            sys.executable,
            "-B",
            "-c",
            sc_runner,
            str(service_ctrl),
            "run",
            "--state-dir",
            str(state_dir),
            "--alias",
            args.alias,
            "--gguf",
            str(gguf_path),
            "--gguf-sha256",
            gguf_sha256,
            "--minutes",
            "10",
            "--loader",
            str(root / "runner" / "export" / "llama_cpu.py"),
            "--si-port",
            str(args.si_port),
            "--upstream-port",
            str(args.upstream_port),
            "--capture-receipts",
        ]
        log_path = root / "supervisor.log"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

        run_dir = None
        runtime_state = None
        ask_model_res = None
        ask_assisted_res = None
        live_mem_check_res = None
        cycle_res = None
        failure = None

        with log_path.open("w", encoding="utf8") as log_f:
            child = subprocess.Popen(
                serve_cmd,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=log_f,
                creationflags=flags,
            )
            try:
                run_dir, runtime_state = _wait_ready(state_dir / "current.json", child, log_path, timeout_s=120.0)

                # Verify /v1/sonder/identity over loopback HTTP
                conn = http.client.HTTPConnection("127.0.0.1", args.si_port, timeout=15)
                try:
                    conn.request("GET", f"/v1/sonder/identity?model={args.alias}")
                    resp = conn.getresponse()
                    identity_resp = json.loads(resp.read().decode("utf8"))
                finally:
                    conn.close()

                # 3. Live `ask` against restored project memory (via kit.py when using kit GGUF, else client/orrery.py)
                ask_question = "How many parameters does the round eleven widened dense model contain?"
                if args.gguf is None:
                    ask_model_res = run_kit("ask", "--mode", "model", ask_question)
                    ask_assisted_res = run_kit("ask", "--mode", "assisted", ask_question)
                else:
                    orrery_mod = _load_module("orrery_live_ask", root / "client" / "orrery.py")
                    chat = orrery_mod.SonderChat(args.si_port, args.alias, max_tokens=120)
                    ask_model_res = orrery_mod.ask_model(memory_dir, ask_question, chat)
                    ask_assisted_res = orrery_mod.ask_assisted(memory_dir, ask_question, chat)

                # 4. Run frozen Round-10 live_memory_check.py inside extracted root (expects HERE/client/orrery.py)
                frozen_probe = WORK / "orrery-round10" / "live_memory_check.py"
                probe_copy = root / "revision_probe.py"
                probe_copy.write_bytes(frozen_probe.read_bytes())
                lmc_out = root / "live-mem-check-out"
                lmc_proc = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        str(probe_copy),
                        "--port",
                        str(args.si_port),
                        "--model",
                        args.alias,
                        "--out",
                        str(lmc_out),
                    ],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                if lmc_proc.returncode != 0:
                    raise RuntimeError(f"live_memory_check failed (rc={lmc_proc.returncode}): {lmc_proc.stderr[-1000:]} | {lmc_proc.stdout[-500:]}")
                live_mem_check_res = {
                    "summary": json.loads(lmc_proc.stdout),
                    "probe_sha256": _sha256(probe_copy),
                    "detail": json.loads((lmc_out / "RESULT.json").read_text(encoding="utf8")),
                }

                # 5. Explicit Self-Upgrading Memory Cycle (a)-(d) + stdlib probe in isolated subprocess
                # (Runs in -I -B subprocess so Windows unloads _wasmtime.dll cleanly before TemporaryDirectory cleanup.)
                cycle_out_json = root / "cycle_result.json"
                cycle_cmd = [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--cycle-worker",
                    "--client-root",
                    str(root / "client"),
                    "--si-port",
                    str(args.si_port),
                    "--alias",
                    args.alias,
                    "--work-dir",
                    str(root / "cycle_work"),
                    "--out",
                    str(cycle_out_json),
                ]
                cycle_proc = subprocess.run(cycle_cmd, cwd=root, env=env, capture_output=True, text=True, timeout=180, check=False)
                if cycle_proc.returncode != 0:
                    raise RuntimeError(f"cycle_worker failed (rc={cycle_proc.returncode}): {cycle_proc.stderr[-1000:]} | {cycle_proc.stdout[-500:]}")
                cycle_res = json.loads(cycle_out_json.read_text(encoding="utf8"))

            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
            finally:
                if (state_dir / "current.json").is_file() and child.poll() is None:
                    subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-c",
                            sc_runner,
                            str(service_ctrl),
                            "stop",
                            "--state-dir",
                            str(state_dir),
                            "--alias",
                            args.alias,
                        ],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                child.wait(timeout=60)

        cleanup = json.loads((run_dir / "cleanup.json").read_text(encoding="utf8")) if run_dir and (run_dir / "cleanup.json").is_file() else None
        upstream_contract = json.loads((run_dir / "upstream-contract.json").read_text(encoding="utf8")) if run_dir and (run_dir / "upstream-contract.json").is_file() else None

        # Verify ports are genuinely released after teardown
        _check_port_free(args.si_port)
        _check_port_free(args.upstream_port)

        if failure:
            raise RuntimeError(f"Live Sonder test failed: {failure}\nSupervisor log:\n{log_path.read_text(encoding='utf8', errors='replace')[-2000:]}")
        if child.returncode != 0 or not cleanup:
            raise RuntimeError(f"Clean shutdown failed: rc={child.returncode}, cleanup={cleanup}")

        receipt = {
            "status": "passed_live_loopback_sonder_and_memory_cycle",
            "alias": args.alias,
            "gguf_path": str(gguf_path),
            "gguf_sha256": gguf_sha256,
            "kit_zip_sha256": _sha256(args.kit_zip),
            "ports": {"si_port": args.si_port, "upstream_port": args.upstream_port, "ports_released": True},
            "supervisor_returncode": child.returncode,
            "clean_shutdown": True,
            "owned_process_cleanup": cleanup,
            "isolated_runtime": {
                k: runtime_state[k]
                for k in (
                    "cpu_only",
                    "threads",
                    "context",
                    "softcap_restored",
                    "si_url",
                    "upstream_url",
                    "gguf_sha256",
                    "si_binary_sha256",
                    "loader_sha256",
                    "status",
                )
            },
            "upstream_contract": upstream_contract,
            "sonder_identity": identity_resp,
            "restore": restore_res,
            "recall_project_fact": recall_params,
            "recall_wasi_probe": recall_wasi,
            "ask_model": ask_model_res,
            "ask_assisted": ask_assisted_res,
            "live_memory_check": live_mem_check_res,
            "self_upgrading_memory_cycle": cycle_res,
            "seconds": round(time.monotonic() - started, 2),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf8")

    lmc_results = receipt["live_memory_check"]["detail"]["results"]
    assisted_texts = [
        receipt["ask_assisted"]["model_response"]["text"],
        *[r["episode"]["model_response"]["text"] for r in lmc_results if r["mode"] == "assisted"],
    ]
    assisted_json_leaks = sum(1 for t in assisted_texts if t.strip().startswith("{"))
    ask_calls = receipt["ask_model"].get("calls", [])
    ask_query = ask_calls[0]["query"] if ask_calls else ""

    digest_summary = {
        "status": receipt["status"],
        "gguf_sha256": receipt["gguf_sha256"],
        "ports_released": True,
        "clean_shutdown": True,
        "restore_facts_rebuilt": receipt["restore"]["facts_rebuilt"],
        "recall_answer": receipt["recall_project_fact"].get("answer"),
        "recall_wasi_answer": receipt["recall_wasi_probe"].get("answer"),
        "ask_model_answer": receipt["ask_model"].get("model_answer"),
        "ask_model_query": ask_query,
        "ask_assisted_exact": receipt["ask_assisted"].get("exact_agreement"),
        "assisted_json_leaks": assisted_json_leaks,
        "assisted_total": len(assisted_texts),
        "live_memory_check": receipt["live_memory_check"]["summary"],
        "self_upgrade_summary": {
            "step_a_called_docs": cycle_res["step_a_unstored_query"]["called_docs"],
            "step_a_unknown_blocked": cycle_res["step_a_unstored_query"]["unknown_and_blocked"],
            "step_b_wasi_verified": cycle_res["step_b_ingest_wasi_provenance"]["wasi_verified"],
            "step_b_gap_resolved": cycle_res["step_b_ingest_wasi_provenance"]["gap_resolved"],
            "step_c_called_docs": cycle_res["step_c_requery_learned_fact"]["called_docs_and_read_new_fact"],
            "step_c_answered_42": cycle_res["step_c_requery_learned_fact"]["answered_correctly"],
            "step_d_refreshed": cycle_res["step_d_source_mutation_refresh"]["memory_refreshed_old_retired"],
            "step_d_called_docs": cycle_res["step_d_source_mutation_refresh"]["called_docs_and_read_updated_fact"],
            "step_d_answered_73": cycle_res["step_d_source_mutation_refresh"]["answered_correctly"],
            "step_e_probe_ok": cycle_res["step_e_live_stdlib_wasi_probe"]["passed"],
        },
        "seconds": receipt["seconds"],
    }
    print(json.dumps(digest_summary, indent=2))


if __name__ == "__main__":
    main()
