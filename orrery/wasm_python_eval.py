"""Evaluate ordinary Python inside capability-limited CPython/WASI.

The host passes candidate source as data to a verified CPython WebAssembly module.
Only its verified read-only standard library is mounted. No environment, stdin,
network socket, process or user-directory capability is inherited.

Integrity limit (not a host-execution path): candidate code shares the guest CPython process with the
judging loop, so it can read the per-run completion marker and forge a pass. Pass counts are valid for
non-adversarial evaluation only; adversarial use needs a separate trusted judging interpreter.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import secrets
import threading
import time

MODULE_SHA256 = "5ce0cbeb843e6e5abf2d50c7158002e8333c26a40fbe27a7a52e66ee48cf64a8"
RUNTIME_FILES = {
    "bin/python-3.12.0.wasm": MODULE_SHA256,
    "usr/local/lib/python312.zip": "74130c400ba5b818bf58bfc2f41fc075f4350cbb13e53099c84e9c0494ec5444",
    "usr/local/lib/python3.12/os.py": "e36b0a6d4feefa0ec1f15b84abd87f61da6f5db434586467869ff0e5f5e1dc24",
    "usr/local/lib/python3.12/lib-dynload/.empty": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}
WASMTIME_VERSION = "51.0.0"
SOURCE_LIMIT = 32_768
SELECTION_SEED = "orrery-mbpp-wasi-test-v1"


class _GuestRuntime:
    def __init__(self, runtime: Path, fuel=3_000_000_000, memory_mib=192, seconds=2.0, output_bytes=8192):
        import wasmtime

        if importlib.metadata.version("wasmtime") != WASMTIME_VERSION:
            raise RuntimeError(f"This judge requires wasmtime=={WASMTIME_VERSION}")
        self.wasmtime = wasmtime
        self.runtime = Path(runtime).resolve()
        expected = set(RUNTIME_FILES)
        actual = {p.relative_to(self.runtime).as_posix() for p in self.runtime.rglob("*") if p.is_file()}
        if actual != expected:
            raise ValueError("Runtime files differ from the verified release")
        if any(p.is_symlink() for p in self.runtime.rglob("*")):
            raise ValueError("Runtime links are not permitted")
        for name, sha in RUNTIME_FILES.items():
            if hashlib.sha256((self.runtime / name).read_bytes()).hexdigest() != sha:
                raise ValueError(f"Runtime checksum mismatch for {name}")
        if fuel < 1 or not 32 <= memory_mib <= 512 or not 0 < seconds <= 10 or not 1 <= output_bytes <= 65536:
            raise ValueError("Invalid guest resource limits")
        self.fuel = fuel
        self.memory_mib = memory_mib
        self.seconds = seconds
        self.output_bytes = output_bytes
        config = wasmtime.Config()
        config.consume_fuel = True
        config.epoch_interruption = True
        self.engine = wasmtime.Engine(config)
        self.module = wasmtime.Module.from_file(self.engine, str(self.runtime / "bin/python-3.12.0.wasm"))
        self.linker = wasmtime.Linker(self.engine)
        self.linker.define_wasi()
        self._invocation_lock = threading.Lock()

    def check(self, source, tests, imports=()):
        # Epoch interruption affects this engine, so serialize guest invocations.
        with self._invocation_lock:
            return self._check(source, tests, imports)

    def _check(self, source, tests, imports):
        if not isinstance(source, str) or len(source) > SOURCE_LIMIT:
            return {"status": "source_limit", "passed": False, "seconds": 0.0}
        if not tests or any(not isinstance(text, str) or len(text) > SOURCE_LIMIT for text in (*tests, *imports)):
            raise ValueError("Expected bounded nonempty Python assertions")
        nonce = secrets.token_hex(16)
        marker = "ORRERY_WASI_PASS_" + nonce
        # This program is compiled by guest CPython. Candidate definitions live
        # in their own namespace, separate from the judging loop and its stream.
        # Residual integrity risk: the candidate shares a CPython process with
        # this harness and can inspect its frames, code constants and argv. The
        # nonce therefore proves ordinary harness completion only. A host-only
        # nonce cannot authenticate assertion completion with this unmodified
        # interpreter: any guest-callable completion channel is also callable
        # by candidate code. A separate trusted interpreter/judging boundary is
        # required for adversarial evaluation integrity.
        guest = (
            "import sys\n"
            "_stream=sys.stdout\n"
            "_compile=compile\n"
            "_exec=exec\n"
            "_source=" + repr(source) + "\n"
            "_tests=" + repr(list(tests)) + "\n"
            "_imports=" + repr(list(imports)) + "\n"
            "for _test in _tests:\n"
            "    _namespace={'__name__':'__candidate__'}\n"
            "    for _imp in _imports:\n"
            "        _exec(_compile(_imp,'<test-import>','exec'),_namespace)\n"
            "    _exec(_compile(_source,'<candidate>','exec'),_namespace)\n"
            "    _exec(_compile(_test,'<official-test>','exec'),_namespace)\n"
            "_stream.write(" + repr("\n" + marker + "\n") + ")\n"
            "_stream.flush()\n"
        )
        wasm = self.wasmtime
        wasi = wasm.WasiConfig()
        # -I implies -E and would ignore the fixed PYTHONHASHSEED. With a
        # capability-limited filesystem and explicitly supplied environment,
        # disable site/user paths directly while honoring the deterministic seed.
        wasi.argv = ["python", "-B", "-s", "-P", "-S", "-c", guest]
        wasi.env = [("PYTHONHOME", "/usr/local"), ("PYTHONDONTWRITEBYTECODE", "1"), ("PYTHONHASHSEED", "0")]
        wasi.preopen_dir(str(self.runtime / "usr/local/lib"), "/usr/local/lib", fs_mutable=False)
        chunks = []
        stdout_chunks = []
        count = 0
        output_limited = False

        def capture(data, *, stdout=False):
            nonlocal count, output_limited
            remaining = self.output_bytes - count
            if remaining > 0:
                chunks.append(data[:remaining])
                if stdout:
                    stdout_chunks.append(data[:remaining])
                count += min(remaining, len(data))
            if len(data) > remaining:
                output_limited = True
            # Discard excess output while fuel and epoch bounds remain active.
            return len(data)

        wasi.stdout_custom = lambda data: capture(data, stdout=True)
        wasi.stderr_custom = capture
        store = wasm.Store(self.engine)
        store.set_fuel(self.fuel)
        store.set_limits(memory_size=self.memory_mib * 1024 * 1024, table_elements=100_000,
                         instances=2, tables=2, memories=2)
        store.set_epoch_deadline(1)
        store.set_wasi(wasi)
        stopped = threading.Event()

        def watchdog():
            if not stopped.wait(self.seconds):
                self.engine.increment_epoch()

        clock = threading.Thread(target=watchdog, daemon=True)
        started = time.monotonic()
        clock.start()
        status = "failed"
        detail = None
        try:
            instance = self.linker.instantiate(store, self.module)
            instance.exports(store)["_start"](store)
            status = "completed"
        except wasm.ExitTrap as error:
            detail = f"guest_exit_{error.code}"
            if error.code == 0:
                status = "completed"
        except wasm.Trap as error:
            text = str(error)
            status = "resource_limit"
            detail = "fuel" if "fuel" in text else "time" if "interrupt" in text else "guest_trap"
        except wasm.WasmtimeError as error:
            if "memory" not in str(error).lower():
                raise
            status, detail = "resource_limit", "guest_memory"
        finally:
            stopped.set()
            clock.join()
        output = b"".join(chunks).decode("utf-8", errors="replace")
        if output_limited:
            status, detail = "output_limit", "stdout_stderr_limit"
        elif status == "completed":
            stdout_lines = b"".join(stdout_chunks).decode("utf-8", errors="replace").splitlines()
            status = "passed" if stdout_lines and stdout_lines[-1] == marker else "failed"
            detail = None if status == "passed" else "missing_completion_marker"
        if status == "failed" and "MemoryError" in output:
            status, detail = "resource_limit", "guest_memory"
        return {"status": status, "passed": status == "passed", "detail": detail,
                "seconds": round(time.monotonic() - started, 6),
                "fuel_used": self.fuel - store.get_fuel(),
                "output": output.replace(marker, "<completion-marker>")}

    def provenance(self):
        return {"engine": "wasmtime", "engine_version": WASMTIME_VERSION,
                "python": "CPython 3.12.0 wasm32-wasi", "runtime_files_sha256": RUNTIME_FILES,
                "fuel_per_task": self.fuel, "memory_mib_per_task": self.memory_mib,
                "seconds_per_task": self.seconds, "output_bytes_per_task": self.output_bytes,
                "preopens": ["/usr/local/lib (read only)"], "inherited_environment": False,
                "inherited_stdin": False, "inherited_network_sockets": False,
                "guest_environment": {"PYTHONHOME": "/usr/local", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"},
                "guest_python_flags": ["-B", "-s", "-P", "-S"],
                "completion_proof": "exit zero and final stdout nonce line",
                "completion_residual_risk": "candidate can inspect harness frames, constants and argv in shared guest CPython",
                "candidate_execution": "CPython inside WebAssembly only"}


def _worker_main(connection, runtime, options):
    try:
        judge = _GuestRuntime(Path(runtime), **options)
        connection.send({"ready": True, "provenance": judge.provenance()})
        while True:
            request = connection.recv()
            if request is None:
                break
            connection.send(judge.check(*request))
    except EOFError:
        pass
    except BaseException as error:
        connection.send({"worker_error": type(error).__name__ + ": " + str(error)})
    finally:
        connection.close()


class WasmPythonJudge:
    """Keep a parent deadline outside the guest and its potentially blocking WASI calls."""

    def __init__(self, runtime: Path, fuel=3_000_000_000, memory_mib=192, seconds=2.0, output_bytes=8192):
        self.runtime = str(Path(runtime).resolve())
        self.options = {"fuel": fuel, "memory_mib": memory_mib, "seconds": seconds, "output_bytes": output_bytes}
        self._lock = threading.Lock()
        self._worker = None
        self._connection = None
        self._start()

    def _start(self):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        worker = context.Process(target=_worker_main, args=(child, self.runtime, self.options), daemon=True)
        worker.start()
        child.close()
        self._worker, self._connection = worker, parent
        if not parent.poll(15):
            self.close()
            raise RuntimeError("WASI worker initialization timed out")
        ready = parent.recv()
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(ready.get("worker_error", "WASI worker failed to initialize"))
        self._provenance = ready["provenance"]
        self._provenance["parent_wall_deadline_seconds"] = self.options["seconds"] + 0.25
        self._provenance["worker_process"] = "Dedicated spawned worker, terminated at deadline"

    def check(self, source, tests, imports=()):
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self.close()
                self._start()
            began = time.monotonic()
            self._connection.send((source, tests, imports))
            if not self._connection.poll(self.options["seconds"] + 0.25):
                self.close()
                return {"status": "resource_limit", "passed": False, "detail": "parent_wall_deadline",
                        "seconds": round(time.monotonic() - began, 6), "output": ""}
            result = self._connection.recv()
            if "worker_error" in result:
                self.close()
                raise RuntimeError(result["worker_error"])
            return result

    def provenance(self):
        return self._provenance

    def close(self):
        worker = self._worker
        self._worker = None
        if worker is not None:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=2)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=2)
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __del__(self):
        self.close()


def prepare_suite(source, out, judge, count=60):
    rows = json.loads(source.read_text(encoding="utf-8"))
    provenance_path = source.with_name("source.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}
    tasks, audit = [], []
    for row in rows:
        result = judge.check(row["code"], row["test_list"], row.get("test_imports", ()))
        audit.append({"task_id": row["task_id"], **result})
        if result["passed"]:
            # Prompts require tested function names, without disclosing assertions.
            import ast
            definitions = {n.name: n for n in ast.parse(row["code"]).body if isinstance(n, ast.FunctionDef)}
            referenced = {
                n.func.id for test in row["test_list"] for n in ast.walk(ast.parse(test))
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in definitions
            }
            signatures = [f"def {name}({ast.unparse(definitions[name].args)}):" for name in sorted(referenced)]
            if not signatures:
                audit[-1]["selection_exclusion"] = "no_tested_function"
                continue
            tasks.append({"id": f"mbpp-wasi-{row['task_id']}", "task_id": row["task_id"],
                          "prompt": row["prompt"].strip() + "\n\nImplement these exact Python interfaces:\n"
                                    + "\n".join(signatures) + "\nReturn Python code only.",
                          "entry_point": sorted(referenced)[0], "reference": row["code"],
                          "tests": row["test_list"], "test_imports": row.get("test_imports", [])})
    tasks.sort(key=lambda t: hashlib.sha256(f"{SELECTION_SEED}:{t['task_id']}".encode()).hexdigest())
    if len(tasks) < count:
        raise ValueError(f"Only {len(tasks)} compatible tasks, requested {count}")
    suite = {"suite": SELECTION_SEED, "source": provenance, "source_records": len(rows),
             "source_json_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
             "reference_passed_records": sum(row["passed"] for row in audit),
             "eligible_records": len(tasks), "selection_seed": SELECTION_SEED,
             "selection": "First fixed-hash ordered task IDs among official references passing original assertions",
             "judge": judge.provenance(), "tasks": tasks[:count]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "suite.json").write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "oracle-audit.jsonl").write_text("".join(json.dumps(row) + "\n" for row in audit), encoding="utf-8")
    return {"source_records": len(rows), "reference_passed_records": suite["reference_passed_records"],
            "eligible_records": len(tasks), "selected_records": count,
            "statuses": dict(Counter(row["status"] for row in audit)),
            "suite_sha256": hashlib.sha256((out / "suite.json").read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--export-prompts", type=Path)
    parser.add_argument("--completions", type=Path)
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.suite and args.export_prompts:
        suite = json.loads(args.suite.read_text(encoding="utf-8"))
        args.export_prompts.parent.mkdir(parents=True, exist_ok=True)
        args.export_prompts.write_text("".join(json.dumps({k: row[k] for k in ("id", "prompt", "entry_point")}) + "\n"
                                             for row in suite["tasks"]), encoding="utf-8")
        print(json.dumps({"prompts": len(suite["tasks"]), "path": str(args.export_prompts)}))
        return
    judge = WasmPythonJudge(args.runtime)
    if args.prepare:
        if not args.out or args.count < 1:
            parser.error("--prepare requires --out and positive --count")
        print(json.dumps(prepare_suite(args.prepare, args.out, judge, args.count)))
        return
    if not args.suite or not args.out:
        parser.error("--suite and --out are required for scoring")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = suite["tasks"]
    if args.references:
        answers = {row["id"]: row["reference"] for row in tasks}
    elif args.completions:
        answers = {}
        with args.completions.open(encoding="utf-8") as source:
            for line in source:
                if len(line) > SOURCE_LIMIT * 4:
                    raise ValueError("Completion row exceeds limit")
                row = json.loads(line)
                if row["id"] in answers or not isinstance(row.get("completion"), str):
                    raise ValueError("Duplicate task ID or invalid completion")
                answers[row["id"]] = row["completion"]
        unknown = answers.keys() - {row["id"] for row in tasks}
        if unknown:
            raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
    else:
        parser.error("Choose --references or --completions")
    results = []
    from .eval_coder import ResourceLimit, source_from_completion
    for task in tasks:
        try:
            answer = source_from_completion(answers.get(task["id"], ""))
        except ResourceLimit:
            result = {"status": "source_limit", "passed": False, "detail": "source_length", "seconds": 0.0}
        else:
            result = judge.check(answer, task["tests"], task["test_imports"])
        results.append({"id": task["id"], "kind": task.get("kind", "function_implementation"), **result})
    passed = sum(row["passed"] for row in results)
    scope = ("Official sanitized MBPP test subset, CPython WASI semantics"
             if suite["source"].get("configuration") == "sanitized"
             else "Independent applied Python repairs, CPython WASI semantics")
    summary = {"suite": suite["suite"], "scope": scope,
               "tasks": len(tasks), "passed": passed, "pass_at_1": passed / len(tasks),
               "reference_self_check": args.references,
               "suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
               "judge_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "judge": judge.provenance(), "source": suite["source"]}
    summary["by_kind"] = {
        kind: {"tasks": sum(row["kind"] == kind for row in results),
               "passed": sum(row["kind"] == kind and row["passed"] for row in results)}
        for kind in sorted({row["kind"] for row in results})
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results), encoding="utf-8")
    print(json.dumps(summary))
    return 1 if args.references and passed != len(tasks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
