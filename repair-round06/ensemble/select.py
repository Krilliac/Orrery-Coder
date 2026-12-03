"""Public-test selector for trusted authored Python cases; candidate code runs in WASI."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import argparse
import hashlib
import json
import os
import sys
import sysconfig
import tempfile
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def safe_case(case):
    identifier = case["id"]
    if not isinstance(identifier, str) or not identifier or len(identifier) > 100 or any(
        not (c.isascii() and (c.isalnum() or c in "-_")) for c in identifier
    ):
        raise ValueError("Unsafe case ID")
    name = case["path"]
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Unsafe case path")
    path = PurePosixPath(name)
    if path.is_absolute() or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError("Unsafe case path")
    if any(PureWindowsPath(p).is_reserved() or p.endswith((" ", ".")) or
           any(ord(c) < 32 or c in '<>"|?*' for c in p) for p in path.parts):
        raise ValueError("Unsafe Windows case path")
    if not isinstance(case["source"], str) or not isinstance(case["tests"], list):
        raise ValueError("Expected source string and list of public tests")
    if not all(isinstance(test, str) for test in case["tests"]):
        raise ValueError("Expected public test strings")


def pool(path, ids, count, approved_public_hashes):
    rows = {}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError("Duplicate candidate ID")
        rows[row["id"]] = row
    if set(rows) != set(ids):
        raise ValueError("Candidate IDs must exactly match selected public cases")
    if any(len(row["candidates"]) < count for row in rows.values()):
        raise ValueError("Insufficient proposals")
    receipt = Path(path).with_name("generation.json")
    checked = {"candidate_sha256": sha(path), "receipt_verified": False}
    if receipt.exists():
        metadata = read(receipt)
        if not metadata.get("complete") or metadata.get("candidates_sha256") != sha(path):
            raise ValueError("Candidate completion/hash receipt mismatch")
        if metadata.get("public_sha256") and metadata["public_sha256"] not in approved_public_hashes:
            raise ValueError("Candidate public input hash mismatch")
        checked.update(receipt_verified=True, receipt_sha256=sha(receipt))
    return rows, checked


def select(args):
    started = time.perf_counter()
    cases = read(args.cases)
    for case in cases:
        safe_case(case)  # Validate all names before any workspace construction.
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate public case ID")
    approved = {sha(args.cases)}
    if args.protocol:
        protocol = read(args.protocol)
        sealed = {protocol.get("public_sha256"), protocol.get("prepared_public_sha256")}
        if sha(args.cases) not in sealed:
            raise ValueError("Public cases differ from protocol")
        approved.update(sealed - {None})
    if args.ids:
        wanted = args.ids.split(",")
        indexed = {c["id"]: c for c in cases}
        if len(set(wanted)) != len(wanted) or set(wanted) - indexed.keys():
            raise ValueError("Duplicate or unknown selected ID")
        cases = [indexed[key] for key in wanted]
    ids = [c["id"] for c in cases]
    main, main_check = pool(args.main, ids, 4 if args.mode == "solo4" else 2, approved)
    pools = {"main": main}
    receipts = {"main": main_check}
    if args.mode == "2+2":
        if not args.node:
            raise ValueError("2+2 requires --node")
        pools["node"], receipts["node"] = pool(args.node, ids, 2, approved)
        for identifier in ids:
            hashes = {p[identifier].get("prompt_token_sha256") for p in pools.values()} - {None}
            if len(hashes) > 1:
                raise ValueError("Main/node prompt token hashes differ")
    # These imports are trusted installed Orrery code; candidate text is never imported.
    sys.path.insert(0, str(args.orrery_root.resolve()))
    if args.wasm_site:
        sys.path.append(str(args.wasm_site.resolve()))
    if not os.environ.get("PROCESSOR_ARCHITECTURE") and sysconfig.get_platform() == "win-amd64":
        os.environ["PROCESSOR_ARCHITECTURE"] = "AMD64"
    from orrery.tool_protocol import parse_action
    from orrery.workspace_tools import WorkspaceTools
    from orrery.wasm_python_eval import WasmPythonJudge
    order = [("main", 0), ("node", 0), ("main", 1), ("node", 1)] if args.mode == "2+2" else [("main", i) for i in range(4)]
    judge = WasmPythonJudge(args.wasm_runtime, seconds=1.5, fuel=3000000000, memory_mib=192, output_bytes=1800)
    results = []
    try:
        with tempfile.TemporaryDirectory(prefix="orrery-selector-") as scratch:
            for case in cases:
                original_passed = judge.check(case["source"], case["tests"])["passed"]
                attempts = []
                chosen = None
                if not original_passed:
                    for origin, index in order:
                        folder = Path(scratch) / (case["id"] + "-" + origin + str(index))
                        file = folder / case["path"]
                        file.parent.mkdir(parents=True)
                        file.write_text(case["source"], encoding="utf8", newline="\n")
                        attempt = {"chosen": origin + str(index), "source": case["source"], "public_passed": False, "changed": False}
                        try:
                            action = parse_action(pools[origin][case["id"]]["candidates"][index]["text"])
                            if action["tool"] == "edit":
                                receipt = WorkspaceTools(folder, allowed_files=[case["path"]]).run(action)
                                if not receipt["ok"]:
                                    raise ValueError("Edit refused")
                            elif action["tool"] != "final":
                                raise ValueError("Expected edit or final proposal")
                            attempt["source"] = file.read_text(encoding="utf8")
                            attempt["changed"] = attempt["source"] != case["source"]
                            attempt["public_passed"] = judge.check(attempt["source"], case["tests"])["passed"]
                        except (ValueError, KeyError, TypeError) as error:
                            attempt["error"] = str(error)
                        attempts.append(attempt)
                        if attempt["changed"] and attempt["public_passed"]:
                            chosen = attempt
                            break
                if original_passed:
                    chosen = {"chosen": "safe_original", "source": case["source"], "public_passed": True, "changed": False}
                elif chosen is None:
                    chosen = {**attempts[0], "fallback": True}
                results.append({"id": case["id"], "path": case["path"], "family": case.get("family"), "original_public_passed": original_passed, "attempts": attempts, **chosen})
    finally:
        judge.close()
    result = {"complete": True, "mode": args.mode, "hidden_tests_read": False, "cases_sha256": sha(args.cases), "selector_sha256": sha(__file__), "inputs": receipts, "seconds": time.perf_counter() - started, "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps({"tasks": len(results), "public_passed": sum(r["public_passed"] for r in results), "seconds": result["seconds"], "selection_sha256": sha(args.out)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--node", type=Path)
    parser.add_argument("--mode", choices=["2+2", "solo4"], default="2+2")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--ids", help="Optional comma-separated IDs, in selection order")
    parser.add_argument("--orrery-root", type=Path, required=True)
    parser.add_argument("--wasm-runtime", type=Path, required=True)
    parser.add_argument("--wasm-site", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    select(parser.parse_args())
