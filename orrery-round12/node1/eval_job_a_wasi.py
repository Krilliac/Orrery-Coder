"""Score Job A greedy held-out actions in pinned WASI (CPU-only, zero GPU usage)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
REPO = WORK / "publish-orrery" / "repository"
ROUND11 = WORK / "orrery-round11"
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")
WASM_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))

from orrery.tool_protocol import parse_action
from orrery.wasm_python_eval import WasmPythonJudge


def load_cases() -> dict[str, dict]:
    cases = {}
    for line in (ROUND11 / "refinement" / "corpus" / "dev.jsonl").read_text(encoding="utf8").splitlines():
        if line.strip():
            r = json.loads(line)
            cases[r["id"]] = r
    for line in (ROUND11 / "quality" / "admitted" / "code-dev.jsonl").read_text(encoding="utf8").splitlines():
        if line.strip():
            r = json.loads(line)
            cases[r["id"]] = r
    return cases


def score_split(actions: list[dict], cases: dict[str, dict], paired_ids: set[str], judge: WasmPythonJudge) -> dict:
    paired_rep = paired_rep_tot = 0
    paired_wrk = paired_wrk_tot = 0
    adm_rep = adm_rep_tot = 0
    adm_wrk = adm_wrk_tot = 0
    details = []
    for row in actions:
        case = cases[row["id"]]
        code = case["source"]
        keep = row["stage"] == "working"
        try:
            act = parse_action(row["raw"])
        except ValueError:
            act = {}
        kind = act.get("tool")
        args = act.get("args", {})
        if (
            kind == "edit"
            and set(args) == {"path", "old", "new"}
            and args["path"] == case["path"]
            and isinstance(args["old"], str)
            and args["old"]
            and isinstance(args["new"], str)
            and code.count(args["old"]) == 1
        ):
            code = code.replace(args["old"], args["new"], 1)
        passed = bool(judge.check(code, case["tests"] + case["extra_tests"])["passed"])
        correct = (
            kind == "final" and args.get("status", "complete") == "complete" and code == case["source"] and passed
            if keep
            else code != case["source"] and passed
        )
        is_adm = row["id"] not in paired_ids
        if is_adm:
            if keep:
                adm_wrk_tot += 1
                adm_wrk += int(correct)
            else:
                adm_rep_tot += 1
                adm_rep += int(correct)
        else:
            if keep:
                paired_wrk_tot += 1
                paired_wrk += int(correct)
            else:
                paired_rep_tot += 1
                paired_rep += int(correct)
        details.append({
            "id": row["id"],
            "source": "admitted" if is_adm else "paired",
            "stage": row["stage"],
            "tool": kind,
            "changed": code != case["source"],
            "passed_wasi": passed,
            "correct": correct,
        })
    return {
        "paired_repairs": paired_rep,
        "paired_repair_total": paired_rep_tot,
        "paired_working": paired_wrk,
        "paired_working_total": paired_wrk_tot,
        "admitted_repairs": adm_rep,
        "admitted_repair_total": adm_rep_tot,
        "admitted_working": adm_wrk,
        "admitted_working_total": adm_wrk_tot,
        "details": details,
    }


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=HERE / "rx-repair-delta")
    args = p.parse_args()
    target = args.dir / "heldout_actions.json"
    data = json.loads(target.read_text(encoding="utf8"))
    cases = load_cases()
    paired_ids = {
        json.loads(line)["id"]
        for line in (ROUND11 / "refinement" / "corpus" / "dev.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    }
    judge = WasmPythonJudge(WASM_RUNTIME, seconds=1, fuel=3_000_000_000, memory_mib=192, output_bytes=1600)
    try:
        base = score_split(data["baseline_actions"], cases, paired_ids, judge)
        sel = score_split(data["selected_actions"], cases, paired_ids, judge)
    finally:
        judge.close()
    out = {
        "baseline_wasi": {k: v for k, v in base.items() if k != "details"},
        "selected_wasi": {k: v for k, v in sel.items() if k != "details"},
        "baseline_details": base["details"],
        "selected_details": sel["details"],
    }
    (args.dir / "wasi_eval.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"baseline_wasi": out["baseline_wasi"], "selected_wasi": out["selected_wasi"]}, indent=2))


if __name__ == "__main__":
    main()
