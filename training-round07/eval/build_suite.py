"""Seal original grouped fixtures with independent WASI behavioral proofs."""
from pathlib import Path
import hashlib
import json
import tempfile
from common import H, ROOT, TOOL_SYSTEM, WorkspaceTools, judge_open, observation_content, runner, sha, wire, write
from cases import CASES


def main():
    if (H / "protocol.json").exists():
        raise FileExistsError("Benchmark is already sealed")
    families = [case["public"]["family"] for case in CASES]
    if len(families) != 40 or len(set(families)) != 40:
        raise ValueError("Expected forty independent named families")
    proof = []
    judge = judge_open()
    groups = {split: {"public": [], "private": [], "prepared": []} for split in ("dev", "final")}
    try:
        with tempfile.TemporaryDirectory(dir=H) as scratch:
            for item in CASES:
                case, secret = item["public"], item["private"]
                original = judge.check(case["source"], case["tests"])
                reference = judge.check(secret["reference"], case["tests"] + secret["hidden"])
                working = case["kind"] == "working_control"
                if not reference["passed"] or original["passed"] != working:
                    raise ValueError((case["id"], "oracle validation", original, reference))
                if working and not judge.check(case["source"], secret["hidden"])["passed"]:
                    raise ValueError("Working control hidden check failed")
                location = Path(scratch) / case["id"]
                file = location / case["path"]
                file.parent.mkdir(parents=True)
                file.write_text(case["source"], encoding="utf-8", newline="\n")
                tools = WorkspaceTools(location, allowed_files=[case["path"]], test_runner=runner(case, judge))
                rd, tr = {"tool": "read", "args": {"path": case["path"]}}, {"tool": "tests", "args": {}}
                ro, to = tools.run(rd), tools.run(tr)
                if not ro["ok"] or to["returncode"] != (0 if working else 1):
                    raise ValueError("Unexpected public tool receipt")
                messages = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": case["request"]},
                    {"role": "assistant", "content": wire(rd)}, {"role": "tool", "content": observation_content(ro)},
                    {"role": "assistant", "content": wire(tr)}, {"role": "tool", "content": observation_content(to)}]
                group = groups[case["split"]]
                group["public"].append(case)
                group["private"].append(secret)
                group["prepared"].append({**case, "messages": messages})
                proof.append({"id": case["id"], "split": case["split"], "family": case["family"], "kind": case["kind"],
                    "original_public_passed": original["passed"], "reference_all_passed": reference["passed"],
                    "hidden_assertions": len(secret["hidden"]), "messages_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()})
    finally:
        judge.close()
    seals = {}
    for split, group in groups.items():
        path = H / split
        path.mkdir(exist_ok=False)
        for key, filename in (("public", "public.json"), ("private", "private.json"), ("prepared", "prepared-public.json")):
            write(path / filename, group[key])
        seals[split] = {"tasks": len(group["public"]), "repairs": sum(c["kind"] == "repair" for c in group["public"]),
            "controls": sum(c["kind"] == "working_control" for c in group["public"]),
            **{name.replace(".json", "").replace("-", "_") + "_sha256": sha(path / name) for name in ("public.json", "private.json", "prepared-public.json")}}
    protocol = {"schema": "round07-independent-repairs-v1", "splits": seals, "families_disjoint": True,
        "generation": {"greedy": 1, "samples": 3, "max_candidates": 4, "temperature": 0.8, "top_p": 0.95,
            "max_new_tokens": 160, "seed_base": 707191, "seed_stride": 13, "sample_seed_offset": 1},
        "proposal_selection": "Native first proposal; public_K chooses first valid public-passing proposal among up to four in fixed order, otherwise native first. Working controls also report a safe-original guard separately; raw native behavior never masked.",
        "model_candidates_in_tiebreak_order": ["start", "minute-030", "minute-060", "minute-090", "minute-120", "minute-150", "last"],
        "model_selection": "Eligible candidates have dev native-greedy working-control damage no greater than starting adapter. Rank by dev repair public_K all-test passes descending, native-greedy all-test passes descending, then earlier candidate in frozen checkpoint order. Selection uses dev only and freezes candidate/score hashes before final prompts are released. No later model may be added after scores are seen.",
        "confirmation": "Once-only pairwise starting adapter versus selected model on twenty fresh repair families and four working controls. Both public selections freeze before hidden loading. No final outcome may change model selection.",
        "execution": "CPython3.12 WASI;192MiB guest memory,3B fuel,1.5sec guest deadline; bounded parent worker; no host candidate execution, filesystem/network/process capabilities unavailable except read-only interpreter stdlib."}
    write(H / "protocol.json", protocol)
    write(H / "verification.json", {"protocol_sha256": sha(H / "protocol.json"), "proof": proof})
    print(json.dumps({"sealed": len(proof), "splits": seals, "protocol_sha256": sha(H / "protocol.json")}))


if __name__ == "__main__":
    main()
