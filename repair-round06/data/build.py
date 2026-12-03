"""Build verified literal-repair preference pairs with explicit no-op negatives."""
from pathlib import Path
import ast
from collections import Counter
import difflib
import hashlib
import json
import os
import sys
import sysconfig
import tempfile
import time

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
ROOT = Path(r"D:/CodexScratch/orrery-coder-20261201")
REPO = ROOT / "worktree"
if sysconfig.get_platform() == "win-amd64":
    os.environ.setdefault("PROCESSOR_ARCHITECTURE", "AMD64")
sys.path.insert(0, str(REPO))
sys.path.append(str(ROOT / "eval/wasm/runtime-env/Lib/site-packages"))
os.environ.update(
    CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
)
from orrery.tool_protocol import TOOL_SYSTEM, parse_action, wire, observation_content
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge


TRAIN_FAMILIES = [
    "inclusive_interval_count", "adjacent_descents", "prefix_before_marker", "right_rotation",
    "last_minimum_index", "alternating_sum", "stable_dedup", "flatten_one_level",
    "nonempty_mean", "empty_product", "mapping_value_sum", "literal_prefix_match",
    "pairwise_difference", "strict_positive_filter", "frequency_count",
]
DEV_FAMILIES = ["max_equal_run", "clamp_interval", "key_intersection"]


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def specification(family, description, source, reference, hard, public, private):
    return dict(family=family, description=description, source=source, reference=reference,
                hard=hard, tests=public, private=private)


def templates():
    return [
        specification("inclusive_interval_count", "Count values inside the inclusive lower and upper bounds.",
            "def $F(values, lower, upper):\n    return sum(lower <= value < upper for value in values)\n",
            "def $F(values, lower, upper):\n    return sum(lower <= value <= upper for value in values)\n",
            "def $F(values, lower, upper):\n    return sum(lower <= value >= upper for value in values)\n",
            ["assert $F([$A, $A+1, $A+2], $A, $A+1) == 2"],
            ["assert $F([], 0, 9) == 0", "assert $F([3,3,4], 3, 3) == 2",
             "assert $F([-4,-3,-2], -4, -2) == 3", "assert $F([0,2,7], 1, 6) == 1"]),
        specification("adjacent_descents", "Count adjacent pairs where the second value is strictly smaller than the first.",
            "def $F(values):\n    return sum(values[i] > values[i-1] for i in range(1, len(values)))\n",
            "def $F(values):\n    return sum(values[i] < values[i-1] for i in range(1, len(values)))\n",
            "def $F(values):\n    return sum(values[i] <= values[i-1] for i in range(1, len(values)))\n",
            ["assert $F([$A+2, $A+1, $A+1, $A]) == 2"],
            ["assert $F([]) == 0", "assert $F([2,2,2]) == 0", "assert $F([4,3,2,1]) == 3",
             "assert $F([-1,-3,0,-5]) == 2"]),
    ]


def all_templates():
    specs = templates()[:2]
    specs.extend([
        specification("prefix_before_marker", "Sum values before the first stop marker, excluding the marker.",
            "def $F(values, stop):\n    total = 0\n    for value in values:\n        total += value\n        if value == stop:\n            break\n    return total\n",
            "def $F(values, stop):\n    total = 0\n    for value in values:\n        if value == stop:\n            break\n        total += value\n    return total\n",
            "def $F(values, stop):\n    return sum(values)\n",
            ["assert $F([$A, $A+3, 9], $A+3) == $A"],
            ["assert $F([], 3) == 0", "assert $F([4,5], 4) == 0", "assert $F([1,2,3], 9) == 6",
             "assert $F([-3,-2,-1], -1) == -5"]),
        specification("right_rotation", "Move the final n values to the front, wrapping n by the input length. Empty input stays empty.",
            "def $F(values, n):\n    if not values:\n        return []\n    n %= len(values)\n    return values[n:] + values[:n]\n",
            "def $F(values, n):\n    if not values:\n        return []\n    n %= len(values)\n    return values[-n:] + values[:-n]\n",
            "def $F(values, n):\n    return values[::-1]\n",
            ["assert $F([$A, $A+1, $A+2, $A+3], 1) == [$A+3, $A, $A+1, $A+2]"],
            ["assert $F([], 3) == []", "assert $F([1,2,3], 0) == [1,2,3]",
             "assert $F([1,2,3], 5) == [2,3,1]", "assert $F([1,2,3], -1) == [2,3,1]"]),
        specification("last_minimum_index", "Return the index of the final occurrence of the smallest value, or -1 for empty input.",
            "def $F(values):\n    best = -1\n    for i, value in enumerate(values):\n        if best == -1 or value < values[best]:\n            best = i\n    return best\n",
            "def $F(values):\n    best = -1\n    for i, value in enumerate(values):\n        if best == -1 or value <= values[best]:\n            best = i\n    return best\n",
            "def $F(values):\n    return 0 if values else -1\n",
            ["assert $F([$A+5, $A, $A+2, $A]) == 3"],
            ["assert $F([]) == -1", "assert $F([7]) == 0", "assert $F([0,0,0]) == 2",
             "assert $F([-3,-2,-3,-1]) == 2"]),
        specification("alternating_sum", "Add values at even indexes and subtract values at odd indexes, starting with plus.",
            "def $F(values):\n    return sum(value if i % 2 else -value for i, value in enumerate(values))\n",
            "def $F(values):\n    return sum(value if i % 2 == 0 else -value for i, value in enumerate(values))\n",
            "def $F(values):\n    return sum(values)\n",
            ["assert $F([$A, 2, 3]) == $A+1"],
            ["assert $F([]) == 0", "assert $F([5]) == 5", "assert $F([-4,2]) == -6",
             "assert $F([2,2,2,2]) == 0"]),
        specification("stable_dedup", "Keep the first occurrence of each value, preserving the original order.",
            "def $F(values):\n    return sorted(set(values))\n",
            "def $F(values):\n    return list(dict.fromkeys(values))\n",
            "def $F(values):\n    return list(values)\n",
            ["assert $F([$A+2, $A, $A+2, $A+1]) == [$A+2, $A, $A+1]"],
            ["assert $F([]) == []", "assert $F([2,2,2]) == [2]", "assert $F(['z','a','z']) == ['z','a']",
             "assert $F([-1,0,-1,2]) == [-1,0,2]"]),
        specification("flatten_one_level", "Flatten a sequence of rows by exactly one level, preserving row and element order.",
            "def $F(rows):\n    return [row for row in rows]\n",
            "def $F(rows):\n    return [value for row in rows for value in row]\n",
            "def $F(rows):\n    return [value * 2 for row in rows for value in row]\n",
            ["assert $F([[$A, $A+1], [], [$A+2]]) == [$A, $A+1, $A+2]"],
            ["assert $F([]) == []", "assert $F([[], []]) == []", "assert $F([[1], [2,3]]) == [1,2,3]",
             "assert $F([[-2,0], [-1]]) == [-2,0,-1]"]),
        specification("nonempty_mean", "Return the arithmetic mean of a nonempty list of numbers.",
            "def $F(values):\n    return sum(values) / (len(values) + 1)\n",
            "def $F(values):\n    return sum(values) / len(values)\n",
            "def $F(values):\n    return sum(values)\n",
            ["assert $F([$A, $A+2]) == $A+1"],
            ["assert $F([5]) == 5", "assert $F([-3,-1]) == -2", "assert $F([0,0,0]) == 0",
             "assert $F([2,4,6,8]) == 5"]),
        specification("empty_product", "Return the product of all numbers, using 1 as the product of an empty list.",
            "def $F(values):\n    total = 0\n    for value in values:\n        total *= value\n    return total\n",
            "def $F(values):\n    total = 1\n    for value in values:\n        total *= value\n    return total\n",
            "def $F(values):\n    total = -1\n    for value in values:\n        total *= value\n    return total\n",
            ["assert $F([$A, $A+1]) == $A * ($A+1)"],
            ["assert $F([]) == 1", "assert $F([0,5]) == 0", "assert $F([-2,3,-4]) == 24",
             "assert $F([7]) == 7"]),
        specification("mapping_value_sum", "Return the sum of a dictionary's numeric values.",
            "def $F(values):\n    return sum(values)\n",
            "def $F(values):\n    return sum(values.values())\n",
            "def $F(values):\n    return sum(values.keys()) * 2\n",
            ["assert $F({1: $A+3, 2: $A+7}) == 2*$A+10"],
            ["assert $F({}) == 0", "assert $F({'a': 4, 'b': -2}) == 2",
             "assert $F({9: 0}) == 0", "assert $F({0: -5, 3: 8}) == 3"]),
        specification("literal_prefix_match", "Count words that start with the literal prefix.",
            "def $F(words, prefix):\n    return sum(word.endswith(prefix) for word in words)\n",
            "def $F(words, prefix):\n    return sum(word.startswith(prefix) for word in words)\n",
            "def $F(words, prefix):\n    return sum(prefix in word for word in words)\n",
            ["assert $F(['abacus', 'zabz', 'ab'], 'ab') == 2"],
            ["assert $F([], 'a') == 0", "assert $F(['a','bb'], '') == 2",
             "assert $F(['xx','xay','ayx'], 'x') == 2", "assert $F(['abc','zabc'], 'abc') == 1"]),
        specification("pairwise_difference", "For each pair return its left value minus its right value.",
            "def $F(pairs):\n    return [left + right for left, right in pairs]\n",
            "def $F(pairs):\n    return [left - right for left, right in pairs]\n",
            "def $F(pairs):\n    return [right - left for left, right in pairs]\n",
            ["assert $F([($A+8,2), (3,$A+1)]) == [$A+6, 2-$A]"],
            ["assert $F([]) == []", "assert $F([(1,5),(-2,-8),(0,0)]) == [-4,6,0]",
             "assert $F([(0,4)]) == [-4]", "assert $F([(-2,3),(8,-1)]) == [-5,9]"]),
        specification("strict_positive_filter", "Return only values strictly greater than zero in their original order.",
            "def $F(values):\n    return [value for value in values if value >= 0]\n",
            "def $F(values):\n    return [value for value in values if value > 0]\n",
            "def $F(values):\n    return [value for value in values if value < 0]\n",
            ["assert $F([-$A, 0, $A]) == [$A]"],
            ["assert $F([]) == []", "assert $F([0,0]) == []", "assert $F([2,1,-4,3]) == [2,1,3]",
             "assert $F([-1,-5]) == []"]),
        specification("frequency_count", "Return a dictionary counting every occurrence of each hashable value.",
            "def $F(values):\n    counts = {}\n    for value in values:\n        counts[value] = 1\n    return counts\n",
            "def $F(values):\n    counts = {}\n    for value in values:\n        counts[value] = counts.get(value, 0) + 1\n    return counts\n",
            "def $F(values):\n    counts = {}\n    for value in values:\n        counts[value] = counts.get(value, 0) - 1\n    return counts\n",
            ["assert $F(['x','x','y']) == {'x': 2, 'y': 1}"],
            ["assert $F([]) == {}", "assert $F([1,1,1]) == {1:3}", "assert $F([0,-1,0]) == {0:2,-1:1}",
             "assert $F(['a','b','a','b','c']) == {'a':2,'b':2,'c':1}"]),
        specification("max_equal_run", "Return the length of the longest consecutive run of equal values, or 0 for empty input.",
            "def $F(values):\n    if not values:\n        return 0\n    best = current = 1\n    for i in range(1, len(values)):\n        if values[i] == values[i-1]:\n            current += 1\n        else:\n            current = 0\n        best = max(best, current)\n    return best\n",
            "def $F(values):\n    if not values:\n        return 0\n    best = current = 1\n    for i in range(1, len(values)):\n        if values[i] == values[i-1]:\n            current += 1\n        else:\n            current = 1\n        best = max(best, current)\n    return best\n",
            "def $F(values):\n    return 1 if values else 0\n",
            ["assert $F([$A,$A,$A+1,$A+1,$A+1]) == 3"],
            ["assert $F([]) == 0", "assert $F([7]) == 1", "assert $F([1,2,3,4]) == 1",
             "assert $F([1,2,2,2,2]) == 4"]),
        specification("clamp_interval", "Clamp a number to the inclusive interval from lower to upper; assume lower <= upper.",
            "def $F(value, lower, upper):\n    return min(lower, max(upper, value))\n",
            "def $F(value, lower, upper):\n    return max(lower, min(upper, value))\n",
            "def $F(value, lower, upper):\n    return value\n",
            ["assert $F($A+9, $A, $A+3) == $A+3"],
            ["assert $F(-4,1,5) == 1", "assert $F(3,1,5) == 3", "assert $F(9,1,5) == 5",
             "assert $F(-2,-4,-1) == -2"]),
        specification("key_intersection", "Return the set of keys that occur in both dictionaries.",
            "def $F(left, right):\n    return set(left) | set(right)\n",
            "def $F(left, right):\n    return set(left) & set(right)\n",
            "def $F(left, right):\n    return set(left) ^ set(right)\n",
            ["assert $F({'a':1,'b':2}, {'b':3,'c':4}) == {'b'}"],
            ["assert $F({}, {}) == set()", "assert $F({'a':1}, {}) == set()",
             "assert $F({1:2,2:3}, {2:0}) == {2}", "assert $F({'x':1}, {'x':9}) == {'x'}"]),
    ])
    return specs


def literal_edit(source, destination, path):
    old_lines, new_lines = source.splitlines(keepends=True), destination.splitlines(keepends=True)
    prefix = 0
    while prefix < min(len(old_lines), len(new_lines)) and old_lines[prefix] == new_lines[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(old_lines) - prefix, len(new_lines) - prefix) and old_lines[-suffix-1] == new_lines[-suffix-1]:
        suffix += 1
    old = "".join(old_lines[prefix:len(old_lines)-suffix if suffix else None])
    new = "".join(new_lines[prefix:len(new_lines)-suffix if suffix else None])
    if not old or source.count(old) != 1:
        old, new = source, destination
    return wire({"tool": "edit", "args": {"path": path, "old": old, "new": new}})


def apply_action(source, response, path):
    action = parse_action(response)
    assert action["tool"] == "edit" and action["args"]["path"] == path
    old, new = action["args"]["old"], action["args"]["new"]
    assert source.count(old) == 1
    return source.replace(old, new)


def authored_tasks():
    result = []
    for spec in all_templates():
        split = "train" if spec["family"] in TRAIN_FAMILIES else "dev"
        for index in range(6 if split == "train" else 4):
            fn = f"repair_{spec['family']}_{['alder','birch','cedar','dahlia','elm','fir'][index]}"
            replace = lambda text: text.replace("$F", fn).replace("$A", str(index + 2))
            task_id = f"authored/{spec['family']}/{index}"
            path = f"src/module_{spec['family']}_{index}.py"
            source = replace(spec["source"])
            reference = replace(spec["reference"])
            chosen = literal_edit(source, reference, path)
            action = parse_action(chosen)
            no_op = wire({"tool": "edit", "args": {"path": path, "old": action["args"]["old"], "new": action["args"]["old"]}})
            result.append({
                "id": task_id, "split": split, "family": spec["family"], "path": path,
                "request": spec["description"] + f" Fix the function in {path}. Use one literal edit action.",
                "source": source, "reference": reference, "tests": [replace(t) for t in spec["tests"]],
                "private": [replace(t) for t in spec["private"]], "chosen": chosen,
                "rejections": [
                    {"response": no_op, "kind": "no_op", "origin": "authored_no_op"},
                    {"response": literal_edit(source, replace(spec["hard"]), path),
                     "kind": "wrong_change", "origin": "authored_wrong_alternative"},
                ],
            })
    return result


def observed_tasks():
    folder = WORKSPACE / "compute-lab05/search"
    public = {row["id"]: row for row in json.loads((folder / "prepared-public.json").read_text(encoding="utf8"))}
    private = {row["id"]: row for row in json.loads((folder / "private.json").read_text(encoding="utf8"))}
    mapping = dict(bounded_count="inclusive_interval_count", neighbor_drop="adjacent_descents",
                   prefix_exclusive="prefix_before_marker", suffix_shift="right_rotation",
                   argmin_last="last_minimum_index", alternating_total="alternating_sum",
                   merge_counts="mapping_value_sum", unique_tail="stable_dedup")
    candidates_path = folder / "run/candidates.jsonl"
    output = []
    for line in candidates_path.read_text(encoding="utf8").splitlines():
        sample = json.loads(line)
        case = public[sample["id"]]
        for index, candidate in enumerate(sample["candidates"]):
            response = candidate["text"]
            try:
                unchanged = apply_action(case["source"], response, case["path"]) == case["source"]
            except (ValueError, AssertionError, KeyError):
                continue
            if unchanged:
                output.append({
                    **case, "id": "observed/" + case["id"], "split": "train", "family": mapping[case["family"]],
                    "reference": private[case["id"]]["reference"], "private": private[case["id"]]["hidden"],
                    "chosen": literal_edit(case["source"], private[case["id"]]["reference"], case["path"]),
                    "rejections": [{"response": response, "kind": "no_op", "origin": "observed_model_response",
                                    "artifact": str(candidates_path.relative_to(WORKSPACE)),
                                    "artifact_sha256": sha(candidates_path), "task_id": case["id"], "candidate_index": index}],
                })
                break
    return output


def main():
    start = time.monotonic()
    tasks = authored_tasks() + observed_tasks()
    assert len(tasks) >= 100
    pairs = {"train": [], "dev": []}
    proofs = []
    judge = WasmPythonJudge(ROOT / "eval/wasm/runtime", seconds=1.5, fuel=3_000_000_000,
                            memory_mib=192, output_bytes=1800)
    try:
        with tempfile.TemporaryDirectory(dir=HERE, prefix="verify_") as scratch:
            for number, task in enumerate(tasks):
                source, reference = task["source"], task["reference"]
                ast.parse(source)
                ast.parse(reference)
                assert source != reference and apply_action(source, task["chosen"], task["path"]) == reference
                broken_public = judge.check(source, task["tests"])
                broken_private = judge.check(source, task["private"])
                good_public = judge.check(reference, task["tests"])
                good_private = judge.check(reference, task["private"])
                assert not broken_public["passed"] and not broken_private["passed"], task["id"]
                assert broken_public["status"] == broken_private["status"] == "failed", task["id"]
                assert good_public["passed"] and good_private["passed"], task["id"]
                work = Path(scratch) / str(number)
                file = work / task["path"]
                file.parent.mkdir(parents=True)
                file.write_text(source, encoding="utf8", newline="\n")

                def run_tests(root):
                    result = judge.check((root / task["path"]).read_text(encoding="utf8"), task["tests"])
                    return {"returncode": 0 if result["passed"] else 1,
                            "stdout": result.get("output", "")[-800:] or ("PASS public assertion" if result["passed"] else "FAIL public assertion"),
                            "stderr": ""}

                tools = WorkspaceTools(work, allowed_files=[task["path"]], test_runner=run_tests)
                read_action = {"tool": "read", "args": {"path": task["path"]}}
                test_action = {"tool": "tests", "args": {}}
                read_observation = tools.run(read_action)
                test_observation = tools.run(test_action)
                assert read_observation["ok"] and test_observation["returncode"] == 1
                messages = [
                    {"role": "system", "content": TOOL_SYSTEM},
                    {"role": "user", "content": task["request"]},
                    {"role": "assistant", "content": wire(read_action)},
                    {"role": "tool", "content": observation_content(read_observation)},
                    {"role": "assistant", "content": wire(test_action)},
                    {"role": "tool", "content": observation_content(test_observation)},
                ]
                accepted = tools.run(parse_action(task["chosen"]))
                assert accepted["ok"] and file.read_text(encoding="utf8") == reference
                for rejection in task["rejections"]:
                    rejected_source = apply_action(source, rejection["response"], task["path"])
                    ast.parse(rejected_source)
                    file.write_text(source, encoding="utf8", newline="\n")
                    rejected_receipt = tools.run(parse_action(rejection["response"]))
                    assert file.read_text(encoding="utf8") == rejected_source
                    unchanged = rejected_source == source
                    assert unchanged == (rejection["kind"] == "no_op")
                    rejected_public = judge.check(rejected_source, task["tests"])
                    rejected_private = judge.check(rejected_source, task["private"])
                    assert not (rejected_public["passed"] and rejected_private["passed"]), task["id"]
                    assert rejected_public["status"] in {"passed", "failed"} and rejected_private["status"] in {"passed", "failed"}
                    pair_id = task["id"] + "/" + rejection["kind"]
                    pair = {
                        "id": pair_id, "family": task["family"], "group_id": task["id"],
                        "messages": messages, "chosen": task["chosen"], "rejected": rejection["response"],
                        "chosen_origin": "authored_verified_reference",
                        "rejected_origin": rejection["origin"], "rejected_kind": rejection["kind"],
                        "verification": {
                            "chosen_source_changed": True, "chosen_public_passed": True, "chosen_private_passed": True,
                            "rejected_source_changed": not unchanged, "rejected_public_passed": rejected_public["passed"],
                            "rejected_private_passed": rejected_private["passed"],
                            "chosen_source_sha256": hashlib.sha256(reference.encode()).hexdigest(),
                            "rejected_source_sha256": hashlib.sha256(rejected_source.encode()).hexdigest(),
                            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                            "literal_edit_verified_by_workspace_tools": True,
                        },
                    }
                    if rejection["origin"] == "observed_model_response":
                        pair["observed_provenance"] = {key: value for key, value in rejection.items() if key not in {"response", "kind", "origin"}}
                    pairs[task["split"]].append(pair)
                    proofs.append({"id": pair_id, **pair["verification"]})
                if (number + 1) % 20 == 0:
                    print("VERIFIED_TASKS", number + 1, flush=True)
        provenance = judge.provenance()
    finally:
        judge.close()
    seen = set()
    for split, rows in pairs.items():
        rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
        with (HERE / f"{split}.jsonl").open("x", encoding="utf8", newline="\n") as sink:
            for row in rows:
                identity = hashlib.sha256(json.dumps([row["messages"], row["chosen"], row["rejected"]], sort_keys=True).encode()).hexdigest()
                assert identity not in seen
                seen.add(identity)
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    assert {row["family"] for row in pairs["train"]}.isdisjoint(row["family"] for row in pairs["dev"])
    with (HERE / "fixtures.jsonl").open("x", encoding="utf8", newline="\n") as sink:
        for task in tasks:
            sink.write(json.dumps({key: value for key, value in task.items() if key != "messages"}, ensure_ascii=False) + "\n")
    write_json(HERE / "proof.json", proofs)
    result = {
        "complete": True, "train_pairs": len(pairs["train"]), "dev_pairs": len(pairs["dev"]),
        "train_families": TRAIN_FAMILIES, "dev_families": DEV_FAMILIES,
        "rejected_origins": dict(Counter(row["rejected_origin"] for rows in pairs.values() for row in rows)),
        "reject_kinds": dict(Counter(row["rejected_kind"] for rows in pairs.values() for row in rows)),
        "judge": provenance, "seconds": time.monotonic() - start,
        "files": {name: sha(HERE / name) for name in ["train.jsonl", "dev.jsonl", "fixtures.jsonl", "proof.json", "build.py"]},
        "scope": "Benign authored one-file Python repairs. Public read/test histories only in preference messages. Private checks establish labels.",
        "limits": "Training examples include related variants within each training family. Development families are separate. Observed no-op responses are reused verbatim with exact original source/path; other negatives are constructed.",
    }
    write_json(HERE / "manifest.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
