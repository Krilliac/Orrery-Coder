"""Original, executed local tool-use curricula, with family-disjoint development.

Fixtures are intentionally small ordinary project functions, not benchmark copies.
Tests evaluate a bounded Python AST subset with trusted host primitives; they do
not launch Python or execute source with eval/exec. Receipts describe this limit.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import operator
from pathlib import Path
import tempfile
from typing import Any

from orrery.workspace_tools import WorkspaceTools
from orrery.tool_protocol import TOOL_SYSTEM, hermes_tools, observation_content, parse_action, wire
from orrery.coder_references import ReferenceLibrary


VALIDATOR = "trusted-ast-behavior-v1"
TRAIN_FAMILIES = ("stock", "deadline", "labels", "paging", "shipping", "active", "discount", "clamp", "unknown_policy")
DEV_FAMILIES = ("fallback", "delimiter", "rename", "exclude", "unknown_format")


REFERENCE_TOOL_TIMEOUT_SECONDS = 60.0


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


class ExpressionRunner:
    """Interpret pure return expressions, never arbitrary fixture Python code.

    Input sizes originate in this trusted generator. The AST and expression-step
    limits also make the runner reject hostile edits before they execute.
    """

    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
    compare = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
               ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
               ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
    primitives = {"min": min, "max": max, "len": len, "sum": sum,
                  "str": str, "sorted": sorted,
                  "bound": lambda value, lower, upper: min(upper, max(lower, value))}
    methods = {str: {"lower", "upper", "strip", "split", "join", "replace"},
               dict: {"get"}}

    def call(self, source: str, function: str, values: list[Any]) -> Any:
        if len(source.encode()) > 16000:
            raise ValueError("fixture source exceeds limit")
        tree = ast.parse(source)
        if len(list(ast.walk(tree))) > 256 or len(tree.body) != 1:
            raise ValueError("expected one small function")
        fn = tree.body[0]
        if not isinstance(fn, ast.FunctionDef) or fn.name != function or fn.decorator_list:
            raise ValueError("expected the declared undecorated function")
        if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.defaults or fn.args.posonlyargs:
            raise ValueError("unsupported signature")
        if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return) or len(values) != len(fn.args.args):
            raise ValueError("only one pure return expression is supported")
        self.steps = 0
        return self.expression(fn.body[0].value, dict(zip((a.arg for a in fn.args.args), values)))

    def expression(self, node: ast.AST, env: dict) -> Any:
        self.steps += 1
        if self.steps > 2048:
            raise ValueError("expression step limit")
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, bool, type(None)):
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expression(x, env) for x in node.elts]
        if isinstance(node, ast.Dict):
            return {self.expression(k, env): self.expression(v, env) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.BinOp) and type(node.op) in self.binary:
            a, b = self.expression(node.left, env), self.expression(node.right, env)
            if isinstance(node.op, ast.Mult) and ((isinstance(a, (str, list)) and abs(b) > 64) or
                                                (isinstance(b, (str, list)) and abs(a) > 64)):
                raise ValueError("sequence expansion limit")
            value = self.binary[type(node.op)](a, b)
            if isinstance(value, int) and value.bit_length() > 64:
                raise ValueError("integer limit")
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
            value = self.expression(node.operand, env)
            return -value if isinstance(node.op, ast.USub) else not value
        if isinstance(node, ast.Compare):
            left = self.expression(node.left, env)
            for op, right_node in zip(node.ops, node.comparators):
                right = self.expression(right_node, env)
                if type(op) not in self.compare or not self.compare[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self.expression(node.body if self.expression(node.test, env) else node.orelse, env)
        if isinstance(node, ast.Subscript):
            value = self.expression(node.value, env)
            if isinstance(node.slice, ast.Slice):
                part = node.slice
                index = slice(*(self.expression(x, env) if x is not None else None for x in (part.lower, part.upper, part.step)))
            else:
                index = self.expression(node.slice, env)
            return value[index]
        if isinstance(node, ast.Call) and not node.keywords:
            args = [self.expression(arg, env) for arg in node.args]
            if isinstance(node.func, ast.Name) and node.func.id in self.primitives:
                return self.primitives[node.func.id](*args)
            if isinstance(node.func, ast.Attribute):
                obj = self.expression(node.func.value, env)
                if node.func.attr in self.methods.get(type(obj), set()):
                    return getattr(obj, node.func.attr)(*args)
            raise ValueError("call is outside trusted primitive set")
        if isinstance(node, (ast.ListComp, ast.DictComp)) and len(node.generators) == 1:
            gen = node.generators[0]
            if not isinstance(gen.target, ast.Name) or gen.is_async:
                raise ValueError("unsupported comprehension")
            values = self.expression(gen.iter, env)
            if len(values) > 64:
                raise ValueError("comprehension input limit")
            result = {} if isinstance(node, ast.DictComp) else []
            for value in values:
                local = {**env, gen.target.id: value}
                if all(self.expression(test, local) for test in gen.ifs):
                    if isinstance(node, ast.DictComp):
                        result[self.expression(node.key, local)] = self.expression(node.value, local)
                    else:
                        result.append(self.expression(node.elt, local))
            return result
        raise ValueError(f"unsupported expression: {type(node).__name__}")


@dataclass
class Scenario:
    family: str
    number: int
    prompt: str
    path: str
    function: str
    signature: str
    initial: str
    corrected: str | None
    cases: list[dict]
    docs: dict[str, str] = field(default_factory=dict)
    doc_query: str | None = None
    intermediate: str | None = None
    explanation: str = ""

    @property
    def identifier(self):
        return f"{self.family}-{self.number:03d}"

    def source(self, expression):
        return f"def {self.function}({self.signature}):\n    return {expression}\n"

    def files(self):
        return {self.path: self.source(self.initial),
                "tests/cases.json": json.dumps({"validator": VALIDATOR, "function": self.function,
                                                "cases": self.cases}, ensure_ascii=False, indent=2) + "\n",
                "README.md": f"Project {self.identifier}.\nSource: {self.path}\nBehavior cases: tests/cases.json\n"
                             "Tests use a trusted AST expression interpreter, not CPython or an external test suite.\n",
                **self.docs}


def case(args, expected, name):
    return {"args": args, "expected": expected, "name": name}


def make_scenario(family: str, n: int) -> Scenario:
    """Human-authored semantic families; variants change names and edge inputs."""
    project = ("cedar", "maple", "willow", "birch", "aspen", "elm")[n % 6]
    path = f"src/{project}_{family}.py"
    function = f"{family}_{project}"
    base = dict(family=family, number=n, path=path, function=function)
    k = n % 7 + 2
    def make(prompt, signature, initial, corrected, cases, explanation, **kwargs):
        return Scenario(**base, prompt=prompt, signature=signature, initial=initial, corrected=corrected,
                        cases=cases, explanation=explanation, **kwargs)
    if family == "stock":
        return make("The stock card reports reserved units as available. Find the source and repair sellable stock; oversubscribed stock must show zero.",
                    "on_hand, reserved", "on_hand + reserved", "max(0, on_hand - reserved)",
                    [case([k * 3, k], k * 2, "reserved units"), case([k, k+1], 0, "oversubscribed"), case([0, 0], 0, "empty")],
                    "Available stock subtracts reservations and clamps at zero.")
    if family == "deadline":
        return make("A reminder due exactly now is missing. Repair the due check; future reminders should remain hidden.",
                    "due, now", "due < now", "due <= now",
                    [case([k, k], True, "exact deadline"), case([k+1, k], False, "future"), case([k-1, k], True, "overdue")],
                    "The due check includes the exact deadline.")
    if family == "labels":
        label = ("review", "queued", "draft", "ready")[n % 4]
        return make("Users cannot match existing ticket labels reliably. Inspect the implementation and local cases, fix the mismatch, and verify it.",
                    "label", "label", "label.strip().lower()",
                    [case([f"  {label}  "], label, "surrounding spaces"), case([label.upper()], label, "uppercase"), case([""], "", "empty label")],
                    "Labels now trim surrounding whitespace and normalize case.", intermediate="label.strip()" if n % 3 == 0 else None)
    if family == "paging":
        return make("The first numbered page skips records. Page numbers start at one; repair the page slice without changing its size.",
                    "records, page, size", "records[page * size:(page + 1) * size]", "records[(page - 1) * size:page * size]",
                    [case([list(range(k+3)), 1, k], list(range(k)), "first page"),
                     case([list(range(k+3)), 2, k], list(range(k, min(2*k, k+3))), "next page"), case([[], 1, k], [], "empty")],
                    "One-based pages now start at (page - 1) * size.")
    if family == "shipping":
        return make("Parcel fees must charge only whole weight units above the included allowance. Light parcels currently get negative fees; repair the calculation.",
                    "weight, included, rate", "(weight - included) * rate", "max(0, weight - included) * rate",
                    [case([k-1, k, 3], 0, "under allowance"), case([k, k, 3], 0, "at allowance"), case([k+2, k, 3], 6, "above allowance")],
                    "Parcel fees cannot fall below zero.")
    if family == "active":
        rows = [{"name": project, "active": True}, {"name": "archived", "active": False}]
        return make("The active-contact list includes archived contacts. Keep the order of active names and handle an empty list.",
                    "contacts", "[row['name'] for row in contacts]", "[row['name'] for row in contacts if row['active']]",
                    [case([rows], [project], "mixed contacts"), case([[]], [], "empty contacts"), case([[rows[1]]], [], "all archived")],
                    "The list includes only active contacts, preserving their order.")
    if family == "discount":
        return make("Invoice discounts are integer percentages, rounded down to whole cents. The existing total ignores the discount; repair it.",
                    "subtotal, percent", "subtotal", "subtotal * (100 - percent) // 100",
                    [case([101+k, 20], (101+k)*80//100, "fractional cent"), case([200, 0], 200, "no discount"), case([200, 100], 0, "full discount")],
                    "Invoice totals apply the percentage and floor fractional cents.")
    if family == "clamp":
        document = ("# bound helper\nThis project injects bound(value, lower, upper). It returns the nearest value "
                    "inside the inclusive interval [lower, upper]. The second argument is the lower limit; "
                    "the third is the upper limit. It is a trusted interpreter primitive, not a Python builtin.\n")
        return make("The progress widget calls the project bound helper with the wrong limits. Look up the local helper contract and fix it.",
                    "progress", f"bound(progress, {k*10}, 0)", f"bound(progress, 0, {k*10})",
                    [case([-1], 0, "below minimum"), case([k], k, "interior"), case([k*10+1], k*10, "above maximum")],
                    f"The documented bound order is value, lower, upper; progress now stays between 0 and {k*10}.",
                    docs={"docs/bound.md": document}, doc_query="bound")
    if family == "fallback":
        return make("Optional report headings should fall back to the supplied default when the title key is absent. An explicit empty title must stay empty.",
                    "settings, default", "settings['title']", "settings.get('title', default)",
                    [case([{}, project], project, "missing key"), case([{"title": ""}, project], "", "explicit empty"), case([{"title": "Notes"}, project], "Notes", "explicit title")],
                    "Missing report titles use the default; explicit empty titles remain empty.")
    if family == "delimiter":
        return make("The export preview uses the wrong separator. Read the local export format contract and repair formatting of the item list.",
                    "items", "','.join(items)", "' | '.join(items)",
                    [case([[project, "closed"]], project+" | closed", "two fields"), case([[]], "", "empty row"), case([[project]], project, "one field")],
                    "Preview fields use the documented spaced vertical-bar separator.",
                    docs={"docs/export.md": "# export preview\nJoin display fields with the exact literal separator ' | '. Empty rows produce an empty string.\n"}, doc_query="export")
    if family == "rename":
        return make("The project metadata mapper should prefix each key while retaining its value. It currently drops the prefix. Repair the mapper.",
                    "mapping, prefix", "{key: mapping[key] for key in mapping}", "{prefix + key: mapping[key] for key in mapping}",
                    [case([{"name": project, "count": k}, "ui_"], {"ui_name": project, "ui_count": k}, "prefixed metadata"), case([{}, "x_"], {}, "empty mapping")],
                    "Mapped metadata keys now include the requested prefix.")
    if family == "exclude":
        return make("The recent-items panel must omit blocked names but keep order and duplicates among allowed names. Repair its filter.",
                    "names, blocked", "[name for name in names if name in blocked]", "[name for name in names if name not in blocked]",
                    [case([[project, "hidden", project], ["hidden"]], [project, project], "order and duplicates"), case([[], []], [], "empty"), case([[project], []], [project], "none blocked")],
                    "Recent items exclude blocked names while preserving order and duplicates.")
    if family in {"unknown_policy", "unknown_format"}:
        subject = "expiry" if family == "unknown_policy" else "locale"
        return make(f"Update the {subject} behavior to match our product policy. I do not know the rule; check local documentation first.",
                    "value", "value", None, [case([project], project, "current identity behavior")],
                    f"Local docs do not define the {subject} rule. Current behavior passes its one existing case; I need the intended policy before changing it.",
                    doc_query=subject, docs={"docs/overview.md": "# local overview\nThis workspace contains a small display helper. Product policy has not been supplied.\n"})
    raise ValueError(f"unknown family: {family}")


def run_cases(root: Path, scenario: Scenario) -> dict:
    source = (root / scenario.path).read_text(encoding="utf-8")
    runner = ExpressionRunner()
    lines = [f"validator={VALIDATOR}; interpreted behavior checks; not CPython execution"]
    failures = 0
    for item in scenario.cases:
        try:
            actual = runner.call(source, scenario.function, item["args"])
            passed = type(actual) is type(item["expected"]) and actual == item["expected"]
            detail = f"expected={canonical(item['expected'])} actual={canonical(actual)}"
        except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, SyntaxError, AttributeError) as exc:
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        failures += not passed
        lines.append(f"{'PASS' if passed else 'FAIL'} {item['name']}: {detail}")
    lines.append(f"{len(scenario.cases)-failures} passed; {failures} failed")
    return {"returncode": int(bool(failures)), "stdout": "\n".join(lines)+"\n", "stderr": ""}


def lookup_docs(root: Path, allowed_files: list[str], query: str) -> dict:
    """Use the shared reference runtime, attributing actual allowed file content."""
    documents = {}
    for name in sorted(allowed_files):
        if not name.startswith("docs/"):
            continue
        text = (root / name).read_text(encoding="utf-8")
        documents[name] = {"text": text, "source": f"{name} sha256={hashlib.sha256(text.encode()).hexdigest()}"}
    return ReferenceLibrary(documents).lookup({"query": query})


def action(tool, **args):
    return {"tool": tool, "args": args}


def reference_actions(scenario: Scenario) -> list[dict]:
    n = scenario.number
    dialect = ("bash", "powershell", "sh")[n % 3]
    listing = "Get-ChildItem" if dialect == "powershell" else "ls"
    read = "Get-Content" if dialect == "powershell" else "cat"
    grep, fixed = ("Select-String", "-SimpleMatch") if dialect == "powershell" else ("grep", "-F")
    actions = []
    # Vary the appropriate discovery choice without charging needless calls.
    if n % 4 == 0:
        actions.append(action("shell", dialect=dialect, argv=[listing, "src"]))
    if n % 4 == 1:
        actions.append(action("shell", dialect=dialect, argv=[grep, fixed, "return", scenario.path]))
    else:
        actions.append(action("shell", dialect=dialect, argv=[read, scenario.path]) if n % 4 == 2 else action("read", path=scenario.path))
    if scenario.doc_query:
        actions.append(action("docs", query=scenario.doc_query))
    if scenario.corrected is None:
        actions += [action("tests"), action("final", answer=scenario.explanation, confidence="low", status="needs_clarification")]
        return actions
    if scenario.intermediate is None and n % 2 == 0:
        actions.append(action("read", path="tests/cases.json"))
    actions.append(action("tests"))
    target = scenario.intermediate or scenario.corrected
    actions.append(action("edit", path=scenario.path, old="    return "+scenario.initial+"\n", new="    return "+target+"\n"))
    actions.append(action("tests"))
    if scenario.intermediate:
        actions += [action("read", path="tests/cases.json"),
                    action("edit", path=scenario.path, old="    return "+target+"\n", new="    return "+scenario.corrected+"\n"), action("tests")]
    actions.append(action("final", answer=scenario.explanation+f" Verified {len(scenario.cases)} local interpreted behavior cases; CPython execution was not checked.", confidence="high", status="complete"))
    return actions


def protocol_system() -> str:
    return TOOL_SYSTEM


def execute_scenario(scenario: Scenario, root: Path, system: str):
    files = scenario.files()
    for name, text in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    # The trusted reference generator runs fixed, known-good actions; a timeout here is never a property of the
    # action, only of a slow host (a cold Windows PowerShell start on a busy CI runner exceeded the 10 s default).
    # Give it the workspace's maximum so a slow start cannot fail the generator; model-facing runs keep the default.
    tools = WorkspaceTools(root, allowed_files=files, test_runner=lambda path: run_cases(path, scenario),
                           timeout_seconds=REFERENCE_TOOL_TIMEOUT_SECONDS)
    fixture_hash = digest(files)
    location = ("Find the relevant source file under src/." if scenario.number % 4 == 0
                else f"Relevant source file: {scenario.path}.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": scenario.prompt+f"\nWorkspace: original project {scenario.identifier}. {location} tests/cases.json describes local checks."}]
    rows, trace, test_results = [], [], []
    for step, call in enumerate(reference_actions(scenario)):
        response = wire(call)
        parse_action(response)
        source = {"kind": "original-executed-tool-dialogue", "scenario": scenario.identifier,
                  "family": scenario.family, "step": step, "fixture_sha256": fixture_hash,
                  "validator": VALIDATOR, "author": "trusted-reference-generator-v1"}
        rows.append({
            "messages": list(messages),
            "response": response,
            "source": source,
            "tools": hermes_tools("builtin"),
        })
        messages.append({"role": "assistant", "content": response})
        if call["tool"] == "final":
            trace.append({"action": call})
            continue
        if call["tool"] == "docs":
            result = lookup_docs(root, list(files), call["args"]["query"])
        else:
            result = tools.run(call)
        if call["tool"] == "tests":
            test_results.append(result["returncode"])
        elif not result["ok"] and call["tool"] != "docs":
            raise RuntimeError(f"reference action failed: {scenario.identifier}: {canonical(result)}")
        trace.append({"action": call, "result": result, "receipt_sha256": digest({"action": call, "result": result})})
        messages.append({"role": "tool", "content": observation_content(result)})
    expected = [0] if scenario.corrected is None else ([1, 1, 0] if scenario.intermediate else [1, 0])
    if test_results != expected:
        raise RuntimeError(f"unexpected baseline/retest: {scenario.identifier}: {test_results} != {expected}")
    final_files = {name: (root / name).read_text(encoding="utf-8") for name in files}
    receipt = {"scenario": scenario.identifier, "family": scenario.family, "fixture_sha256": fixture_hash,
               "fixture_files": files, "final_files_sha256": digest(final_files), "trace": trace,
               "test_returncodes": test_results, "validator": VALIDATOR}
    return rows, receipt


def build(output: Path, variants: int = 24, system: str | None = None) -> dict:
    if not 1 <= variants <= 100:
        raise ValueError("variants must be between one and 100")
    output.mkdir(parents=True, exist_ok=False)
    system = protocol_system() if system is None else system
    stats = {"format": "one SFT row per assistant decision", "validator": VALIDATOR,
             "origin": "human-authored original local project families; no public benchmarks or evaluation input",
             "generation": "all tool receipts executed fresh; no replay cache", "splits": {},
             "system_sha256": hashlib.sha256(system.encode()).hexdigest()}
    with tempfile.TemporaryDirectory(prefix="orrery-reference-", dir=output) as temp:
        for split, families in (("train", TRAIN_FAMILIES), ("dev", DEV_FAMILIES)):
            counts = Counter()
            path = output / f"{split}.jsonl"
            receipts_path = output / f"{split}.receipts.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as stream, receipts_path.open("w", encoding="utf-8", newline="\n") as receipts:
                for family in families:
                    for number in range(variants):
                        scenario = make_scenario(family, number)
                        root = Path(temp) / scenario.identifier
                        root.mkdir()
                        rows, receipt = execute_scenario(scenario, root, system)
                        for row in rows:
                            stream.write(canonical(row)+"\n")
                            counts[json.loads(row["response"])["tool"]] += 1
                        receipts.write(canonical(receipt)+"\n")
                        counts["scenarios"] += 1
            stats["splits"][split] = {"families": list(families), "counts": dict(counts),
                                       "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                       "receipts_sha256": hashlib.sha256(receipts_path.read_bytes()).hexdigest()}
    stats["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Original tool-dialogue training data\n\n"
        "train/dev are disjoint by semantic family. Each row teaches one assistant decision using actual prior tool receipts. "
        "Receipts include original fixture text, exact actions, results and hashes. Shell observations come from pinned native "
        "inspection processes. Tests execute behavior through a bounded trusted AST interpreter, not CPython or a public benchmark harness. "
        "Docs search only the fixture's declared local documentation. Missing policy tasks end without edits and with low confidence. "
        "Some label tasks record a failed first repair, inspect the remaining cases, and revise. "
        "No external evaluator, model, GPU, service or benchmark was used. Regenerate to a new output directory; generation refuses overwrite.\n",
        encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.variants), indent=2))


if __name__ == "__main__":
    main()
