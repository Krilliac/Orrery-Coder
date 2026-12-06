"""Functional pass@1 on a fixed Python holdout through a bounded AST interpreter.

No candidate source is compiled or executed by CPython. The interpreter supports
functions, ordinary expressions, comprehensions and loops on bounded primitive
values. Imports, classes, decorators and access to arbitrary attributes are
outside this evaluator's language. An unsupported answer is recorded explicitly.
This suite measures this restricted ordinary-Python workload.
"""
from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import operator
from pathlib import Path
import re
import time

FIXTURES = Path(__file__).with_name("coding_holdout.json")
MAX_SOURCE = 32_768
MAX_ITEMS = 4096
MAX_STRING = 8192
MAX_BITS = 4096
WALL_SAFETY_SECONDS = 30.0


class UnsupportedCode(ValueError):
    pass


class ResourceLimit(RuntimeError):
    pass


class WallTimeLimit(ResourceLimit):
    """The wall-clock safety net fired; depends on host load, so it is reported
    separately from the deterministic operation budget (audit #116)."""


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


@dataclass
class _Function:
    definition: ast.FunctionDef


@dataclass
class _Builtin:
    name: str


BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
    ast.BitXor: operator.xor, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
}
COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.In: lambda x, y: x in y, ast.NotIn: lambda x, y: x not in y,
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
}
BUILTINS = {
    "len", "range", "enumerate", "zip", "sorted", "sum", "min", "max",
    "abs", "round", "int", "float", "str", "bool", "list", "tuple",
    "dict", "set", "reversed", "all", "any", "divmod",
}
METHODS = {
    str: {"lower", "upper", "strip", "lstrip", "rstrip", "split", "rsplit",
          "join", "replace", "startswith", "endswith", "isalpha", "isalnum",
          "isdigit", "isspace", "count", "find", "index", "capitalize", "title"},
    list: {"append", "extend", "pop", "insert", "remove", "count", "index",
           "reverse", "sort", "copy", "clear"},
    dict: {"get", "items", "keys", "values", "copy", "pop", "setdefault", "update"},
    set: {"add", "discard", "remove", "union", "intersection", "difference"},
    tuple: {"count", "index"},
}


class Interpreter:
    # The operation budget is the deterministic limit. The wall clock is only a
    # generous safety net so a loaded host does not change which answers pass.
    def __init__(self, source: str, max_ops: int = 200_000, seconds: float = WALL_SAFETY_SECONDS):
        if len(source) > MAX_SOURCE:
            raise ResourceLimit("source_length")
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
        if len(nodes) > 4096:
            raise ResourceLimit("ast_nodes")
        self.remaining = max_ops
        self.deadline = time.monotonic() + seconds
        self.depth = 0
        self.globals = {name: _Builtin(name) for name in BUILTINS}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                if node.decorator_list:
                    raise UnsupportedCode("decorator")
                self.globals[node.name] = _Function(node)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                self.statement(node, self.globals)
            else:
                raise UnsupportedCode(type(node).__name__)

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise ResourceLimit("operation_or_time_budget")
        if time.monotonic() > self.deadline:
            raise WallTimeLimit("wall_time")

    def check(self, value, depth=0):
        self.tick()
        if depth > 32:
            raise ResourceLimit("value_depth")
        if type(value) in (int, bool):
            if value.bit_length() > MAX_BITS:
                raise ResourceLimit("integer_bits")
        elif type(value) is float:
            # +/-inf is a bounded value (the common min/max sentinel
            # float('inf')); only NaN, which poisons every comparison, is rejected.
            if math.isnan(value):
                raise ResourceLimit("nonfinite_number")
        elif type(value) is str:
            if len(value) > MAX_STRING:
                raise ResourceLimit("string_length")
        elif type(value) in (list, tuple, dict, set):
            if len(value) > MAX_ITEMS:
                raise ResourceLimit("container_length")
            iterable = value.items() if type(value) is dict else value
            for item in iterable:
                self.check(item, depth + 1)
        elif value is not None:
            raise UnsupportedCode("nonprimitive_value")
        return value

    def function(self, name, args):
        if name not in self.globals or not isinstance(self.globals[name], _Function):
            raise NameError("missing_entry_point")
        return self.call(self.globals[name], args, {})

    def call(self, fn, args, kwargs):
        self.tick()
        if isinstance(fn, _Builtin):
            return self.builtin(fn.name, args, kwargs)
        if not isinstance(fn, _Function):
            raise UnsupportedCode("call_target")
        self.depth += 1
        try:
            if self.depth > 32:
                raise ResourceLimit("call_depth")
            definition = fn.definition
            spec = definition.args
            if spec.kwonlyargs or spec.kwarg or spec.vararg:
                raise UnsupportedCode("variadic_function")
            params = spec.posonlyargs + spec.args
            if len(args) > len(params):
                raise TypeError("argument_count")
            local = dict(self.globals)
            defaults = dict(zip([p.arg for p in params[-len(spec.defaults):]], spec.defaults)) if spec.defaults else {}
            for index, param in enumerate(params):
                if index < len(args):
                    if param.arg in kwargs:
                        raise TypeError("duplicate_argument")
                    local[param.arg] = args[index]
                elif param.arg in kwargs:
                    local[param.arg] = kwargs.pop(param.arg)
                elif param.arg in defaults:
                    local[param.arg] = self.expression(defaults[param.arg], local)
                else:
                    raise TypeError("missing_argument")
            if kwargs:
                raise TypeError("unknown_argument")
            try:
                self.block(definition.body, local)
            except _Return as result:
                return self.check(result.value)
            except (_Break, _Continue) as error:
                raise UnsupportedCode("loop_control_outside_loop") from error
            return None
        finally:
            self.depth -= 1

    def binary(self, op, left, right):
        kind = type(op)
        if kind not in BINOPS:
            raise UnsupportedCode(kind.__name__)
        if kind is ast.Mod and type(left) is str:
            raise UnsupportedCode("string_percent_format")
        if kind is ast.Mult:
            for seq, count in ((left, right), (right, left)):
                if type(seq) in (str, list, tuple) and type(count) is int:
                    limit = MAX_STRING if type(seq) is str else MAX_ITEMS
                    if len(seq) * max(count, 0) > limit:
                        raise ResourceLimit("sequence_multiply")
        if kind is ast.Add and type(left) in (str, list, tuple):
            limit = MAX_STRING if type(left) is str else MAX_ITEMS
            if len(left) + len(right) > limit:
                raise ResourceLimit("sequence_add")
        if kind is ast.Pow:
            if type(right) not in (int, float) or abs(right) > 1000:
                raise ResourceLimit("power")
            if type(left) is int and type(right) is int and left.bit_length() * max(0, right) > MAX_BITS:
                raise ResourceLimit("power_bits")
        if kind in (ast.LShift, ast.RShift) and (type(right) is not int or abs(right) > MAX_BITS):
            raise ResourceLimit("shift")
        return self.check(BINOPS[kind](left, right))

    def expression(self, node, env):
        self.tick()
        if isinstance(node, ast.Constant):
            return self.check(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise NameError(node.id)
            return env[node.id]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            values = [self.expression(x, env) for x in node.elts]
            return self.check({ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](values))
        if isinstance(node, ast.Dict):
            if any(x is None for x in node.keys):
                raise UnsupportedCode("dictionary_unpack")
            return self.check({self.expression(k, env): self.expression(v, env) for k, v in zip(node.keys, node.values)})
        if isinstance(node, ast.BinOp):
            return self.binary(node.op, self.expression(node.left, env), self.expression(node.right, env))
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand, env)
            funcs = {ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}
            if type(node.op) not in funcs:
                raise UnsupportedCode("unary")
            return self.check(funcs[type(node.op)](value))
        if isinstance(node, ast.BoolOp):
            value = None
            for child in node.values:
                value = self.expression(child, env)
                if isinstance(node.op, ast.And) and not value or isinstance(node.op, ast.Or) and value:
                    break
            return value
        if isinstance(node, ast.Compare):
            left = self.expression(node.left, env)
            for op, child in zip(node.ops, node.comparators):
                right = self.expression(child, env)
                if type(op) not in COMPARE:
                    raise UnsupportedCode("comparison")
                if not COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self.expression(node.body if self.expression(node.test, env) else node.orelse, env)
        if isinstance(node, ast.Subscript):
            return self.check(self.expression(node.value, env)[self.expression(node.slice, env)])
        if isinstance(node, ast.Slice):
            return slice(*(self.expression(x, env) if x is not None else None for x in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.Call):
            args = [self.expression(x, env) for x in node.args]
            if any(k.arg is None for k in node.keywords) or any(isinstance(x, ast.Starred) for x in node.args):
                raise UnsupportedCode("call_unpack")
            kwargs = {k.arg: self.expression(k.value, env) for k in node.keywords}
            if isinstance(node.func, ast.Attribute):
                obj = self.expression(node.func.value, env)
                return self.method(obj, node.func.attr, args, kwargs)
            return self.call(self.expression(node.func, env), args, kwargs)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            collected = []
            scope = dict(env)
            def collect(index):
                self.tick()
                if index == len(node.generators):
                    value = (self.expression(node.key, scope), self.expression(node.value, scope)) if isinstance(node, ast.DictComp) else self.expression(node.elt, scope)
                    collected.append(value)
                    if len(collected) > MAX_ITEMS:
                        raise ResourceLimit("comprehension_length")
                    return
                gen = node.generators[index]
                if gen.is_async:
                    raise UnsupportedCode("async_comprehension")
                for value in self.expression(gen.iter, scope):
                    self.tick()
                    self.assign(gen.target, value, scope)
                    if all(self.expression(test, scope) for test in gen.ifs):
                        collect(index + 1)
            collect(0)
            if isinstance(node, ast.DictComp):
                return self.check(dict(collected))
            if isinstance(node, ast.SetComp):
                return self.check(set(collected))
            return self.check(collected)
        if isinstance(node, ast.JoinedStr):
            parts = []
            for part in node.values:
                if isinstance(part, ast.Constant):
                    parts.append(str(part.value))
                elif isinstance(part, ast.FormattedValue) and part.format_spec is None and part.conversion in (-1, 115, 114):
                    value = self.check(self.expression(part.value, env))
                    if type(value) in (list, tuple, dict, set):
                        raise UnsupportedCode("container_formatted_string")
                    parts.append(repr(value) if part.conversion == 114 else str(value))
                else:
                    raise UnsupportedCode("formatted_string")
            return self.check("".join(parts))
        raise UnsupportedCode(type(node).__name__)

    def assign(self, target, value, env):
        self.tick()
        self.check(value)
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if len(value) != len(target.elts):
                raise ValueError("unpack_length")
            for child, item in zip(target.elts, value):
                self.assign(child, item, env)
        elif isinstance(target, ast.Subscript):
            obj = self.expression(target.value, env)
            if type(obj) not in (list, dict):
                raise UnsupportedCode("assignment_target")
            obj[self.expression(target.slice, env)] = value
            self.check(obj)
        else:
            raise UnsupportedCode("assignment_target")

    def block(self, nodes, env):
        for node in nodes:
            self.statement(node, env)

    def statement(self, node, env):
        self.tick()
        if isinstance(node, ast.Return):
            raise _Return(self.expression(node.value, env) if node.value is not None else None)
        if isinstance(node, ast.Assign):
            value = self.expression(node.value, env)
            for target in node.targets:
                self.assign(target, value, env)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self.assign(node.target, self.expression(node.value, env), env)
        elif isinstance(node, ast.AugAssign):
            self.assign(node.target, self.binary(node.op, self.expression(node.target, env), self.expression(node.value, env)), env)
        elif isinstance(node, ast.Expr):
            self.expression(node.value, env)
        elif isinstance(node, ast.If):
            self.block(node.body if self.expression(node.test, env) else node.orelse, env)
        elif isinstance(node, (ast.For, ast.While)):
            stopped = False
            values = self.expression(node.iter, env) if isinstance(node, ast.For) else None
            if isinstance(node, ast.For):
                iterator = iter(values)
            while True:
                self.tick()
                if isinstance(node, ast.For):
                    try:
                        value = next(iterator)
                    except StopIteration:
                        break
                    self.assign(node.target, value, env)
                elif not self.expression(node.test, env):
                    break
                try:
                    self.block(node.body, env)
                except _Break:
                    stopped = True
                    break
                except _Continue:
                    continue
            if not stopped:
                self.block(node.orelse, env)
        elif isinstance(node, ast.Break):
            raise _Break()
        elif isinstance(node, ast.Continue):
            raise _Continue()
        elif isinstance(node, ast.Pass):
            pass
        else:
            raise UnsupportedCode(type(node).__name__)

    def builtin(self, name, args, kwargs):
        self.tick()
        for value in args:
            self.check(value)
        for value in kwargs.values():
            self.check(value)
        if name == "range":
            result = range(*args, **kwargs)
            if len(result) > MAX_ITEMS:
                raise ResourceLimit("range_length")
            return list(result)
        if name in ("list", "tuple", "set") and args and type(args[0]) is int:
            raise TypeError("iterable_required")
        if name == "dict" and args:
            self.check(args[0])
        if name == "enumerate":
            return self.check(list(enumerate(*args, **kwargs)))
        if name == "zip":
            if kwargs:
                raise UnsupportedCode("zip_keyword")
            return self.check(list(zip(*args)))
        if name == "str" and args and type(args[0]) in (list, tuple, dict, set):
            def representation_size(value):
                self.tick()
                if type(value) in (list, tuple, dict, set):
                    items = value.items() if type(value) is dict else value
                    return 2 + sum(2 + representation_size(item) for item in items)
                return len(repr(value))
            if representation_size(args[0]) > MAX_STRING:
                raise ResourceLimit("representation_length")
        funcs = {
            "len": len, "sorted": sorted, "sum": sum, "min": min, "max": max,
            "abs": abs, "round": round, "int": int, "float": float, "str": str,
            "bool": bool, "list": list, "tuple": tuple, "dict": dict, "set": set,
            "reversed": lambda value: list(reversed(value)), "all": all, "any": any,
            "divmod": divmod,
        }
        if name not in funcs:
            raise UnsupportedCode("builtin")
        return self.check(funcs[name](*args, **kwargs))

    def method(self, obj, name, args, kwargs):
        self.tick()
        if name not in METHODS.get(type(obj), set()):
            raise UnsupportedCode("attribute")
        self.check(obj)
        for value in args:
            self.check(value)
        if type(obj) is str:
            if name == "replace" and len(args) >= 2 and len(obj) * max(1, len(args[1])) > MAX_STRING:
                raise ResourceLimit("replace_length")
            if name == "join" and args and sum(len(x) + len(obj) for x in args[0]) > MAX_STRING:
                raise ResourceLimit("join_length")
        result = getattr(obj, name)(*args, **kwargs)
        if type(obj) is dict and name in ("items", "keys", "values"):
            result = list(result)
        self.check(obj)
        return self.check(result)


def source_from_completion(completion: str) -> str:
    if not isinstance(completion, str):
        raise ValueError("completion must be a string")
    if len(completion) > MAX_SOURCE:
        raise ResourceLimit("source_length")
    source = completion.strip()
    if "```" not in source:
        return source
    try:
        # Markdown-looking text inside a valid Python string is source data.
        ast.parse(source)
        return source
    except (SyntaxError, ValueError, RecursionError):
        pass
    # Keep the established first Python/py/unlabelled block behavior, including
    # mixed answers that contain an additional python3 block later.
    match = re.search(r"\x60\x60\x60(?:python|py)?\s*\n(.*?)\x60\x60\x60", completion, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Extend only the unambiguous, standalone python3 form. Never choose a
    # candidate from multiple or mixed fenced answers for this new form.
    python3 = re.search(r"(?im)^[ \t]*\x60{3}python3[ \t]*\r?$", completion)
    if python3 is not None:
        fences = list(re.finditer(r"(?m)^[ \t]*\x60{3}[^\r\n]*\r?$", completion))
        if (len(fences) == 2 and fences[0].start() == python3.start()
                and fences[1].group().strip() == "\x60" * 3):
            return completion[python3.end():fences[1].start()].strip()
        return completion.strip()
    lines = source.splitlines(keepends=True)
    if lines and lines[-1].strip() == "\x60" * 3:
        candidate = "".join(lines[:-1]).rstrip()
        try:
            # Parsing constructs an AST; candidate code is never executed.
            if candidate and ast.parse(candidate).body:
                return candidate
        except (SyntaxError, ValueError, RecursionError):
            pass
    return source


def load_tasks(path: Path = FIXTURES):
    tasks = json.loads(path.read_text(encoding="utf-8"))
    ids = [t["id"] for t in tasks]
    if not tasks or len(ids) != len(set(ids)):
        raise ValueError("holdout must have unique task IDs")
    return tasks


def score_one(task, completion):
    began = time.monotonic()
    passed = 0
    status = "failed"
    detail = None
    try:
        source = source_from_completion(completion)
        for case in task["tests"]:
            interpreter = Interpreter(source)
            args = copy.deepcopy(case["args"])
            for value in args:
                interpreter.check(value)
            actual = interpreter.function(task["entry_point"], args)
            expected = case["expected"]
            if actual != expected:
                detail = "output_mismatch"
                break
            passed += 1
        status = "passed" if passed == len(task["tests"]) else "failed"
    except UnsupportedCode as exc:
        status, detail = "unsupported", str(exc)
    except WallTimeLimit as exc:
        status, detail = "timeout", str(exc)
    except ResourceLimit as exc:
        status, detail = "resource_limit", str(exc)
    # Plain RuntimeError is what CPython raises for "dictionary/set changed size
    # during iteration" in candidate code; it is a failed answer, not an abort.
    except (RuntimeError, SyntaxError, RecursionError, ValueError, TypeError, KeyError, IndexError, NameError, ZeroDivisionError, OverflowError) as exc:
        status, detail = "failed", type(exc).__name__
    return {"id": task["id"], "status": status, "passed_tests": passed,
            "total_tests": len(task["tests"]), "detail": detail,
            "seconds": round(time.monotonic() - began, 6)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-prompts", type=Path)
    parser.add_argument("--completions", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--references", action="store_true", help="Self-check held-out reference solutions")
    parser.add_argument("--split", choices=("dev", "final", "all"), default="final")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Score task IDs absent from --completions as 'missing' instead of refusing")
    args = parser.parse_args(argv)
    tasks = load_tasks()
    if args.split != "all":
        tasks = [task for task in tasks if task["split"] == args.split]
    if args.export_prompts:
        args.export_prompts.parent.mkdir(parents=True, exist_ok=True)
        with args.export_prompts.open("w", encoding="utf-8", newline="\n") as out:
            for task in tasks:
                out.write(json.dumps({key: task[key] for key in ("id", "prompt", "entry_point")}, ensure_ascii=False) + "\n")
        print(json.dumps({"prompts": len(tasks), "path": str(args.export_prompts)}))
        return
    if args.references:
        completions = {t["id"]: t["reference"] for t in tasks}
    elif args.completions:
        completions = {}
        with args.completions.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if len(line) > MAX_SOURCE * 4:
                    raise ResourceLimit(f"completion_line_length:{number}")
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["id"] in completions or not isinstance(row.get("completion"), str):
                    raise ValueError(f"Duplicate ID or invalid completion on line {number}")
                completions[row["id"]] = row["completion"]
        unknown = completions.keys() - {t["id"] for t in tasks}
        if unknown:
            raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
        missing_ids = sorted({t["id"] for t in tasks} - completions.keys())
        if missing_ids and not args.allow_missing:
            raise ValueError(
                f"{len(missing_ids)} of {len(tasks)} task IDs have no completion "
                f"(pass --allow-missing to score them as 'missing'): {missing_ids[:10]}")
    else:
        parser.error("Choose --export-prompts, --completions, or --references")
    results = [score_one(t, completions[t["id"]]) if t["id"] in completions else
               {"id": t["id"], "status": "missing", "passed_tests": 0,
                "total_tests": len(t["tests"]), "detail": "missing_completion", "seconds": 0.0}
               for t in tasks]
    summary = {"suite": "orrery-python-holdout-v1", "tasks": len(tasks),
               "split": args.split,
               "passed": sum(r["status"] == "passed" for r in results),
               "pass_at_1": sum(r["status"] == "passed" for r in results) / len(tasks),
               "unsupported": sum(r["status"] == "unsupported" for r in results),
               "resource_limits": sum(r["status"] == "resource_limit" for r in results),
               "timeouts": sum(r["status"] == "timeout" for r in results),
               "missing": sum(r["status"] == "missing" for r in results),
               "reference_self_check": args.references,
               "task_sha256": hashlib.sha256(FIXTURES.read_bytes()).hexdigest(),
               "interpreter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "execution": "Bounded AST interpreter; imports/classes/decorators and arbitrary attributes unsupported"}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0 if not args.references or summary["passed"] == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
