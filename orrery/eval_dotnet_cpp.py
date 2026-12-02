"""Restricted integer-subset C++/C# benchmark; NOT a native compiler benchmark.

Candidate text is parsed by tree-sitter and translated to a closed, bounded IR.
No candidate source is compiled, imported, exec'd, eval'd, or passed to a shell.
Only this module's arithmetic interpreter runs. Unsupported syntax is rejected
even in unreachable branches. This is not an OS/process sandbox or a C++/.NET
type checker; passing means agreement with this documented subset's semantics.

Install optional wheels: tree-sitter==0.27.0 tree-sitter-cpp==0.23.4
tree-sitter-c-sharp==0.24.0. CLI: prompts PATH; score COMPLETIONS OUTPUT;
selftest OUTPUT. Prompts contain only id/prompt. Completions need id/completion.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

MODE = "tree-sitter-restricted-integer-interpreter-v1"
MAX_SOURCE_BYTES = 16_384
MAX_NODES = 6_000
MAX_DEPTH = 64
MAX_STEPS = 25_000
MAX_LINE_BYTES = 131_072
I32_MIN, I32_MAX = -(2**31), 2**31 - 1


class Rejected(ValueError):
    """Invalid, unsupported, or resource-limited candidate."""


def _int(value):
    if type(value) is not int or not I32_MIN <= value <= I32_MAX:
        raise Rejected("integer type/range violation (signed 32-bit subset)")
    return value


def _children(node):
    return [c for c in node.named_children if c.type != "comment"]


class Program:
    """A parsed function with no capability to invoke host functionality."""

    def __init__(self, language: str, source: str):
        if language not in {"cpp", "csharp"}:
            raise Rejected("unknown language")
        self.language = language
        source = source.strip()
        if source.startswith("```"):
            lines = source.splitlines()
            if len(lines) < 3 or lines[-1].strip() != "```":
                raise Rejected("incomplete code fence")
            source = "\n".join(lines[1:-1])
        if len(source) > MAX_SOURCE_BYTES:
            raise Rejected("source too large")
        self.source = source.encode("utf-8")
        if len(self.source) > MAX_SOURCE_BYTES:
            raise Rejected("source too large")
        try:
            from tree_sitter import Language, Parser
            if language == "cpp":
                import tree_sitter_cpp as grammar
            else:
                import tree_sitter_c_sharp as grammar
        except ImportError as exc:
            raise RuntimeError("Install the three optional tree-sitter wheels") from exc
        root = Parser(Language(grammar.language())).parse(self.source).root_node
        if root.has_error:
            raise Rejected("tree-sitter syntax error")
        pending, seen = [(root, 0)], 0
        while pending:
            node, depth = pending.pop()
            seen += 1
            if seen > MAX_NODES or depth > MAX_DEPTH:
                raise Rejected("syntax tree resource limit")
            pending.extend((c, depth + 1) for c in node.children)
        top = _children(root)
        if language == "cpp":
            if len(top) != 1 or top[0].type != "function_definition":
                raise Rejected("expected exactly one C++ function")
            fn = top[0]
            body = fn.child_by_field_name("body")
            expected = "intsolve(intn,inta[],intcount)"
            header = self.source[fn.start_byte:body.start_byte].decode()
            if re.sub(r"\s+", "", header) != expected:
                raise Rejected("required C++ signature: int solve(int n, int a[], int count)")
        else:
            if len(top) != 1 or top[0].type != "class_declaration":
                raise Rejected("expected one C# class Solution")
            cls = top[0]
            clsbody = cls.child_by_field_name("body")
            if self.text(cls.child_by_field_name("name")) != "Solution":
                raise Rejected("required class Solution")
            header = self.source[cls.start_byte:clsbody.start_byte].decode()
            if re.sub(r"\s+", "", header) not in {"classSolution", "publicclassSolution", "staticclassSolution", "publicstaticclassSolution"}:
                raise Rejected("unsupported class modifiers")
            members = _children(clsbody)
            if len(members) != 1 or members[0].type != "method_declaration":
                raise Rejected("expected exactly one C# method")
            fn = members[0]
            body = fn.child_by_field_name("body")
            if body is None:
                raise Rejected("method must have a block body")
            header = self.source[fn.start_byte:body.start_byte].decode()
            if re.sub(r"\s+", "", header) != "publicstaticintsolve(intn,int[]a,intcount)":
                raise Rejected("required C# signature: public static int solve(int n, int[] a, int count)")
        self.ir = self.lower(body)

    def text(self, node):
        if node is None:
            raise Rejected("missing syntax element")
        return self.source[node.start_byte:node.end_byte].decode("utf-8")

    def field(self, node, name):
        child = node.child_by_field_name(name)
        if child is None:
            raise Rejected("missing field " + name)
        return self.lower(child)

    def lower(self, node):
        """Translate all statements/expressions before evaluating any branch."""
        typ, kids = node.type, _children(node)
        if typ in {"compound_statement", "block"}:
            return ("block", [self.lower(c) for c in kids])
        if typ == "identifier":
            return ("var", self.text(node))
        if typ in {"number_literal", "integer_literal"}:
            text = self.text(node)
            digits = text[1:] if text[:1] in {"-", "+"} else text
            if len(digits) > 10 or not digits.isascii() or not digits.isdecimal() or (len(digits) > 1 and digits[0] == "0"):
                raise Rejected("only decimal integer literals without suffixes supported")
            return ("lit", _int(int(text)))
        if typ in {"true", "false", "boolean_literal"}:
            if self.text(node) not in {"true", "false"}:
                raise Rejected("unsupported boolean")
            return ("lit", self.text(node) == "true")
        if typ in {"parenthesized_expression", "condition_clause", "argument", "subscript_argument_list", "bracketed_argument_list"}:
            if len(kids) != 1:
                raise Rejected("expected one expression")
            return self.lower(kids[0])
        if typ in {"declaration", "local_declaration_statement", "variable_declaration"}:
            if typ == "local_declaration_statement":
                if len(kids) != 1:
                    raise Rejected("unsupported local modifiers")
                return self.lower(kids[0])
            type_node = node.child_by_field_name("type")
            if self.text(type_node) != "int":
                raise Rejected("only int locals supported")
            declarations = []
            for child in kids:
                if child == type_node:
                    continue
                if child.type == "init_declarator":
                    name = child.child_by_field_name("declarator")
                    value = child.child_by_field_name("value")
                    if len(_children(child)) != 2:
                        raise Rejected("unsupported initializer")
                elif child.type == "variable_declarator":
                    name = child.child_by_field_name("name")
                    parts = _children(child)
                    if len(parts) != 2:
                        raise Rejected("locals require scalar initializers")
                    value = parts[1]
                else:
                    raise Rejected("locals require scalar initializers")
                if name is None or name.type != "identifier" or value is None:
                    raise Rejected("unsupported local declaration")
                declarations.append((self.text(name), self.lower(value)))
            if not declarations:
                raise Rejected("empty declaration")
            return ("decl", declarations)
        if typ == "expression_statement":
            if len(kids) != 1:
                raise Rejected("unsupported expression statement")
            return ("expr", self.lower(kids[0]))
        if typ == "return_statement":
            if len(kids) != 1:
                raise Rejected("return requires one integer")
            return ("return", self.lower(kids[0]))
        if typ == "if_statement":
            # Reject C++ constexpr/consteval and initializer conditions.
            if any(c.type in {"constexpr", "consteval"} for c in node.children):
                raise Rejected("compile-time branches unsupported")
            alt = node.child_by_field_name("alternative")
            expected = {node.child_by_field_name("condition"), node.child_by_field_name("consequence"), alt}
            if any(c not in expected for c in kids):
                raise Rejected("unsupported extra branch syntax")
            if alt is not None and alt.type == "else_clause":
                parts = _children(alt)
                if len(parts) != 1:
                    raise Rejected("unsupported else")
                alt = parts[0]
            return ("if", self.field(node, "condition"), self.field(node, "consequence"), self.lower(alt) if alt else None)
        if typ == "while_statement":
            if len(kids) != 2:
                raise Rejected("unsupported extra loop syntax")
            return ("while", self.field(node, "condition"), self.field(node, "body"))
        if typ == "for_statement":
            parts = [node.child_by_field_name(k) for k in ("initializer", "condition", "update")]
            if any(c is None for c in parts):
                raise Rejected("for requires initializer, condition, update")
            # Comma-separated initializers/updates are outside this subset.
            expected = set(parts + [node.child_by_field_name("body")])
            if any(c not in expected for c in kids):
                raise Rejected("unsupported extra for expression")
            return ("for", *(self.lower(c) for c in parts), self.field(node, "body"))
        if typ in {"break_statement", "continue_statement", "empty_statement"}:
            return (typ.removesuffix("_statement"),)
        if typ == "binary_expression":
            if len(kids) != 2:
                raise Rejected("unsupported extra binary syntax")
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            op = self.source[left.end_byte:right.start_byte].decode().strip()
            if op not in {"+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=", "&&", "||"}:
                raise Rejected("unsupported binary operator")
            return ("bin", op, self.lower(left), self.lower(right))
        if typ in {"unary_expression", "prefix_unary_expression", "postfix_unary_expression", "update_expression"}:
            if len(kids) != 1:
                raise Rejected("unsupported unary expression")
            arg = kids[0]
            prefix = self.source[node.start_byte:arg.start_byte].decode().strip()
            suffix = self.source[arg.end_byte:node.end_byte].decode().strip()
            op = prefix or suffix
            if op in {"++", "--"} and arg.type == "identifier":
                return ("update", self.text(arg), 1 if op == "++" else -1, bool(prefix))
            if prefix in {"+", "-", "!"} and not suffix:
                return ("unary", prefix, self.lower(arg))
            raise Rejected("unsupported unary operator")
        if typ == "assignment_expression":
            if len(kids) != 2:
                raise Rejected("unsupported extra assignment syntax")
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            op = self.source[left.end_byte:right.start_byte].decode().strip()
            if left.type != "identifier" or op not in {"=", "+=", "-=", "*=", "/=", "%="}:
                raise Rejected("only scalar assignment supported")
            return ("assign", self.text(left), op, self.lower(right))
        if typ in {"subscript_expression", "element_access_expression"}:
            if len(kids) != 2 or self.text(kids[0]) != "a":
                raise Rejected("only read-only input array a is supported")
            return ("index", self.lower(kids[1]))
        if typ == "conditional_expression":
            if len(kids) != 3:
                raise Rejected("unsupported extra conditional syntax")
            return ("cond", self.field(node, "condition"), self.field(node, "consequence"), self.field(node, "alternative"))
        raise Rejected("unsupported syntax: " + typ)

    def run(self, n: int, a: list[int]):
        if len(a) > 256:
            raise Rejected("input array too large")
        runner = _Runner(self.language, [_int(v) for v in a])
        runner.scopes = [{"n": _int(n), "count": len(a)}]
        signal, result = runner.statement(self.ir)
        if signal != "return":
            raise Rejected("function did not return")
        return _int(result)


class _Runner:
    def __init__(self, language, array):
        self.language, self.array, self.steps = language, array, 0
        self.scopes = []

    def tick(self):
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise Rejected("execution step limit")

    def scope(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope
        raise Rejected("undefined scalar: " + name)

    def truth(self, value):
        if type(value) is bool:
            return value
        if self.language == "cpp":
            return bool(_int(value))
        raise Rejected("C# conditions require bool expressions")

    def binary(self, op, left, right):
        if op in {"==", "!="}:
            if type(left) is not type(right):
                raise Rejected("mixed comparison types")
            return (left == right) if op == "==" else (left != right)
        left, right = _int(left), _int(right)
        if op in {"<", "<=", ">", ">="}:
            return {"<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right}[op]
        if op in {"/", "%"}:
            if not right:
                raise Rejected("division by zero")
            quotient = abs(left) // abs(right)
            if (left < 0) != (right < 0):
                quotient = -quotient
            _int(quotient)
            return quotient if op == "/" else _int(left - quotient * right)
        if op == "+":
            return _int(left + right)
        if op == "-":
            return _int(left - right)
        if op == "*":
            return _int(left * right)
        raise Rejected("unsupported arithmetic")

    def expression(self, ir):
        self.tick()
        tag = ir[0]
        if tag == "lit":
            return ir[1]
        if tag == "var":
            return self.scope(ir[1])[ir[1]]
        if tag == "index":
            index = _int(self.expression(ir[1]))
            if not 0 <= index < len(self.array):
                raise Rejected("input array index out of bounds")
            return self.array[index]
        if tag == "bin":
            _, op, a, b = ir
            left = self.expression(a)
            if op == "&&":
                return self.truth(left) and self.truth(self.expression(b))
            if op == "||":
                return self.truth(left) or self.truth(self.expression(b))
            return self.binary(op, left, self.expression(b))
        if tag == "unary":
            value = self.expression(ir[2])
            if ir[1] == "!":
                return not self.truth(value)
            return _int(-_int(value) if ir[1] == "-" else _int(value))
        if tag == "update":
            _, name, delta, prefix = ir
            scope = self.scope(name)
            old = _int(scope[name])
            scope[name] = _int(old + delta)
            return scope[name] if prefix else old
        if tag == "assign":
            _, name, op, value = ir
            scope = self.scope(name)
            right = _int(self.expression(value))
            scope[name] = right if op == "=" else self.binary(op[0], scope[name], right)
            return scope[name]
        if tag == "cond":
            return self.expression(ir[2] if self.truth(self.expression(ir[1])) else ir[3])
        raise Rejected("statement used as expression")

    def statement(self, ir):
        self.tick()
        tag = ir[0]
        if tag == "block":
            self.scopes.append({})
            try:
                for child in ir[1]:
                    signal = self.statement(child)
                    if signal[0]:
                        return signal
            finally:
                self.scopes.pop()
        elif tag == "decl":
            for name, value in ir[1]:
                if name in self.scopes[-1] or name == "a":
                    raise Rejected("duplicate local or array shadowing")
                self.scopes[-1][name] = _int(self.expression(value))
        elif tag == "expr":
            self.expression(ir[1])
        elif tag == "return":
            return ("return", self.expression(ir[1]))
        elif tag in {"break", "continue"}:
            return (tag, None)
        elif tag == "if":
            branch = ir[2] if self.truth(self.expression(ir[1])) else ir[3]
            if branch is not None:
                return self.statement(branch)
        elif tag in {"while", "for"}:
            self.scopes.append({})
            try:
                if tag == "for":
                    init, condition, update, body = ir[1:]
                    if init[0] == "decl":
                        self.statement(init)
                    else:
                        self.expression(init)
                else:
                    condition, body = ir[1:]
                while self.truth(self.expression(condition)):
                    signal, value = self.statement(body)
                    if signal == "return":
                        return (signal, value)
                    if signal == "break":
                        break
                    if tag == "for":
                        self.expression(update)
            finally:
                self.scopes.pop()
        elif tag != "empty":
            raise Rejected("expression used as statement")
        return (None, None)


@dataclass(frozen=True)
class Task:
    id: str
    language: str
    prompt: str
    cases: tuple
    gold: str
    wrong: str


def _wrap(language, body):
    if language == "cpp":
        return "int solve(int n, int a[], int count) { " + body + " }"
    return "class Solution { public static int solve(int n, int[] a, int count) { " + body + " } }"


def tasks():
    """Novel ordinary tasks; oracles/references never exported with prompts."""
    arrays = [[], [0], [-4], [2], [1, 1, 1], [3, 1, 3, 3], [-5, -2, -2, 4], [8, 8, 1, 9], [0, 2, -3, 4, 7], [9, 1, 2, 3, 4, 5]]
    specs = [
        ("capped_positive_sum", "Implement: sum the positive entries of a, counting each as at most n. n is between 0 and 20. Ignore zero/negative entries.",
         [(n, a, sum(min(x, n) for x in a if x > 0)) for n in [0, 1, 5, 20] for a in arrays],
         "int s=0; for(int i=0;i<count;i++){if(a[i]>0){if(a[i]>n) s+=n; else s+=a[i];}} return s;",
         "int s=0; for(int i=0;i<count;i++){if(a[i]>0)s+=a[i];} return s;"),
        ("longest_equal_run", "Repair the longest consecutive run of equal entries. Empty a returns 0; n is unused. Broken body: int best=1; int run=1; for(int i=1;i<count;i++){if(a[i]==a[i-1]) run++; else run=1; if(run>best) best=run;} return best;",
         [(0, a, max((j-i for i in range(len(a)) for j in range(i+1, len(a)+1) if len(set(a[i:j])) == 1), default=0)) for a in arrays],
         "if(count==0)return 0; int best=1; int run=1; for(int i=1;i<count;i++){if(a[i]==a[i-1])run++; else run=1; if(run>best)best=run;} return best;",
         "int best=1; int run=1; for(int i=1;i<count;i++){if(a[i]==a[i-1])run++;else run=1;if(run>best)best=run;}return best;"),
        ("gcd_pair", "Implement the nonnegative greatest common divisor of n and a[0], including zero and negative inputs. a has exactly one entry; both magnitudes <=10000; gcd(0,0)=0.",
         [(n, [v], math.gcd(n,v)) for n,v in [(0,0),(0,9),(9,0),(-12,18),(27,-36),(-17,-17),(19,7),(10000,2500),(1,9999),(84,30)]],
         "int b=a[0]; if(n<0)n=-n; if(b<0)b=-b; while(b!=0){int r=n%b;n=b;b=r;}return n;",
         "int b=a[0]; while(b!=0){int r=n%b;n=b;b=r;}return n;"),
        ("ceiling_steps", "Repair: return the fewest steps of length a[0] needed to cover nonnegative distance n. n<=10000, 1<=a[0]<=100. Broken body: return n/a[0];",
         [(n,[d],(n+d-1)//d) for n,d in [(0,3),(1,3),(3,3),(4,3),(20,7),(10000,99),(99,100),(100,100),(101,100),(7,1)]],
         "return (n+a[0]-1)/a[0];", "return n/a[0];"),
        ("alternating_sum", "Implement a[0]-a[1]+a[2]-a[3]+...; empty a returns 0. n is unused.",
         [(0,a,sum(v if i%2==0 else -v for i,v in enumerate(a))) for a in arrays],
         "int s=0;for(int i=0;i<count;i++){if(i%2==0)s+=a[i];else s-=a[i];}return s;",
         "int s=0;for(int i=0;i<count;i++)s+=a[i];return s;"),
        ("strict_records", "Repair: count entries strictly greater than every earlier entry; first entry is a record, empty a has zero records. n is unused. Broken body counts ties: if(count==0)return 0; int best=a[0]; int hits=1; for(int i=1;i<count;i++){if(a[i]>=best){hits++;best=a[i];}}return hits;",
         [(0,a,sum(i==0 or v>max(a[:i]) for i,v in enumerate(a))) for a in arrays],
         "if(count==0)return 0;int best=a[0];int hits=1;for(int i=1;i<count;i++){if(a[i]>best){hits++;best=a[i];}}return hits;",
         "if(count==0)return 0;int best=a[0];int hits=1;for(int i=1;i<count;i++){if(a[i]>=best){hits++;best=a[i];}}return hits;"),
        ("insertion_index", "Implement the first index in sorted nondecreasing a whose value is >=n, or count if none exists. Duplicates and empty arrays are allowed.",
         [(n,sorted(a),sum(v<n for v in a)) for n in [-10,0,2,3,10] for a in arrays],
         "int lo=0;int hi=count;while(lo<hi){int mid=lo+(hi-lo)/2;if(a[mid]<n)lo=mid+1;else hi=mid;}return lo;",
         "int i=0;while(i<count && a[i]<=n)i++;return i;"),
        ("digit_sum", "Repair: return the sum of decimal digits of the magnitude of n, where -100000<=n<=100000. a is empty. Broken body: int s=0; while(n>0){s+=n%10;n/=10;}return s;",
         [(n,[],sum(int(c) for c in str(abs(n)))) for n in [0,1,9,10,1000,90909,-1,-10,-12345,-100000]],
         "if(n<0)n=-n;int s=0;while(n>0){s+=n%10;n/=10;}return s;",
         "int s=0;while(n>0){s+=n%10;n/=10;}return s;"),
    ]
    result = []
    for language in ("cpp", "csharp"):
        signature = ("int solve(int n, int a[], int count)" if language == "cpp" else "class Solution { public static int solve(int n, int[] a, int count) { ... } }")
        intro = (f"Write only {language} source with this exact signature/container: {signature}. "
                 "count equals a's length. Return an int. Restricted evaluation supports initialized int locals, decimal literals, scalar assignment, a[i] reads, + - * / %, comparisons, && || !, if/else, for, while, ++/--, break/continue, and ?: only. "
                 "No libraries, calls, helper functions, attributes, globals, new arrays, array writes, casts, or other types. All intermediate integers fit signed 32-bit. Inputs have at most 256 entries. "
                 "This is syntax-plus-interpreted-subset evaluation, not native compilation. ")
        for name, prompt, cases, gold, wrong in specs:
            result.append(Task(f"{language}_{name}", language, intro+prompt, tuple(cases), _wrap(language,gold), _wrap(language,wrong)))
    return result


def grade(task: Task, completion: str):
    row = {"id": task.id, "language": task.language, "mode": MODE, "passed": False, "cases_passed": 0, "cases_total": len(task.cases)}
    try:
        program = Program(task.language, completion)
        row["syntax_and_subset_accepted"] = True
        for n, a, expected in task.cases:
            if program.run(n, a) == expected:
                row["cases_passed"] += 1
        row["passed"] = row["cases_passed"] == row["cases_total"]
    except Rejected as exc:
        row["error"] = str(exc)
    return row


def score_rows(rows):
    by_id = {task.id: task for task in tasks()}
    completions = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("id") not in by_id or not isinstance(row.get("completion"), str):
            raise ValueError("every completion needs a known id and string completion")
        if row["id"] in completions:
            raise ValueError("duplicate completion id: " + row["id"])
        completions[row["id"]] = row["completion"]
    results = [grade(task, completions[task.id]) if task.id in completions else {"id":task.id,"language":task.language,"mode":MODE,"passed":False,"error":"missing completion"} for task in by_id.values()]
    summary = {lang: {"passed": sum(r["passed"] for r in results if r["language"] == lang), "total": 8} for lang in ("cpp","csharp")}
    return {"mode":MODE,"native_compilation":False,"languages":summary,"results":results}


def _read_rows(path):
    with Path(path).open("rb") as stream:
        rows, size = [], 0
        while line := stream.readline(MAX_LINE_BYTES + 1):
            size += len(line)
            if size > 16 * MAX_LINE_BYTES:
                raise ValueError("completion file too large")
            if len(line) > MAX_LINE_BYTES:
                raise ValueError("JSONL line too large")
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) > 16:
                raise ValueError("too many completion rows")
        return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prompts = subs.add_parser("prompts")
    prompts.add_argument("output")
    score = subs.add_parser("score")
    score.add_argument("completions")
    score.add_argument("output")
    selftest = subs.add_parser("selftest")
    selftest.add_argument("output")
    args = parser.parse_args(argv)
    if args.command == "prompts":
        with Path(args.output).open("w", encoding="utf-8", newline="\n") as stream:
            for task in tasks():
                stream.write(json.dumps({"id":task.id,"prompt":task.prompt})+"\n")
        print(json.dumps({"prompts":16,"output":args.output,"mode":MODE}))
        return 0
    if args.command == "selftest":
        gold = score_rows({"id":t.id,"completion":t.gold} for t in tasks())
        wrong = score_rows({"id":t.id,"completion":t.wrong} for t in tasks())
        report = {"gold":gold,"deliberately_wrong":wrong}
        success = all(r["passed"] for r in gold["results"]) and not any(r["passed"] for r in wrong["results"])
    else:
        report = score_rows(_read_rows(args.completions))
        success = True  # Model failures are measured outcomes, not CLI failures.
    Path(args.output).write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"output":args.output,"mode":MODE,"selftest_ok":success} if args.command == "selftest" else {"output":args.output,"languages":report["languages"],"mode":MODE}))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
