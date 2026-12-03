"""Comprehensive Round-12 exclusion registry for all_around_corpus.

Enforces exclusions across:
- Round-07/08/09/10/11 training, dev, and holdout tasks (AST hashes, function names, QA scopes/fields)
- Round-11 reserved families
- @eval-auditor #6 reservations (8 families + stems, 4 QA scopes + keywords)
- @eval-auditor #14 reservations (16 standalone synthesis functions + stems)
- REPO/orrery/coding_holdout.json (28 tasks)
- Raw MBPP (974) + HumanEval (164) benchmarks (names, AST family hashes, 15-word n-grams)
- @corpus-architect Round-12 authored function names (disjointness)
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import warnings
from pathlib import Path

WORK = Path(r"C:\Users\Nathan\Documents\Codex\2026-12-01\https-chatgpt-com-share-6b0f0f01-e980")
REPO = WORK / "publish-orrery" / "repository"
RAW_BENCH = Path(r"D:\CodexScratch\orrery-coder-20261201\data\raw")

import sys
if str(WORK / "orrery-round12" / "corpus") not in sys.path:
    sys.path.insert(0, str(WORK / "orrery-round12" / "corpus"))

from exclusions import (  # noqa: E402
    ExclusionRegistry,
    R07_DOMAIN_BLOCK,
    R08_EXCLUDED,
    R09_EXCLUDED,
    R11_BANNED,
    R11_RESERVED_FAMILIES,
    R12_RESERVED_FAMILIES,
    R12_RESERVED_QA_KEYWORDS,
    R12_RESERVED_QA_SCOPES,
    R12_RESERVED_STEMS,
    ast_family_hash,
)

# @eval-auditor #14 reserved Round-12 standalone Python synthesis functions + stems
R14_RESERVED_FUNCTIONS = (
    "zig_zag_encode_int",
    "kahn_stage_layers",
    "balanced_delimiter_depth",
    "spiral_matrix_walk",
    "levenshtein_edit_steps",
    "radix_lsb_sort",
    "sliding_window_maximum",
    "cidr_prefix_contains",
    "bsearch_leftmost_geq",
    "base32_crockford_encode",
    "cron_field_values",
    "gray_code_sequence",
    "dijkstra_unit_grid",
    "kmp_match_offsets",
    "sweep_max_concurrency",
    "roman_to_decimal",
)

R14_RESERVED_STEMS = (
    "zig_zag", "zigzag",
    "kahn",
    "delimiter_depth", "balanced_delimiter",
    "spiral",
    "levenshtein",
    "radix",
    "sliding_window",
    "cidr",
    "bsearch", "leftmost",
    "base32", "crockford",
    "cron",
    "gray_code",
    "dijkstra",
    "kmp",
    "sweep_max", "max_concurrency",
    "roman_to_decimal", "roman_numeral",
)

BENCHMARK_NAME_RE = re.compile(
    r"\b(?:humaneval|human.?eval|mbpp|evalplus|apps.?dataset|codecontests|leetcode|codeforces|atcoder)\b",
    re.IGNORECASE,
)
WORDS_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+")


def _words(text: str) -> list[str]:
    return [m.lower() for m in WORDS_RE.findall(text)]


def _ngrams(tokens: list[str], size: int = 15):
    for i in range(len(tokens) - size + 1):
        yield tuple(tokens[i : i + size])


class AllAroundExclusions:
    def __init__(self):
        self.base = ExclusionRegistry()
        self.extra_fn_names: set[str] = set(R14_RESERVED_FUNCTIONS)
        self.extra_ast_hashes: set[str] = set()
        self.benchmark_15grams: set[tuple[str, ...]] = set()
        self.benchmark_sources_checked: list[str] = []
        self._load_extras()

    def _add_py_code(self, code: str):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        self.extra_fn_names.add(node.name)
                self.extra_ast_hashes.add(ast_family_hash(code))
        except (SyntaxError, ValueError, TypeError):
            pass

    def _load_extras(self):
        # 1. REPO/orrery/coding_holdout.json
        holdout = REPO / "orrery" / "coding_holdout.json"
        if holdout.is_file():
            self.benchmark_sources_checked.append(str(holdout))
            rows = json.loads(holdout.read_text(encoding="utf-8"))
            for row in rows:
                if row.get("entry_point"):
                    self.extra_fn_names.add(row["entry_point"])
                if row.get("reference"):
                    self._add_py_code(row["reference"])
                txt = "\n".join(str(row.get(k, "")) for k in ("prompt", "reference"))
                self.benchmark_15grams.update(_ngrams(_words(txt)))

        # 2. Raw MBPP & HumanEval
        for fn in ("mbpp.jsonl", "humaneval.jsonl"):
            p = RAW_BENCH / fn
            if p.is_file():
                self.benchmark_sources_checked.append(str(p))
                with p.open(encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if row.get("entry_point"):
                            self.extra_fn_names.add(row["entry_point"])
                        for code_k in ("code", "canonical_solution"):
                            if isinstance(row.get(code_k), str):
                                self._add_py_code(row[code_k])
                        if isinstance(row.get("prompt"), str) and isinstance(row.get("canonical_solution"), str):
                            self._add_py_code(row["prompt"] + "\n" + row["canonical_solution"])
                        txt = "\n".join(str(row.get(k, "")) for k in ("text", "code", "prompt", "canonical_solution", "test", "test_list"))
                        self.benchmark_15grams.update(_ngrams(_words(txt)))

        # 3. @corpus-architect authored_tasks.py function names + corpus JSONLs if present
        authored_py = WORK / "orrery-round12" / "corpus" / "authored_tasks.py"
        if authored_py.is_file():
            self.benchmark_sources_checked.append(str(authored_py))
            src = authored_py.read_text(encoding="utf-8")
            for fn in re.findall(r"def ([a-z_][a-z0-9_]*)\(", src):
                if fn not in ("_slug_case", "authored_two_edit_tasks", "authored_contract_workspace_tasks"):
                    self.extra_fn_names.add(fn)
        for jname in ("train.jsonl", "dev.jsonl"):
            jp = WORK / "orrery-round12" / "corpus" / jname
            if jp.is_file():
                self.benchmark_sources_checked.append(str(jp))
                with jp.open(encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        for k in ("reference", "source", "response"):
                            v = row.get(k)
                            if isinstance(v, str) and "def " in v:
                                self._add_py_code(v)

    def check_reserved_stems(self, text: str) -> str | None:
        low = text.casefold()
        for stem in (*R12_RESERVED_STEMS, *R12_RESERVED_QA_KEYWORDS, *R14_RESERVED_STEMS, *R14_RESERVED_FUNCTIONS):
            if stem in low:
                return f"reserved_stem:{stem}"
        if BENCHMARK_NAME_RE.search(text):
            return "benchmark_name"
        if any(gram in self.benchmark_15grams for gram in _ngrams(_words(text))):
            return "benchmark_15gram_overlap"
        return None

    def check_python_synthesis(self, prompt: str, code: str, *, strict_historical: bool = True) -> str | None:
        text = f"{prompt}\n{code}"
        stem_hit = self.check_reserved_stems(text)
        if stem_hit:
            return stem_hit
        low = text.casefold()
        for word in R11_BANNED:
            if word in low:
                return f"r11_banned:{word}"
        if strict_historical:
            if R07_DOMAIN_BLOCK.search(text):
                return "r07_domain_block"
            if R08_EXCLUDED.search(text):
                return "r08_excluded"
            if R09_EXCLUDED.search(text):
                return "r09_excluded"
        fam = ast_family_hash(code)
        if fam in self.base.historical_families or fam in self.extra_ast_hashes:
            return "ast_family_collision"
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                if node.name.startswith("__") and node.name.endswith("__"):
                    continue
                if node.name in self.base.historical_function_names or node.name in self.extra_fn_names:
                    return f"function_name_collision:{node.name}"
        return None

    def check_multilang(self, language: str, prompt: str, code: str) -> str | None:
        text = f"{prompt}\n{code}"
        stem_hit = self.check_reserved_stems(text)
        if stem_hit:
            return stem_hit
        if language in ("cpp", "csharp"):
            low = text.casefold()
            for word in R11_BANNED:
                if word in low:
                    return f"r11_banned:{word}"
            if R07_DOMAIN_BLOCK.search(text):
                return "r07_domain_block"
            if R08_EXCLUDED.search(text):
                return "r08_excluded"
            if R09_EXCLUDED.search(text):
                return "r09_excluded"
        return None

    def check_qa(self, scope: str, question: str, extra: str = "") -> str | None:
        reason = self.base.check_qa(scope, question, extra)
        if reason:
            return reason
        return self.check_reserved_stems(f"{scope} {question} {extra}")

    def summary(self) -> dict:
        s = self.base.summary()
        s.update({
            "r14_reserved_functions": list(R14_RESERVED_FUNCTIONS),
            "r14_reserved_stems": list(R14_RESERVED_STEMS),
            "extra_function_names_excluded": len(self.extra_fn_names),
            "extra_ast_hashes_excluded": len(self.extra_ast_hashes),
            "benchmark_15grams_excluded": len(self.benchmark_15grams),
            "benchmark_sources_checked": self.benchmark_sources_checked,
        })
        return s


if __name__ == "__main__":
    reg = AllAroundExclusions()
    print(json.dumps(reg.summary(), indent=2))
