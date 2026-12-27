"""Build strictly decontaminated Round-13 CPT shards, Unified SFT mix, and RL pools.

Produces under WORK/orrery-round13/data/:
  - cpt_mix/{train.bin, val.bin, manifest.json}
  - sft_mix/{train.jsonl, dev.jsonl, MANIFEST.json}
  - rl_pools/{mt_pool.jsonl, se_pool.jsonl, synth_pool.jsonl}
  - DECONTAMINATION-PROOF.json (asserting blocked_hits == 0 on all outputs)

Runs cleanly on CPU with zero torch/transformers imports.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import os
import random
import re
import sys
import warnings

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
WORK = R13.parent
REPO = WORK / "publish-orrery" / "repository"
_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
SCRATCH = _SCRATCH_DIR
SCRATCH_DATA = SCRATCH / "data"
EVAL_DIR = SCRATCH / "eval"
F03_EVAL = EVAL_DIR / "foundation-03"
WASI_RUNTIME = EVAL_DIR / "wasm" / "runtime"
WASM_SITE = EVAL_DIR / "wasm" / "runtime-env" / "Lib" / "site-packages"
R12_DIR = WORK / "orrery-round12"
TOKENIZER_PATH = R12_DIR / "rtx" / "selected-1b" / "tokenizer.json"

for p in (str(REPO), str(REPO / "orrery-round12" / "corpus"), str(WASM_SITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exclusions import (  # noqa: E402
    ExclusionRegistry,
    R11_RESERVED_FAMILIES,
    R12_RESERVED_FAMILIES,
    R12_RESERVED_QA_KEYWORDS,
    R12_RESERVED_QA_SCOPES,
    R12_RESERVED_STEMS,
    ast_family_hash,
)
from mutator import generate_mutations  # noqa: E402
from orrery.tool_protocol import TOOL_SYSTEM, observation_content, wire  # noqa: E402
from orrery.wasm_python_eval import WasmPythonJudge  # noqa: E402

assert "torch" not in sys.modules
assert "transformers" not in sys.modules

WORDS_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+")
CHAT_MARKER_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|<\|tool\|>|<bos>|<eos>")
BENCH_RE = re.compile(r"\b(?:humaneval|human_eval|mbpp|evalplus)\b", re.I)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_ws(text: str) -> str:
    return " ".join(text.casefold().split())


def words(text: str) -> list[str]:
    return [m.lower() for m in WORDS_RE.findall(text)]


def ngrams15_hashes(text: str) -> list[bytes]:
    toks = words(text)
    if len(toks) < 15:
        return []
    out: list[bytes] = []
    for i in range(len(toks) - 14):
        s = " ".join(toks[i : i + 15]).encode("utf-8")
        out.append(hashlib.blake2b(s, digest_size=8).digest())
    return out


def write_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class R13Decontaminator:
    """Comprehensive decontamination filter covering R11, R12, Foundation-03, Raw MBPP & HumanEval."""

    def __init__(self) -> None:
        self.base = ExclusionRegistry()
        self.blocked_row_ids: set[str] = set()
        self.blocked_group_ids: set[str] = set()
        self.blocked_mbpp_ids: set[int] = set()
        self.blocked_humaneval_ids: set[str] = set()
        self.blocked_code_hashes: set[str] = set()
        self.blocked_problem_hashes: set[str] = set()
        self.blocked_ast_hashes: set[str] = set(self.base.historical_families)
        self.blocked_entry_points: set[str] = set(self.base.historical_function_names) | set(R11_RESERVED_FAMILIES) | set(R12_RESERVED_FAMILIES)
        self.blocked_norm_prompts: set[str] = set()
        self.blocked_slices: set[str] = set()
        self.blocked_15grams: set[bytes] = set()
        self.blocked_qa_scopes: set[str] = set(self.base.historical_qa_scopes) | set(R12_RESERVED_QA_SCOPES)
        self.blocked_qa_questions: set[str] = set(self.base.historical_qa_questions)
        self.qa_rejection_counts: Counter[str] = Counter()
        self.reserved_fn_re: re.Pattern[str] | None = None
        self.sources_loaded: list[str] = []
        self._load_all()

    def _add_code(self, code: str) -> None:
        if not isinstance(code, str) or not code.strip():
            return
        self.blocked_code_hashes.add(sha256_text(code.strip()))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and len(node.name) >= 5:
                        self.blocked_entry_points.add(node.name)
                self.blocked_ast_hashes.add(ast_family_hash(code))
        except (SyntaxError, ValueError, TypeError):
            pass

    def _add_prompt(self, prompt: str) -> None:
        if not isinstance(prompt, str):
            return
        np = norm_ws(prompt)
        if len(np) >= 20:
            self.blocked_norm_prompts.add(np)
        if len(np) >= 72:
            self.blocked_slices.add(np[:72])
            if len(np) >= 140:
                mid = len(np) // 2 - 36
                self.blocked_slices.add(np[mid : mid + 72])
        self.blocked_15grams.update(ngrams15_hashes(prompt))

    def _ingest_eval_row(self, row: dict) -> None:
        for k in ("id", "row_id"):
            v = row.get(k)
            if isinstance(v, str) and v:
                self.blocked_row_ids.add(v)
        for k in ("group", "group_id", "family", "source_identity"):
            v = row.get(k)
            if isinstance(v, str) and v:
                self.blocked_group_ids.add(v)
        tid = row.get("task_id")
        if isinstance(tid, int):
            self.blocked_mbpp_ids.add(tid)
        elif isinstance(tid, str) and tid.startswith("HumanEval/"):
            self.blocked_humaneval_ids.add(tid)

        src = row.get("source")
        if isinstance(src, dict):
            for k in ("row_id", "source_row_sha256"):
                if isinstance(src.get(k), str):
                    self.blocked_row_ids.add(src[k])
            if isinstance(src.get("group_id"), str):
                self.blocked_group_ids.add(src["group_id"])
            if isinstance(src.get("code_sha256"), str):
                self.blocked_code_hashes.add(src["code_sha256"])
            if isinstance(src.get("problem_sha256"), str):
                self.blocked_problem_hashes.add(src["problem_sha256"])
        elif isinstance(src, str):
            self._add_code(src)

        ep = row.get("entry_point")
        if isinstance(ep, str) and len(ep) >= 4:
            self.blocked_entry_points.add(ep)

        for k in ("prompt", "request", "text"):
            v = row.get(k)
            if isinstance(v, str):
                self._add_prompt(v)
                if row.get("kind") in ("project", "absent", "natural", "python") or "scope" in row:
                    self.blocked_qa_questions.add(norm_ws(v))

        if isinstance(row.get("scope"), str):
            self.blocked_qa_scopes.add(row["scope"])

        for k in ("reference", "code", "canonical_solution"):
            v = row.get(k)
            if isinstance(v, str):
                self._add_code(v)
                self.blocked_15grams.update(ngrams15_hashes(v))

        if isinstance(row.get("prompt"), str) and isinstance(row.get("canonical_solution"), str):
            self._add_code(row["prompt"] + "\n" + row["canonical_solution"])

        sfiles = row.get("sandbox_files")
        if isinstance(sfiles, dict):
            for fp, txt in sfiles.items():
                if isinstance(txt, str) and fp.endswith(".py"):
                    self._add_code(txt)
                    self._add_prompt(txt)
        redits = row.get("reference_edits")
        if isinstance(redits, list):
            for ed in redits:
                if isinstance(ed, list) and len(ed) == 3:
                    self._add_code(str(ed[1]))
                    self._add_code(str(ed[2]))

    def _load_all(self) -> None:
        eval_files = [
            # R11 fresh & confirm & r08
            REPO / "orrery-round11/evaluation/final/coding.jsonl",
            REPO / "orrery-round11/evaluation/final/questions.jsonl",
            REPO / "orrery-round11/evaluation/confirmation/final/coding.jsonl",
            REPO / "orrery-round11/evaluation/confirmation/final/questions.jsonl",
            REPO / "orrery-round11/evaluation/r08-cpu-baseline/coding.json",
            REPO / "orrery-round11/evaluation/r08-cpu-baseline/questions.json",
            # R12 fresh
            REPO / "orrery-round12/evaluation/r12-fresh/final/coding.jsonl",
            REPO / "orrery-round12/evaluation/r12-fresh/final/multiturn.jsonl",
            REPO / "orrery-round12/evaluation/r12-fresh/final/synthesis.jsonl",
            REPO / "orrery-round12/evaluation/r12-fresh/final/questions.jsonl",
            # Holdout
            REPO / "orrery/coding_holdout.json",
            # Foundation-03 suites
            F03_EVAL / "mbpp/development/suite.json",
            F03_EVAL / "mbpp/final/suite.json",
            F03_EVAL / "humaneval/final/suite.json",
            F03_EVAL / "workspace/suite.json",
            F03_EVAL / "provider-unseen/suite.json",
            F03_EVAL / "visible-debug-03/protocol.json",
            # Raw official MBPP & HumanEval
            SCRATCH_DATA / "raw/mbpp.jsonl",
            SCRATCH_DATA / "raw/humaneval.jsonl",
        ]
        # Historical SCRATCH dev files
        for p in sorted(EVAL_DIR.glob("*.jsonl")):
            eval_files.append(p)
        for p in sorted(EVAL_DIR.glob("*/dev.jsonl")):
            eval_files.append(p)
        for p in sorted((EVAL_DIR / "continuation-02").rglob("*.jsonl")) if (EVAL_DIR / "continuation-02").exists() else []:
            eval_files.append(p)

        for p in eval_files:
            if not p.is_file():
                continue
            self.sources_loaded.append(str(p))
            if p.suffix == ".jsonl":
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            self._ingest_eval_row(json.loads(line))
            else:
                obj = json.loads(p.read_text(encoding="utf-8"))
                rows = obj if isinstance(obj, list) else (obj.get("tasks") or obj.get("results") or obj.get("items") or [])
                for row in rows:
                    if isinstance(row, dict):
                        self._ingest_eval_row(row)

        # R11/R12 project names as scopes
        for proj_root in (
            REPO / "orrery-round11/evaluation/final/projects",
            REPO / "orrery-round11/evaluation/confirmation/final/projects",
            REPO / "orrery-round12/evaluation/r12-fresh/final/projects",
        ):
            if proj_root.is_dir():
                for d in proj_root.iterdir():
                    if d.is_dir():
                        self.blocked_qa_scopes.add(d.name)

        # Audit manifests
        for jl_name in ("prior-id-audit.jsonl", "reference-exclusion-audit.jsonl"):
            jp = F03_EVAL / jl_name
            if jp.is_file():
                self.sources_loaded.append(str(jp))
                with jp.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        self.blocked_mbpp_ids.update(int(x) for x in row.get("mbpp_ids", []))
                        self.blocked_humaneval_ids.update(str(x) for x in row.get("humaneval_ids", []))
                        if row.get("dataset") == "mbpp" and isinstance(row.get("task_id"), int):
                            self.blocked_mbpp_ids.add(row["task_id"])

        # Add F03 workspace/provider-unseen/r12 specific function names + reserved stems
        fn_candidates = sorted(
            f for f in self.blocked_entry_points
            if len(f) >= 7 and not f.startswith("__") and f not in ("solution", "forward", "wrapper", "compute")
        )
        # Keep regex reasonably bounded: check def <name>( in AST + exact token match via set
        self._fn_set = {f for f in self.blocked_entry_points if len(f) >= 6 or f in R12_RESERVED_FAMILIES or f in R11_RESERVED_FAMILIES}
        self._slices_by_len = list(self.blocked_slices)

    def check_document(self, doc: dict) -> str | None:
        text = doc.get("text", "")
        if not text:
            return "empty_text"
        for k in ("id", "source_file_sha256", "source_row_sha256"):
            v = doc.get(k)
            if isinstance(v, str) and v in self.blocked_row_ids:
                return f"blocked_id:{k}"
        g = doc.get("group")
        if isinstance(g, str) and g in self.blocked_group_ids:
            return "blocked_group"
        psha = doc.get("problem_sha256")
        if isinstance(psha, str) and psha in self.blocked_problem_hashes:
            return "blocked_problem_sha"
        tsha = doc.get("text_sha256") or sha256_text(text.strip())
        if tsha in self.blocked_code_hashes:
            return "blocked_code_sha"
        src = doc.get("source")
        if isinstance(src, dict):
            rid = src.get("task_id")
            if isinstance(rid, int) and rid in self.blocked_mbpp_ids:
                return "blocked_mbpp_id"
            if isinstance(rid, str) and rid in self.blocked_humaneval_ids:
                return "blocked_humaneval_id"

        # Fast AST/def/n-gram check
        low = text.casefold()
        if any(stem in low for stem in (*R12_RESERVED_FAMILIES, *R11_RESERVED_FAMILIES)):
            return "reserved_family_name"
        for ng in ngrams15_hashes(text):
            if ng in self.blocked_15grams:
                return "blocked_15gram_overlap"
        if "def " in text:
            for fn in re.findall(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", text):
                if fn in self._fn_set:
                    return f"blocked_fn:{fn}"
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ah = ast_family_hash(text)
                    if ah in self.blocked_ast_hashes:
                        return "blocked_ast_family"
            except (SyntaxError, ValueError, TypeError):
                pass
        return None

    def check_coding_item(
        self,
        *,
        prompt: str = "",
        code: str = "",
        entry_point: str = "",
        source_meta: dict | None = None,
        strict_stems: bool = False,
    ) -> str | None:
        if entry_point and (entry_point in self.blocked_entry_points or entry_point in self._fn_set):
            return f"blocked_entry_point:{entry_point}"
        if isinstance(source_meta, dict):
            for k in ("row_id", "source_row_sha256"):
                if isinstance(source_meta.get(k), str) and source_meta[k] in self.blocked_row_ids:
                    return f"blocked_source:{k}"
            for k in ("group_id",):
                if isinstance(source_meta.get(k), str) and source_meta[k] in self.blocked_group_ids:
                    return f"blocked_source:{k}"
            if isinstance(source_meta.get("code_sha256"), str) and source_meta["code_sha256"] in self.blocked_code_hashes:
                return "blocked_code_sha"
            if isinstance(source_meta.get("problem_sha256"), str) and source_meta["problem_sha256"] in self.blocked_problem_hashes:
                return "blocked_problem_sha"
            if isinstance(source_meta.get("task_id"), int) and source_meta["task_id"] in self.blocked_mbpp_ids:
                return "blocked_mbpp_id"

        np = norm_ws(prompt)
        if np in self.blocked_norm_prompts:
            return "blocked_norm_prompt"
        if len(np) >= 72:
            for s in self._slices_by_len:
                if s in np:
                    return "blocked_prompt_slice"
        if code and sha256_text(code.strip()) in self.blocked_code_hashes:
            return "blocked_code_hash"

        combined = f"{prompt}\n{code}"
        low = combined.casefold()
        for stem in (*R12_RESERVED_FAMILIES, *R11_RESERVED_FAMILIES):
            if stem in low:
                return f"reserved_family:{stem}"
        if strict_stems:
            for stem in (*R12_RESERVED_STEMS, *R12_RESERVED_QA_KEYWORDS):
                if stem in low:
                    return f"reserved_stem:{stem}"
        if BENCH_RE.search(prompt):
            return "benchmark_name_in_prompt"

        for ng in ngrams15_hashes(combined):
            if ng in self.blocked_15grams:
                return "blocked_15gram_overlap"

        if code.strip():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    tree = ast.parse(code)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.FunctionDef) and node.name in self._fn_set:
                            return f"blocked_fn:{node.name}"
                    if ast_family_hash(code) in self.blocked_ast_hashes:
                        return "blocked_ast_family"
            except (SyntaxError, ValueError, TypeError):
                pass
        return None

    def check_sft_row(self, row: dict) -> str | None:
        cat = str(row.get("category", ""))
        if cat.startswith("qa_"):
            scope = str(row.get("scope", ""))
            req = str(row.get("request", ""))
            msgs_txt = "\n".join(m.get("content", "") for m in row.get("messages", [])) if "messages" in row else (row.get("prompt") or "")
            resp_txt = str(row.get("response", ""))
            extra_text = f"{msgs_txt}\n{resp_txt}"[:16384]
            qa_reason = self.base.check_qa(scope, req, extra_text)
            if qa_reason:
                self.qa_rejection_counts[qa_reason.split(":", 1)[0]] += 1
                return qa_reason
            if scope in self.blocked_qa_scopes or "r12-" in scope.casefold():
                self.qa_rejection_counts["blocked_qa_scope"] += 1
                return f"blocked_qa_scope:{scope}"
            if req and norm_ws(req) in self.blocked_qa_questions:
                self.qa_rejection_counts["blocked_qa_question"] += 1
                return "blocked_qa_question"
            # Check raw text against reserved QA keywords & 15-grams
            for ng in ngrams15_hashes(msgs_txt + "\n" + resp_txt):
                if ng in self.blocked_15grams:
                    self.qa_rejection_counts["blocked_15gram"] += 1
                    return "blocked_15gram"
            return None

        prompt_txt = row.get("prompt") or ""
        if not prompt_txt and isinstance(row.get("messages"), list):
            prompt_txt = "\n".join(m.get("content", "") for m in row["messages"] if m.get("role") != "system")
        resp_txt = str(row.get("response") or "")
        code_part = resp_txt if row.get("target_format") == "chat" else (str(row.get("old_line") or "") + "\n" + str(row.get("new_line") or ""))
        return self.check_coding_item(
            prompt=prompt_txt,
            code=code_part,
            entry_point=str(row.get("entry_point") or ""),
            strict_stems=cat.startswith(("mt_", "wrong_", "missing_", "inverted_", "comprehension_", "off_by_", "slice_", "regex_", "working_")),
        )


def strip_leading_docstring(code: str) -> str:
    """Remove redundant docstring in top-level function if it compiles cleanly without it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
        lines = code.splitlines(keepends=True)
        remove_spans: list[tuple[int, int]] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    if len(node.body) > 1 and getattr(first, "lineno", None) and getattr(first, "end_lineno", None):
                        remove_spans.append((first.lineno, first.end_lineno))
        if not remove_spans:
            return code.rstrip()
        keep_lines = []
        for idx, ln in enumerate(lines, start=1):
            if any(a <= idx <= b for a, b in remove_spans):
                continue
            keep_lines.append(ln)
        cleaned = "".join(keep_lines).rstrip()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(cleaned)
        return cleaned
    except Exception:
        return code.rstrip()


def extract_signature_and_name(code: str) -> tuple[str, str] | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for ln in code.splitlines():
                    if re.match(rf"\s*def\s+{re.escape(node.name)}\s*\(", ln):
                        return node.name, ln.strip()
        return None
    except Exception:
        return None


def make_he_style_prompt(problem: str, sig_line: str, fn_name: str) -> str:
    # Clean trailing "Expected interface:..." section from instruct-03 prompt
    desc = re.split(r"\n\s*Expected interface:\s*\n|\n\s*Use this exact Python signature:\s*\n", problem)[0].strip()
    if len(desc) > 900:
        desc = desc[:900].rsplit(" ", 1)[0].strip()
    indented_doc = "\n".join("    " + ln if ln.strip() else "" for ln in desc.replace('"""', "'''").splitlines())
    return (
        f"\n{sig_line}\n"
        f'    """\n{indented_doc}\n    """\n\n'
        f"Return a complete Python implementation of {fn_name}, including its def signature. Return Python code only."
    )


def make_mbpp_style_prompt(problem: str, sig_line: str) -> str:
    desc = re.split(r"\n\s*Expected interface:\s*\n|\n\s*Use this exact Python signature:\s*\n", problem)[0].strip()
    if len(desc) > 900:
        desc = desc[:900].rsplit(" ", 1)[0].strip()
    return f"{desc}\n\nImplement these exact Python interfaces:\n{sig_line}\nReturn Python code only."


def build_cpt_shards(decon: R13Decontaminator, tok: Tokenizer, rng: random.Random) -> dict:
    cpt_dir = R13 / "data" / "cpt_mix"
    cpt_dir.mkdir(parents=True, exist_ok=True)
    train_bin = cpt_dir / "train.bin"
    val_bin = cpt_dir / "val.bin"

    sources = [
        ("release-004", SCRATCH_DATA / "foundation-03/release-004/train_documents.jsonl", 20_000_000),
        ("program-foundation-03", SCRATCH_DATA / "program-foundation-03/train_documents.jsonl", 14_000_000),
        ("cpt-v2", SCRATCH_DATA / "cpt-v2/train_documents.jsonl", 13_000_000),
    ]

    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    assert (bos_id, eos_id) == (1, 2)

    seen_hashes: set[str] = set()
    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_tokens = 0
    val_tokens = 0
    val_target = 1_100_000
    stats: dict[str, dict] = {}
    audit_samples: list[dict] = []

    for src_name, src_path, tok_budget in sources:
        kept_toks = 0
        kept_docs = 0
        blocked = Counter()
        batch_texts: list[str] = []
        batch_meta: list[dict] = []

        def flush_batch() -> None:
            nonlocal kept_toks, kept_docs, train_tokens, val_tokens
            if not batch_texts:
                return
            encs = tok.encode_batch(batch_texts)
            for meta, enc in zip(batch_meta, encs):
                arr = np.array([bos_id, *enc.ids, eos_id], dtype=np.uint16)
                n_tok = int(arr.size)
                if kept_toks + n_tok > tok_budget and kept_toks > tok_budget * 0.9:
                    continue
                is_val = val_tokens < val_target and (kept_docs % 37 == 0)
                if is_val:
                    val_chunks.append(arr)
                    val_tokens += n_tok
                else:
                    train_chunks.append(arr)
                    train_tokens += n_tok
                kept_toks += n_tok
                kept_docs += 1
                if len(audit_samples) < 200 or kept_docs % 250 == 0:
                    audit_samples.append(meta)
            batch_texts.clear()
            batch_meta.clear()

        docs_raw: list[dict] = []
        with src_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs_raw.append(json.loads(line))
        rng.shuffle(docs_raw)

        for doc in docs_raw:
            if kept_toks >= tok_budget:
                break
            txt = doc.get("text", "")
            if not txt or len(txt) < 64 or len(txt) > 36000:
                blocked["length_bounds"] += 1
                continue
            if CHAT_MARKER_RE.search(txt):
                blocked["chat_marker"] += 1
                continue
            h = doc.get("text_sha256") or sha256_text(txt.strip())
            if h in seen_hashes:
                blocked["duplicate_text"] += 1
                continue
            reason = decon.check_document(doc)
            if reason:
                blocked[reason.split(":", 1)[0]] += 1
                continue
            seen_hashes.add(h)
            batch_texts.append(txt)
            batch_meta.append({"source": src_name, "id": doc.get("id", h[:16]), "text_sha256": h})
            if len(batch_texts) >= 256:
                flush_batch()
        flush_batch()
        stats[src_name] = {
            "kept_docs": kept_docs,
            "kept_tokens": kept_toks,
            "blocked": dict(blocked),
        }
        print(f"[CPT] {src_name}: docs={kept_docs}, tokens={kept_toks:,}, blocked={sum(blocked.values())}", flush=True)

    train_arr = np.concatenate(train_chunks) if train_chunks else np.zeros((0,), dtype=np.uint16)
    val_arr = np.concatenate(val_chunks) if val_chunks else np.zeros((0,), dtype=np.uint16)
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)

    manifest = {
        "schema": "orrery-r13-cpt-v1",
        "tokenizer_path": str(TOKENIZER_PATH),
        "tokenizer_sha256": sha256_file(TOKENIZER_PATH),
        "vocab_size": tok.get_vocab_size(),
        "dtype": "uint16",
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "train_bin_sha256": sha256_file(train_bin),
        "val_bin_sha256": sha256_file(val_bin),
        "sources": stats,
        "audit_sample_count": len(audit_samples),
    }
    write_json(cpt_dir / "manifest.json", manifest)
    write_jsonl(cpt_dir / "audit_accepted_docs.jsonl", audit_samples)
    return manifest


def _debug_to_multiturn_rows(
    d: dict,
    *,
    variant_idx: int,
    with_docs_step: bool,
    with_docs_recovery: bool,
    working_mode: bool,
    split_tag: str,
) -> tuple[list[dict], list[dict]]:
    """Build clean TOOL_SYSTEM multi-turn & single-turn rows from one WASI-verified tools-03 debug workspace."""
    did = str(d.get("id", f"dbg_{variant_idx}"))
    ref = str(d["reference"]).rstrip("\n") + "\n"
    mut = d["mutation"]
    broken = str(mut["before"]).rstrip("\n") + "\n"
    old_line = str(mut["old"])
    new_line = str(mut["new"])
    readme = str((d.get("before_files") or {}).get("README.md") or "")
    fn_info = extract_signature_and_name(ref)
    fn_name = fn_info[0] if fn_info else f"mod_{variant_idx}"

    path_choices = ["solution.py", f"pkg/{fn_name}.py", f"lib/{fn_name}.py", f"core/{fn_name}.py"]
    target_path = path_choices[0] if variant_idx % 5 < 3 else path_choices[(variant_idx % 3) + 1]

    # Build clean concise prompt from user msg or README
    base_req = ""
    for m in d.get("base_messages", []):
        if m.get("role") == "user":
            base_req = str(m["content"])
            break
    if not base_req:
        base_req = readme.strip() or f"Repair {fn_name}."
    base_req = base_req.replace("solution.py", target_path)
    # Trim very long README boilerplate for clean token bounds
    if len(base_req) > 1100:
        base_req = base_req[:1100].rsplit("\n", 1)[0].strip()

    prompts = [
        f"Repair {target_path}. {base_req}",
        f"Investigate and repair this small repository. Read the local source and run the tests before editing.\n{base_req}",
        f"Inspect {target_path}, run tests, and fix any bug found. Target file: {target_path}\n{base_req}",
        f"Debug `{target_path}` using the supplied workspace tools and verify all tests pass before finishing.\n{base_req}",
    ]
    user_prompt = prompts[variant_idx % len(prompts)]
    if CHAT_MARKER_RE.search(user_prompt) or CHAT_MARKER_RE.search(broken) or CHAT_MARKER_RE.search(ref):
        return [], []

    code_before_sha = sha256_text(broken)
    code_after_sha = sha256_text(ref)
    fail_obs = d["mutation"]["actual_negative_precheck"]
    n_asserts = len(d.get("upstream_tests") or [])
    fail_stdout = json.dumps(
        {
            "assertions": n_asserts,
            "detail": fail_obs.get("detail", "guest_exit_1"),
            "output": (fail_obs.get("output") or "")[:300],
            "passed": False,
            "status": "failed",
        },
        ensure_ascii=False,
    )
    pass_stdout = json.dumps({"assertions": n_asserts, "passed": True, "status": "passed"}, ensure_ascii=False)

    mt_rows: list[dict] = []
    se_rows: list[dict] = []

    if working_mode:
        # Clean already-working workspace: read -> tests (pass) -> final
        msgs = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
        a_read = wire({"tool": "read", "args": {"path": target_path}})
        mt_rows.append({
            "id": f"r13/mt_working/{split_tag}/{did}/t0_read",
            "category": "mt_working",
            "stage": "mt_read",
            "entry_point": fn_name,
            "path": target_path,
            "target_format": "tool",
            "messages": list(msgs),
            "response": a_read,
            "hard_negatives": [
                {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}})},
                {"kind": "wrong_docs", "response": wire({"tool": "docs", "args": {"query": "requirement"}})},
            ],
        })
        msgs = [*msgs, {"role": "assistant", "content": a_read}, {"role": "tool", "content": observation_content({"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": ref})}]
        a_tests = wire({"tool": "tests", "args": {}})
        mt_rows.append({
            "id": f"r13/mt_working/{split_tag}/{did}/t1_tests",
            "category": "mt_working",
            "stage": "mt_tests_pass",
            "entry_point": fn_name,
            "path": target_path,
            "target_format": "tool",
            "messages": list(msgs),
            "response": a_tests,
        })
        msgs = [*msgs, {"role": "assistant", "content": a_tests}, {"role": "tool", "content": observation_content({"tool": "tests", "ok": True, "status": "ok", "returncode": 0, "stdout": pass_stdout})}]
        a_final = wire({"tool": "final", "args": {"answer": f"Already correct in {target_path}; all {n_asserts} supplied tests pass.", "confidence": "high", "status": "complete"}})
        mt_rows.append({
            "id": f"r13/mt_working/{split_tag}/{did}/t2_final",
            "category": "mt_working",
            "stage": "mt_final",
            "entry_point": fn_name,
            "path": target_path,
            "source": ref,
            "target_format": "tool",
            "messages": list(msgs),
            "response": a_final,
        })
        return mt_rows, se_rows

    msgs = [
        {"role": "system", "content": TOOL_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    if with_docs_step and readme:
        doc_path = "docs/contract.md" if variant_idx % 2 == 0 else "README.md"
        a_rdoc = wire({"tool": "read", "args": {"path": doc_path}})
        mt_rows.append({
            "id": f"r13/mt_contract/{split_tag}/{did}/t0_rdoc",
            "category": "mt_contract",
            "stage": "mt_read_doc",
            "entry_point": fn_name,
            "path": target_path,
            "target_format": "tool",
            "messages": list(msgs),
            "response": a_rdoc,
            "hard_negatives": [
                {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}})},
            ],
        })
        msgs = [*msgs, {"role": "assistant", "content": a_rdoc}, {"role": "tool", "content": observation_content({"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": readme[:1000]})}]

    a_read = wire({"tool": "read", "args": {"path": target_path}})
    mt_rows.append({
        "id": f"r13/mt_repair/{split_tag}/{did}/t1_read",
        "category": "mt_single_edit",
        "stage": "mt_read",
        "entry_point": fn_name,
        "path": target_path,
        "target_format": "tool",
        "messages": list(msgs),
        "response": a_read,
        "hard_negatives": [
            {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}})},
            {"kind": "wrong_docs", "response": wire({"tool": "docs", "args": {"query": "requirement"}})},
        ],
    })

    if with_docs_recovery:
        # Inoculation turn: if an accidental docs lookup happens -> recover via read(target_path), NEVER final!
        rec_msgs = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": wire({"tool": "docs", "args": {"query": "requirement"}})},
            {"role": "tool", "content": observation_content({"tool": "docs", "ok": False, "status": "not_found", "returncode": 1, "stdout": "", "stderr": "No matching document in this session's reference collection."})},
        ]
        mt_rows.append({
            "id": f"r13/mt_recover/{split_tag}/{did}/recover_read",
            "category": "mt_recover_read",
            "stage": "mt_read",
            "entry_point": fn_name,
            "path": target_path,
            "target_format": "tool",
            "messages": rec_msgs,
            "response": a_read,
            "hard_negatives": [
                {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}})},
            ],
        })

    msgs = [*msgs, {"role": "assistant", "content": a_read}, {"role": "tool", "content": observation_content({"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": broken})}]
    a_tfail = wire({"tool": "tests", "args": {}})
    mt_rows.append({
        "id": f"r13/mt_repair/{split_tag}/{did}/t2_tests_fail",
        "category": "mt_single_edit",
        "stage": "mt_tests_fail1",
        "entry_point": fn_name,
        "path": target_path,
        "target_format": "tool",
        "messages": list(msgs),
        "response": a_tfail,
    })

    msgs = [*msgs, {"role": "assistant", "content": a_tfail}, {"role": "tool", "content": observation_content({"tool": "tests", "ok": False, "status": "failed", "returncode": 1, "stdout": fail_stdout})}]
    a_edit = wire({"tool": "edit", "args": {"path": target_path, "old": old_line, "new": new_line}})
    edit_row = {
        "id": f"r13/mt_repair/{split_tag}/{did}/t3_edit",
        "category": "mt_single_edit",
        "stage": "mt_edit1",
        "entry_point": fn_name,
        "path": target_path,
        "source": broken,
        "old_line": old_line,
        "new_line": new_line,
        "target_format": "tool",
        "messages": list(msgs),
        "response": a_edit,
    }
    mt_rows.append(edit_row)

    # Also build one single-edit copy (messages already ends right after failing tests)
    se_rows.append({**edit_row, "id": f"r13/se_repair/{split_tag}/{did}", "category": str(mut.get("kind", "single_mutation")), "stage": "single_edit"})

    msgs = [
        *msgs,
        {"role": "assistant", "content": a_edit},
        {
            "role": "tool",
            "content": observation_content({
                "tool": "edit",
                "ok": True,
                "status": "ok",
                "returncode": 0,
                "stdout": "",
                "changes": [{"path": target_path, "before_sha256": code_before_sha, "after_sha256": code_after_sha, "bytes": len(ref.encode("utf-8"))}],
            }),
        },
    ]
    a_tpass = wire({"tool": "tests", "args": {}})
    mt_rows.append({
        "id": f"r13/mt_repair/{split_tag}/{did}/t4_tests_pass",
        "category": "mt_single_edit",
        "stage": "mt_tests_pass",
        "entry_point": fn_name,
        "path": target_path,
        "target_format": "tool",
        "messages": list(msgs),
        "response": a_tpass,
    })

    msgs = [*msgs, {"role": "assistant", "content": a_tpass}, {"role": "tool", "content": observation_content({"tool": "tests", "ok": True, "status": "ok", "returncode": 0, "stdout": pass_stdout})}]
    a_final = wire({"tool": "final", "args": {"answer": f"Updated {target_path}; all {n_asserts} supplied tests pass.", "confidence": "high", "status": "complete"}})
    mt_rows.append({
        "id": f"r13/mt_repair/{split_tag}/{did}/t5_final",
        "category": "mt_single_edit",
        "stage": "mt_final",
        "entry_point": fn_name,
        "path": target_path,
        "source": ref,
        "target_format": "tool",
        "messages": list(msgs),
        "response": a_final,
    })
    return mt_rows, se_rows


def build_sft_and_rl(decon: R13Decontaminator, tok: Tokenizer, rng: random.Random) -> tuple[dict, list[dict], list[dict], dict]:
    synth_candidates: list[dict] = []
    synth_blocked = Counter()
    seen_code_ast: set[str] = set()
    seen_prompt_keys: set[str] = set()

    # ------------------------------------------------------------------
    # 0. Multi-Turn + Single-Edit from tools-03/outcomes FIRST (strict ref + broken AST checks!)
    # ------------------------------------------------------------------
    outcome_paths = sorted((SCRATCH_DATA / "tools-03/outcomes").glob("debug-*.json"))
    rng.shuffle(outcome_paths)
    clean_outcomes: list[dict] = []
    dbg_blocked = Counter()
    for p in outcome_paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        mut = d.get("mutation")
        if not isinstance(mut, dict) or not mut.get("before") or not mut.get("old") or not mut.get("new"):
            dbg_blocked["no_mutation"] += 1
            continue
        ref = str(d.get("reference", ""))
        broken = str(mut.get("before", ""))
        readme = str((d.get("before_files") or {}).get("README.md") or "")
        user_base = next((str(m["content"]) for m in d.get("base_messages", []) if m.get("role") == "user"), "")
        full_prompt = (readme + "\n" + user_base).strip()
        fn_info = extract_signature_and_name(ref)
        fn_name = fn_info[0] if fn_info else ""
        reason = (
            decon.check_coding_item(
                prompt=full_prompt,
                code=ref,
                entry_point=fn_name,
                source_meta=d.get("source"),
                strict_stems=True,
            )
            or decon.check_coding_item(
                prompt="",
                code=broken,
                entry_point=fn_name,
                strict_stems=True,
            )
        )
        if reason:
            dbg_blocked[reason.split(":", 1)[0]] += 1
            continue
        ah_ref = ast_family_hash(ref)
        ah_brk = ast_family_hash(broken)
        if ah_ref in seen_code_ast:
            dbg_blocked["dup_ast"] += 1
            continue
        seen_code_ast.add(ah_ref)
        seen_code_ast.add(ah_brk)
        if full_prompt:
            seen_prompt_keys.add(norm_ws(full_prompt))
        clean_outcomes.append(d)

    n_rl_mt = min(40, max(10, len(clean_outcomes) // 2))
    n_dev_dbg = min(15, max(4, (len(clean_outcomes) - n_rl_mt) // 3))
    rl_mt_raw = clean_outcomes[:n_rl_mt]
    dev_dbg = clean_outcomes[n_rl_mt : n_rl_mt + n_dev_dbg]
    train_dbg = clean_outcomes[n_rl_mt + n_dev_dbg :]

    rl_mt_pool: list[dict] = []
    for idx, d in enumerate(rl_mt_raw):
        ref = str(d["reference"]).rstrip("\n") + "\n"
        mut = d["mutation"]
        broken = str(mut["before"]).rstrip("\n") + "\n"
        fn_info = extract_signature_and_name(ref)
        fn_name = fn_info[0] if fn_info else f"mod_{idx}"
        target_path = "solution.py" if idx % 2 == 0 else f"pkg/{fn_name}.py"
        readme = str((d.get("before_files") or {}).get("README.md") or "")
        user_base = next((str(m["content"]) for m in d.get("base_messages", []) if m.get("role") == "user"), "")
        body_desc = (readme or user_base or fn_name)[:900].strip()
        req = f"Repair {target_path}. {body_desc}"
        sfiles = {target_path: broken}
        if readme:
            sfiles["README.md"] = readme[:1000]
        rl_mt_pool.append({
            "id": f"r13_rl_mt_{idx:03d}_{d['id']}",
            "entry_point": fn_name,
            "path": target_path,
            "request": req,
            "sandbox_files": sfiles,
            "tests": [t.strip() for t in d.get("upstream_tests", []) if t.strip()],
            "reference": ref,
            "old_line": str(mut["old"]),
            "new_line": str(mut["new"]),
        })

    # ------------------------------------------------------------------
    # 1. Verified Functions (RL synth_pool + WASI-mutated RL se_pool & extra MT/SE SFT!)
    # ------------------------------------------------------------------
    rl_synth_pool: list[dict] = []
    rl_se_pool: list[dict] = []

    with (SCRATCH_DATA / "verified-functions-02/train.jsonl").open("r", encoding="utf-8") as f:
        vf_rows = [json.loads(l) for l in f if l.strip()]
    rng.shuffle(vf_rows)

    vf_repair_src: list[tuple[int, dict, str, str, list[str]]] = []
    for idx, r in enumerate(vf_rows):
        code = str(r["response"]).rstrip() + "\n"
        prompt = str(r["prompt"])
        if CHAT_MARKER_RE.search(prompt) or CHAT_MARKER_RE.search(code):
            continue
        sig = extract_signature_and_name(code)
        if not sig:
            continue
        fn_name, sig_line = sig
        reason = decon.check_coding_item(prompt=prompt, code=code, entry_point=fn_name, source_meta=r.get("source"))
        if reason:
            synth_blocked[reason.split(":", 1)[0]] += 1
            continue
        ah = ast_family_hash(code)
        pk = norm_ws(prompt)
        if ah in seen_code_ast or pk in seen_prompt_keys:
            continue
        seen_code_ast.add(ah)
        seen_prompt_keys.add(pk)
        asserts = [ln.strip() for ln in prompt.splitlines() if ln.strip().startswith("assert ")]
        if len(rl_synth_pool) < 120 and len(asserts) >= 2:
            rl_synth_pool.append({
                "id": f"r13_rl_synth_{len(rl_synth_pool):03d}",
                "entry_point": fn_name,
                "prompt": make_mbpp_style_prompt(prompt, sig_line) if len(rl_synth_pool) % 2 == 0 else make_he_style_prompt(prompt, sig_line, fn_name),
                "reference": code.rstrip(),
                "tests": asserts,
            })
        elif len(asserts) >= 2 and decon.check_coding_item(prompt=prompt, code=code, entry_point=fn_name, strict_stems=True) is None and len(vf_repair_src) < 380:
            vf_repair_src.append((idx, r, code, fn_name, asserts))
        else:
            p_fmt = prompt
            if idx % 3 == 0:
                p_fmt = make_he_style_prompt(prompt, sig_line, fn_name)
            elif idx % 3 == 1:
                p_fmt = make_mbpp_style_prompt(prompt, sig_line)
            synth_candidates.append({
                "id": f"r13/synth/vf02/{idx:04d}",
                "category": "python_synthesis",
                "stage": "code",
                "entry_point": fn_name,
                "target_format": "chat",
                "prompt": p_fmt,
                "response": code.rstrip(),
                "wasi_verified": True,
                "preferred_split": "train",
            })

    # WASI-verify AST mutations on vf_repair_src for extra RL se_pool + rich TOOL_SYSTEM multi-turn & single-edit SFT!
    if vf_repair_src:
        judge = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=2048)
        try:
            mutated_ok = 0
            for idx, r, ref_code, fn_name, asserts in vf_repair_src:
                ref_res = judge.check(ref_code, asserts)
                if not ref_res.get("passed"):
                    continue
                chosen_mut = None
                chosen_fail = None
                for cand in generate_mutations(ref_code, max_candidates=16):
                    if decon.check_coding_item(prompt="", code=cand["source"], entry_point=fn_name, strict_stems=True):
                        continue
                    fail_res = judge.check(cand["source"], asserts)
                    if not fail_res.get("passed"):
                        chosen_mut = cand
                        chosen_fail = fail_res
                        break
                if chosen_mut is None or chosen_fail is None:
                    continue
                mutated_ok += 1
                desc = re.split(r"\n\s*```|\n\s*Use this exact Python signature:", str(r["prompt"]))[0].strip()
                if len(rl_se_pool) < 75:
                    target_path = "solution.py" if len(rl_se_pool) % 2 == 0 else f"lib/{fn_name}.py"
                    is_working = len(rl_se_pool) % 6 == 0
                    rl_se_pool.append({
                        "id": f"r13_rl_se_{len(rl_se_pool):03d}_vf{idx:04d}",
                        "entry_point": fn_name,
                        "path": target_path,
                        "request": (desc[:800] or f"Fix bug in {fn_name}"),
                        "source": ref_code if is_working else chosen_mut["source"],
                        "reference": ref_code,
                        "tests": asserts,
                        "old_line": str(chosen_mut["old"]),
                        "new_line": str(chosen_mut["new"]),
                        "is_working": is_working,
                    })
                else:
                    train_dbg.append({
                        "id": f"vfmut-{idx:04d}",
                        "reference": ref_code,
                        "before_files": {"README.md": desc},
                        "base_messages": [{"role": "user", "content": desc}],
                        "upstream_tests": asserts,
                        "mutation": {
                            "before": chosen_mut["source"],
                            "old": str(chosen_mut["old"]),
                            "new": str(chosen_mut["new"]),
                            "kind": str(chosen_mut["category"]),
                            "actual_negative_precheck": chosen_fail,
                        },
                    })
            print(f"[WF-Mutate] synthesized {mutated_ok} WASI-verified repair workspaces from verified-functions-02", flush=True)
        finally:
            judge.close()

    # Load all_around clean python_synthesis rows + instruct-03
    for fname, split in [("all_around_train.jsonl", "train"), ("all_around_dev.jsonl", "dev")]:
        p = R12_DIR / "branches" / "all_around_corpus" / fname
        if p.is_file():
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("category") != "python_synthesis":
                        continue
                    reason = decon.check_sft_row(r)
                    if reason:
                        synth_blocked[reason.split(":", 1)[0]] += 1
                        continue
                    ah = ast_family_hash(r["response"])
                    pk = norm_ws(r["prompt"])
                    if ah in seen_code_ast or pk in seen_prompt_keys:
                        continue
                    seen_code_ast.add(ah)
                    seen_prompt_keys.add(pk)
                    synth_candidates.append({
                        "id": f"r13/synth/{r['id']}",
                        "category": "python_synthesis",
                        "stage": "code",
                        "entry_point": r.get("entry_point", ""),
                        "target_format": "chat",
                        "prompt": r["prompt"],
                        "response": r["response"].rstrip(),
                        "wasi_verified": True,
                        "preferred_split": split,
                    })

    ins_rows = []
    with (SCRATCH_DATA / "instruct-03/train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ins_rows.append(json.loads(line))
    rng.shuffle(ins_rows)
    ins_kept = 0
    for idx, r in enumerate(ins_rows):
        if ins_kept >= 4500:
            break
        raw_code = str(r.get("response", "")).rstrip()
        prompt = str(r.get("prompt", ""))
        if not raw_code or raw_code.lstrip().startswith("```"):
            continue
        if CHAT_MARKER_RE.search(prompt) or CHAT_MARKER_RE.search(raw_code):
            continue
        sig = extract_signature_and_name(raw_code)
        if not sig:
            continue
        fn_name, sig_line = sig
        code = strip_leading_docstring(raw_code) if idx % 10 < 7 else raw_code
        if len(code) > 2200 or len(prompt) > 2000:
            continue
        reason = decon.check_coding_item(prompt=prompt, code=code, entry_point=fn_name, source_meta=r.get("source"))
        if reason:
            synth_blocked[reason.split(":", 1)[0]] += 1
            continue
        ah = ast_family_hash(code)
        pk = norm_ws(prompt)
        if ah in seen_code_ast or pk in seen_prompt_keys:
            continue
        if len(tok.encode(prompt + "\n" + code, add_special_tokens=False).ids) > 1250:
            continue
        seen_code_ast.add(ah)
        seen_prompt_keys.add(pk)
        mode = idx % 10
        if mode < 4:
            p_fmt = make_he_style_prompt(prompt, sig_line, fn_name)
        elif mode < 8:
            p_fmt = make_mbpp_style_prompt(prompt, sig_line)
        else:
            p_fmt = prompt
        synth_candidates.append({
            "id": f"r13/synth/ins03/{idx:05d}",
            "category": "python_synthesis",
            "stage": "code",
            "entry_point": fn_name,
            "target_format": "chat",
            "prompt": p_fmt,
            "response": code,
            "wasi_verified": True,
            "preferred_split": "dev" if (ins_kept >= 4350 and len([x for x in synth_candidates if x["preferred_split"] == "dev"]) < 180) else "train",
        })
        ins_kept += 1

    train_mt_rows: list[dict] = []
    train_se_rows: list[dict] = []
    dev_mt_rows: list[dict] = []
    dev_se_rows: list[dict] = []

    for idx, d in enumerate(train_dbg):
        is_working = idx % 7 == 0
        mt_r, se_r = _debug_to_multiturn_rows(
            d,
            variant_idx=idx,
            with_docs_step=(idx % 4 == 0 and not is_working),
            with_docs_recovery=(idx % 4 == 1 and not is_working),
            working_mode=is_working,
            split_tag="train",
        )
        train_mt_rows.extend(mt_r)
        train_se_rows.extend(se_r)

    for idx, d in enumerate(dev_dbg):
        is_working = idx % 5 == 0
        mt_r, se_r = _debug_to_multiturn_rows(
            d,
            variant_idx=idx,
            with_docs_step=(idx % 4 == 0 and not is_working),
            with_docs_recovery=False,
            working_mode=is_working,
            split_tag="dev",
        )
        dev_mt_rows.extend(mt_r)
        dev_se_rows.extend(se_r)

    # ------------------------------------------------------------------
    # 3. Merge clean R12 corpus rows (mt_*, counterfactual single_edit/working, balanced QA)
    #    + multilang/assisted QA from all_around & multilang-v1
    # ------------------------------------------------------------------
    r12_mt: list[dict] = []
    r12_se: list[dict] = []
    r12_qa_by_stage: dict[str, list[dict]] = {}
    with (R12_DIR / "corpus/train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if decon.check_sft_row(r):
                continue
            cat = str(r.get("category", ""))
            st = str(r.get("stage", ""))
            # Strip overly large trainer_meta/wasi_proof? Keep minimal fields + hard_negatives
            slim = {
                "id": r["id"],
                "category": cat,
                "stage": st,
                "target_format": r.get("target_format", "tool"),
                "path": r.get("path", ""),
                "request": r.get("request", ""),
                "old_line": r.get("old_line", ""),
                "new_line": r.get("new_line", ""),
                "scope": r.get("scope", ""),
                "messages": r["messages"],
                "response": r["response"],
                "hard_negatives": r.get("hard_negatives", []),
            }
            if cat.startswith("mt_"):
                r12_mt.append(slim)
            elif st in ("single_edit", "single_final"):
                r12_se.append(slim)
            elif cat.startswith("qa_"):
                r12_qa_by_stage.setdefault(f"{cat}:{st}", []).append(slim)

    # Balance QA down so POLICY->docs (~600) < TOOL_SYSTEM->read (>850)
    qa_balanced: list[dict] = []
    qa_caps = {
        "qa_project:docs": 320,
        "qa_project:answer": 320,
        "qa_curious:docs": 120,
        "qa_curious:answer": 90,
        "qa_curious:abstain": 40,
        "qa_absent:docs": 120,
        "qa_absent:abstain": 120,
        "qa_schema_retry:docs": 60,
        "qa_schema_retry:answer": 60,
        "qa_natural:docs": 28,
        "qa_natural:answer": 28,
        "qa_python:docs": 40,
        "qa_python:answer": 40,
        "qa_direct:direct": 220,
    }
    for k, cap in qa_caps.items():
        lst = list(r12_qa_by_stage.get(k, []))
        rng.shuffle(lst)
        qa_balanced.extend(lst[:cap])

    # R12 dev rows (filtered)
    r12_dev: list[dict] = []
    with (R12_DIR / "corpus/dev.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if decon.check_sft_row(r):
                continue
            r12_dev.append({
                "id": r["id"],
                "category": r.get("category", ""),
                "stage": r.get("stage", ""),
                "target_format": r.get("target_format", "tool"),
                "path": r.get("path", ""),
                "request": r.get("request", ""),
                "old_line": r.get("old_line", ""),
                "new_line": r.get("new_line", ""),
                "scope": r.get("scope", ""),
                "messages": r["messages"],
                "response": r["response"],
                "hard_negatives": r.get("hard_negatives", []),
            })

    # All-around non-python rows (multilang, assisted QA, curious)
    aa_other_train: list[dict] = []
    aa_other_dev: list[dict] = []
    for fname, dest in [("all_around_train.jsonl", aa_other_train), ("all_around_dev.jsonl", aa_other_dev)]:
        p = R12_DIR / "branches" / "all_around_corpus" / fname
        if p.is_file():
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("category") == "python_synthesis":
                        continue
                    if decon.check_sft_row(r):
                        continue
                    dest.append(r)

    # Assemble final train/dev SFT splits and check disjoint keys + token lengths
    raw_train = (
        [r for r in synth_candidates if r.get("preferred_split", "train") == "train"]
        + train_mt_rows
        + r12_mt
        + train_se_rows
        + r12_se
        + qa_balanced
        + aa_other_train
    )
    raw_dev = (
        [r for r in synth_candidates if r.get("preferred_split") == "dev"]
        + dev_mt_rows
        + dev_se_rows
        + r12_dev
        + aa_other_dev
    )

    def conv_key(r: dict) -> str:
        if "messages" in r:
            base = [{"role": m["role"], "content": norm_ws(m["content"])} for m in r["messages"]]
        else:
            base = [{"role": "user", "content": norm_ws(r["prompt"])}]
        return sha256_text(json.dumps(base, sort_keys=True, separators=(",", ":")))

    dev_keys = {conv_key(r) for r in raw_dev}
    seen_train_keys: set[str] = set()
    final_train: list[dict] = []
    for r in raw_train:
        ck = conv_key(r)
        if ck in dev_keys or ck in seen_train_keys:
            continue
        seen_train_keys.add(ck)
        r_clean = {k: v for k, v in r.items() if k != "preferred_split"}
        final_train.append(r_clean)

    seen_dev_keys: set[str] = set()
    final_dev: list[dict] = []
    for r in raw_dev:
        ck = conv_key(r)
        if ck in seen_dev_keys or ck in seen_train_keys:
            continue
        seen_dev_keys.add(ck)
        r_clean = {k: v for k, v in r.items() if k != "preferred_split"}
        final_dev.append(r_clean)

    rng.shuffle(final_train)

    sft_dir = R13 / "data" / "sft_mix"
    rl_dir = R13 / "data" / "rl_pools"
    write_jsonl(sft_dir / "train.jsonl", final_train)
    write_jsonl(sft_dir / "dev.jsonl", final_dev)
    write_jsonl(rl_dir / "mt_pool.jsonl", rl_mt_pool)
    write_jsonl(rl_dir / "se_pool.jsonl", rl_se_pool)
    write_jsonl(rl_dir / "synth_pool.jsonl", [{k: v for k, v in x.items() if k != "ast_hash"} for x in rl_synth_pool])

    # Summary counters
    def summarize_rows(rows: list[dict]) -> dict:
        by_cat = Counter(str(r.get("category")) for r in rows)
        by_fmt = Counter(str(r.get("target_format", "tool")) for r in rows)
        sys_tool = Counter()
        for r in rows:
            fmt = r.get("target_format", "tool")
            if "messages" in r and r["messages"] and r["messages"][0]["role"] == "system":
                sc = r["messages"][0]["content"]
                st = "TOOL_SYSTEM" if sc == TOOL_SYSTEM else ("POLICY" if "question-answer mode" in sc else "OTHER_SYS")
            else:
                st = "NO_SYS"
            tool = "-"
            if fmt == "tool":
                try:
                    tool = json.loads(r["response"]).get("tool", "?")
                except Exception:
                    tool = "parse_err"
            sys_tool[f"{st}:{tool}"] += 1
        return {"rows": len(rows), "by_format": dict(by_fmt), "by_sys_tool": dict(sys_tool), "by_category": dict(by_cat)}

    manifest = {
        "schema": "orrery-r13-sft-rl-v1",
        "train": summarize_rows(final_train),
        "dev": summarize_rows(final_dev),
        "rl_pools": {"mt_pool": len(rl_mt_pool), "se_pool": len(rl_se_pool), "synth_pool": len(rl_synth_pool)},
        "filtered_stats": {
            "synth_blocked": dict(synth_blocked),
            "debug_workspaces_blocked": dict(dbg_blocked),
            "qa_rejection_counts": dict(decon.qa_rejection_counts),
        },
    }
    write_json(sft_dir / "MANIFEST.json", manifest)
    return manifest, final_train, final_dev, {"mt": rl_mt_pool, "se": rl_se_pool, "synth": rl_synth_pool}


def run_post_write_audit(decon: R13Decontaminator) -> dict:
    """Re-read every saved JSONL/manifest output and assert zero blocked benchmark hits."""
    files_to_audit = [
        R13 / "data/sft_mix/train.jsonl",
        R13 / "data/sft_mix/dev.jsonl",
        R13 / "data/rl_pools/mt_pool.jsonl",
        R13 / "data/rl_pools/se_pool.jsonl",
        R13 / "data/rl_pools/synth_pool.jsonl",
    ]
    per_file: dict[str, dict] = {}
    total_hits = 0
    for fp in files_to_audit:
        rows = 0
        hits = []
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rows += 1
                r = json.loads(line)
                if "rl_pools" in str(fp):
                    reason = decon.check_coding_item(
                        prompt=str(r.get("prompt") or r.get("request") or ""),
                        code=str(r.get("reference") or r.get("source") or ""),
                        entry_point=str(r.get("entry_point") or ""),
                        strict_stems=("mt_pool" in fp.name or "se_pool" in fp.name),
                    )
                else:
                    reason = decon.check_sft_row(r)
                if reason:
                    hits.append({"id": r.get("id"), "reason": reason})
        total_hits += len(hits)
        per_file[str(fp.relative_to(R13))] = {
            "rows": rows,
            "sha256": sha256_file(fp),
            "blocked_hits": len(hits),
            "sample_hits": hits[:5],
        }

    # Audit accepted CPT samples
    cpt_audit = R13 / "data/cpt_mix/audit_accepted_docs.jsonl"
    cpt_hits = 0
    cpt_checked = 0
    with cpt_audit.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            cpt_checked += 1
            d = json.loads(line)
            if d.get("id") in decon.blocked_row_ids or d.get("text_sha256") in decon.blocked_code_hashes:
                cpt_hits += 1
    total_hits += cpt_hits

    proof = {
        "schema": "orrery-r13-decontamination-proof-v1",
        "eval_sources_checked_count": len(decon.sources_loaded),
        "eval_sources_checked": decon.sources_loaded,
        "blocked_entry_points_count": len(decon.blocked_entry_points),
        "blocked_ast_hashes_count": len(decon.blocked_ast_hashes),
        "blocked_15grams_count": len(decon.blocked_15grams),
        "blocked_hits": total_hits,
        "cpt_sample_audit": {"checked": cpt_checked, "blocked_hits": cpt_hits},
        "files": per_file,
    }
    write_json(R13 / "data/DECONTAMINATION-PROOF.json", proof)
    if total_hits != 0:
        raise RuntimeError(f"Decontamination audit failed with {total_hits} blocked_hits!")
    return proof


def main() -> int:
    import argparse
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cpt", action="store_true")
    args = ap.parse_args()

    rng = random.Random(20261203)
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    decon = R13Decontaminator()
    print(
        f"[Decon] loaded {len(decon.sources_loaded)} sources; "
        f"entry_points={len(decon.blocked_entry_points)}, ast={len(decon.blocked_ast_hashes)}, 15g={len(decon.blocked_15grams)}",
        flush=True,
    )
    cpt_manifest_path = R13 / "data" / "cpt_mix" / "manifest.json"
    if args.skip_cpt and cpt_manifest_path.is_file():
        cpt_manifest = json.loads(cpt_manifest_path.read_text(encoding="utf-8"))
        print(f"[CPT] reused existing {cpt_manifest['train_tokens']:,} train / {cpt_manifest['val_tokens']:,} val tokens", flush=True)
    else:
        cpt_manifest = build_cpt_shards(decon, tok, rng)
    sft_manifest, _, _, _ = build_sft_and_rl(decon, tok, rng)
    proof = run_post_write_audit(decon)
    print(json.dumps({
        "cpt_train_tokens": cpt_manifest["train_tokens"],
        "cpt_val_tokens": cpt_manifest["val_tokens"],
        "sft_train_rows": sft_manifest["train"]["rows"],
        "sft_dev_rows": sft_manifest["dev"]["rows"],
        "sft_sys_tool": sft_manifest["train"]["by_sys_tool"],
        "rl_pools": sft_manifest["rl_pools"],
        "decon_blocked_hits": proof["blocked_hits"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
