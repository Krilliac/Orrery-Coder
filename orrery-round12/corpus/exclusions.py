"""Authoritative Round-12 family, source-identity, function-name, and QA-scope exclusions.

Pure stdlib only (no torch/transformers/tokenizers imports) so WASI worker spawns remain fast.
Never reads any sealed evaluation/final or evaluation/confirmation prompt/answer files.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
import warnings

from orrery.artifact_paths import resolve_work_root
_REPO_ROOT = Path(__file__).resolve().parents[2]
import os

try:
    WORK = resolve_work_root(_REPO_ROOT)  # import-time default; ExclusionRegistry re-resolves per instance
except ValueError:  # only a set-but-invalid ORRERY_WORK_ROOT raises; keep the module importable
    WORK = _REPO_ROOT.parent
REPO = WORK / "publish-orrery" / "repository"
_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
SCRATCH_DATA = _SCRATCH_DIR / "data"
WASI_RUNTIME = _SCRATCH_DIR / "eval" / "wasm" / "runtime"

# Historical domain regexes copied verbatim from audited R07/R08/R09 builders (no heavy module imports).
R07_DOMAIN_BLOCK = re.compile(
    r"ceil|fahrenheit|celsius|kelvin|temperature|popcount|hamming.?weight|count.{0,15}(?:bits|ones)|"
    r"caesar|cipher|run.?length|\brle\b|transpose|transposition|balanced|bracket|parenthes|lower.?bound|binary.?search|bisect|"
    r"multiset|round.?robin|binary.{0,15}(?:represent|convert|format)|(?:represent|convert|format).{0,15}binary|"
    r"\bljust\b|pad.{0,20}(?:right|text|string)|percent.?decod|url.?decod|unquote|roman|cartesian|chunk|"
    r"identifier|variable.?name|revers.{0,12}words?|words?.{0,12}revers|triangle|rectang|prime|sieve|"
    r"duration|hours?.{0,15}minutes?|injectiv|invert.{0,15}(?:dict|map)|inverse.{0,15}(?:dict|map)|\bsqrt\b|isqrt|square.?root|"
    r"middle.{0,15}char|absolute|\babs\s*\(|revers.{0,15}tuple|concatenat|separator|\bjoin\b|"
    r"strip|trim|prepend|implication|implies|leap|gregorian|overlap.{0,15}(?:substr|occurr)|"
    r"weighted.{0,15}(?:mean|averag)|root.?mean|\brms\b|polynomial|horner|sparse|dot.?product|row.?major|"
    r"in.?degrees?|file.?extension|suffix.{0,15}(?:remov|strip)|(?:remov|strip).{0,15}suffix|exponential.{0,15}(?:smooth|averag)|"
    r"sliding|probabilit|matrix.?trace|diagonal.?sum|euclidean|distance|boolean.?parity|jaccard|interleav|"
    r"\bgcd\b|greatest.?common.?divisor|levenshtein|edit.?distance|linspace|linear.?sampl|binomial|choose.{0,5}\bk\b|"
    r"html|hexadec|manhattan|add.{0,15}digit.{0,15}lists?|remove.{0,15}(?:index|position)|arithmetic.?progress|"
    r"postfix|reverse.?polish|flood.?fill|determinant|utf.?8|\bdepth\b|_depth|nest.{0,15}(?:depth|level)|fixed.?width|\bzfill\b|\bbin\s*\(|"
    r"exploit|vulnerab|malware|hack|weapon|credential|password|encrypt|decrypt|socket|subprocess|command.?exec",
    re.I,
)

R08_EXCLUDED = re.compile(
    r"utc|time.?zone|time.?offset|luhn|dot.?segments?|normpath|posix|word.?wrap|textwrap|ipv4|ip.?address|inventory|\bstock\b|"
    r"polynomial|derivative|rotat|quarter.?turn|overrid|config|thousands|fixed.?decimal|parse.{0,20}decimal|dedent|margin|"
    r"newline|line.?ending|\btab\b|tabstop|expandtabs|permutation|tic.?tac|text.?splic|record.?group|groupby|"
    r"consecutive.{0,20}integer|game.?of.?life|expir|\bttl\b|query|quoted|tokeniz|factoriz|prime.?factor|continued.?fraction|"
    r"factorial|trailing.?zero|matrix|\bgrid\b|matmul|\bcnf\b|boolean.?formula|interval.{0,20}(?:subtr|diff)|heading|"
    r"markdown|block.?comment|semantic.?version|version.{0,20}compar|bounding|bound.?box|partition|finite.?state|state.?machine|"
    r"automata|\bdfa\b|harmonic|transitive.?closure|floyd|warshall|powerset|power.?set|subset|kadane|"
    r"(?:max|maximum).{0,25}subarray|contiguous.{0,30}sum|knight|chess|surround|enclos|namedtuple|named.?record|"
    r"\bpoint\b|_point|point_|circle|circumference|fibonacc|\.get\s*\(|mapping.{0,15}get|dict.{0,15}default|default.{0,15}dict|"
    r"\bcomplex\b|conjugat",
    re.I,
)

R09_EXCLUDED = re.compile(
    r"\bcsv\b|compact.?duration|duration|wildcard|sparse|matrix|ring.?buffer|enqueue|rename.{0,20}keys|coin|currency.?notes|"
    r"numeric.?template|histogram|bucketiz|integer.?remainder|distribut.{0,20}(?:remain|remainder)|ipv6|escaped.?delimit|"
    r"interval|logical.?lines|line.?continuation|shortest.{0,20}path|dijkstra|bellman|weighted.?path|bipartite|matching|"
    r"periodic|period.?length|long.?division|knapsack|lexicographic.?rank|permutation|bresenham|prefix.?cod|huffman|"
    r"transaction|commit|rollback|natural.?sort|binary.?root|morton|interleav.{0,15}bits|bit.?mask|bit.?field|"
    r"nest.{0,20}(?:number|parse)|integer.?partition|\bheap\b|monotonic|next.?greater|lattice|backspace|"
    r"deep.{0,15}dict|dict.{0,15}diff|compensated|kahan|neumaier|ordinal.?suffix|index.?pairs|non.?none|"
    r"compos.{0,15}function|function.{0,15}compos|divmod|leading.?digit|success.?value|reverse.?map|map.{0,15}revers",
    re.I,
)

R11_BANNED = (
    "flatten", "dedup", "duplicate", "interval", "pairwise", "pair-wise",
    "consecutive", "adjacent", "run length", "run-length", "run_length",
    "compress", "chunk", "rotate", "rotation", "last wins", "last-wins", "last occurrence",
)

R11_RESERVED_FAMILIES = (
    "compress_adjacent_runs",
    "chunk_full_groups",
    "lookup_pairs_last_wins",
    "rotate_right_modulo",
    "interleave_strings_with_tail",
    "transpose_rectangular_rows",
)

# Round-12 @eval-auditor sealed evaluation reservations (board messages #6 and #14)
R12_RESERVED_FAMILIES = (
    "normalize_posix_subpath",
    "parse_semicolon_kv",
    "evaluate_postfix_tokens",
    "decode_varint_bytes",
    "reconcile_ledger_deltas",
    "bucket_histogram_edges",
    "compact_sparse_offsets",
    "compute_backoff_schedule",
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

R12_RESERVED_STEMS = (
    "normalize_posix_subpath", "posix", "subpath",
    "parse_semicolon_kv", "semicolon",
    "evaluate_postfix_tokens", "postfix", "rpn", "reverse_polish",
    "decode_varint_bytes", "varint", "leb128",
    "reconcile_ledger_deltas", "reconcile", "ledger", "deltas",
    "bucket_histogram_edges", "histogram", "bin_edges",
    "compact_sparse_offsets", "sparse", "offsets",
    "compute_backoff_schedule", "backoff",
    "zig_zag_encode_int", "zig_zag", "zigzag",
    "kahn_stage_layers", "kahn",
    "balanced_delimiter_depth", "delimiter_depth", "balanced_delimiter",
    "spiral_matrix_walk", "spiral",
    "levenshtein_edit_steps", "levenshtein",
    "radix_lsb_sort", "radix",
    "sliding_window_maximum", "sliding_window",
    "cidr_prefix_contains", "cidr",
    "bsearch_leftmost_geq", "bsearch", "leftmost",
    "base32_crockford_encode", "base32", "crockford",
    "cron_field_values", "cron",
    "gray_code_sequence", "gray_code",
    "dijkstra_unit_grid", "dijkstra",
    "kmp_match_offsets", "kmp",
    "sweep_max_concurrency", "sweep_max", "max_concurrency",
    "roman_to_decimal", "roman_numeral",
    "compress_adjacent_runs", "chunk_full_groups", "lookup_pairs_last_wins", "rotate_right_modulo",
    "interleave_strings_with_tail", "transpose_rectangular_rows", "interleav", "transpos",
)

R12_RESERVED_QA_SCOPES = (
    "r12-cobalt-daemon",
    "r12-amber-gateway",
    "r12-python-oracle-0",
    "r12-python-oracle-1",
)

R12_RESERVED_QA_KEYWORDS = (
    "cobalt", "amber", "daemon", "gateway", "oracle",
)

ALL_RESERVED_STEMS = tuple(dict.fromkeys((*R12_RESERVED_STEMS, *R12_RESERVED_QA_KEYWORDS)))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ast_family_hash(code: str) -> str:
    """Normalized AST family hash (identifiers + constants erased), identical to r04.group()."""
    tree = ast.parse(code)
    binding = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            binding.append(node.name)
        elif isinstance(node, ast.arg):
            binding.append(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            binding.append(node.id)
    mapping = {name: f"v{idx}" for idx, name in enumerate(dict.fromkeys(binding))}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = mapping.get(node.id, node.id)
        elif isinstance(node, ast.arg):
            node.arg = mapping[node.arg]
        elif isinstance(node, ast.FunctionDef):
            node.name = mapping[node.name]
        elif isinstance(node, ast.Constant):
            node.value = "CONST"
    return sha256_text(ast.dump(tree, include_attributes=False))


def r11_pair_mapping_exclusion(request: str, source: str, reference: str) -> str | None:
    """Same conservative pair-mapping exclusion from orrery-round11/quality/admit.py."""
    text = f"{request} {source} {reference}".casefold()
    if any(frag in text for frag in ("last_wins", "last_occurrence", "last-occurrence")):
        return "reserved_last_wins_alias"
    tree = ast.parse(reference)
    if any(isinstance(node, ast.DictComp) for node in ast.walk(tree)):
        return "conservative_dict_comprehension"
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and node.args
           for node in ast.walk(tree)):
        return "conservative_dict_from_iterable"
    dict_names = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and (
            isinstance(node.value, ast.Dict)
            or (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                and node.value.func.id in ("dict", "defaultdict"))
        )
        for target in node.targets if isinstance(target, ast.Name)
    }
    for loop in [node for node in ast.walk(tree) if isinstance(node, (ast.For, ast.AsyncFor))]:
        from_mapping = (isinstance(loop.iter, ast.Call) and isinstance(loop.iter.func, ast.Attribute)
                        and loop.iter.func.attr == "items")
        if from_mapping:
            continue
        for node in ast.walk(loop):
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else [])
            if any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in dict_names
                   for t in targets):
                return "conservative_mapping_assignment_from_sequence"
    if any(word in text for word in ("pair", "tuple")) and any(word in text for word in ("mapping", "dictionary")):
        return "conservative_pair_mapping_description"
    return None


def _iter_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


class ExclusionRegistry:
    """Complete Round-07..Round-12 exclusion database."""

    def __init__(self):
        self.historical_families: set[str] = set()
        self.historical_source_ids: set[str] = set()
        self.historical_function_names: set[str] = set()
        self.historical_qa_questions: set[str] = set()
        self.historical_qa_fields: set[str] = set()
        self.historical_qa_scopes: set[str] = set()
        self.historical_python_expressions: set[str] = set()
        self.source_manifests_checked: list[str] = []
        # ORRERY_WORK_ROOT, else the publish-orrery layout, else the repo's parent. Never raises for a clean clone:
        # a missing workspace shows up as the zero-manifest RuntimeWarning below, not as an exception.
        self.work = resolve_work_root(_REPO_ROOT)
        self._load()
        if not self.source_manifests_checked:
            warnings.warn(
                f"ExclusionRegistry found none of the historical exclusion manifests under {self.work}; "
                "no historical exclusions are loaded. Set ORRERY_WORK_ROOT to the workspace that holds them.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _add_code(self, code: str):
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    self.historical_function_names.add(node.name)
            self.historical_families.add(ast_family_hash(code))
        except (SyntaxError, ValueError):
            pass

    def _load(self):
        code_jsonl_paths = [
            self.work / "training-round07/data/v1-safe/train.jsonl",
            self.work / "training-round07/data/v1-safe/dev.jsonl",
            self.work / "training-round07/data/v2/train.jsonl",
            self.work / "training-round07/data/v2/dev.jsonl",
            self.work / "training-round08/data/v1/cases-train.jsonl",
            self.work / "training-round08/data/v1/cases-dev.jsonl",
            self.work / "training-round08/data/fit-v1/cases-dev.jsonl",
            self.work / "repair-round09/data/v1/train.jsonl",
            self.work / "repair-round09/data/v1/dev.jsonl",
            self.work / "repair-round09/data/v2/train.jsonl",
            self.work / "repair-round09/data/v2/dev.jsonl",
            self.work / "repair-round09/data/source-holdout-private.jsonl",
            self.work / "orrery-round10/learning/data/guards.jsonl",
            self.work / "orrery-round10/learning/data/controls.jsonl",
            self.work / "orrery-round10/learning/data/heldout-edits.jsonl",
            self.work / "orrery-round10/learning/data/anchor.jsonl",
            self.work / "orrery-round11/quality/data/code-train-cases.jsonl",
            self.work / "orrery-round11/quality/data/code-dev.jsonl",
            self.work / "orrery-round11/quality/admitted/code-train-cases.jsonl",
            self.work / "orrery-round11/quality/admitted/code-dev.jsonl",
            self.work / "orrery-round11/refinement/corpus/train.jsonl",
            self.work / "orrery-round11/refinement/corpus/dev.jsonl",
            self.work / "orrery-round11/quality/admitted/train.jsonl",
            self.work / "orrery-round11/quality/admitted/dev-sft.jsonl",
        ]
        for path in code_jsonl_paths:
            if not path.is_file():
                continue
            self.source_manifests_checked.append(str(path.relative_to(self.work)))
            for row in _iter_jsonl(path):
                for key in ("family", "group_id"):
                    val = row.get(key)
                    if isinstance(val, str):
                        self.historical_families.add(val)
                sid = row.get("source_identity")
                if isinstance(sid, str):
                    self.historical_source_ids.add(sid)
                for key in ("reference", "source"):
                    val = row.get(key)
                    if isinstance(val, str):
                        self._add_code(val)
                if isinstance(row.get("scope"), str):
                    self.historical_qa_scopes.add(row["scope"])

        # JSON reservation manifests
        for path in [
            self.work / "repair-round09/data/RESERVATIONS.json",
            self.work / "training-round08/data/SPLIT.json",
            self.work / "training-round08/data/anchor-followup/SELECTED.json",
            self.work / "orrery-round11/quality/admitted/FAMILY-METADATA.json",
        ]:
            if not path.is_file():
                continue
            self.source_manifests_checked.append(str(path.relative_to(self.work)))
            data = json.loads(path.read_text(encoding="utf-8"))
            self._visit_json(data)

        # Historical QA facts & fields (R10 & R11)
        for path in [
            self.work / "orrery-round10/learning/data/facts.jsonl",
            self.work / "orrery-round10/learning/data/dev.jsonl",
            self.work / "orrery-round10/learning/data/final.jsonl",
            self.work / "orrery-round11/quality/data/facts.jsonl",
            self.work / "orrery-round11/quality/admitted/facts.jsonl",
            self.work / "orrery-round11/quality/admitted/qa-dev.jsonl",
        ]:
            if not path.is_file():
                continue
            self.source_manifests_checked.append(str(path.relative_to(self.work)))
            for row in _iter_jsonl(path):
                q = row.get("question") or row.get("request")
                if isinstance(q, str):
                    self.historical_qa_questions.add(" ".join(q.casefold().split()))
                    if q.startswith("What is the configured ") and q.endswith("?"):
                        field = q[len("What is the configured "):-1]
                        self.historical_qa_fields.add(field.casefold())
                    if q.startswith("What does ") and q.endswith(" return?"):
                        self.historical_python_expressions.add(q[len("What does "):-len(" return?")].strip())
                if isinstance(row.get("scope"), str):
                    self.historical_qa_scopes.add(row["scope"])

        field_meta = self.work / "orrery-round11/quality/data/FIELD-METADATA.json"
        if field_meta.is_file():
            self.source_manifests_checked.append(str(field_meta.relative_to(self.work)))
            meta = json.loads(field_meta.read_text(encoding="utf-8"))
            for split_fields in meta.values():
                if isinstance(split_fields, list):
                    for f in split_fields:
                        if isinstance(f, str):
                            self.historical_qa_fields.add(f.casefold())
                            self.historical_qa_questions.add(f"what is the configured {f.casefold()}?")

        # Also reserve names from REPO tool_bench / tool_development / prepare_tool_dialogues
        self.historical_function_names.update({
            "can_enqueue", "timeout_seconds", "parse_labels", "collect", "mime_for",
            "ttl_seconds", "totals", "latest", "healthy", "round_amount", "solve",
            *R11_RESERVED_FAMILIES, *R12_RESERVED_FAMILIES,
        })

    def _visit_json(self, value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k == "family" and isinstance(v, str):
                    self.historical_families.add(v)
                elif k == "source_identity" and isinstance(v, str):
                    self.historical_source_ids.add(v)
                elif k == "function_names" and isinstance(v, list):
                    self.historical_function_names.update(x for x in v if isinstance(x, str))
                elif k in ("families", "heldout_families", "holdout_families", "selection_dev_candidate_identities") and isinstance(v, list):
                    for x in v:
                        if isinstance(x, str):
                            if "id" in k:
                                self.historical_source_ids.add(x)
                            else:
                                self.historical_families.add(x)
                else:
                    self._visit_json(v)
        elif isinstance(value, list):
            for sub in value:
                self._visit_json(sub)

    def check_code(self, prompt: str, source: str, reference: str, *,
                   source_id: str | None = None,
                   allow_pair_mapping_for_authored: bool = False) -> str | None:
        if source_id and source_id in self.historical_source_ids:
            return "historical_source_identity"
        text = f"{prompt}\n{source}\n{reference}"
        low = text.casefold()
        for stem in ALL_RESERVED_STEMS:
            if stem in low:
                return f"reserved_stem:{stem}"
        for word in R11_BANNED:
            if word in low:
                return f"r11_banned:{word}"
        if R07_DOMAIN_BLOCK.search(text):
            return "r07_domain_block"
        if R08_EXCLUDED.search(text):
            return "r08_excluded"
        if R09_EXCLUDED.search(text):
            return "r09_excluded"
        if not allow_pair_mapping_for_authored:
            admit_reason = r11_pair_mapping_exclusion(prompt, source, reference)
            if admit_reason:
                return f"r11_admit:{admit_reason}"
        fam = ast_family_hash(reference)
        if fam in self.historical_families:
            return "historical_ast_family"
        tree = ast.parse(reference)
        fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        for fn in fn_names:
            if fn in self.historical_function_names:
                return f"historical_function_name:{fn}"
        return None

    def check_qa(self, scope: str, question: str, extra_text: str = "") -> str | None:
        s_low = scope.casefold()
        if s_low.startswith("r12-") or "r12-" in s_low or scope in R12_RESERVED_QA_SCOPES or scope in self.historical_qa_scopes:
            return f"reserved_scope:{scope}"
        combined = f"{scope} {question} {extra_text}".casefold()
        for stem in ALL_RESERVED_STEMS:
            if stem in combined:
                return f"reserved_qa_stem:{stem}"
        q_norm = " ".join(question.casefold().split())
        if q_norm in self.historical_qa_questions:
            return "historical_qa_question"
        if q_norm.startswith("what is the configured ") and q_norm.endswith("?"):
            field = q_norm[len("what is the configured "):-1]
            if field in self.historical_qa_fields:
                return f"historical_qa_field:{field}"
        if q_norm.startswith("what does ") and q_norm.endswith(" return?"):
            expr = question[len("What does "):-len(" return?")].strip()
            if expr in self.historical_python_expressions:
                return "historical_python_expression"
        return None

    def summary(self) -> dict:
        return {
            "historical_ast_families_excluded": len(self.historical_families),
            "historical_source_identities_excluded": len(self.historical_source_ids),
            "historical_function_names_excluded": len(self.historical_function_names),
            "historical_qa_questions_excluded": len(self.historical_qa_questions),
            "historical_qa_fields_excluded": len(self.historical_qa_fields),
            "historical_qa_scopes_excluded": len(self.historical_qa_scopes),
            "historical_python_expressions_excluded": len(self.historical_python_expressions),
            "r11_reserved_families": list(R11_RESERVED_FAMILIES),
            "r12_reserved_families": list(R12_RESERVED_FAMILIES),
            "r12_reserved_stems": list(R12_RESERVED_STEMS),
            "r12_reserved_qa_scopes": list(R12_RESERVED_QA_SCOPES),
            "r12_reserved_qa_keywords": list(R12_RESERVED_QA_KEYWORDS),
            "source_manifests_checked": self.source_manifests_checked,
        }


if __name__ == "__main__":
    reg = ExclusionRegistry()
    print(json.dumps(reg.summary(), indent=2))
