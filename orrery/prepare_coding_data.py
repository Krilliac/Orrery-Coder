"""Prepare attributed Python SFT examples with grouped splits and benchmark exclusion."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable
import warnings

from orrery.provenance_guard import refuse_model_generated_script


SOURCE_REPO = "bigcode/self-oss-instruct-sc2-exec-filter-50k"
SOURCE_REVISION = "356bb069eee815daa6e23e9a282eeefe1490ad44"
SOURCE_FILE = "data/train-00000-of-00001.parquet"
SOURCE_SHA256 = "7bd6092e9940aedebe31f7049c460ba1549a920de5cb4b9bb36b0093cd51fc93"
SAFE_IMPORTS = frozenset({
    "__future__", "array", "bisect", "calendar", "collections", "copy", "dataclasses",
    "datetime", "decimal", "enum", "fractions", "functools", "heapq", "itertools",
    "json", "math", "operator", "random", "re", "statistics", "string", "typing",
    "unittest",
})
EXCLUDED_DOMAIN = re.compile(
    r"\b(?:exploit|exploits|ransomware|malware|phishing|keylogger|keylogging|"
    r"credential(?:s)?|password(?:s)?|brute.force|penetration.testing|"
    r"shellcode|sql.injection|xss|denial.of.service|reverse.shell|"
    r"vulnerabilit(?:y|ies)|hacking|hackers?|cyberattack|cyber.attacks?)\b",
    re.IGNORECASE,
)
BENCHMARK_NAMES = re.compile(
    r"\b(?:humaneval|human.eval|mbpp|evalplus|apps.dataset|codecontests|"
    r"leetcode|codeforces|atcoder)\b", re.IGNORECASE,
)
FENCES = re.compile(r"```([A-Za-z0-9_-]*)[^\n]*\n(.*?)```", re.DOTALL)
WORDS = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+")
BANNED_CALLS = {"eval", "exec", "compile", "open", "input", "__import__", "breakpoint"}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def words(text: str) -> list[str]:
    return [token.lower() for token in WORDS.findall(text)]


def ngrams(tokens: list[str], size: int = 15) -> Iterable[tuple[str, ...]]:
    for start in range(len(tokens) - size + 1):
        yield tuple(tokens[start:start + size])


def prompt_key(text: str) -> str:
    # Numeric variants of a task stay in one split.
    return digest(" ".join(re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", text.lower()).split()))


PYTHON_FENCE_TAGS = frozenset({"", "py", "python", "python3", "py3"})
# Fences that hold plain data, never code that could run: allowed to sit beside the screened python.
INERT_FENCE_TAGS = frozenset({"text", "txt", "output", "plaintext", "json"})


def python_blocks(response: str) -> list[str]:
    blocks = []
    for match in FENCES.finditer(response):
        if match.group(1).lower() not in PYTHON_FENCE_TAGS:
            continue
        blocks.append(match.group(2).strip())
    return blocks


def unscreened_fence(response: str) -> bool:
    """True when the response has a code fence that python_blocks would not screen.

    The whole raw response is written out, so every fence must be either screened python or an inert
    data fence; a bash/sh/other-language fence, or an unclosed fence, rejects the response.
    """
    for match in FENCES.finditer(response):
        tag = match.group(1).lower()
        if tag not in PYTHON_FENCE_TAGS and tag not in INERT_FENCE_TAGS:
            return True
    return "```" in FENCES.sub("", response)


def inspect_example(row: dict[str, Any], blocked: set[tuple[str, ...]]) -> tuple[dict[str, Any] | None, str]:
    prompt, response = row.get("instruction"), row.get("response")
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None, "missing_text"
    prompt, response = prompt.strip(), response.strip()
    if not 30 <= len(prompt) <= 3000 or not 50 <= len(response) <= 6500:
        return None, "length"
    full = prompt + "\n" + response
    if EXCLUDED_DOMAIN.search(full):
        return None, "excluded_domain"
    if BENCHMARK_NAMES.search(full):
        return None, "benchmark_name"
    if "<|im_start|>" in full or "<|im_end|>" in full:
        return None, "chat_control_token"
    if any(gram in blocked for gram in ngrams(words(full))):
        return None, "benchmark_15_word_overlap"
    if unscreened_fence(response):
        return None, "unscreened_fence"
    blocks = python_blocks(response)
    if not blocks:
        return None, "no_python_block"
    trees = []
    has_definition = False
    for code in blocks:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return None, "python_syntax"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                has_definition = True
            if isinstance(node, ast.Import):
                if any(alias.name.split(".")[0] not in SAFE_IMPORTS for alias in node.names):
                    return None, "external_or_io_import"
            if isinstance(node, ast.ImportFrom):
                if node.level or not node.module or node.module.split(".")[0] not in SAFE_IMPORTS:
                    return None, "external_or_io_import"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                return None, "dynamic_or_io_call"
        trees.append(ast.dump(tree, include_attributes=False))
    if not has_definition:
        return None, "no_definition"
    seed = row.get("sha1")
    if not isinstance(seed, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", seed):
        return None, "missing_seed_identity"
    record = {
        "id": f"bigcode-sc2/{row['id']}",
        "prompt": prompt,
        "response": response,
        "source": {
            "repo": SOURCE_REPO,
            "revision": SOURCE_REVISION,
            "row_id": row["id"],
            "seed_sha1": seed.lower(),
            "license": "ODC-By-1.0",
        },
        "_keys": ["seed:" + seed.lower(), "prompt:" + prompt_key(prompt), "code:" + digest("\n".join(trees))],
    }
    return record, "accepted"


def benchmark_ngrams(paths: list[Path]) -> set[tuple[str, ...]]:
    result = set()
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                # These files are used only as exclusion material.
                text = "\n".join(str(row.get(key, "")) for key in (
                    "prompt", "text", "code", "canonical_solution", "test", "test_list",
                    "reference", "tests", "solution", "entry_point",
                ))
                result.update(ngrams(words(text)))
    return result


def split_examples(records: list[dict[str, Any]], dev_fraction: float, seed: int) -> tuple[list[dict], list[dict], dict]:
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    known: dict[str, int] = {}
    for index, record in enumerate(records):
        for key in record["_keys"]:
            if key in known:
                left, right = find(index), find(known[key])
                parents[max(left, right)] = min(left, right)
            else:
                known[key] = index
    groups: dict[int, list[dict]] = {}
    for index, record in enumerate(records):
        groups.setdefault(find(index), []).append(record)
    train, dev = [], []
    dropped = 0
    for group in groups.values():
        group_id = digest("\n".join(sorted(key for record in group for key in record["_keys"])))
        value = int(digest(f"{seed}:{group_id}")[:16], 16) / 2**64
        destination = dev if value < dev_fraction else train
        seen_prompt, seen_code = set(), set()
        for record in group:
            _, pk, ck = record.pop("_keys")
            if pk in seen_prompt or ck in seen_code:
                dropped += 1
                continue
            seen_prompt.add(pk)
            seen_code.add(ck)
            record["group_id"] = group_id
            destination.append(record)
    train.sort(key=lambda record: digest(f"{seed}:{record['id']}"))
    dev.sort(key=lambda record: digest(f"{seed}:{record['id']}"))
    assert {r["group_id"] for r in train}.isdisjoint(r["group_id"] for r in dev)
    assert {r["source"]["seed_sha1"] for r in train}.isdisjoint(r["source"]["seed_sha1"] for r in dev)
    return train, dev, {"groups": len(groups), "duplicate_prompt_or_solution": dropped}


def main(argv: list[str] | None = None) -> dict:
    refuse_model_generated_script("orrery/prepare_coding_data.py", SOURCE_REPO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-parquet", type=Path, required=True)
    parser.add_argument("--benchmark-jsonl", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dev-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    if not 0 < args.dev_fraction < 0.5:
        parser.error("--dev-fraction must be between zero and 0.5")
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = ["code_train.jsonl", "code_dev.jsonl", "coding_data_manifest.json"]
    if any((output / name).exists() for name in names):
        raise FileExistsError("The output set already exists. Choose a fresh --out-dir.")
    import pyarrow.parquet as pq

    source_sha256 = file_digest(args.source_parquet)
    if source_sha256 != SOURCE_SHA256:
        raise ValueError(f"The source parquet does not match pinned revision {SOURCE_REVISION}")
    blocked = benchmark_ngrams(args.benchmark_jsonl)
    reasons = Counter()
    records = []
    for batch in pq.ParquetFile(args.source_parquet).iter_batches(
        batch_size=256, columns=["sha1", "instruction", "response", "id"],
    ):
        for row in batch.to_pylist():
            record, reason = inspect_example(row, blocked)
            reasons[reason] += 1
            if record is not None:
                records.append(record)
    train, dev, grouping = split_examples(records, args.dev_fraction, args.seed)
    if not train or not dev:
        raise ValueError("The prepared training and development splits must both be nonempty")
    artifacts = {}
    for name, examples in zip(names[:2], (train, dev)):
        destination = output / name
        with destination.open("x", encoding="utf-8", newline="\n") as sink:
            for record in examples:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        artifacts[name] = {"rows": len(examples), "sha256": file_digest(destination), "bytes": destination.stat().st_size}
    manifest = {
        "format_version": 1,
        "source": {
            "repo": SOURCE_REPO, "revision": SOURCE_REVISION, "file": SOURCE_FILE,
            "url": f"https://huggingface.co/datasets/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/{SOURCE_FILE}",
            "license": "ODC-By-1.0", "local_sha256": source_sha256,
            "attribution": "BigCode StarCoder2 self-alignment team, self-oss-instruct-sc2-exec-filter-50k",
            "license_url": "https://opendatacommons.org/licenses/by/1-0/",
        },
        "preparation_script_sha256": file_digest(Path(__file__)),
        "filters": dict(reasons),
        "split": {"seed": args.seed, "requested_dev_fraction": args.dev_fraction, **grouping},
        "benchmark_exclusion": {
            "method": "Exclude benchmark names and any exact contiguous 15-word overlap with benchmark prompt/reference/test fields.",
            "files": [{"name": path.name, "sha256": file_digest(path)} for path in args.benchmark_jsonl],
            "distinct_15_word_sequences": len(blocked),
        },
        "artifacts": artifacts,
        "validation": {
            "python_blocks": "AST parsed, definition required, standalone standard-library allowlist",
            "group_separation": "No shared seed SHA1, normalized prompt, or complete solution AST between splits",
            "execution": "Source dataset reports execution-filtered responses. This preparation does not execute downloaded code.",
        },
    }
    with (output / names[2]).open("x", encoding="utf-8") as sink:
        json.dump(manifest, sink, ensure_ascii=False, indent=2)
        sink.write("\n")
    print(json.dumps({"artifacts": artifacts, "filters": dict(reasons), "grouping": grouping}))
    return manifest


if __name__ == "__main__":
    main()
