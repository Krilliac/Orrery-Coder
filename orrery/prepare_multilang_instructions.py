"""Prepare attributed algorithm and data-logic instructions from pinned Magicoder data."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import warnings

from orrery.prepare_coding_data import (
    BENCHMARK_NAMES, EXCLUDED_DOMAIN, SAFE_IMPORTS, benchmark_ngrams,
    digest, file_digest, ngrams, prompt_key, words,
)
from orrery.provenance_guard import refuse_model_generated_script


REPO = "ise-uiuc/Magicoder-OSS-Instruct-75K"
REVISION = "5f839b1f368a76b161028bb9edff055db34022b2"
SOURCE_SHA256 = "f988f14d3516a9f958eeea310f63903727c6d3463bc9cb435288b6ca4bb09cf9"
LANGUAGES = {
    "python": "python", "py": "python", "cpp": "cpp", "c++": "cpp", "cxx": "cpp",
    "csharp": "csharp", "cs": "csharp", "c#": "csharp",
    "javascript": "javascript", "js": "javascript", "typescript": "typescript", "ts": "typescript",
}
FENCES = re.compile(r"```([A-Za-z0-9_+#-]*)[^\n]*\n(.*?)```", re.DOTALL)
POSITIVE_DOMAIN = re.compile(
    r"\b(?:arrays?|lists?|vectors?|strings?|sets?|tuples?|dictionar(?:y|ies)|maps?|hashmaps?|"
    r"sort(?:ing|ed)?|search(?:ing)?|trees?|graphs?|nodes?|matri(?:x|ces)|numbers?|integers?|"
    r"floats?|fractions?|polynomials?|sequences?|subsequences?|substrings?|permutations?|"
    r"combinations?|recursi(?:on|ve)|stacks?|queues?|linked.lists?|palindromes?|"
    r"geometr(?:y|ic)|coordinates?|distances?|statistics|mean|median|variance|"
    r"aggregate|aggregat(?:ion|ing)|grouping|counts?|frequency|parsing|"
    r"tokeniz(?:ing|er|ation)|formatting|validation|calendar|dates?|times?|"
    r"intervals?|ranges?|arithmetic|calculat(?:e|ing|ion)|convert(?:ing|sion)?|"
    r"filter(?:ing)?|transform(?:ation|ing)?|iterat(?:ing|or|ion)|"
    r"iterator|comparator|comparable|collection|data.structure)\b", re.IGNORECASE,
)
EXCLUDED_ACTIVITY = re.compile(
    r"\b(?:weapon(?:s|ization)?|explosives?|ballistics|firearms?|shell.commands?|"
    r"operating.system|registry|device.driver|kernel.module|win32|"
    r"web.server|http.server|web.request|web.scrap(?:e|er|ing)|"
    r"authentication|authorization|access.token|api.key|encryption|cryptograph(?:y|ic)|"
    r"network.socket|network.packet|packet.capture|network.scanner|"
    r"subprocess|powershell|bash.script|shell.script|command.line.tool|"
    r"file.system|filesystem|read.a.file|write.a.file|read.from.a.file|write.to.a.file|"
    r"database.connection|sql.query|sql.queries|sql.statement|"
    r"download|upload|web.browser|browser.extension)\b", re.IGNORECASE,
)
FORBIDDEN_CODE = re.compile(
    r"\b(?:eval|exec|execSync|spawn|spawnSync|popen|system|ShellExecute|CreateProcess|"
    r"VirtualAlloc|VirtualProtect|WriteProcessMemory|ReadProcessMemory|"
    r"LoadLibrary|GetProcAddress|DllImport|Assembly\.Load|GetType|"
    r"Process\.Start|Console\.ReadLine|File\.Read|File\.Write|Directory\.|Registry\.)\s*\("
    r"|\b(?:require|import)\s*\(?\s*['\"](?:fs|child_process|http|https|net|dgram|vm|os|"
    r"worker_threads|readline)['\"]"
    r"|\b(?:std::)?(?:ifstream|ofstream|fstream|filesystem)\b"
    r"|\b(?:System\.IO|System\.Diagnostics|System\.Reflection|Microsoft\.Win32)\b"
    r"|\b(?:File|Directory|Registry)\.[A-Za-z_]\w*\s*\("
    r"|\b(?:fs|fsPromises|child_process|process|Deno|Bun)\."
    r"|\bnew\s+Function\s*\("
    r"|\brequire\s*\(\s*[^'\"\s]"
    r"|\b(?:fetch|XMLHttpRequest|WebSocket)\s*\("
    r"|\b(?:cin|std::cin)\s*>>",
    re.IGNORECASE,
)
CPP_INCLUDE = re.compile(r"^\s*#\s*include\s*[<\"]([^>\"]+)[>\"]", re.MULTILINE)
CPP_HEADERS = frozenset({
    "algorithm", "array", "bit", "bitset", "cassert", "cctype", "cfloat", "climits", "cmath",
    "complex", "cstddef", "cstdint", "cstdlib", "cstring", "deque", "exception", "functional",
    "initializer_list", "iomanip", "ios", "iostream", "iterator", "limits", "list", "map",
    "memory", "numeric", "optional", "queue", "set", "sstream", "stack", "stdexcept", "string",
    "string_view", "tuple", "type_traits", "unordered_map", "unordered_set", "utility",
    "variant", "vector", "bits/stdc++.h",
})
STRINGS_COMMENTS = re.compile(
    r"//[^\n]*|/\*.*?\*/|@?\"(?:\\.|\"\"|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`",
    re.DOTALL,
)
DEFINITION = re.compile(
    r"\b(?:class|struct|function|interface)\s+[A-Za-z_]\w*|=>|"
    r"\b[A-Za-z_][\w:<>,*&\s]*\s+[A-Za-z_]\w*\s*\([^;{}]*\)\s*(?:const\s*)?\{",
)


def balanced_code(code: str) -> bool:
    stripped = STRINGS_COMMENTS.sub("", code)
    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for char in stripped:
        if char in "([{":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


def screen_row(row: dict, blocked: set[tuple[str, ...]]) -> tuple[dict | None, str]:
    prompt, response = row.get("problem"), row.get("solution")
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None, "missing_text"
    prompt, response = prompt.strip(), response.strip()
    if not 60 <= len(prompt) <= 6000 or not 50 <= len(response) <= 9000:
        return None, "length"
    text = prompt + "\n" + response
    if EXCLUDED_DOMAIN.search(text) or EXCLUDED_ACTIVITY.search(text):
        return None, "excluded_activity"
    if BENCHMARK_NAMES.search(text):
        return None, "benchmark_name"
    if not POSITIVE_DOMAIN.search(prompt):
        return None, "outside_positive_domain"
    if any(gram in blocked for gram in ngrams(words(text))):
        return None, "benchmark_or_existing_dev_overlap"
    fenced = [(language.lower(), code.strip()) for language, code in FENCES.findall(response)]
    if "```" in FENCES.sub("", response):
        return None, "unclosed_fence"
    if any(not lang for lang, _ in fenced):
        return None, "unlabeled_block"
    accepted = [(LANGUAGES[lang], code) for lang, code in fenced if lang in LANGUAGES]
    if not accepted:
        return None, "unsupported_or_unlabeled_language"
    if len({lang for lang, _ in accepted}) != 1:
        return None, "mixed_target_languages"
    language = accepted[0][0]
    requested = re.findall(
        r"\b(?:in|using)\s+(?:the\s+)?(Python|C\+\+|C#|CSharp|JavaScript|TypeScript|Java|Rust|PHP|Swift)(?!\w)"
        r"|\b(Python|C\+\+|C#|CSharp|JavaScript|TypeScript|Java|Rust|PHP|Swift)\s+(?:function|class|program|method|code)\b",
        prompt, re.IGNORECASE,
    )
    for pair in requested:
        name = next(value for value in pair if value).lower()
        expected = LANGUAGES.get(name)
        if expected != language and not {expected, language} <= {"javascript", "typescript"}:
            return None, "prompt_answer_language_mismatch"
    if any(lang and lang not in LANGUAGES and lang not in {"text", "output", "plaintext", "console"} for lang, _ in fenced):
        return None, "other_language_block"
    code_parts = []
    for _, code in accepted:
        if not code or FORBIDDEN_CODE.search(code):
            return None, "excluded_code_activity"
        if language == "python":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    tree = ast.parse(code)
            except (SyntaxError, ValueError, RecursionError):
                return None, "python_syntax"
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(alias.name.split(".")[0] not in SAFE_IMPORTS for alias in node.names):
                    return None, "python_external_or_io_import"
                if isinstance(node, ast.ImportFrom) and (node.level or not node.module or node.module.split(".")[0] not in SAFE_IMPORTS):
                    return None, "python_external_or_io_import"
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"open", "input", "__import__", "compile"}:
                    return None, "python_dynamic_or_io_call"
            code_parts.append(ast.dump(tree, include_attributes=False))
        else:
            if language == "cpp" and any(header not in CPP_HEADERS for header in CPP_INCLUDE.findall(code)):
                return None, "cpp_external_or_os_header"
            if not balanced_code(code) or not DEFINITION.search(code):
                return None, "unbalanced_or_no_definition"
            code_parts.append(" ".join(STRINGS_COMMENTS.sub("", code).split()))
    seed = str(row.get("seed", "")).strip()
    if not seed:
        return None, "empty_seed"
    record = {
        "id": f"magicoder/{row.get('lang')}/{row.get('raw_index')}/{row.get('index')}",
        "prompt": prompt, "response": response, "language": language,
        "source": {
            "repo": REPO, "revision": REVISION, "license": "MIT",
            "raw_index": row.get("raw_index"), "index": row.get("index"),
            "seed_language": row.get("lang"), "seed_sha256": digest(seed),
        },
        "_keys": [
            "seed:" + digest(seed), "prompt:" + prompt_key(prompt),
            "code:" + digest(language + "\n" + "\n".join(code_parts)),
        ],
    }
    return record, "accepted"


def grouped_split(records: list[dict], dev_fraction: float, seed: int):
    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen = {}
    for index, row in enumerate(records):
        for key in row["_keys"]:
            if key in seen:
                left, right = find(index), find(seen[key])
                parent[max(left, right)] = min(left, right)
            seen[key] = index
    groups = {}
    for index, row in enumerate(records):
        groups.setdefault(find(index), []).append(row)
    train, dev = [], []
    duplicates = 0
    for rows in groups.values():
        group_id = digest("\n".join(sorted(key for row in rows for key in row["_keys"])))
        destination = dev if int(digest(f"{seed}:{group_id}")[:16], 16) / 2**64 < dev_fraction else train
        prompts, codes = set(), set()
        for row in rows:
            _, prompt, code = row.pop("_keys")
            if prompt in prompts or code in codes:
                duplicates += 1
                continue
            prompts.add(prompt)
            codes.add(code)
            row["group_id"] = group_id
            destination.append(row)
    train.sort(key=lambda row: digest(f"{seed}:{row['id']}"))
    dev.sort(key=lambda row: digest(f"{seed}:{row['id']}"))
    assert {row["group_id"] for row in train}.isdisjoint(row["group_id"] for row in dev)
    return train, dev, {"connected_source_groups": len(groups), "duplicate_prompt_or_code": duplicates}


def main(argv=None):
    refuse_model_generated_script("orrery/prepare_multilang_instructions.py", REPO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--benchmark-jsonl", type=Path, action="append", required=True)
    parser.add_argument("--existing-dev-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--license-file", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--dev-fraction", type=float, default=0.05)
    args = parser.parse_args(argv)
    if not 0 < args.dev_fraction < 0.5:
        parser.error("--dev-fraction must be between zero and 0.5")
    if file_digest(args.source_jsonl) != SOURCE_SHA256:
        raise ValueError("Magicoder source does not match the pinned dataset revision")
    license_text = args.license_file.read_text(encoding="utf8")
    if "MIT License" not in license_text or "Copyright (c) 2023 iSE-UIUC" not in license_text:
        raise ValueError("Expected the original Magicoder MIT license notice")
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("train.jsonl", "dev.jsonl", "manifest.json")):
        raise FileExistsError("Use a fresh multilingual output set")
    blocked = benchmark_ngrams(args.benchmark_jsonl)
    for path in args.existing_dev_jsonl:
        with path.open(encoding="utf8") as source:
            for line in source:
                row = json.loads(line)
                blocked.update(ngrams(words(str(row.get("prompt", "")) + "\n" + str(row.get("response", "")))))
    records = []
    reasons, original_languages = Counter(), Counter()
    with args.source_jsonl.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            original_languages[str(row.get("lang"))] += 1
            record, reason = screen_row(row, blocked)
            reasons[reason] += 1
            if record:
                records.append(record)
    train, dev, grouping = grouped_split(records, args.dev_fraction, args.seed)
    if len({row["id"] for row in [*train, *dev]}) != len(train) + len(dev):
        raise ValueError("Source row identifiers must be unique across languages and splits")
    if not train or not dev:
        raise ValueError("Both splits must contain examples")
    artifacts = {}
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev)):
        path = output / name
        with path.open("x", encoding="utf8", newline="\n") as sink:
            for row in rows:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        artifacts[name] = {"rows": len(rows), "languages": dict(Counter(row["language"] for row in rows)),
                           "bytes": path.stat().st_size, "sha256": file_digest(path)}
    shutil.copyfile(args.license_file, output / "LICENSE")
    manifest = {
        "recipe": "magicoder-ordinary-multilang-v1",
        "source": {"repo": REPO, "revision": REVISION, "sha256": SOURCE_SHA256,
                   "license": "MIT", "url": f"https://huggingface.co/datasets/{REPO}",
                   "original_seed_language_counts": dict(original_languages)},
        "artifacts": artifacts, "filters": dict(reasons), "split": {"seed": args.seed, **grouping},
        "excluded_reference_files": [
            {"name": path.name, "sha256": file_digest(path)}
            for path in [*args.benchmark_jsonl, *args.existing_dev_jsonl]
        ],
        "preparation_script_sha256": file_digest(Path(__file__)),
        "coverage": {
            "python": "All retained Python fenced blocks AST-parse with standalone stdlib imports.",
            "other_languages": "Language-labeled fenced references pass scope, header and bracket screening. They were not compiled or executed.",
            "overlap": "Benchmark names and exact 15-word prompt/solution/reference overlaps rejected. Semantic decontamination is not proven.",
            "attribution": "Magicoder OSS-Instruct, iSE-UIUC, Copyright (c) 2023 iSE-UIUC. Preserve LICENSE with redistribution.",
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"artifacts": artifacts, "filters": dict(reasons), "groups": grouping}))
    return manifest


if __name__ == "__main__":
    main()
