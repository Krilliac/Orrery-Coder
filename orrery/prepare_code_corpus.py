"""Build code-only continuation shards from the filtered SFT split and verified SymPy sources."""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
from typing import Iterator
import warnings

from tokenizers import Tokenizer

from orrery.prepare_coding_data import (
    BENCHMARK_NAMES, EXCLUDED_DOMAIN, SOURCE_REPO, SOURCE_REVISION,
    benchmark_ngrams, file_digest, ngrams, python_blocks, words,
)
from orrery.provenance_guard import refuse_model_generated_script


SYMPY_PARTS = frozenset({
    "algebras", "assumptions", "calculus", "categories", "combinatorics", "concrete", "core",
    "diffgeom", "discrete", "functions", "geometry", "holonomic", "integrals", "liealgebras",
    "logic", "matrices", "polys", "series", "sets", "simplify", "solvers", "stats", "tensor",
})
IO_IMPORTS = frozenset({
    "subprocess", "socket", "requests", "urllib", "http", "ftplib", "smtplib", "ctypes",
    "multiprocessing", "pickle", "shelve", "sqlite3", "tempfile", "pathlib",
})
IO_CALLS = frozenset({"open", "input", "exec", "eval", "__import__"})
LIBRARY_PREFIXES = {
    "numpy": ("numpy/_core/", "numpy/lib/", "numpy/linalg/", "numpy/fft/", "numpy/polynomial/", "numpy/random/"),
    "pandas": ("pandas/core/", "pandas/util/", "pandas/tseries/", "pandas/arrays/"),
    "networkx": ("networkx/algorithms/", "networkx/classes/", "networkx/generators/", "networkx/linalg/"),
    "torch": ("torch/nn/", "torch/optim/", "torch/linalg/", "torch/fft/", "torch/signal/", "torch/special/",
              "torch/distributions/", "torch/func/", "torch/_refs/", "torch/functional.py", "torch/_tensor.py"),
    "transformers": ("transformers/models/", "transformers/activations.py", "transformers/modeling_utils.py",
                     "transformers/modeling_rope_utils.py", "transformers/modeling_attn_mask_utils.py"),
    "mpmath": ("mpmath/calculus/", "mpmath/functions/", "mpmath/matrices/", "mpmath/libmp/"),
    "einops": ("einops/",),
    "pygments": ("pygments/lexers/", "pygments/filters/", "pygments/styles/"),
}


def checked_tree(text: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(text)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def corpus_config(additional_packages: list[str], explicit: str | None = None) -> str:
    if explicit is not None:
        if not explicit.strip():
            raise ValueError("The dataset configuration must be nonempty")
        return explicit
    return "code-blocks-and-libraries-v2" if additional_packages else "code-blocks-and-sympy-v1"


def source_is_ordinary_python(text: str, blocked: set[tuple[str, ...]]) -> tuple[bool, str]:
    if EXCLUDED_DOMAIN.search(text) or BENCHMARK_NAMES.search(text):
        return False, "excluded_scope"
    if any(item in blocked for item in ngrams(words(text))):
        return False, "benchmark_overlap"
    try:
        tree = checked_tree(text)
    except (SyntaxError, ValueError, RecursionError):
        return False, "syntax"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in IO_IMPORTS for alias in node.names):
                return False, "io_import"
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in IO_IMPORTS:
            return False, "io_import"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in IO_CALLS:
            return False, "dynamic_or_io_call"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id in {"os", "sys"}:
                if node.func.attr in {"system", "popen", "remove", "unlink", "rmdir", "exit", "spawn", "execv", "fork",
                                      "makedirs", "mkdir", "rename", "replace", "symlink"}:
                    return False, "process_or_mutation_call"
    return True, "accepted"


def split_sft_records(path: Path, split: str) -> Iterator[dict]:
    with path.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            origin = row.get("source", {})
            if origin.get("repo") != SOURCE_REPO or origin.get("revision") != SOURCE_REVISION:
                raise ValueError(f"Unexpected SFT source identity in {path}")
            blocks = python_blocks(row["response"])
            # Preserve whitespace and comments inside each original Python block.
            text = "\n\n".join(block.rstrip() for block in blocks).strip() + "\n"
            if text.strip():
                yield {"text": text, "split": split, "group": row["group_id"],
                       "source": "bigcode-code-blocks", "id": row["id"]}


def sympy_records(package: Path, dist_info: Path, seed: int, filters: Counter) -> Iterator[dict]:
    hashes = {}
    with (dist_info / "RECORD").open(encoding="utf8", newline="") as source:
        for name, checksum, _ in csv.reader(source):
            if name.startswith("sympy/") and checksum.startswith("sha256="):
                hashes[name[6:]] = checksum[7:]
    for current, dirs, files in os.walk(package):
        relative = Path(current).relative_to(package)
        dirs[:] = sorted(name for name in dirs if name not in {"tests", "benchmarks", "__pycache__"}
                         and (relative.parts or name in SYMPY_PARTS))
        for name in sorted(files):
            if not relative.parts or not name.endswith(".py"):
                continue
            path = Path(current) / name
            rel = path.relative_to(package).as_posix()
            raw = path.read_bytes()
            actual = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
            if hashes.get(rel) != actual:
                filters["sympy_record_hash_mismatch"] += 1
                continue
            text = raw.decode("utf8")
            # Hold out entire files. Identical solution code is deduplicated globally later.
            group = "sympy/" + rel
            is_dev = int(digest(f"{seed}:{group}")[:8], 16) % 20 == 0
            yield {"text": text, "split": "dev" if is_dev else "train", "group": group,
                   "source": "SymPy-1.14.0", "id": group, "sha256": hashlib.sha256(raw).hexdigest()}


def library_records(name: str, output: Path, seed: int, filters: Counter, metadata: list[dict]) -> Iterator[dict]:
    distribution = importlib.metadata.distribution(name)
    prefixes = LIBRARY_PREFIXES[name]
    package_meta = distribution.metadata
    license_text = package_meta.get("License-Expression") or package_meta.get("License") or ""
    notices = output / "licenses" / name
    notices.mkdir(parents=True)
    records = []
    notice_paths = []
    for file in sorted(distribution.files or [], key=str):
        rel = str(file).replace("\\", "/")
        local = distribution.locate_file(file)
        leaf = Path(rel).name.upper()
        if ".dist-info/" in rel and (
            "/licenses/" in rel or leaf in {"LICENSE", "LICENSE.TXT", "LICENSE.MD", "NOTICE", "COPYING"}
        ) and local.is_file():
            filename = rel.split(".dist-info/", 1)[1].replace("/", "__")
            shutil.copyfile(local, notices / filename)
            notice_paths.append(str((notices / filename).relative_to(output)))
        if not rel.endswith(".py") or not rel.startswith(prefixes):
            continue
        parts = Path(rel).parts
        if any(part in {"tests", "testing", "benchmarks", "examples", "__pycache__"} for part in parts):
            continue
        if Path(rel).name.startswith(("test_", "conftest", "benchmark_")):
            continue
        if file.hash is None or file.hash.mode != "sha256":
            filters[f"{name}:missing_RECORD_hash"] += 1
            continue
        raw = local.read_bytes()
        checksum = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        if checksum != file.hash.value:
            filters[f"{name}:RECORD_hash_mismatch"] += 1
            continue
        try:
            text = raw.decode("utf8")
        except UnicodeDecodeError:
            filters[f"{name}:non_utf8"] += 1
            continue
        # Architecture families and library submodules stay together across splits.
        family = "/".join(parts[:3] if rel.startswith("transformers/models/") else parts[:2])
        group = f"{name}/{family}"
        is_dev = int(digest(f"{seed}:{group}")[:8], 16) % 20 == 0
        records.append({"text": text, "split": "dev" if is_dev else "train", "group": group,
                        "source": f"{name}-{distribution.version}", "id": f"{name}/{rel}",
                        "sha256": hashlib.sha256(raw).hexdigest()})
    if not notice_paths:
        raise ValueError(f"No installed license notices found for {name}")
    metadata.append({"name": name, "version": distribution.version, "license_expression": license_text,
                     "license_notices": notice_paths, "included_prefixes": prefixes,
                     "upstream_url": package_meta.get("Home-page") or package_meta.get("Project-URL")})
    yield from records


def prepare(args) -> dict:
    refuse_model_generated_script("orrery/prepare_code_corpus.py", SOURCE_REPO)
    output = args.out_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh corpus output directory: {output}")
    output.mkdir(parents=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer_dir / "tokenizer.json"))
    # Match prepare_shards: literal text resembling a special token stays text.
    tokenizer.encode_special_tokens = True
    blocked = benchmark_ngrams(args.benchmark_jsonl)
    filters = Counter()
    seen: dict[str, str] = {}
    train, dev = [], []
    sources = [
        split_sft_records(args.sft_dev, "dev"),
        split_sft_records(args.sft_train, "train"),
    ]
    package_metadata = []
    if args.sympy_root:
        if not args.sympy_dist_info or not (args.sympy_dist_info / "licenses" / "LICENSE").is_file():
            raise ValueError("SymPy source requires its dist-info directory and license")
        metadata = (args.sympy_dist_info / "METADATA").read_text(encoding="utf8")
        if "\nVersion: 1.14.0\n" not in "\n" + metadata:
            raise ValueError("This corpus recipe requires the verified SymPy 1.14.0 distribution")
        sources.append(sympy_records(args.sympy_root, args.sympy_dist_info, args.seed, filters))
        shutil.copyfile(args.sympy_dist_info / "licenses" / "LICENSE", output / "SYMPY-LICENSE")
        shutil.copyfile(args.sympy_dist_info / "METADATA", output / "SYMPY-METADATA")
    for name in args.additional_package:
        sources.append(library_records(name, output, args.seed, filters, package_metadata))
    for records in sources:
        for record in records:
            valid, reason = source_is_ordinary_python(record["text"], blocked)
            filters[f"{record['source']}:{reason}"] += 1
            if not valid:
                continue
            key = digest(ast.dump(checked_tree(record["text"]), include_attributes=False))
            if key in seen:
                filters["duplicate_code_ast"] += 1
                continue
            seen[key] = record["split"]
            record["text_sha256"] = digest(record["text"])
            record["tokens_with_boundaries"] = len(tokenizer.encode(record["text"], add_special_tokens=False).ids) + 2
            (train if record["split"] == "train" else dev).append(record)
    train.sort(key=lambda row: digest(f"{args.seed}:{row['id']}"))
    dev.sort(key=lambda row: digest(f"{args.seed}:{row['id']}"))
    train_groups, dev_groups = {r["group"] for r in train}, {r["group"] for r in dev}
    if not train_groups.isdisjoint(dev_groups):
        raise ValueError("A source group occurs in both splits")
    if not train or not dev:
        raise ValueError("Both corpus splits must contain documents")
    for name, rows in (("train_documents.jsonl", train), ("dev_documents.jsonl", dev)):
        with (output / name).open("x", encoding="utf8", newline="\n") as sink:
            for row in rows:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    train_tokens = sum(row["tokens_with_boundaries"] for row in train)
    dev_tokens = sum(row["tokens_with_boundaries"] for row in dev)
    config = corpus_config(args.additional_package, args.dataset_config)
    revision = digest(json.dumps({
        "config": config,
        "documents": [(row["id"], row["text_sha256"]) for row in [*dev, *train]],
    }, sort_keys=True, separators=(",", ":")))
    from orrery.data_pipeline import prepare_shards

    docs = ({"text": row["text"]} for row in [*dev, *train])
    manifest = prepare_shards(
        out_dir=output / "shards", tokenizer_dir=args.tokenizer_dir,
        dataset="orrery-code-cpt", config=config, dataset_revision=revision,
        skip_tokenizer_docs=0, val_docs=len(dev), train_tokens=train_tokens,
        dataset_iter=docs, shard_tokens=2_000_000, shuffle_seed=args.seed,
    )
    by_source = {}
    for row in [*dev, *train]:
        entry = by_source.setdefault(row["source"], {"train_documents": 0, "dev_documents": 0,
                                                    "train_tokens": 0, "dev_tokens": 0})
        entry[row["split"] + "_documents"] += 1
        entry[row["split"] + "_tokens"] += row["tokens_with_boundaries"]
    result = {
        "recipe_version": 2 if args.additional_package else 1,
        "dataset": "orrery-code-cpt", "config": config, "dataset_revision": revision,
        "train_documents": len(train), "dev_documents": len(dev),
        "train_tokens": train_tokens, "dev_tokens": dev_tokens, "sources": by_source,
        "filters": dict(filters), "shards": str(output / "shards"),
        "tokenizer_json_sha256": file_digest(args.tokenizer_dir / "tokenizer.json"),
        "sft_inputs": [{"name": p.name, "sha256": file_digest(p)} for p in [args.sft_train, args.sft_dev]],
        "benchmark_exclusions": [{"name": p.name, "sha256": file_digest(p)} for p in args.benchmark_jsonl],
        "preparation_script_sha256": file_digest(Path(__file__)),
        "license_notices": [
            "BigCode self-oss-instruct-sc2-exec-filter-50k, revision 356bb069eee815daa6e23e9a282eeefe1490ad44, ODC-By-1.0.",
            "SymPy 1.14.0 mathematical modules, BSD license. Copyright (c) 2006-2023 SymPy Development Team. See SYMPY-LICENSE.",
        ],
        "additional_packages": package_metadata,
        "complete": manifest["complete"],
    }
    (output / "corpus_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result))
    return result


def main(argv=None):
    refuse_model_generated_script("orrery/prepare_code_corpus.py", SOURCE_REPO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-train", type=Path, required=True)
    parser.add_argument("--sft-dev", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--benchmark-jsonl", type=Path, action="append", required=True)
    parser.add_argument("--sympy-root", type=Path)
    parser.add_argument("--sympy-dist-info", type=Path)
    parser.add_argument("--additional-package", action="append", choices=sorted(LIBRARY_PREFIXES), default=[])
    parser.add_argument("--dataset-config", help="Dataset identity (defaults to the selected corpus recipe)")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out-dir", type=Path, required=True)
    return prepare(parser.parse_args(argv))


if __name__ == "__main__":
    main()
