"""Reproducible quality baseline + frozen-anchor runner for HF-format Orrery checkpoints (review F05 / F06).

One JSON + one markdown receipt per checkpoint, built only from existing Orrery evaluators:

* **Frozen anchor BPB** (F06). ``build-anchor`` selects one immutable slice of the shard set's per-language held-out
  files (each file pinned by the shard manifest's sha256; a seeded, file-order-independent selection) and writes
  ``anchor_docs.jsonl`` + ``anchor_manifest.json`` (content hash). ``run`` re-verifies that hash, encodes every document
  exactly as the shard builder does (``<|file_sep|>`` id + literal ``{path}\\n{code}`` + ``<eos>``, no BOS), packs each
  language into rows of ``--seq-len`` tokens (the trailing partial row is dropped and counted) and scores them with the
  trainer's own fixed-batch validation, ``orrery.train_lm.evaluate_val``: token-weighted CE, ``packed_doc_mask`` for an
  ``intra_doc_mask`` model, scored bytes from the byte-length table over exactly the scored targets. The same slice is
  used for every checkpoint; ``--replay N`` scores it N times on one loaded checkpoint to measure eval variability, and
  ``snr.compute_snr`` turns replays of >= 2 checkpoints into an equal-artifact signal/noise table.
* **Frozen pass@1 suite** (F05). Greedy, one sample per problem: HumanEval+ and MBPP+ (EvalPlus exports registered in
  ``eval_registry.json``, sha256-checked against the committed ``public_eval_manifest.json`` with ``decon``'s own
  check), MultiPL-E HumanEval C++ / C# (same registry export) and the repo's Bash / PowerShell hand suites. Prompts use
  the trained document framing ``<|file_sep|>{path}\\n{code}`` (``encode_document_prompt``: literal encoding, no special
  tokens added, no chat format). Programs are assembled with the E1 harness (Python) or ``run_multilang_eval`` (other
  languages) and executed through ``run_multilang_eval.run_sample`` -> ``executors.run_program``: an isolation backend
  (``--isolation``) or explicit ``--allow-unsandboxed-exec``; never anything else. Per suite: pass@1 with a Wilson
  interval over an explicit denominator (over-window, infra and toolchain-skipped problems stay in it as failures),
  parse/compile success where measurable, gold-span BPB (``likelihood_code_eval.score_gold_items``), repetition and
  output-limit rates, EOS/stop behaviour, and canonical / negative controls (references must pass, a deliberate wrong
  answer must fail). A language whose toolchain is unavailable is reported ``UNMEASURED`` with the reason, never 0.
* **Identity**: sha256 of weights / config / tokenizer / code files, anchor and eval dataset hashes, source commit and
  dirty flag, dtype / device / numeric mode, the command and per-phase timings.

Generation budget (F07 semantics, implemented here, ``run_multilang_eval`` is unchanged): the evaluated window
``--window`` (default 2048, the trained context) is separate from the config's ``max_position_embeddings``; the budget is
``min(max_new_tokens, window - prompt_len)``; a prompt that leaves no room is ``over_window`` (not generated, counted
as a failure in the denominator and reported separately).

Usage (placeholders, no real paths):
    python -m orrery.quality_baseline build-anchor --shard-manifest <SHARDS>/manifest.json --out <ANCHOR_DIR>
    python -m orrery.quality_baseline run --anchor <ANCHOR_DIR> --checkpoints <CKPT_A> <CKPT_B> --out-dir <OUT> --quick \\
        --allow-unsandboxed-exec --device cpu
    python -m orrery.quality_baseline run ... --plan          (time one anchor row + a short decode, print estimates)
    python -m orrery.quality_baseline run ... --parts anchor --replay 3
    python -m orrery.quality_baseline compare --receipts <OUT_A>/<label>.baseline.json <OUT_B>/<label>.baseline.json

Validity: a pass@1 suite is ``valid`` only when its controls ran and passed (references pass through the model-output
assembly where they are completions; every deliberate wrong answer ends ``fail`` / ``compile_error``). Exit codes: 0,
2 (``compare`` refused a non-comparable pair), 3 (a run hit infrastructure errors).

Ownership / threading: single-threaded except program execution, which runs in a ``ThreadPoolExecutor`` exactly like
``run_multilang_eval.evaluate_language`` (``--workers``; forced to 1 under an isolation backend). The tokenizer is only
used from the main thread (``encode_literal_batch`` toggles shared backend state). Each checkpoint's model is loaded,
used and released before the next one is loaded. Nothing is written outside ``--out`` / ``--out-dir``; checkpoints and
data are only read.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import gc
import hashlib
import json
import math
import os
import platform
import re
import stat
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_EVAL_DIR = REPO_ROOT / "orrery-zero" / "eval"
_MULTILANG_DIR = _EVAL_DIR / "multilang"
_FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
for _p in (str(_FACTORY_DIR), str(_MULTILANG_DIR), str(_EVAL_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import likelihood_code_eval as LC  # noqa: E402
import run_multilang_eval as RM  # noqa: E402
import snr as SNR  # noqa: E402
from import_external import decon as DECON  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.artifact_paths import REDACTED_DIAGNOSTIC, portable_path, portable_value  # noqa: E402
from orrery.artifact_paths import redacted_tail as _redacted_tail  # noqa: E402
from orrery.bpb import bpb as bits_per_byte  # noqa: E402
from orrery.dataset_files import heldout_file_path, repository_id, split_generation_dir  # noqa: E402
from orrery.document_prompts import (  # noqa: E402
    document_prompt_body,
    encode_document_prompt,
    encode_literal_batch,
    resolve_checkpoint_doc_start,
)

SCHEMA = "orrery-quality-baseline-v1"
ANCHOR_SCHEMA = "orrery-quality-anchor-v1"
ANCHOR_DOCS = "anchor_docs.jsonl"
ANCHOR_MANIFEST = "anchor_manifest.json"
DEFAULT_SEQ_LEN = 2048
DEFAULT_WINDOW = 2048
DEFAULT_MAX_NEW_TOKENS = 384
DEFAULT_CHARS_PER_LANGUAGE = 65536
DEFAULT_MAX_DOC_CHARS = 32768
DEFAULT_ANCHOR_SEED = 0
REGISTRY_PATH = _FACTORY_DIR / "import_external" / "config" / "eval_registry.json"
# The repo-authored hand suites, pinned by the sha256 of their LF-normalised bytes (the git blob content), so a checkout
# with CRLF line endings (Windows autocrlf) and an LF checkout (the Linux VM) verify against the same value.
REPO_SUITE_SHA256_LF = {
    "bash_suite": "3428b59cb9b4666cb3e6ac300303178416b9c3a4db7955b0e805f3eeb292cd05",
    "powershell_suite": "a6be42bd2447e568ec102ba78803b167bc8f46e87b774d67d21b4cb5a6d0de34",  # 0ae8258: Assert-Equal hard exit
}

# Repetition: share of repeated token 4-grams in the raw generated ids; a sample is "repetitive" from REP_FLAG on, once
# it has at least REP_MIN_TOKENS tokens (short completions cannot repeat meaningfully).
REP_N = 4
REP_FLAG = 0.5
REP_MIN_TOKENS = 32

# Deliberate wrong answers for the negative control: they compile/parse where the language allows, then must fail.
_NEGATIVE_BODY = {
    "cpp": "    return {};",
    "cs": "        return default;",
    "sh": "    echo __orrery_wrong_answer__",
    "ps1": "    return '__orrery_wrong_answer__'",
}

# name -> spec. ``quick`` is the problem count of the fixed quick subset (the first N problems in dataset order).
SUITES: dict[str, dict[str, Any]] = {
    "humaneval_plus": {"language": "python", "exec_lang": "py", "root": "evalsets", "set": "humaneval_plus",
                       "rel": "humaneval_plus/problems.jsonl", "quick": 20},
    "mbpp_plus": {"language": "python", "exec_lang": "py", "root": "evalsets", "set": "mbpp_plus",
                  "rel": "mbpp_plus/problems.jsonl", "quick": 20},
    "multipl_e_cpp": {"language": "cpp", "exec_lang": "cpp", "root": "evalsets", "set": "multipl_e",
                      "rel": "multipl_e/problems.jsonl", "filter_language": "cpp", "quick": 10},
    "multipl_e_cs": {"language": "csharp", "exec_lang": "cs", "root": "evalsets", "set": "multipl_e",
                     "rel": "multipl_e/problems.jsonl", "filter_language": "cs", "quick": 10},
    "bash_suite": {"language": "bash", "exec_lang": "sh", "root": "repo",
                   "rel": "orrery-zero/eval/multilang/bash_suite.jsonl", "quick": 10},
    "powershell_suite": {"language": "powershell", "exec_lang": "ps1", "root": "repo",
                         "rel": "orrery-zero/eval/multilang/powershell_suite.jsonl", "quick": 10},
}
PRESETS: dict[str, dict[str, Any]] = {
    "quick": {"anchor_rows_per_language": 2, "suite_limit": {k: v["quick"] for k, v in SUITES.items()}},
    "full": {"anchor_rows_per_language": None, "suite_limit": {k: None for k in SUITES}},
}
PARTS = ("anchor", "pass1", "gold", "controls")


class BaselineError(RuntimeError):
    """A condition that would make a receipt untrustworthy (hash mismatch, wrong framing, unusable input)."""


# ----------------------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return RM.sha256_file(Path(path))


def sha256_lf(path: Path) -> str:
    """sha256 of the file with CRLF line endings normalised to LF."""
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def path_label(path: Path | str) -> str:
    """Portable label of a local path (the repo's convention: no user paths in receipts)."""
    return portable_path(str(path), REPO_ROOT)


def _peak_rss_bytes() -> int:
    from audit_v4_corpus_gates import peak_rss_bytes

    return int(peak_rss_bytes())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def source_commit() -> dict[str, Any]:
    """HEAD of this checkout and whether tracked files differ from it (None when git is unavailable)."""
    def git(*argv: str) -> Optional[str]:
        try:
            out = subprocess.run(["git", "-C", str(REPO_ROOT), *argv], capture_output=True, text=True, timeout=30,
                                 stdin=subprocess.DEVNULL, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": head, "dirty": None if status is None else bool(status)}


def _looks_like_abs_path(text: str) -> bool:
    return len(text) > 2 and (re.match(r"^[A-Za-z]:[\\/]", text) is not None or text.startswith(("/", "\\\\")))


def portable_argv(argv: Sequence[str]) -> list[str]:
    """The command line with absolute paths (bare or as ``--opt=PATH``) replaced by portable labels."""
    out = []
    for arg in argv:
        if _looks_like_abs_path(arg):
            out.append(path_label(arg))
        elif arg.startswith("-") and "=" in arg and _looks_like_abs_path(arg.split("=", 1)[1]):
            opt, value = arg.split("=", 1)
            out.append(f"{opt}={path_label(value)}")
        else:
            out.append(arg)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# frozen anchor: build
# ----------------------------------------------------------------------------------------------------------------------
def _selection_key(seed: int, lang: str, doc_id: str) -> str:
    return sha256_bytes(f"{int(seed)}\0{lang}\0{doc_id}".encode("utf-8"))


def build_anchor(shard_manifest: Path, out_dir: Path, *, languages: Optional[Sequence[str]] = None,
                 chars_per_language: int = DEFAULT_CHARS_PER_LANGUAGE, max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
                 seed: int = DEFAULT_ANCHOR_SEED) -> dict[str, Any]:
    """Select the anchor slice from the shard set's pinned per-language held-out files and write it to ``out_dir``.

    Every held-out file must hash to the shard manifest's ``heldout_files_sha256``. Per language, documents with text of
    1..``max_doc_chars`` characters are ordered by ``sha256(seed, lang, sha1)`` (independent of file order) and taken until
    their text reaches ``chars_per_language`` characters. An existing anchor in ``out_dir`` is never overwritten: an
    identical rebuild returns it, a different one raises.
    """
    if chars_per_language < 1 or max_doc_chars < 1:
        raise ValueError("chars_per_language and max_doc_chars must be >= 1")
    shard_manifest = Path(shard_manifest)
    manifest = json.loads(shard_manifest.read_text(encoding="utf-8"))
    heldout = manifest.get("heldout_files") or {}
    heldout_sha = manifest.get("heldout_files_sha256") or {}
    available = list(manifest.get("languages") or [])
    langs = sorted(languages) if languages else sorted(available)
    if not langs:
        raise BaselineError(f"{shard_manifest}: no languages")
    unknown = [lang for lang in langs if lang not in available]
    if unknown:
        raise BaselineError(f"languages not in the shard manifest: {unknown}")
    if not str(manifest.get("document_format", "")).startswith(formats.FILE_SEP):
        raise BaselineError(f"{shard_manifest}: document_format {manifest.get('document_format')!r} is not the file_sep format")

    split_dir = split_generation_dir(shard_manifest.parent, manifest)
    shard_root = os.path.abspath(os.fspath(shard_manifest.parent))
    shard_root_pfx = shard_root if shard_root.endswith((os.sep, "/")) else (shard_root + os.sep)
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
    lines: list[str] = []
    doc_sources: list[dict[str, Any]] = []
    per_language: dict[str, Any] = {}
    for lang in langs:
        logical_name = f"heldout_{lang}.jsonl"
        fname = heldout.get(logical_name)
        if not fname:
            raise BaselineError(f"{shard_manifest}: no held-out file for {lang}")
        src = heldout_file_path(split_dir, manifest, logical_name)
        src_abs = os.path.abspath(os.fspath(src))
        if not src_abs.startswith(shard_root_pfx):
            raise ValueError(f"held-out file escapes shard root: {Path(src_abs).name}")
        st_src = os.lstat(src_abs)
        if (
            stat.S_ISLNK(st_src.st_mode)
            or (int(getattr(st_src, "st_file_attributes", 0) or 0) & reparse_flag)
            or not stat.S_ISREG(st_src.st_mode)
        ):
            raise ValueError(f"unsafe held-out file entry: {Path(src_abs).name}")
        src_path = Path(src_abs)
        want = heldout_sha.get(fname)
        got = sha256_file(src_path)
        if not want or got != want:
            raise BaselineError(f"{fname}: sha256 {got} does not match the shard manifest ({want})")
        candidates: list[tuple[str, int, dict[str, Any]]] = []
        too_long = 0
        empty = 0
        with src_path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row.get("text")
                if not isinstance(text, str) or not text:
                    empty += 1
                    continue
                if len(text) > max_doc_chars:
                    too_long += 1
                    continue
                doc_id = str(row.get("sha1") or sha256_bytes(text.encode("utf-8")))
                candidates.append((_selection_key(seed, lang, doc_id), index, row))
        candidates.sort(key=lambda c: (c[0], c[1]))
        chars = 0
        n_bytes = 0
        taken = 0
        unique_repos: set[str] = set()
        for _key, index, row in candidates:
            if chars >= chars_per_language:
                break
            path = row.get("path") or ""
            if not isinstance(path, str):
                raise BaselineError(f"{fname} line {index}: path is not a string")
            repo_key = repository_id(row.get("repo"))
            if repo_key is not None:
                unique_repos.add(repo_key)
            # the hashed row holds document content only, so the anchor id depends on content and order, never on
            # where a document sat in the held-out file; its location is kept in the manifest (doc_sources)
            doc = {"lang": lang, "path": path, "text": row["text"], "sha1": row.get("sha1"), "repo": row.get("repo"),
                   "license": row.get("license")}
            lines.append(json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            doc_sources.append({"lang": lang, "sha1": row.get("sha1"), "source_file": fname, "source_line": index})
            chars += len(row["text"])
            n_bytes += len(row["text"].encode("utf-8"))
            taken += 1
        if taken == 0:
            raise BaselineError(f"{lang}: no held-out document of 1..{max_doc_chars} characters")
        per_language[lang] = {"docs": taken, "chars": chars, "text_utf8_bytes": n_bytes, "candidates": len(candidates),
                              "skipped_too_long": too_long, "skipped_empty": empty, "source_file": fname,
                              "source_sha256": got, "unique_repos": len(unique_repos)}
    docs_text = "\n".join(lines) + "\n"
    docs_sha = sha256_bytes(docs_text.encode("utf-8"))
    anchor_manifest = {
        "schema": ANCHOR_SCHEMA,
        "anchor_id": docs_sha[:16],
        "docs_file": ANCHOR_DOCS,
        "docs_sha256": docs_sha,
        "n_docs": len(lines),
        "per_language": per_language,
        "doc_sources": doc_sources,
        "selection": {
            "rule": "per language: held-out docs with 1..max_doc_chars characters, ordered by "
                    "sha256(f'{seed}\\0{lang}\\0{sha1}'), taken until chars_per_language characters",
            "seed": int(seed), "chars_per_language": int(chars_per_language), "max_doc_chars": int(max_doc_chars),
            "languages": langs,
        },
        "source": {
            "shard_manifest_sha256": sha256_file(shard_manifest),
            "dataset": manifest.get("dataset"), "format": manifest.get("format"),
            "generation": manifest.get("generation"), "document_format": manifest.get("document_format"),
            "file_sep_token_id": manifest.get("file_sep_token_id"), "eos_token_id": manifest.get("eos_token_id"),
            "tokenizer_json_sha256": manifest.get("tokenizer_json_sha256"),
            "heldout_repo_list_sha256": manifest.get("heldout_repo_list_sha256"),
            "split_manifest_sha256": manifest.get("split_manifest_sha256"),
        },
    }
    anchor_manifest["training_overlap"] = anchor_overlap_basis(anchor_manifest["source"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / ANCHOR_MANIFEST
    # Commit point: exclusive creation of the manifest, so two concurrent builds can never both write (or mix) an anchor.
    try:
        fd = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    except FileExistsError:
        return _existing_anchor(out_dir, docs_sha)
    tmp_docs = out_dir / f"{ANCHOR_DOCS}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    try:
        tmp_docs.write_text(docs_text, encoding="utf-8", newline="\n")
        os.replace(tmp_docs, out_dir / ANCHOR_DOCS)
        payload = (json.dumps(anchor_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        written = 0
        while written < len(payload):
            written += os.write(fd, payload[written:])
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        manifest_path.unlink(missing_ok=True)  # we own the claimed manifest: release it so a retry can build
        tmp_docs.unlink(missing_ok=True)
        raise
    os.close(fd)
    return anchor_manifest


def _existing_anchor(out_dir: Path, docs_sha: str) -> dict[str, Any]:
    """An anchor directory that already has a manifest: identical content is returned, anything else refused."""
    try:
        old = json.loads((out_dir / ANCHOR_MANIFEST).read_text(encoding="utf-8"))
    except ValueError:
        raise BaselineError(f"{path_label(out_dir)} holds an incomplete anchor (another build is running or one was "
                            "interrupted); anchors are immutable: choose a new directory") from None
    if old.get("docs_sha256") != docs_sha:
        raise BaselineError(f"{path_label(out_dir)} already holds a different anchor ({old.get('docs_sha256')}); anchors "
                            "are immutable: choose a new directory")
    load_anchor(out_dir)  # the existing files must still verify
    return old


_SPLIT_FIELDS = ("generation", "heldout_repo_list_sha256", "split_manifest_sha256")


def anchor_overlap_basis(source: dict[str, Any]) -> dict[str, Any]:
    """What is known, from the shard manifest alone, about overlap between the anchor and training data."""
    split = bool(source.get("heldout_repo_list_sha256") and source.get("split_manifest_sha256"))
    return {
        "same_shard_set_train_split": ("disjoint by repo split" if split else
                                       "unverified (the shard manifest records no repository split)"),
        "other_training_sets": "unverified unless `run --training-manifest` names a shard manifest whose generation, "
                               "heldout_repo_list_sha256 and split_manifest_sha256 all match the anchor source",
        "basis": {k: source.get(k) for k in _SPLIT_FIELDS},
    }


def training_overlap(anchor: Anchor, training_manifest: Optional[Path]) -> dict[str, Any]:
    """Overlap status of the anchor against the checkpoint's training set, as far as manifests can show it.

    ``disjoint by repo split`` only when a training shard manifest is given and its generation, held-out repository list
    and split manifest hashes equal the anchor source's (the anchor's held-out repos were split out of that very set);
    ``unverified`` without one (e.g. a cloud ``pretrain_v4_fim`` checkpoint); ``mismatch`` when the hashes differ.
    """
    source = anchor.manifest["source"]
    basis = anchor.manifest.get("training_overlap") or anchor_overlap_basis(source)
    out: dict[str, Any] = {"anchor_basis": basis}
    if training_manifest is None:
        out.update(status="unverified", reason="no --training-manifest given: the checkpoint's training set is not checked "
                                               "against the anchor's held-out split")
        return out
    path = Path(training_manifest)
    tm = json.loads(path.read_text(encoding="utf-8"))
    fields = {k: {"anchor": source.get(k), "training": tm.get(k)} for k in _SPLIT_FIELDS}
    missing = [k for k, v in fields.items() if not v["anchor"] or not v["training"]]
    differ = [k for k, v in fields.items() if k not in missing and v["anchor"] != v["training"]]
    out["training_manifest"] = {"path": path_label(path), "sha256": sha256_file(path), "dataset": tm.get("dataset"),
                                "fields": fields}
    if differ:
        out.update(status="mismatch", reason=f"training manifest differs from the anchor source in {differ}: the anchor's "
                                             "held-out repositories may be in this training set")
    elif missing:
        out.update(status="unverified", reason=f"{missing} not recorded in the anchor source or the training manifest")
    else:
        out.update(status="disjoint by repo split", reason="the training manifest's generation and split hashes equal the "
                                                           "anchor source's")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# frozen anchor: load, pack, score
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Anchor:
    manifest: dict[str, Any]
    manifest_sha256: str
    docs: tuple[dict[str, Any], ...]


def load_anchor(anchor_dir: Path) -> Anchor:
    """Read an anchor and verify the documents file against the manifest's content hash (fails closed)."""
    anchor_dir = Path(anchor_dir)
    mpath = anchor_dir / ANCHOR_MANIFEST
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema") != ANCHOR_SCHEMA:
        raise BaselineError(f"{mpath}: not an {ANCHOR_SCHEMA} manifest")
    docs_path = anchor_dir / manifest["docs_file"]
    got = sha256_file(docs_path)
    if got != manifest["docs_sha256"]:
        raise BaselineError(f"{docs_path}: sha256 {got} differs from the anchor manifest ({manifest['docs_sha256']})")
    docs = tuple(_read_jsonl(docs_path))
    if len(docs) != int(manifest["n_docs"]):
        raise BaselineError(f"{docs_path}: {len(docs)} documents, manifest says {manifest['n_docs']}")
    return Anchor(manifest, sha256_file(mpath), docs)


def require_file_sep_framing(tok: Any, doc_start: Optional[tuple[Optional[int], str]]) -> tuple[int, str]:
    """The trained framing: a ``<|file_sep|>`` id opener. Anything else is refused (prompts would be out of regime)."""
    if doc_start is None or doc_start[0] is None or not str(doc_start[1]).startswith("file_sep"):
        raise BaselineError(f"checkpoint document opener {doc_start!r} is not the <|file_sep|> id framing of the shards")
    if tok.get_vocab().get(formats.FILE_SEP) != int(doc_start[0]):
        raise BaselineError(f"document opener id {doc_start[0]} is not the tokenizer's {formats.FILE_SEP} id")
    if tok.convert_tokens_to_ids(formats.EOS) != formats.EOS_ID:
        raise BaselineError(f"tokenizer {formats.EOS} id is not {formats.EOS_ID}")
    return int(doc_start[0]), str(doc_start[1])


def encode_anchor_documents(tok: Any, docs: Sequence[dict[str, Any]], doc_start: tuple[int, str]) -> list[list[int]]:
    """``[<|file_sep|>] + literal(path \\n text) + [<eos>]`` per document: the shard builder's ``encode_documents``."""
    bodies = [document_prompt_body(d["text"], doc_start, path=d.get("path") or "") for d in docs]
    ids = encode_literal_batch(tok, bodies)
    return [[int(doc_start[0])] + [int(t) for t in row] + [formats.EOS_ID] for row in ids]


def pack_anchor(tok: Any, anchor: Anchor, doc_start: tuple[int, str], *, seq_len: int,
                languages: Optional[Sequence[str]] = None, max_rows_per_language: Optional[int] = None) -> dict[str, Any]:
    """Per language: the token stream of its documents (anchor order) cut into rows of exactly ``seq_len`` tokens.

    Rows never pad; the trailing partial row is dropped and reported (``tail_tokens_dropped``), as the trainer's
    ``load_val_tokens`` drops the remainder of ``val.bin``. ``max_rows_per_language`` keeps a prefix of the rows (the
    quick preset), so a quick result is always a subset of the full one.
    """
    import torch

    if seq_len < 2:
        raise ValueError("seq_len must be >= 2")
    want = list(languages) if languages else list(anchor.manifest["selection"]["languages"])
    missing = [lang for lang in want if lang not in anchor.manifest["per_language"]]
    if missing:
        raise BaselineError(f"languages not in the anchor: {missing}")
    packed: dict[str, Any] = {}
    for lang in want:
        docs = [d for d in anchor.docs if d["lang"] == lang]
        stream: list[int] = []
        for ids in encode_anchor_documents(tok, docs, doc_start):
            stream.extend(ids)
        n_rows = len(stream) // seq_len
        tail = len(stream) - n_rows * seq_len
        all_rows = torch.tensor(stream[: n_rows * seq_len], dtype=torch.long).view(n_rows, seq_len)
        rows = all_rows if max_rows_per_language is None else all_rows[: int(max_rows_per_language)]
        packed[lang] = {
            "rows": rows.contiguous(),
            "docs": len(docs),
            "stream_tokens": len(stream),
            "rows_available": n_rows,
            "rows_used": int(rows.shape[0]),
            "tail_tokens_dropped": tail,
            "token_sha256": rows_sha256(rows),
        }
    return packed


def rows_sha256(rows: Any) -> str:
    """sha256 over the row shape (``n_rows x seq_len``) and the little-endian int32 token ids, so the same token stream
    cut at another ``seq_len`` (or a different row count) never shares a hash."""
    n_rows, seq_len = (int(d) for d in rows.shape)
    header = f"orrery-anchor-rows-v2\0shape={n_rows}x{seq_len}\0seq_len={seq_len}\0".encode("ascii")
    return sha256_bytes(header + rows.numpy().astype("<i4").tobytes())


def numeric_mode(model: Any, device: Any, intra_doc: Optional[dict[str, Any]]) -> dict[str, Any]:
    import torch

    params = {str(p.dtype).replace("torch.", "") for p in model.parameters()}
    bf16_cpu = device.type == "cpu" and "bfloat16" in params
    return {
        "device_type": device.type,
        "param_dtypes": sorted(params),
        "autocast": "bfloat16" if (device.type == "cuda" or bf16_cpu) else "none",
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_threads": int(torch.get_num_threads()),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "intra_doc_backend": intra_doc,
        "attn_implementation": getattr(getattr(model, "config", None), "_attn_implementation", None),
    }


def score_anchor_once(model: Any, packed: dict[str, Any], device: Any, *, batch_size: int, byte_table: Any) -> dict[str, Any]:
    """Score every packed language with ``train_lm.evaluate_val`` (one call per batch, so per-batch NLL is kept)."""
    from orrery import train_lm as T

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    started = time.perf_counter()
    per_language: dict[str, Any] = {}
    doc_mask_flags = set()
    for lang, info in packed.items():
        rows = info["rows"]
        if int(rows.shape[0]) == 0:
            per_language[lang] = {"status": "too_short", "rows": 0, "stream_tokens": info["stream_tokens"],
                                  "tail_tokens_dropped": info["tail_tokens_dropped"]}
            continue
        batch_nll: list[float] = []
        tokens = 0
        n_bytes = 0
        for batch in rows.split(int(batch_size), dim=0):
            res = T.evaluate_val(model, [batch.contiguous()], device, with_raw=True, byte_table=byte_table)
            if "_raw_val_nll" not in res:
                raise BaselineError("evaluate_val returned no raw NLL (byte table missing)")
            nll = float(res["_raw_val_nll"])
            if not math.isfinite(nll):
                raise BaselineError(f"{lang}: non-finite anchor NLL")
            batch_nll.append(nll)
            tokens += int(res["val_tokens"])
            n_bytes += int(res["val_bytes"])
            doc_mask_flags.add(bool(res["val_packed_doc_mask"]))
        nll_sum = math.fsum(batch_nll)
        per_language[lang] = {
            "status": "ok", "rows": int(rows.shape[0]), "scored_tokens": tokens, "scored_bytes": n_bytes,
            "nll_nats": nll_sum, "mean_ce_nats": nll_sum / tokens, "bpb": bits_per_byte(nll_sum, n_bytes),
            "batch_nll_nats": batch_nll,
        }
    ok = [v for v in per_language.values() if v["status"] == "ok"]
    if not ok:
        raise BaselineError("no anchor language has a full row")
    total_nll = math.fsum(v["nll_nats"] for v in ok)
    total_tokens = sum(v["scored_tokens"] for v in ok)
    total_bytes = sum(v["scored_bytes"] for v in ok)
    seconds = time.perf_counter() - started
    return {
        "per_language": per_language,
        "total": {"nll_nats": total_nll, "scored_tokens": total_tokens, "scored_bytes": total_bytes,
                  "mean_ce_nats": total_nll / total_tokens, "bpb": bits_per_byte(total_nll, total_bytes),
                  "macro_bpb": statistics.fmean(v["bpb"] for v in ok), "languages_scored": len(ok)},
        "packed_doc_mask": sorted(doc_mask_flags),
        "seconds": seconds,
        "input_tokens_per_second": sum(v["rows"] for v in ok) * int(next(iter(packed.values()))["rows"].shape[1]) / max(seconds, 1e-9),
    }


def replay_summary(passes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Equal-artifact variability over N scoring passes of one checkpoint on one slice."""
    bpbs = [p["total"]["bpb"] for p in passes]
    nlls = [p["total"]["nll_nats"] for p in passes]
    langs = sorted(passes[0]["per_language"])
    per_lang_identical = all(
        all(p["per_language"][lang].get("nll_nats") == passes[0]["per_language"][lang].get("nll_nats") for p in passes)
        for lang in langs)
    return {
        "n": len(passes),
        "bpb": bpbs,
        "nll_nats": nlls,
        "bpb_mean": statistics.fmean(bpbs),
        "bpb_std": statistics.stdev(bpbs) if len(bpbs) >= 2 else None,
        "bpb_range": max(bpbs) - min(bpbs),
        "bitwise_identical_total_nll": all(n == nlls[0] for n in nlls),
        "bitwise_identical_per_language_nll": per_lang_identical,
        "seconds": [p["seconds"] for p in passes],
    }


# ----------------------------------------------------------------------------------------------------------------------
# suites
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Problem:
    """One frozen problem. Callables are pure string functions of the model completion."""

    suite: str
    pid: str
    exec_lang: str
    prompt: str                       # text after the document header; the model continues it
    path: str                         # file path written in the <|file_sep|> header
    stops: tuple[str, ...]
    skip_leading_newlines: bool       # stop strings are searched after the completion's leading newlines
    prompt_transform: str
    assemble: Callable[[str], str]    # completion -> full program (prompt + truncated completion + tests)
    used_completion: Callable[[str], str]  # completion -> the part that enters the program
    canonical_program: Optional[str]
    canonical_via: Optional[str]      # "assemble" (the model-output path) | "raw: <why the reference is not a completion>"
    negative_program: str
    parse_mode: str                   # "python" (ast, in-process, no execution) | "compile" | "none"
    candidate_source: Optional[Callable[[str], str]]
    gold: Optional[tuple[str, str]]   # (context, reference completion) for gold-span BPB


def _e1():
    import run_e1_harness as H

    return H


def humaneval_plus_problems(rows: Sequence[dict[str, Any]], suite: str = "humaneval_plus") -> list[Problem]:
    H = _e1()
    out = []
    for row in rows:
        ep = str(row["entry_point"])
        task = {"id": str(row["task_id"]), "benchmark": "humaneval", "prompt": str(row["prompt"]), "entry_point": ep}
        tests = str(row["test"]).rstrip() + f"\n\ncheck({ep})\n"

        def candidate(c: str, task: dict = task) -> str:
            return H.assemble_candidate_source(task, c, strip_prompt_tail=True)

        def assemble(c: str, candidate: Callable = candidate, tests: str = tests) -> str:
            return candidate(c) + "\n\n" + tests

        prompt = H.generation_prompt(task, True)
        # The reference as the model would have to emit it: the text after the (stripped) generation prompt.
        reference = (str(row["prompt"]) + str(row["canonical_solution"]))[len(prompt):]
        out.append(Problem(
            suite=suite, pid=task["id"], exec_lang="py", prompt=prompt,
            path=f"{task['id'].replace('/', '_')}.py", stops=tuple(H.STOP_MARKERS), skip_leading_newlines=True,
            prompt_transform="E1 humaneval: prompt.rstrip(); candidate = E1 assemble_candidate_source(strip_prompt_tail)",
            assemble=assemble,
            used_completion=lambda c: H._truncate_at_stop_markers(c.replace("\r\n", "\n"), skip_leading_newlines=True),
            canonical_program=assemble(reference), canonical_via="assemble",
            negative_program=assemble("\n    return None\n"),
            parse_mode="python", candidate_source=candidate,
            gold=(str(row["prompt"]), str(row["canonical_solution"]))))
    return out


def _completion_shaped(code: str, entry_point: str) -> Optional[str]:
    """None when the MBPP reference is exactly one top-level ``def <entry_point>`` (a model can emit it after the prompt's
    signature, and the E1 assembly keeps it whole); otherwise why it is not (preamble, helpers, top-level statements)."""
    try:
        body = ast.parse(code).body
    except SyntaxError as exc:
        return f"reference does not parse ({exc.msg})"
    if len(body) == 1 and isinstance(body[0], ast.FunctionDef) and body[0].name == entry_point:
        return None
    return (f"reference has {len(body)} top-level statements besides/instead of a single def {entry_point}: the E1 stop "
            "markers would cut it, so a model cannot emit it as one completion")


def mbpp_plus_problems(rows: Sequence[dict[str, Any]], suite: str = "mbpp_plus") -> list[Problem]:
    H = _e1()
    out = []
    for row in rows:
        prompt, header, ep = H._build_mbpp_prompt(row)
        pid = f"Mbpp/{row['task_id']}"
        task = {"id": pid, "benchmark": "mbpp_sanitized", "prompt": prompt, "header_prefix": header, "entry_point": ep}
        imports = "\n".join(str(x).strip() for x in (row.get("test_imports") or []) if str(x).strip())
        tests = (imports + "\n\n" if imports else "") + str(row["test"]).rstrip() + "\n"

        def candidate(c: str, task: dict = task) -> str:
            return H.assemble_candidate_source(task, c, strip_prompt_tail=True)

        def assemble(c: str, candidate: Callable = candidate, tests: str = tests) -> str:
            return candidate(c) + "\n\n" + tests

        code = str(row["code"]).strip("\n")
        not_shaped = _completion_shaped(code, ep)
        out.append(Problem(
            suite=suite, pid=pid, exec_lang="py", prompt=H.generation_prompt(task, True),
            path=f"Mbpp_{row['task_id']}.py", stops=tuple(H.STOP_MARKERS), skip_leading_newlines=True,
            prompt_transform="E1 mbpp: '# Task:' header + tested signatures, .rstrip(); candidate = E1 assemble_candidate_source",
            assemble=assemble,
            used_completion=lambda c: H._truncate_at_stop_markers(c.replace("\r\n", "\n"), skip_leading_newlines=True),
            canonical_program=assemble(code) if not_shaped is None else header + code + "\n\n" + tests,
            canonical_via="assemble" if not_shaped is None else f"raw: {not_shaped}",
            negative_program=assemble(f"def {ep}(*args, **kwargs):\n    return None\n"),
            parse_mode="python", candidate_source=candidate, gold=(header, str(row["code"]))))
    return out


def multilang_problems(rows: Sequence[dict[str, Any]], suite: str, exec_lang: str, *, has_canonical: bool) -> list[Problem]:
    out = []
    for row in rows:
        if not isinstance(row.get("tests"), str) or not row["tests"].strip():
            raise BaselineError(f"{suite}/{row.get('name')}: no trusted test harness")
        stops = tuple(row.get("stop_tokens") or [])
        canonical = RM.assemble_program(row, str(row["canonical"])) if has_canonical else None
        out.append(Problem(
            suite=suite, pid=str(row["name"]), exec_lang=exec_lang, prompt=str(row["prompt"]),
            path=f"{row['name']}.{exec_lang}", stops=stops, skip_leading_newlines=False,
            prompt_transform="run_multilang_eval: prompt verbatim; program = prompt + completion cut at first stop + '\\n' + tests",
            assemble=lambda c, row=row: RM.assemble_program(row, c),
            used_completion=lambda c, stops=stops: RM.truncate_at_stop(c.replace("\r\n", "\n"), stops),
            canonical_program=canonical, canonical_via="assemble" if has_canonical else None,
            negative_program=RM.assemble_program(row, _NEGATIVE_BODY[exec_lang]),
            parse_mode="compile" if exec_lang in ("cpp", "cs") else "none", candidate_source=None,
            gold=(str(row["prompt"]), str(row["canonical"])) if has_canonical else None))
    return out


def resolve_suite_dataset(name: str, *, evalsets_root: Optional[Path], public_manifest: Path,
                          registry_path: Path = REGISTRY_PATH) -> tuple[Path, dict[str, Any]]:
    """The suite's file and its provenance; refuses a file that is not in the frozen registry or fails the freeze check."""
    spec = SUITES[name]
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    entry_id = f"{spec['root']}:{spec['rel']}"
    entry = next((e for e in registry.get("entries", []) if e.get("id") == entry_id), None)
    if entry is None:
        raise BaselineError(f"{entry_id} is not in the frozen eval registry")
    if spec["root"] == "repo":
        path = REPO_ROOT / spec["rel"]
        if not path.is_file():
            raise BaselineError(f"{entry_id}: {path_label(path)} is missing")
        lf = sha256_lf(path)
        pinned = REPO_SUITE_SHA256_LF[name]
        if lf != pinned:
            raise BaselineError(f"{entry_id}: freeze check failed: LF-normalised sha256 {lf} differs from the pinned "
                                f"{pinned} (update REPO_SUITE_SHA256_LF in the same change as a deliberate suite edit)")
        return path, {"registry_id": entry_id, "sha256": sha256_file(path), "sha256_lf": lf,
                      "verified": "repo file pinned by its LF-normalised sha256 (REPO_SUITE_SHA256_LF)",
                      "path": path_label(path)}
    try:
        path, digest = DECON.check_public_eval_file(entry_id, registry_path=Path(registry_path), root_dir=evalsets_root,
                                                    public_manifest=Path(public_manifest))
    except DECON.EvalFreezeError as exc:
        raise BaselineError(f"{entry_id}: freeze check failed: {exc}"
                            + ("" if evalsets_root is not None else " (or pass --evalsets-root)")) from None
    committed = json.loads(Path(public_manifest).read_text(encoding="utf-8"))["sets"][spec["set"]]
    return path, {"registry_id": entry_id, "sha256": digest, "path": path_label(path),
                  "verified": "committed public_eval_manifest.json + export root manifest.json",
                  "hf_dataset": committed.get("hf_dataset"), "revision": committed.get("revision"),
                  "license": committed.get("license")}


def load_suite(name: str, path: Path, *, limit: Optional[int]) -> list[Problem]:
    """Problems of one suite in dataset order; ``limit`` keeps the first N (the quick subset)."""
    spec = SUITES[name]
    rows = _read_jsonl(path)
    if spec.get("filter_language"):
        rows = [r for r in rows if r.get("language") == spec["filter_language"] and str(r.get("name", "")).startswith("HumanEval_")]
    if limit is not None:
        rows = rows[: int(limit)]
    if name == "humaneval_plus":
        problems = humaneval_plus_problems(rows)
    elif name == "mbpp_plus":
        problems = mbpp_plus_problems(rows)
    else:
        problems = multilang_problems(rows, name, spec["exec_lang"], has_canonical=spec["root"] == "repo")
    if not problems:
        raise BaselineError(f"suite {name} is empty")
    return problems


# ----------------------------------------------------------------------------------------------------------------------
# generation
# ----------------------------------------------------------------------------------------------------------------------
def strict_generation_budget(window: int, prompt_len: int, requested: int) -> tuple[int, int]:
    """``(budget, remaining)``: the budget is ``run_e1_harness.plan_new_tokens`` (``min(requested, window - prompt_len)``,
    0 = over window); ``remaining`` is reported next to it."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    return _e1().plan_new_tokens(int(window), int(prompt_len), int(requested)), int(window) - int(prompt_len)


def repetition_stats(ids: Sequence[int], text: str) -> dict[str, Any]:
    """Repeated-4-gram share of the generated ids and duplicate share of its non-blank lines."""
    grams = [tuple(ids[i:i + REP_N]) for i in range(len(ids) - REP_N + 1)]
    rep = (1.0 - len(set(grams)) / len(grams)) if grams else None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    dup = (1.0 - len(set(lines)) / len(lines)) if len(lines) >= 2 else None
    flagged = bool(rep is not None and len(ids) >= REP_MIN_TOKENS and rep >= REP_FLAG)
    return {"rep4": rep, "dup_line_ratio": dup, "repetitive": flagged}


def _stop_criteria(tok: Any, prompt_len: int, stops: Sequence[str], skip_leading_newlines: bool):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    active = [s for s in stops if s]

    class StopOnStrings(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = False
            if active and input_ids.shape[1] > prompt_len:
                text = tok.decode(input_ids[0, prompt_len:].tolist(), skip_special_tokens=False)
                start = (len(text) - len(text.lstrip("\n"))) if skip_leading_newlines else 0
                done = any(text.find(s, start) >= 0 for s in active)
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([StopOnStrings()])


# Pure greedy decoding: every knob that could change the argmax path is set explicitly (transformers fills only unset
# (None) fields from the model's generation_config, and ``use_clean_generation_config`` replaces that too).
GENERATION_SETTINGS: dict[str, Any] = {
    "do_sample": False, "num_beams": 1, "num_return_sequences": 1, "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0, "encoder_no_repeat_ngram_size": 0, "min_length": 0, "length_penalty": 1.0,
    "use_cache": True,
}


def use_clean_generation_config(model: Any) -> dict[str, Any]:
    """Replace the model's generation defaults (the checkpoint's ``generation_config.json``: penalties, min lengths, bad
    words, suppressed tokens, ...) with ``GENERATION_SETTINGS``; returns what was replaced (non-default fields)."""
    from transformers import GenerationConfig

    current = getattr(model, "generation_config", None)
    replaced = current.to_diff_dict() if current is not None else {}
    replaced.pop("transformers_version", None)
    model.generation_config = GenerationConfig(**GENERATION_SETTINGS)
    return replaced


def has_clean_generation_config(model: Any) -> bool:
    """True when the model's generation defaults are exactly ``GENERATION_SETTINGS`` (what ``use_clean_generation_config``
    installs); transformers fills unset fields of the per-call config from them."""
    from transformers import GenerationConfig

    current = getattr(model, "generation_config", None)
    if current is None:
        return False
    want = GenerationConfig(**GENERATION_SETTINGS).to_diff_dict()
    got = current.to_diff_dict()
    for d in (want, got):
        d.pop("transformers_version", None)
    return got == want


def generation_stop_ids(tok: Any) -> list[int]:
    """``<eos>`` ends a document; a ``<|file_sep|>`` would open the next one: both end a completion."""
    sep = tok.get_vocab().get(formats.FILE_SEP)
    return [formats.EOS_ID] + ([int(sep)] if sep is not None else [])


def generation_config_for(budget: int, stop_ids: Sequence[int], pad_id: int) -> Any:
    from transformers import GenerationConfig

    return GenerationConfig(**GENERATION_SETTINGS, max_new_tokens=int(budget), eos_token_id=[int(t) for t in stop_ids],
                            pad_token_id=int(pad_id))


def greedy_complete(model: Any, tok: Any, prompt_ids: Sequence[int], *, device: Any, window: int, max_new_tokens: int,
                    stops: Sequence[str], skip_leading_newlines: bool) -> dict[str, Any]:
    """One greedy completion under the strict budget. ``ended_by``: eos | file_sep | stop_string | length | window.

    Decoding uses an explicit ``GenerationConfig`` (``GENERATION_SETTINGS``). The model's own generation defaults must be
    the clean ones ``load_checkpoint`` installs (``use_clean_generation_config``); anything else is refused, so a
    checkpoint's ``generation_config.json`` cannot alter the greedy path."""
    import torch

    plen = len(prompt_ids)
    budget, remaining = strict_generation_budget(window, plen, max_new_tokens)
    base = {"prompt_len": plen, "budget": budget, "remaining": remaining, "requested": int(max_new_tokens)}
    if budget <= 0:
        return {**base, "status": RM.STATUS_OVER_WINDOW, "new_ids": [], "text": "", "raw_text": "", "ended_by": RM.STATUS_OVER_WINDOW,
                "seconds": 0.0}
    eos = formats.EOS_ID
    sep = tok.get_vocab().get(formats.FILE_SEP)
    stop_ids = generation_stop_ids(tok)
    if not has_clean_generation_config(model):
        raise BaselineError("model.generation_config is not the clean greedy config (load the model with load_checkpoint, "
                            "which replaces the checkpoint's generation defaults)")
    gen_config = generation_config_for(budget, stop_ids, tok.pad_token_id if tok.pad_token_id is not None else eos)
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    started = time.perf_counter()
    with torch.no_grad():
        seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=gen_config,
                             stopping_criteria=_stop_criteria(tok, plen, stops, skip_leading_newlines))
    seconds = time.perf_counter() - started
    new = [int(t) for t in seq[0, plen:].tolist()]
    raw = tok.decode(new, skip_special_tokens=False)
    start = (len(raw) - len(raw.lstrip("\n"))) if skip_leading_newlines else 0
    if new and new[-1] == eos:
        ended_by = "eos"
    elif new and sep is not None and new[-1] == int(sep):
        ended_by = "file_sep"
    elif any(s and raw.find(s, start) >= 0 for s in stops):
        ended_by = "stop_string"
    elif len(new) >= budget:
        ended_by = "window" if budget < int(max_new_tokens) else "length"
    else:
        ended_by = "unknown"
    return {**base, "status": "generated", "new_ids": new, "text": tok.decode(new, skip_special_tokens=True),
            "raw_text": raw, "ended_by": ended_by, "seconds": seconds}


def python_parses(source: str) -> bool:
    """``ast.parse`` only: the candidate is parsed in-process and never executed here."""
    try:
        ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return True


# ----------------------------------------------------------------------------------------------------------------------
# execution: controls and model samples
# ----------------------------------------------------------------------------------------------------------------------
_ISOLATION_ENV = "ORRERY_EXEC_ISOLATION"
_EXEC_ENV_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class ExecSettings:
    """Immutable execution settings; shared read-only with the executor worker threads."""

    allow_unsandboxed_exec: bool
    isolation: Optional[str]
    timeout: float
    compile_timeout: float
    workers: int
    execution_environment: Optional[str] = None  # a label for where native execution happens (e.g. disposable-gcp-vm)

    def backend(self) -> str:
        containment = "job-object" if os.name == "nt" else "rlimit + process-group"
        return f"isolation:{self.isolation}" if self.isolation else (
            f"native-unsandboxed ({containment} containment only, {platform.system() or os.name})"
            if self.allow_unsandboxed_exec else "none")

    def record(self) -> dict[str, Any]:
        return {"execution_backend": self.backend(), "isolation": self.isolation,
                "allow_unsandboxed_exec": self.allow_unsandboxed_exec,
                "execution_environment": self.execution_environment or "unlabelled",
                "timeout": self.timeout, "compile_timeout": self.compile_timeout, "workers": self.workers}


@contextlib.contextmanager
def isolation_scope(settings: ExecSettings):
    """Select ``settings.isolation`` for the executors for the duration of the block, then restore the caller's value.

    ``executors``/``execution_guard`` read the backend only from ``ORRERY_EXEC_ISOLATION`` (no parameter exists), so this
    is the one place the variable is touched; it is entered on the main thread around a whole batch (the worker threads
    only read it) and is a no-op when the variable already holds the selection.
    """
    previous = os.environ.get(_ISOLATION_ENV)
    if previous == settings.isolation:
        yield
        return
    if settings.isolation is None:
        os.environ.pop(_ISOLATION_ENV, None)
    else:
        os.environ[_ISOLATION_ENV] = settings.isolation
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_ISOLATION_ENV, None)
        else:
            os.environ[_ISOLATION_ENV] = previous


def toolchain(exec_lang: str, settings: ExecSettings) -> Any:
    with isolation_scope(settings):
        return RM.ex.execution_toolchains(allow_unsandboxed_exec=settings.allow_unsandboxed_exec)[exec_lang]


def _run_programs(items: Sequence[tuple[str, str]], settings: ExecSettings, *, trusted: bool) -> list[Any]:
    """Run ``(exec_lang, program)`` pairs; results in input order (``run_multilang_eval.run_sample`` semantics)."""
    def run(item: tuple[str, str]) -> Any:
        lang, program = item
        return RM.run_sample(lang, program, tool_timeout=settings.timeout, compile_timeout=settings.compile_timeout,
                             allow_unsandboxed_exec=settings.allow_unsandboxed_exec, trusted_input=trusted)

    with isolation_scope(settings), ThreadPoolExecutor(max_workers=max(1, int(settings.workers))) as pool:
        return list(pool.map(run, items))


# A negative control is "caught" only by a real model-style failure. A timeout, an infrastructure error or a skipped
# toolchain says nothing about whether the tests reject a wrong answer, so it never counts as caught.
_NEGATIVE_CAUGHT = ("fail", "compile_error")


def run_controls(problems_by_suite: dict[str, list[Problem]], settings: ExecSettings) -> dict[str, Any]:
    """Per suite (repo-authored, trusted input): every reference must pass and every deliberate wrong answer must fail.

    ``result``: ``passed`` (references ran and passed, every negative caught), ``partial`` (no references in the dataset,
    every negative caught: MultiPL-E), ``failed`` (a reference failed, a negative passed, or a negative ended in a
    status that proves nothing: timeout / infra_error / skipped_toolchain). Python references go through the same
    assembly as model output when the reference is a completion (``canonical_via``).
    """
    out: dict[str, Any] = {}
    for suite, problems in problems_by_suite.items():
        lang = problems[0].exec_lang
        tool = toolchain(lang, settings)
        if not tool.available:
            out[suite] = {"status": "UNMEASURED", "result": "not run", "ok": False, "reason": tool.version,
                          **settings.record()}
            continue
        canon = [p for p in problems if p.canonical_program is not None]
        results = _run_programs([(p.exec_lang, p.canonical_program) for p in canon]
                                + [(p.exec_lang, p.negative_program) for p in problems], settings, trusted=True)
        canon_res, neg_res = results[: len(canon)], results[len(canon):]
        failed = [{"id": p.pid, "status": r.status, "via": p.canonical_via,
                   "stderr_tail": redacted_tail(r.stderr_tail, 300)}
                  for p, r in zip(canon, canon_res, strict=True) if not r.passed]
        via: dict[str, int] = {}
        for p in canon:
            key = "assemble" if p.canonical_via == "assemble" else "raw"
            via[key] = via.get(key, 0) + 1
        survivors = [p.pid for p, r in zip(problems, neg_res, strict=True) if r.passed]
        inconclusive = [{"id": p.pid, "status": r.status} for p, r in zip(problems, neg_res, strict=True)
                        if not r.passed and r.status not in _NEGATIVE_CAUGHT]
        caught = len(problems) - len(survivors) - len(inconclusive)
        neg_status: dict[str, int] = {}
        for r in neg_res:
            neg_status[r.status] = neg_status.get(r.status, 0) + 1
        infra = sum(1 for r in results if r.status == RM.ex.STATUS_INFRA_ERROR)
        if failed or survivors or inconclusive:
            result = "failed"
        elif canon:
            result = "passed"
        else:
            result = "partial"
        entry: dict[str, Any] = {
            "status": "ok", "result": result, "ok": result == "passed", "toolchain": tool.version, **settings.record(),
            "canonical": ({"available": False, "reason": "the dataset has no reference solutions (MultiPL-E)"} if not canon
                          else {"available": True, "n": len(canon), "passed": len(canon) - len(failed), "failed": failed,
                                "via": via}),
            "negative": {"n": len(problems), "caught": caught, "counted_as_caught": list(_NEGATIVE_CAUGHT),
                         "survivors": survivors, "inconclusive": inconclusive, "statuses": neg_status,
                         "wrong_answer": "deliberate wrong body (see _NEGATIVE_BODY / 'return None' for Python)"},
            "infra_errors": infra,
        }
        out[suite] = entry
    return out


def pass1_validity(entry: dict[str, Any], controls: dict[str, Any], suite: str,
                   parts: Sequence[str]) -> tuple[str, bool, str]:
    """``(controls result, valid, reason)`` for a measured suite: its controls must have passed, and no model sample may
    have ended in ``infra_error`` or ``skipped_toolchain`` (those are failures of the harness, not of the model, so the
    pass rate would understate the model by an unknown amount)."""
    result, valid, reason = suite_validity(controls, suite, parts)
    if entry.get("status") != "ok":
        return result, False, f"suite {entry.get('status')}"
    if entry.get("infra_errors"):
        return result, False, f"{entry['infra_errors']} sample(s) ended in infra_error"
    if entry.get("toolchain_skipped"):
        return result, False, f"{entry['toolchain_skipped']} sample(s) skipped for a missing toolchain"
    return result, valid, reason


def suite_validity(controls: dict[str, Any], suite: str, parts: Sequence[str]) -> tuple[str, bool, str]:
    """``(controls result, valid, reason)`` for one pass@1 suite: valid only when its controls ran and passed."""
    if "controls" not in parts:
        return "not run", False, "controls part not run"
    c = controls.get(suite)
    if c is None:
        return "not run", False, "no controls for this suite"
    result = c.get("result", "not run")
    if result == "passed":
        return result, True, "references passed and every negative control was caught"
    if result == "partial":
        return result, False, ("negative controls only (no reference solutions): the tests reject wrong answers, but "
                               "no reference proves the harness can pass")
    if result == "failed":
        return result, False, "controls failed (see controls: a reference failed or a negative was not caught)"
    return result, False, f"controls {result}: {c.get('reason')}"


def evaluate_suite(model: Any, tok: Any, problems: Sequence[Problem], *, device: Any, doc_start: tuple[int, str],
                   window: int, max_new_tokens: int, settings: ExecSettings, sink: list[dict[str, Any]],
                   progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Greedy pass@1 of one suite. The denominator is every selected problem."""
    H = _e1()
    suite = problems[0].suite
    lang = problems[0].exec_lang
    tool = toolchain(lang, settings)
    entry: dict[str, Any] = {"suite": suite, "language": SUITES.get(suite, {}).get("language", lang),
                             "exec_language": lang, "problems_selected": len(problems), "toolchain": tool.version,
                             **settings.record()}
    if not tool.available:
        entry.update(status="UNMEASURED", reason=tool.version)
        return entry
    gens: list[dict[str, Any]] = []
    started = time.perf_counter()
    for i, p in enumerate(problems):
        ids = encode_document_prompt(tok, p.prompt, doc_start, path=p.path)
        g = greedy_complete(model, tok, ids, device=device, window=window, max_new_tokens=max_new_tokens,
                            stops=p.stops, skip_leading_newlines=p.skip_leading_newlines)
        g["prompt_ids"] = ids
        gens.append(g)
        elapsed = time.perf_counter() - started
        progress(f"  {suite} {i + 1}/{len(problems)} {p.pid}: {g['ended_by']} {len(g['new_ids'])} tok "
                 f"{g['seconds']:.1f}s (eta {elapsed / (i + 1) * (len(problems) - i - 1) / 60:.1f} min)")
    gen_seconds = time.perf_counter() - started
    to_run = [(i, p.exec_lang, p.assemble(g["text"])) for i, (p, g) in enumerate(zip(problems, gens, strict=True))
              if g["status"] == "generated"]
    exec_started = time.perf_counter()
    results = _run_programs([(lang_, prog) for _, lang_, prog in to_run], settings, trusted=False)
    exec_seconds = time.perf_counter() - exec_started
    by_index = {i: r for (i, _, _), r in zip(to_run, results, strict=True)}
    counts: dict[str, int] = {}
    ended: dict[str, int] = {}
    passed = parse_ok = parse_n = compile_ok = compile_n = compile_unknown = compile_timeouts = rep_flag = immediate_eos = 0
    rep_values: list[float] = []
    for i, (p, g) in enumerate(zip(problems, gens, strict=True)):
        res = by_index.get(i)
        status = res.status if res is not None else RM.STATUS_OVER_WINDOW
        counts[status] = counts.get(status, 0) + 1
        ended[g["ended_by"]] = ended.get(g["ended_by"], 0) + 1
        passed += int(bool(res is not None and res.passed))
        row: dict[str, Any] = {
            "suite": p.suite, "id": p.pid, "path": p.path, "prompt_ids": g["prompt_ids"],
            "prompt_sha256": sha256_bytes(p.prompt.encode("utf-8")), "prompt_len": g["prompt_len"],
            "budget": g["budget"], "remaining": g["remaining"], "requested": g["requested"], "ended_by": g["ended_by"],
            "new_ids": g["new_ids"], "raw_text": g["raw_text"], "completion": g["text"], "status": status,
            "gen_seconds": round(g["seconds"], 3)}
        if g["status"] == "generated":
            used = p.used_completion(g["text"])
            program = p.assemble(g["text"])
            rep = repetition_stats(g["new_ids"], g["text"])
            rep_flag += int(rep["repetitive"])
            if rep["rep4"] is not None:
                rep_values.append(rep["rep4"])
            immediate_eos += int(g["ended_by"] == "eos" and len(g["new_ids"]) == 1)
            stderr_tail = redacted_tail(res.stderr_tail, 400)
            row.update(completion_used=used, program_sha256=sha256_bytes(program.encode("utf-8")), **rep,
                       exec_seconds=round(res.seconds, 3), stderr_tail=stderr_tail)
            if stderr_tail == REDACTED_DIAGNOSTIC:
                row["redacted_fields"] = ["stderr_tail"]
            if p.parse_mode == "python" and p.candidate_source is not None:
                ok = python_parses(p.candidate_source(g["text"]))
                parse_n += 1
                parse_ok += int(ok)
                row["parse_ok"] = ok
            elif p.parse_mode == "compile":
                compiled = compile_outcome(res)
                row["compile_ok"] = compiled
                if compiled is None:
                    compile_unknown += 1
                else:
                    compile_n += 1
                    compile_ok += int(compiled)
                    compile_timeouts += int(status == RM.ex.STATUS_TIMEOUT and not compiled)
        sink.append(portable_sample_row(row))
    n = len(problems)
    generated = sum(1 for g in gens if g["status"] == "generated")
    entry.update(
        status="ok", problems_scored=n, passed=passed, pass_at_1=H.wilson_interval(passed, n), counts=counts,
        over_window={"problems": counts.get(RM.STATUS_OVER_WINDOW, 0), "denominator": RM.OVER_WINDOW_DENOMINATOR,
                     "names": [p.pid for p, g in zip(problems, gens, strict=True) if g["status"] == RM.STATUS_OVER_WINDOW]},
        problems_generated=generated,
        infra_errors=counts.get(RM.ex.STATUS_INFRA_ERROR, 0), toolchain_skipped=counts.get(RM.ex.STATUS_SKIPPED, 0),
        denominator_note="every selected problem; over_window / infra_error / skipped count as failures",
        parse=({"measured": True, "method": "ast.parse of the assembled candidate (no execution)", "n": parse_n,
                "ok": parse_ok, "rate": parse_ok / parse_n if parse_n else None} if problems[0].parse_mode == "python"
               else {"measured": True, "method": "executor compile phase: compile_error and '[compile timeout]' are not "
                                                 "ok, any status after a finished compile is ok; infra / skipped / "
                                                 "isolation-wall timeouts are excluded (unknown)",
                     "n": compile_n, "ok": compile_ok, "rate": compile_ok / compile_n if compile_n else None,
                     "compile_timeouts": compile_timeouts, "unknown": compile_unknown}
               if problems[0].parse_mode == "compile"
               else {"measured": False, "reason": "no separate parse phase in the executor for this language"}),
        stop_behavior={"ended_by": ended, "eos_rate": (ended.get("eos", 0) + ended.get("file_sep", 0)) / generated
                       if generated else None, "stop_string_rate": ended.get("stop_string", 0) / generated if generated else None,
                       "output_limit_rate": (ended.get("length", 0) + ended.get("window", 0)) / generated if generated else None,
                       "immediate_eos": immediate_eos},
        repetition={"definition": f"rep4 = 1 - distinct/total token {REP_N}-grams of the raw generation; repetitive "
                                  f"when rep4 >= {REP_FLAG} with >= {REP_MIN_TOKENS} tokens",
                    "repetitive": rep_flag, "rate": rep_flag / generated if generated else None,
                    "rep4_mean": statistics.fmean(rep_values) if rep_values else None},
        gen_seconds=gen_seconds, exec_seconds=exec_seconds,
        new_tokens_total=sum(len(g["new_ids"]) for g in gens),
    )
    if lang == "ps1":
        # Informational only. The executor verdict and denominator retain every actual attempt.
        entry["pwsh_crash_banner_fails"] = sum(RM.ex.is_pwsh_crash_banner_fail(res) for res in results)
    entry["decode_tokens_per_second"] = entry["new_tokens_total"] / gen_seconds if gen_seconds > 0 else None
    if entry["infra_errors"] or entry["toolchain_skipped"]:
        entry["incomplete"] = True
    return entry


def compile_outcome(res: Any) -> Optional[bool]:
    """Did the program compile? None when the result cannot tell (infra error, skipped toolchain, a backend wall limit).

    ``executors._finish`` marks a compile-phase timeout with a ``[compile timeout]`` stderr prefix (native and isolation
    paths alike); any other timeout happened while the compiled program ran."""
    status = res.status
    if status == RM.ex.STATUS_COMPILE_ERROR:
        return False
    if status == RM.ex.STATUS_TIMEOUT:
        if res.stderr_tail.startswith("[compile timeout]"):
            return False
        if res.stderr_tail.startswith("[isolation wall limit]"):
            return None
        return True
    if status in (RM.ex.STATUS_PASS, RM.ex.STATUS_FAIL):
        return True
    return None


def portable_sample_row(row: dict[str, Any]) -> dict[str, Any]:
    """A samples.jsonl row with every absolute path / path-bearing diagnostic replaced (``artifact_paths.portable_value``,
    as for the receipt). Text fields that had to be redacted are listed; the token ids are kept, so the model's text is
    still recoverable with the checkpoint's tokenizer."""
    out = portable_value(row, REPO_ROOT)
    redacted = sorted({k for k, v in row.items() if isinstance(v, str) and out.get(k) != v}
                      | set(row.get("redacted_fields") or ()))
    if redacted:
        out["redacted_fields"] = redacted
    return out


def redacted_tail(text: str | None, n: int) -> str:
    """The last ``n`` characters of an executor diagnostic, redacted before slicing (``artifact_paths.redacted_tail``)."""
    return _redacted_tail(text, n, REPO_ROOT)


def gold_items(suite: str, problems: Sequence[Problem]) -> list[Any]:
    return [LC.GoldItem(suite, p.pid, p.path, p.gold[0], p.gold[1]) for p in problems if p.gold is not None]


def gold_decontamination(problems_by_suite: dict[str, list[Problem]], suite_paths: dict[str, Path], *, check: bool,
                         freeze_path: Optional[Path], ack_unavailable: bool,
                         registry_path: Path = REGISTRY_PATH) -> dict[str, Any]:
    """Once per invocation: ``likelihood_code_eval.build_eval_contract`` over the gold-bearing suites' files (registry
    entry + frozen digest of the file actually scored, fails closed) and, with ``check``, the frozen-registry
    ``DeconSuite`` (via ``RegistryDecontaminator``) asked whether each gold document would be dropped from the corpus."""
    gold_files = {name: Path(suite_paths[name]) for name, problems in problems_by_suite.items()
                  if any(p.gold is not None for p in problems)}
    if not gold_files:
        return {"gold_files": {}, "contract": None, "decontamination": "no gold-bearing suite selected"}
    contract, decontaminator = LC.build_eval_contract(gold_files, registry_path=registry_path, freeze_path=freeze_path,
                                                      ack_unavailable=ack_unavailable, build_suite=check)
    items = [it for name in gold_files for it in gold_items(name, problems_by_suite[name])]
    if check and decontaminator is not None:
        verdict: Any = LC.decontamination_verdict(LC.decontamination_coverage(items, decontaminator))
    elif check:
        verdict = {"sets": {}, "uncovered_sets": sorted(gold_files), "numbers_usable": False,
                   "error": "decontamination not run: " + "; ".join(contract["errors"])}
    else:
        verdict = "not checked (--no-gold-decontamination-check): the gold-span numbers are not cleared for use"
    return {"gold_files": gold_files, "contract": contract, "decontamination": verdict}


def score_gold(model: Any, tok: Any, problems_by_suite: dict[str, list[Problem]], *, device: Any,
               doc_start: tuple[int, str], window: int, byte_table: Any, decon: dict[str, Any],
               ckpt: Optional[Path] = None, dtype: Any = None, command: Sequence[str] = ()) -> dict[str, Any]:
    """Gold-span BPB per suite (``likelihood_code_eval.score_gold_items``); over-window items are excluded and counted,
    never truncated. ``decon`` is ``gold_decontamination``'s record; with ``ckpt`` the block also carries the likelihood
    eval's ``build_identity`` and ``comparability`` (so ``reports_comparable`` applies to two gold blocks)."""
    out: dict[str, Any] = {}
    for suite, problems in problems_by_suite.items():
        items = gold_items(suite, problems)
        if not items:
            out[suite] = {"status": "UNMEASURED", "reason": "no reference solutions in this dataset"}
            continue
        keep, over = [], []
        for it in items:
            if len(LC.encode_gold_item(tok, it, doc_start).ids) > int(window):
                over.append(it.name)
            else:
                keep.append(it)
        if not keep:
            out[suite] = {"status": "UNMEASURED", "reason": "every item is over the window", "over_window": over}
            continue
        started = time.perf_counter()
        res = LC.score_gold_items(model, tok, keep, device=device, doc_start=doc_start, window=window, batch_size=1,
                                  byte_table=byte_table)
        s = res["sets"][suite]
        out[suite] = {"status": "ok", "n_items": s["n_items"], "over_window_excluded": len(over), "over_window": over,
                      "gold_tokens": s["gold_tokens"], "gold_bytes": s["gold_bytes"], "nll_nats": s["nll_nats"],
                      "bpb": s["bpb"], "boundary_excluded": s["boundary_excluded"], "per_item_bpb": s["per_item_bpb"],
                      "seconds": time.perf_counter() - started}
    block: dict[str, Any] = {"window": int(window), "doc_start": list(doc_start), "suites": out,
                             "contract": decon.get("contract"), "decontamination": decon.get("decontamination")}
    scored = {k: v["n_items"] for k, v in out.items() if v.get("status") == "ok"}
    gold_files = {k: v for k, v in decon.get("gold_files", {}).items() if k in scored}
    if ckpt is not None and decon.get("contract") is not None and gold_files:
        block["identity"] = LC.build_identity(
            model_spec=str(ckpt), model=model, tokenizer=tok, tokenizer_dir=None, device=device, dtype=dtype,
            doc_start=doc_start, window=window, command=list(command), contract=decon["contract"], gold_files=gold_files,
            limit=None, item_counts=scored)
        block["comparability"] = LC.comparability(block["identity"], decon["contract"], decon["decontamination"])
    else:
        block["comparability"] = {"comparable": False, "reasons": ["no eval contract for the scored gold sets"]}
    return block


# ----------------------------------------------------------------------------------------------------------------------
# identity
# ----------------------------------------------------------------------------------------------------------------------
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def checkpoint_identity(ckpt: Path) -> dict[str, Any]:
    """sha256 of every top-level file of an HF checkpoint dir, grouped; a sibling ``stage_receipt.json`` is cross-checked.

    Config and ``*.safetensors`` digests come from ``quant_gate_protocol.checkpoint_fingerprint`` (the fingerprint the
    likelihood eval and the quant gate record); every other file is hashed here, so each file is read once."""
    from orrery.quant_gate_protocol import checkpoint_fingerprint

    ckpt = Path(ckpt)
    fingerprint = checkpoint_fingerprint(ckpt)
    if fingerprint is None:
        raise BaselineError(f"{path_label(ckpt)} is not a release dir with config.json and *.safetensors weights")
    known = {**fingerprint["weights"], "config.json": fingerprint["config_sha256"]}
    files: dict[str, Any] = {}
    for f in sorted(p for p in ckpt.iterdir() if p.is_file()):
        files[f.name] = {"bytes": f.stat().st_size, "sha256": known.get(f.name) or sha256_file(f)}
    weights = {k: v["sha256"] for k, v in files.items() if k.endswith(_WEIGHT_SUFFIXES)}
    ident: dict[str, Any] = {
        "label": checkpoint_label(ckpt),
        "path": path_label(ckpt),
        "name_hint": "/".join(ckpt.resolve().parts[-2:]),
        "files": files,
        "weights_fingerprint": fingerprint,
        "weights_sha256": weights,
        "config_sha256": fingerprint["config_sha256"],
        "tokenizer_sha256": {k: files[k]["sha256"] for k in _TOKENIZER_FILES if k in files},
        "remote_code_files_sha256": {k: v["sha256"] for k, v in files.items() if k.endswith(".py")},
    }
    receipt = ckpt.parent / "stage_receipt.json"
    if receipt.is_file():
        rec = json.loads(receipt.read_text(encoding="utf-8"))
        want = rec.get("safetensors_sha256")
        got = weights.get("model.safetensors")
        ident["stage_receipt"] = {
            "sha256": sha256_file(receipt), "step": rec.get("step"), "global_tokens": rec.get("global_tokens"),
            "main_tokens": rec.get("main_tokens"), "last_eval": portable_value(rec.get("last_eval"), REPO_ROOT),
            "hf_repo": "<omitted: remote repository names are not published in receipts>" if rec.get("hf_repo") else None,
            "safetensors_sha256": want,
            "weights_match": (want == got) if (want and got) else None}
    else:
        ident["stage_receipt"] = None
    ident["training_progress"] = ({"step": ident["stage_receipt"]["step"], "global_tokens": ident["stage_receipt"]["global_tokens"],
                                   "source": "stage_receipt.json"} if ident["stage_receipt"] else
                                  {"step": None, "global_tokens": None, "source": "unknown (no stage receipt next to the checkpoint)"})
    return ident


def checkpoint_label(ckpt: Path) -> str:
    p = Path(ckpt).resolve()
    name = p.name
    if name.lower() in ("hf", "release", "model", "export") and p.parent.name:
        name = f"{p.parent.name}"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name) or "checkpoint"


def environment(device: Any) -> dict[str, Any]:
    import numpy
    import tokenizers
    import torch
    import transformers

    env = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "tokenizers": tokenizers.__version__, "numpy": numpy.__version__, "platform": platform.platform(),
           "processor": platform.processor(), "cpu_count": os.cpu_count(), "device": str(device),
           "torch_threads": int(torch.get_num_threads())}
    if device.type == "cuda":
        env["cuda_device_name"] = torch.cuda.get_device_name(device)
    return env


# ----------------------------------------------------------------------------------------------------------------------
# per-checkpoint run
# ----------------------------------------------------------------------------------------------------------------------
def refuse_intra_doc_start_mismatch(cfg: Any, doc_start: tuple[int, str]) -> None:
    """Mirror of ``train_lm._refuse_intra_doc_start_mismatch``: an ``intra_doc_mask`` model opens a new document at its
    ``bos_token_id``; if that is not the shards' document opener, the mask never opens and every score is out of regime."""
    if not getattr(cfg, "intra_doc_mask", False):
        return
    bos = getattr(cfg, "bos_token_id", None)
    if bos is None or int(bos) != int(doc_start[0]):
        raise BaselineError(f"the checkpoint has intra_doc_mask=True with bos_token_id={bos}, but documents open with id "
                            f"{doc_start[0]} ({doc_start[1]}): the intra-document mask would never open a new document")


def load_checkpoint(ckpt: Path, device: Any, dtype: Any) -> tuple[Any, Any, dict[str, Any], tuple[int, str]]:
    """Load model + tokenizer (in-package class, local files only), check the framing, and replace the checkpoint's
    generation defaults (``meta["generation_config_replaced"]`` records what was replaced)."""
    H = _e1()
    model, tok, meta = H.load_eval_model_and_tokenizer(str(ckpt), device=device, dtype=dtype, local_files_only=True)
    if meta.get("source_kind") != "orrery_release_dir":
        raise BaselineError(f"{path_label(ckpt)} is not an Orrery HF release dir (source_kind={meta.get('source_kind')})")
    doc_start = require_file_sep_framing(tok, resolve_checkpoint_doc_start(tok, model.config, recorded=meta.get("document_start")))
    refuse_intra_doc_start_mismatch(model.config, doc_start)
    meta = {**meta, "generation_config_replaced": portable_value(use_clean_generation_config(model), REPO_ROOT)}
    model.eval()
    return model, tok, meta, doc_start


def _byte_table(tok: Any, model: Any) -> Any:
    from orrery import train_lm as T

    table, reason = T.build_val_byte_table_with_reason(tok, int(getattr(model.config, "vocab_size", 0)) or None)
    if table is None:
        raise BaselineError(f"byte-length table unavailable: {reason}")
    return table


def run_checkpoint(ckpt: Path, args: argparse.Namespace, *, ident: dict[str, Any], label: str, anchor: Optional[Anchor],
                   problems_by_suite: dict[str, list[Problem]], suite_meta: dict[str, Any], controls: dict[str, Any],
                   settings: ExecSettings, overlap: Optional[dict[str, Any]] = None,
                   gold_decon: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Score one checkpoint. ``ident`` (``checkpoint_identity``) and the invocation-unique ``label`` are settled by the
    caller before anything is written, so ``<out>/<label>/samples.jsonl`` is never shared between checkpoints."""
    import torch

    H = _e1()
    from orrery.modeling_orrery import configure_intra_doc_backend

    timings: dict[str, float] = {"hash_seconds": float(ident.get("hash_seconds", 0.0))}
    t0 = time.perf_counter()
    ident = {**ident, "label": label}
    device = H.resolve_device(args.device)
    dtype = H.resolve_dtype(args.dtype, device)
    t1 = time.perf_counter()
    model, tok, meta, doc_start = load_checkpoint(ckpt, device, dtype)
    timings["load_seconds"] = time.perf_counter() - t1
    intra = configure_intra_doc_backend(model, args.intra_doc_backend, device)
    cfg = model.config
    ident.update(model_type=getattr(cfg, "model_type", None), architectures=getattr(cfg, "architectures", None),
                 param_count=int(meta.get("param_count", 0)), max_position_embeddings=getattr(cfg, "max_position_embeddings", None),
                 layer_types=sorted(set(getattr(cfg, "trunk_layer_types", []) or [])),
                 intra_doc_mask=bool(getattr(cfg, "intra_doc_mask", False)), document_start=list(doc_start),
                 bos_token_id=getattr(cfg, "bos_token_id", None), eos_token_id=getattr(cfg, "eos_token_id", None),
                 loaded_class=f"{type(model).__module__}.{type(model).__name__} (in-package; checkpoint remote code not executed)")
    table = _byte_table(tok, model)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": utc_now(), "checkpoint": ident,
        "environment": {**environment(device), "dtype": str(dtype).replace("torch.", ""), **source_commit()},
        "command": ["python", "-m", "orrery.quality_baseline", *portable_argv(args.argv)], "mode": args.mode, "settings": settings_record(args, settings),
        "numeric_mode": numeric_mode(model, device, intra),
        "evaluated_window": int(args.window), "config_max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
        "notes": [],
    }
    tok_sha = ident["tokenizer_sha256"].get("tokenizer.json")
    # anchor
    if "anchor" in args.parts and anchor is not None:
        t2 = time.perf_counter()
        packed = pack_anchor(tok, anchor, doc_start, seq_len=args.seq_len, languages=args.anchor_languages,
                             max_rows_per_language=args.anchor_rows_per_language)
        passes = []
        for k in range(int(args.replay)):
            print(f"[{label}] anchor pass {k + 1}/{args.replay}", flush=True)
            passes.append(score_anchor_once(model, packed, device, batch_size=args.anchor_batch_size, byte_table=table))
        first = passes[0]
        per_lang = {}
        for lang, info in packed.items():
            per_lang[lang] = {**first["per_language"][lang], "docs": info["docs"], "stream_tokens": info["stream_tokens"],
                              "rows_available": info["rows_available"], "rows_used": info["rows_used"],
                              "tail_tokens_dropped": info["tail_tokens_dropped"], "token_sha256": info["token_sha256"]}
        rows_sha = sha256_bytes("".join(f"{lang}:{packed[lang]['token_sha256']}\n" for lang in sorted(packed)).encode())
        receipt["anchor"] = {
            "anchor_id": anchor.manifest["anchor_id"], "docs_sha256": anchor.manifest["docs_sha256"],
            "manifest_sha256": anchor.manifest_sha256, "source": anchor.manifest["source"],
            "tokenizer_matches_shard_tokenizer": (tok_sha == anchor.manifest["source"].get("tokenizer_json_sha256")),
            "seq_len": int(args.seq_len), "batch_size": int(args.anchor_batch_size),
            "rows_per_language_limit": args.anchor_rows_per_language,
            "languages": sorted(packed), "scored_rows_sha256": rows_sha,
            "masking": {"packed_doc_mask": first["packed_doc_mask"], "scored_targets": "x[:, 1:] of every row (trainer "
                        "evaluate_val); special tokens count 0 bytes; path headers count as text bytes"},
            "framing": "<|file_sep|> id + literal '{path}\\n{code}' + <eos> per document (shard builder encode_documents)",
            "total": first["total"], "per_language": per_lang, "seconds": first["seconds"],
            "input_tokens_per_second": first["input_tokens_per_second"],
            "replay": replay_summary(passes),
            "training_overlap": overlap if overlap is not None else training_overlap(anchor, None),
        }
        if not receipt["anchor"]["tokenizer_matches_shard_tokenizer"]:
            receipt["notes"].append("tokenizer.json differs from the shard tokenizer the anchor was drawn for")
        timings["anchor_seconds"] = time.perf_counter() - t2
    else:
        receipt["anchor"] = {"status": "not run"}
    # gold-span
    if "gold" in args.parts and problems_by_suite:
        t3 = time.perf_counter()
        receipt["gold_span_bpb"] = score_gold(model, tok, problems_by_suite, device=device, doc_start=doc_start,
                                              window=args.window, byte_table=table, decon=gold_decon or {},
                                              ckpt=ckpt, dtype=dtype, command=receipt["command"])
        timings["gold_seconds"] = time.perf_counter() - t3
    else:
        receipt["gold_span_bpb"] = {"status": "not run"}
    # pass@1
    samples: list[dict[str, Any]] = []
    if "pass1" in args.parts and args.suites:
        t4 = time.perf_counter()
        suites = {}
        for name in args.suites:
            if name not in problems_by_suite:  # missing or failed its freeze check: recorded, never silently dropped
                suites[name] = {"suite": name, "status": "UNMEASURED", "reason": suite_meta[name].get("reason"),
                                "controls": "not run", "valid": False, "validity_reason": "suite dataset unavailable"}
                continue
            problems = problems_by_suite[name]
            print(f"[{label}] pass@1 {name}: {len(problems)} problems", flush=True)
            suites[name] = evaluate_suite(model, tok, problems, device=device, doc_start=doc_start, window=args.window,
                                          max_new_tokens=args.max_new_tokens, settings=settings, sink=samples)
            suites[name]["dataset"] = suite_meta[name]
            suites[name].update(zip(("controls", "valid", "validity_reason"),
                                    pass1_validity(suites[name], controls, name, args.parts), strict=True))
        receipt["pass_at_1"] = {"greedy": True, "samples_per_problem": 1, "max_new_tokens": int(args.max_new_tokens),
                                "window": int(args.window), "framing": "<|file_sep|>{path}\\n{prompt}, add_special_tokens="
                                "False (no <bos>, no chat format)",
                                "generation_config": {
                                    **GENERATION_SETTINGS,
                                    "max_new_tokens": "min(max_new_tokens, window - prompt_len) per problem",
                                    "eos_token_id": generation_stop_ids(tok),
                                    "stop_strings": "per suite (Problem.stops), via a StoppingCriteria",
                                    "checkpoint_generation_config_replaced": meta.get("generation_config_replaced")},
                                "suites": suites,
                                "valid_suites": sorted(k for k, v in suites.items() if v.get("valid")),
                                "unmeasured": sorted(k for k, v in suites.items() if v.get("status") != "ok")}
        timings["pass1_seconds"] = time.perf_counter() - t4
    else:
        receipt["pass_at_1"] = {"status": "not run"}
    receipt["controls"] = controls
    receipt["eval_datasets"] = suite_meta
    out_dir = Path(args.out_dir)
    if samples:
        spath = out_dir / label / "samples.jsonl"
        _write_text_atomic(spath, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in samples))
        receipt["samples_file"] = {"path": f"{label}/samples.jsonl", "sha256": sha256_file(spath), "rows": len(samples)}
    timings["total_seconds"] = time.perf_counter() - t0
    receipt["timings"] = timings
    receipt["peak_rss_bytes"] = _peak_rss_bytes()
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return receipt


def settings_record(args: argparse.Namespace, settings: ExecSettings) -> dict[str, Any]:
    return {"parts": list(args.parts), "seq_len": int(args.seq_len), "window": int(args.window),
            "max_new_tokens": int(args.max_new_tokens), "anchor_rows_per_language": args.anchor_rows_per_language,
            "anchor_languages": args.anchor_languages, "anchor_batch_size": int(args.anchor_batch_size),
            "replay": int(args.replay), "suite_limit": args.suite_limit, "suites": list(args.suites),
            "intra_doc_backend": args.intra_doc_backend, **settings.record(),
            "training_manifest": path_label(args.training_manifest) if args.training_manifest is not None else None}


# ----------------------------------------------------------------------------------------------------------------------
# markdown + cross-checkpoint index
# ----------------------------------------------------------------------------------------------------------------------
def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def render_markdown(r: dict[str, Any]) -> str:
    c = r["checkpoint"]
    lines = [f"# Quality baseline: {c['label']}", "",
             f"- Schema `{r['schema']}`, created {r['created_utc']}, mode `{r['mode']}`",
             "- Weights sha256: " + ", ".join(f"`{k}` {v}" for k, v in c["weights_sha256"].items()),
             f"- Config sha256 {c['config_sha256']}; tokenizer.json sha256 {c['tokenizer_sha256'].get('tokenizer.json')}",
             f"- Training progress: step {c['training_progress']['step']}, global tokens "
             f"{c['training_progress']['global_tokens']} ({c['training_progress']['source']})",
             f"- Source commit {r['environment'].get('commit')} (dirty: {r['environment'].get('dirty')}); "
             f"torch {r['environment']['torch']}, transformers {r['environment']['transformers']}",
             f"- Device {r['environment']['device']}, dtype {r['environment']['dtype']}, numeric mode: autocast "
             f"{r['numeric_mode']['autocast']}, threads {r['numeric_mode']['torch_threads']}, intra-doc backend "
             f"{(r['numeric_mode']['intra_doc_backend'] or {}).get('resolved')}",
             f"- Evaluated window {r['evaluated_window']} (config max positions {r['config_max_position_embeddings']})",
             f"- Code execution: {r['settings']['execution_backend']}, environment "
             f"`{r['settings']['execution_environment']}`",
             ""]
    a = r.get("anchor") or {}
    if a.get("total"):
        t = a["total"]
        lines += ["## Frozen anchor", "",
                  f"Anchor `{a['anchor_id']}` (docs sha256 {a['docs_sha256']}), seq_len {a['seq_len']}, batch {a['batch_size']}, "
                  f"rows/language limit {a['rows_per_language_limit']}, scored rows sha256 {a['scored_rows_sha256'][:16]}.",
                  "",
                  f"**Total BPB {t['bpb']:.5f}** (NLL {t['nll_nats']:.3f} nats over {t['scored_tokens']} tokens / "
                  f"{t['scored_bytes']} bytes; macro {t['macro_bpb']:.5f}; {a['input_tokens_per_second']:.1f} input tok/s)",
                  "", "| language | rows | scored tokens | scored bytes | NLL (nats) | BPB |", "|---|---:|---:|---:|---:|---:|"]
        for lang, v in sorted(a["per_language"].items()):
            if v.get("status") == "ok":
                lines.append(f"| {lang} | {v['rows']} | {v['scored_tokens']} | {v['scored_bytes']} | {v['nll_nats']:.3f} | {v['bpb']:.5f} |")
            else:
                lines.append(f"| {lang} | 0 | - | - | - | {v.get('status')} |")
        rp = a["replay"]
        lines += ["", f"Replay: {rp['n']} pass(es); BPB range {rp['bpb_range']:.3g}, std {_fmt(rp['bpb_std'], 3)}, "
                      f"bitwise-identical total NLL: {rp['bitwise_identical_total_nll']}", ""]
        ov = a.get("training_overlap") or {}
        lines += [f"Training overlap: **{ov.get('status')}** ({ov.get('reason')}). Same shard set's train split: "
                  f"{(ov.get('anchor_basis') or {}).get('same_shard_set_train_split')}.", ""]
    p = r.get("pass_at_1") or {}
    if p.get("suites"):
        lines += ["## Greedy pass@1", "", f"max_new_tokens {p['max_new_tokens']}, window {p['window']}, framing {p['framing']}",
                  "", "A suite is **valid** only when its controls ran and passed (references pass, every wrong answer is "
                  "caught); `partial` = negative controls only.", "",
                  "| suite | status | valid (controls) | pass@1 [95% CI] | passed/denominator | over window | parse/compile ok "
                  "| EOS | output limit | repetitive |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, s in p["suites"].items():
            validity = f"{'yes' if s.get('valid') else 'NO'} ({s.get('controls')})"
            if s.get("status") != "ok":
                lines.append(f"| {name} | {s.get('status')} ({s.get('reason')}) | {validity} | - | -/{s.get('problems_selected')} "
                             "| - | - | - | - | - |")
                continue
            ci = s["pass_at_1"]
            pr = s["parse"]
            parse = f"{pr['ok']}/{pr['n']}" if pr.get("measured") else "not measured"
            sb = s["stop_behavior"]
            lines.append(f"| {name} | ok | {validity} | {ci['rate']:.3f} [{ci['ci_lo']:.3f}, {ci['ci_hi']:.3f}] "
                         f"| {s['passed']}/{s['problems_scored']} | {s['over_window']['problems']} | {parse} | {_fmt(sb['eos_rate'], 2)} "
                         f"| {_fmt(sb['output_limit_rate'], 2)} | {_fmt(s['repetition']['rate'], 2)} |")
        lines.append("")
        for name, s in p["suites"].items():
            if s.get("exec_language") == "ps1" and "pwsh_crash_banner_fails" in s:
                lines += [f"PowerShell crash-banner failures ({name}): {s['pwsh_crash_banner_fails']} "
                          "(informational; counted in the sample failures).", ""]
    g = r.get("gold_span_bpb") or {}
    if g.get("suites"):
        lines += ["## Gold-span BPB", "", "| suite | items | over window | gold bytes | BPB |", "|---|---:|---:|---:|---:|"]
        for name, s in g["suites"].items():
            if s.get("status") == "ok":
                lines.append(f"| {name} | {s['n_items']} | {s['over_window_excluded']} | {s['gold_bytes']} | {s['bpb']:.5f} |")
            else:
                lines.append(f"| {name} | - | - | - | {s.get('status')} ({s.get('reason')}) |")
        dv = g.get("decontamination")
        if isinstance(dv, dict):
            dv = (f"numbers usable: {dv.get('numbers_usable')}, uncovered sets {dv.get('uncovered_sets')}"
                  + (f" ({dv['error']})" if dv.get("error") else ""))
        cmp_ = g.get("comparability") or {}
        lines += ["", f"Decontamination (frozen-registry suite, likelihood_code_eval): {dv}",
                  f"Comparable (likelihood_code_eval.comparability): {cmp_.get('comparable')}"
                  + (f"; reasons: {'; '.join(cmp_.get('reasons') or [])}" if cmp_.get("reasons") else ""), ""]
    if r.get("controls"):
        lines += ["## Controls", "", "| suite | result | references pass (via) | negatives caught | inconclusive |",
                  "|---|---|---|---|---:|"]
        for name, s in r["controls"].items():
            if s.get("status") != "ok":
                lines.append(f"| {name} | {s.get('result')}: {s.get('status')} ({s.get('reason')}) | - | - | - |")
                continue
            can = s["canonical"]
            cs = (f"{can['passed']}/{can['n']} ({', '.join(f'{k} {v}' for k, v in sorted(can['via'].items()))})"
                  if can.get("available") else "n/a (" + can["reason"] + ")")
            neg = s["negative"]
            lines.append(f"| {name} | {s['result']} | {cs} | {neg['caught']}/{neg['n']} | {len(neg['inconclusive'])} |")
        lines.append("")
    lines += ["## Timings", "", "```", json.dumps(r["timings"], indent=1), "```", "",
              f"Peak working set: {r['peak_rss_bytes'] / 2**30:.2f} GiB", ""]
    if r.get("notes"):
        lines += ["## Notes", ""] + [f"- {n}" for n in r["notes"]] + [""]
    return "\n".join(lines)


def _numeric_key(r: dict[str, Any]) -> dict[str, Any]:
    nm = r.get("numeric_mode") or {}
    return {"device_type": nm.get("device_type"), "param_dtypes": nm.get("param_dtypes"), "autocast": nm.get("autocast"),
            "intra_doc_backend": (nm.get("intra_doc_backend") or {}).get("resolved")}


def anchor_comparability_key(r: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Everything that must be equal for two anchor BPBs to be compared (None when the anchor was not scored)."""
    a = r.get("anchor") or {}
    if not a.get("total"):
        return None
    return {"schema": r.get("schema"), "anchor_docs_sha256": a.get("docs_sha256"),
            "scored_rows_sha256": a.get("scored_rows_sha256"), "seq_len": a.get("seq_len"),
            "packed_doc_mask": (a.get("masking") or {}).get("packed_doc_mask"), **_numeric_key(r)}


def pass1_comparability_key(r: dict[str, Any], suite: str) -> Optional[dict[str, Any]]:
    """Everything that must be equal for two pass@1 results of one suite to be compared (None when not measured)."""
    p = r.get("pass_at_1") or {}
    s = (p.get("suites") or {}).get(suite)
    if not s or s.get("status") != "ok":
        return None
    gen = {k: v for k, v in (p.get("generation_config") or {}).items() if k != "checkpoint_generation_config_replaced"}
    ds = s.get("dataset") or {}
    return {"schema": r.get("schema"), "dataset_sha256": ds.get("sha256"), "selected_ids_sha256": ds.get("selected_ids_sha256"),
            "window": p.get("window"), "max_new_tokens": p.get("max_new_tokens"), "framing": p.get("framing"),
            "generation_config": gen, "execution_backend": s.get("execution_backend"),
            "execution_environment": s.get("execution_environment"), "toolchain": s.get("toolchain"),
            # wall-clock limits and parallelism decide timeouts, so they can turn a pass into a fail
            "timeout": s.get("timeout"), "compile_timeout": s.get("compile_timeout"), "workers": s.get("workers"),
            **_numeric_key(r)}


def _suite_trustworthy(entry: dict[str, Any]) -> bool:
    """Valid, and no sample ended in ``infra_error`` / ``skipped_toolchain`` (also checked here, not only through
    ``valid``, so a receipt written before that rule cannot slip through)."""
    return bool(entry.get("valid")) and not entry.get("infra_errors") and not entry.get("toolchain_skipped")


def _key_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def compare_receipts(receipts: Sequence[dict[str, Any]], names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Pairwise comparison of receipts (any invocations). A pair is compared only when its comparability keys are equal
    (and, for pass@1, both suites are valid); otherwise it is refused with the fields that differ. ``refused`` counts
    refused anchor / suite comparisons."""
    if len(receipts) < 2:
        raise BaselineError("compare needs at least two receipts")
    for r in receipts:
        if r.get("schema") != SCHEMA:
            raise BaselineError(f"not a {SCHEMA} receipt (schema {r.get('schema')!r})")
    names = list(names) if names is not None else [f"{i}:{r['checkpoint']['label']}" for i, r in enumerate(receipts)]
    pairs = []
    refused = 0
    for i in range(len(receipts)):
        for j in range(i + 1, len(receipts)):
            ra, rb = receipts[i], receipts[j]
            entry: dict[str, Any] = {"a": names[i], "b": names[j]}
            ka, kb = anchor_comparability_key(ra), anchor_comparability_key(rb)
            if ka is None or kb is None:
                entry["anchor"] = {"status": "missing", "reason": "anchor not scored in " +
                                   " and ".join(n for n, k in ((names[i], ka), (names[j], kb)) if k is None)}
            elif _key_diff(ka, kb):
                refused += 1
                entry["anchor"] = {"status": "refused", "differs": {k: [ka.get(k), kb.get(k)] for k in _key_diff(ka, kb)}}
            else:
                ta, tb = ra["anchor"]["total"], rb["anchor"]["total"]
                pla, plb = ra["anchor"]["per_language"], rb["anchor"]["per_language"]
                entry["anchor"] = {
                    "status": "comparable", "bpb": [ta["bpb"], tb["bpb"]], "delta_bpb": tb["bpb"] - ta["bpb"],
                    "per_language_delta_bpb": {lang: plb[lang]["bpb"] - pla[lang]["bpb"] for lang in sorted(pla)
                                               if pla[lang].get("status") == "ok" and (plb.get(lang) or {}).get("status") == "ok"}}
            suites: dict[str, Any] = {}
            names_a = set((ra.get("pass_at_1") or {}).get("suites") or {})
            names_b = set((rb.get("pass_at_1") or {}).get("suites") or {})
            for suite in sorted(names_a | names_b):
                sa, sb = pass1_comparability_key(ra, suite), pass1_comparability_key(rb, suite)
                if sa is None or sb is None:
                    suites[suite] = {"status": "missing", "reason": "not measured in both receipts"}
                    continue
                va = ra["pass_at_1"]["suites"][suite]
                vb = rb["pass_at_1"]["suites"][suite]
                if _key_diff(sa, sb):
                    refused += 1
                    suites[suite] = {"status": "refused", "differs": {k: [sa.get(k), sb.get(k)] for k in _key_diff(sa, sb)}}
                elif not (_suite_trustworthy(va) and _suite_trustworthy(vb)):
                    refused += 1
                    suites[suite] = {"status": "refused", "reason": "suite not valid (or with infra errors / skipped "
                                     "toolchains) in " + " and ".join(n for n, v in ((names[i], va), (names[j], vb))
                                                                      if not _suite_trustworthy(v))}
                else:
                    suites[suite] = {"status": "comparable", "passed": [va["passed"], vb["passed"]],
                                     "denominator": [va["problems_scored"], vb["problems_scored"]],
                                     "delta_pass_at_1": vb["pass_at_1"]["rate"] - va["pass_at_1"]["rate"]}
            entry["pass_at_1"] = suites
            ga, gb = ra.get("gold_span_bpb") or {}, rb.get("gold_span_bpb") or {}
            if not ga.get("suites") or not gb.get("suites"):
                entry["gold_span_bpb"] = {"status": "missing", "reason": "gold-span not scored in both receipts"}
            else:
                ok, reasons = LC.reports_comparable(ga, gb)  # the likelihood eval's own identity/comparability rule
                if not ok:
                    refused += 1
                    entry["gold_span_bpb"] = {"status": "refused", "reasons": reasons}
                else:
                    both = sorted(k for k in ga["suites"] if ga["suites"][k].get("status") == "ok"
                                  and (gb["suites"].get(k) or {}).get("status") == "ok")
                    entry["gold_span_bpb"] = {"status": "comparable", "delta_bpb": {
                        k: gb["suites"][k]["bpb"] - ga["suites"][k]["bpb"] for k in both}}
            pairs.append(entry)
    return {"schema": SCHEMA + "-compare", "created_utc": utc_now(),
            "receipts": [{"name": n, "weights_sha256": r["checkpoint"]["weights_sha256"], "created_utc": r.get("created_utc"),
                          "anchor_key": anchor_comparability_key(r)} for n, r in zip(names, receipts, strict=True)],
            "pairs": pairs, "refused": refused, "comparable": _count_comparable(pairs)}


def write_index(out_dir: Path, receipts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Cross-checkpoint table; anchors are comparable only with equal ``anchor_comparability_key`` (scored rows, seq_len,
    masking, numeric mode, intra-doc backend)."""
    rows = []
    for r in receipts:
        a = r.get("anchor") or {}
        rows.append({"label": r["checkpoint"]["label"], "weights_sha256": r["checkpoint"]["weights_sha256"],
                     "training_progress": r["checkpoint"]["training_progress"],
                     "anchor_bpb": (a.get("total") or {}).get("bpb"), "anchor_key": anchor_comparability_key(r),
                     "replay": a.get("replay")})
    keys = {json.dumps(row["anchor_key"], sort_keys=True) for row in rows if row["anchor_key"] is not None}
    index: dict[str, Any] = {"schema": SCHEMA + "-index", "created_utc": utc_now(), "checkpoints": rows,
                             "anchor_comparable": len(keys) == 1}
    runs = {row["label"]: {0: {"anchor_bpb": list(row["replay"]["bpb"])}} for row in rows
            if row.get("replay") and row["replay"]["n"] >= 2}
    if index["anchor_comparable"] and len(runs) >= 2 and len({len(v[0]["anchor_bpb"]) for v in runs.values()}) == 1:
        table = SNR.compute_snr(runs, ["anchor_bpb"])
        index["replay_snr"] = {**table, "choice": SNR.choose_metric(table),
                               "note": "noise here is equal-artifact eval replay variability (std over --replay passes), "
                                       "not training-tail noise; snr.py's SNR >= 1 rule is a local proposal"}
    _write_text_atomic(out_dir / "baseline_index.json", json.dumps(index, indent=2) + "\n")
    return index


# ----------------------------------------------------------------------------------------------------------------------
# plan (time estimates from a measured micro-calibration)
# ----------------------------------------------------------------------------------------------------------------------
def plan(args: argparse.Namespace, anchor: Optional[Anchor], problems_full: dict[str, int]) -> dict[str, Any]:
    import torch

    H = _e1()
    device = H.resolve_device(args.device)
    dtype = H.resolve_dtype(args.dtype, device)
    ckpt = Path(args.checkpoints[0])
    model, tok, _meta, doc_start = load_checkpoint(ckpt, device, dtype)
    from orrery.modeling_orrery import configure_intra_doc_backend

    configure_intra_doc_backend(model, args.intra_doc_backend, device)
    table = _byte_table(tok, model)
    rows_full: dict[str, int] = {}
    one_row = None
    if anchor is not None:
        packed = pack_anchor(tok, anchor, doc_start, seq_len=args.seq_len, languages=args.anchor_languages)
        rows_full = {lang: info["rows_available"] for lang, info in packed.items()}
        one_row = next((info["rows"][:1] for info in packed.values() if info["rows_available"] > 0), None)
        if one_row is None:
            raise BaselineError(f"no anchor language has a full row of --seq-len {args.seq_len} tokens "
                                f"(stream tokens per language: { {k: v['stream_tokens'] for k, v in packed.items()} }); "
                                "lower --seq-len or choose other --anchor-languages")
    if one_row is None:
        one_row = torch.randint(40, int(model.config.vocab_size), (1, args.seq_len))
    one = {"x": {"rows": one_row, "docs": 0, "stream_tokens": 0, "rows_available": 1, "rows_used": 1,
                 "tail_tokens_dropped": 0, "token_sha256": ""}}
    score_anchor_once(model, one, device, batch_size=1, byte_table=table)  # warm-up
    row_s = score_anchor_once(model, one, device, batch_size=1, byte_table=table)["seconds"]
    prompt = [int(t) for t in one_row[0, :256].tolist()]
    t = time.perf_counter()
    g1 = greedy_complete(model, tok, prompt, device=device, window=args.window, max_new_tokens=1, stops=(), skip_leading_newlines=False)
    prefill_s = time.perf_counter() - t
    t = time.perf_counter()
    g32 = greedy_complete(model, tok, prompt, device=device, window=args.window, max_new_tokens=32, stops=(), skip_leading_newlines=False)
    t32 = time.perf_counter() - t
    n32 = max(1, len(g32["new_ids"]) - len(g1["new_ids"]))
    decode_tps = n32 / max(t32 - prefill_s, 1e-6)
    est: dict[str, Any] = {}
    for mode, preset in PRESETS.items():
        lim = preset["anchor_rows_per_language"]
        rows = sum(min(v, lim) if lim is not None else v for v in rows_full.values())
        n_prob = sum(min(n, preset["suite_limit"][k]) if preset["suite_limit"][k] is not None else n
                     for k, n in problems_full.items())
        anchor_s = rows * row_s * int(args.replay)
        gen_upper = n_prob * (prefill_s + args.max_new_tokens / decode_tps)
        gold_s = n_prob * prefill_s * 2  # one forward per gold document of ~prompt+reference length
        est[mode] = {"anchor_rows": rows, "problems": n_prob, "anchor_minutes": anchor_s / 60,
                     "generation_minutes_upper_bound": gen_upper / 60, "gold_minutes_approx": gold_s / 60,
                     "total_minutes_upper_bound_excl_execution": (anchor_s + gen_upper + gold_s) / 60}
    result = {"device": str(device), "dtype": str(dtype).replace("torch.", ""), "torch_threads": torch.get_num_threads(),
              "measured": {"anchor_row_seconds": row_s, "seq_len": int(args.seq_len), "prefill_256_seconds": prefill_s,
                           "decode_tokens_per_second": decode_tps},
              "anchor_rows_full": rows_full, "problems_full": problems_full, "estimates": est,
              "notes": ["generation upper bound assumes every completion runs to max_new_tokens (the 2.2B handoff "
                        "samples all did); execution time is toolchain-dependent and not included"],
              "peak_rss_bytes": _peak_rss_bytes()}
    del model
    gc.collect()
    return result


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------
def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m orrery.quality_baseline", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build-anchor", help="select and freeze the anchor slice from a shard set's held-out files")
    b.add_argument("--shard-manifest", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True, help="new directory for anchor_docs.jsonl + anchor_manifest.json")
    b.add_argument("--languages", nargs="+", default=None, help="default: every language of the shard manifest")
    b.add_argument("--chars-per-language", type=int, default=DEFAULT_CHARS_PER_LANGUAGE)
    b.add_argument("--max-doc-chars", type=int, default=DEFAULT_MAX_DOC_CHARS)
    b.add_argument("--seed", type=int, default=DEFAULT_ANCHOR_SEED)

    r = sub.add_parser("run", help="score checkpoints; one JSON + markdown receipt each")
    r.add_argument("--checkpoints", nargs="+", type=Path, required=True, help="HF-format Orrery checkpoint dirs (read only)")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--anchor", type=Path, default=None, help="anchor dir from build-anchor (needed for the anchor part)")
    size = r.add_mutually_exclusive_group()
    size.add_argument("--quick", dest="mode", action="store_const", const="quick")
    size.add_argument("--full", dest="mode", action="store_const", const="full")
    r.set_defaults(mode="quick")
    r.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    r.add_argument("--suites", nargs="+", choices=sorted(SUITES), default=list(SUITES))
    r.add_argument("--limit-per-suite", type=int, default=None, help="override the preset: first N problems of every suite")
    r.add_argument("--anchor-rows-per-language", type=int, default=-1, help="override the preset (-1 = preset)")
    r.add_argument("--anchor-languages", nargs="+", default=None, help="subset of the anchor's languages")
    r.add_argument("--anchor-batch-size", type=int, default=1)
    r.add_argument("--replay", type=int, default=1, help="anchor scoring passes per checkpoint (>= 2 measures variability)")
    r.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    r.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="evaluated generation/gold window (trained context)")
    r.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    r.add_argument("--device", default="cpu", help="cpu | cuda | cuda:N")
    r.add_argument("--dtype", default="auto", help="auto (cpu: float32, cuda: bfloat16) | float32 | bfloat16")
    r.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    r.add_argument("--intra-doc-backend", choices=("sdpa", "auto", "flex"), default="sdpa")
    r.add_argument("--evalsets-root", type=Path, default=None, help="default: $ORRERY_PUBLIC_EVAL_ROOT (registry root)")
    r.add_argument("--public-eval-manifest", type=Path, default=DECON.PUBLIC_MANIFEST_PATH)
    r.add_argument("--allow-unsandboxed-exec", action="store_true")
    r.add_argument("--isolation", choices=("windows-sandbox", "wsl", "auto"), default=None,
                   help=f"isolation backend (default: ${_ISOLATION_ENV} if set)")
    r.add_argument("--execution-environment", default=None, metavar="LABEL",
                   help="label recorded next to the execution backend (e.g. disposable-gcp-vm); it grants nothing: native "
                        "execution still needs --allow-unsandboxed-exec")
    r.add_argument("--training-manifest", type=Path, default=None,
                   help="shard manifest of the checkpoint's training set, checked against the anchor's repo split")
    r.add_argument("--gold-decontamination-check", action=argparse.BooleanOptionalAction, default=True,
                   help="check the gold documents against the frozen-registry decontamination suite (likelihood_code_eval)")
    r.add_argument("--eval-freeze", type=Path, default=None,
                   help="a written eval freeze to verify and use instead of freezing the registry now")
    r.add_argument("--ack-unavailable", action="store_true",
                   help="accept a freeze that lists unavailable evals (recorded; otherwise gold-span is non-comparable)")
    r.add_argument("--timeout", type=float, default=RM.ex.DEFAULT_RUN_TIMEOUT)
    r.add_argument("--compile-timeout", type=float, default=RM.ex.DEFAULT_COMPILE_TIMEOUT)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--plan", action="store_true", help="measure speed on the first checkpoint and print time estimates only")

    c = sub.add_parser("compare", help="compare receipts from any invocations; refuses non-comparable pairs (exit 2)")
    c.add_argument("--receipts", nargs="+", type=Path, required=True, help="<label>.baseline.json files")
    c.add_argument("--out", type=Path, default=None, help="write the comparison JSON here")
    args = ap.parse_args(argv)
    if args.command == "compare" and len(args.receipts) < 2:
        ap.error("compare needs at least two --receipts")
    if args.command == "run":
        if args.execution_environment is not None:
            if not _EXEC_ENV_LABEL.match(args.execution_environment):
                ap.error("--execution-environment must be 1-64 characters of [A-Za-z0-9._-]")
            if not args.allow_unsandboxed_exec and args.isolation is None and os.environ.get(_ISOLATION_ENV) is None:
                ap.error("--execution-environment only labels where code runs; native execution still needs an explicit "
                         "--allow-unsandboxed-exec (or an isolation backend)")
        preset = PRESETS[args.mode]
        if args.anchor_rows_per_language == -1:
            args.anchor_rows_per_language = preset["anchor_rows_per_language"]
        elif args.anchor_rows_per_language < 1:
            ap.error("--anchor-rows-per-language must be >= 1 (or -1 for the preset)")
        args.suite_limit = {k: (args.limit_per_suite if args.limit_per_suite is not None else preset["suite_limit"][k])
                            for k in args.suites}
        if args.replay < 1:
            ap.error("--replay must be >= 1")
        if "anchor" in args.parts and args.anchor is None:
            ap.error("the anchor part needs --anchor")
        if args.window < 1 or args.seq_len < 2 or args.max_new_tokens < 1:
            ap.error("--window, --seq-len and --max-new-tokens must be positive")
    return args


def _run(args: argparse.Namespace) -> list[dict[str, Any]]:
    import torch

    if args.threads is not None:
        torch.set_num_threads(int(args.threads))
    # The isolation selection is read here and carried in ExecSettings; the process environment is not changed
    # (``isolation_scope`` selects it only around executor calls).
    isolation = args.isolation if args.isolation else os.environ.get(_ISOLATION_ENV)
    workers = 1 if isolation else int(args.workers)
    settings = ExecSettings(bool(args.allow_unsandboxed_exec), isolation, float(args.timeout), float(args.compile_timeout),
                            workers, args.execution_environment)
    if args.allow_unsandboxed_exec:
        with isolation_scope(settings):
            RM.require_execution_permission(True)
    anchor = load_anchor(args.anchor) if args.anchor is not None else None
    overlap = training_overlap(anchor, args.training_manifest) if anchor is not None else None
    problems_by_suite: dict[str, list[Problem]] = {}
    suite_meta: dict[str, Any] = {}
    problems_full: dict[str, int] = {}
    suite_paths: dict[str, Path] = {}
    needs_suites = any(p in args.parts for p in ("pass1", "gold", "controls"))
    for name in (args.suites if needs_suites else []):
        try:
            path, meta = resolve_suite_dataset(name, evalsets_root=args.evalsets_root, public_manifest=args.public_eval_manifest)
        except BaselineError as exc:
            reason = portable_value(str(exc), REPO_ROOT)
            if reason == REDACTED_DIAGNOSTIC:  # keep what happened; the redacted detail named a local path
                reason = (f"{name}: dataset missing or failed its freeze check ({type(exc).__name__}; the detail named "
                          "a local path and was redacted)")
            suite_meta[name] = {"status": "UNMEASURED", "reason": reason}
            print(f"suite {name}: UNMEASURED ({exc})", flush=True)
            continue
        problems = load_suite(name, path, limit=args.suite_limit[name])
        problems_by_suite[name] = problems
        suite_paths[name] = path
        problems_full[name] = len(load_suite(name, path, limit=None)) if args.plan else len(problems)
        meta.update(selected=len(problems), selected_ids_sha256=sha256_bytes("\n".join(p.pid for p in problems).encode()),
                    selected_ids=[p.pid for p in problems], selection=f"first {args.suite_limit[name]} in dataset order"
                    if args.suite_limit[name] is not None else "all")
        suite_meta[name] = meta
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.plan:
        result = plan(args, anchor, problems_full)
        _write_text_atomic(out_dir / "plan.json", json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return [result]
    # Identity and labels are settled for every checkpoint before anything is scored or written.
    identities = []
    for ckpt in args.checkpoints:
        t = time.perf_counter()
        ident = checkpoint_identity(Path(ckpt))
        identities.append({**ident, "hash_seconds": time.perf_counter() - t})
    labels = assign_labels(args.checkpoints, identities)
    gold_decon = None
    if "gold" in args.parts and problems_by_suite:
        print("gold-span: eval contract + decontamination coverage (likelihood_code_eval)", flush=True)
        gold_decon = gold_decontamination(problems_by_suite, suite_paths, check=args.gold_decontamination_check,
                                          freeze_path=args.eval_freeze, ack_unavailable=args.ack_unavailable)
    controls: dict[str, Any] = {}
    if "controls" in args.parts and problems_by_suite:
        print("controls: canonical must pass, deliberate wrong answers must fail", flush=True)
        controls = run_controls(problems_by_suite, settings)
    receipts = []
    for ckpt, ident, label in zip(args.checkpoints, identities, labels, strict=True):
        receipt = run_checkpoint(Path(ckpt), args, ident=ident, label=label, anchor=anchor,
                                 problems_by_suite=problems_by_suite, suite_meta=suite_meta, controls=controls,
                                 settings=settings, overlap=overlap, gold_decon=gold_decon)
        receipt["infra_errors"] = infra_error_count(receipt)
        receipt["suites_unavailable"] = unavailable_suites(receipt)
        receipt = portable_value(receipt, REPO_ROOT)  # defence in depth: no absolute local path reaches a receipt
        _write_text_atomic(out_dir / f"{label}.baseline.json", json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        _write_text_atomic(out_dir / f"{label}.baseline.md", render_markdown(receipt))
        print(f"wrote {label}.baseline.json / .md", flush=True)
        receipts.append(receipt)
    write_index(out_dir, receipts)
    return receipts


def assign_labels(checkpoints: Sequence[Path], identities: Sequence[dict[str, Any]]) -> list[str]:
    """One label per checkpoint, unique within the invocation: the directory-derived label, suffixed with the first 8 hex
    digits of the combined weights fingerprint (``checkpoint_fingerprint``) when it collides, then with a counter if that
    still collides. The same directory passed twice is refused. Labels are compared case-folded (they name files, and
    Windows / macOS file systems are case-insensitive: ``run-0`` and ``RUN-0`` would be one file)."""
    resolved = [os.path.normcase(str(Path(c).resolve())) for c in checkpoints]
    dupes = sorted({r for r in resolved if resolved.count(r) > 1})
    if dupes:
        raise BaselineError(f"the same checkpoint is listed twice: {[path_label(d) for d in dupes]}")
    base = [str(i["label"]) for i in identities]
    folded = [b.casefold() for b in base]
    taken: set[str] = set()
    labels: list[str] = []
    for b, ident in zip(base, identities, strict=True):
        label = b if folded.count(b.casefold()) == 1 else f"{b}-{ident['weights_fingerprint']['weights_sha256'][:8]}"
        candidate, n = label, 2
        while candidate.casefold() in taken or (candidate.casefold() in folded and candidate.casefold() != b.casefold()):
            candidate = f"{label}-{n}"
            n += 1
        taken.add(candidate.casefold())
        labels.append(candidate)
    return labels


def unavailable_suites(receipt: dict[str, Any]) -> list[str]:
    """Requested suites that produced no measurement: the dataset was missing or failed its freeze check (any run), or
    the suite was UNMEASURED, or some of its samples were skipped, for a missing toolchain although execution was
    permitted."""
    out = {k for k, v in (receipt.get("eval_datasets") or {}).items() if v.get("status") == "UNMEASURED"}
    executing = (receipt.get("settings") or {}).get("execution_backend") not in (None, "none")
    if executing:
        out |= {k for k, v in ((receipt.get("pass_at_1") or {}).get("suites") or {}).items()
                if v.get("status") != "ok" or v.get("toolchain_skipped")}
        out |= {k for k, v in (receipt.get("controls") or {}).items()
                if isinstance(v, dict) and v.get("status") not in (None, "ok")}
    return sorted(out)


def _count_comparable(pairs: Sequence[dict[str, Any]]) -> int:
    n = 0
    for p in pairs:
        n += int((p.get("anchor") or {}).get("status") == "comparable")
        n += int((p.get("gold_span_bpb") or {}).get("status") == "comparable")
        n += sum(1 for v in (p.get("pass_at_1") or {}).values() if v.get("status") == "comparable")
    return n


def infra_error_count(receipt: dict[str, Any]) -> int:
    """Executions that ended in ``infra_error`` (model samples and controls); any makes the CLI exit non-zero."""
    n = 0
    for s in ((receipt.get("pass_at_1") or {}).get("suites") or {}).values():
        n += int(s.get("infra_errors") or 0)
    for c in (receipt.get("controls") or {}).values():
        n += int(c.get("infra_errors") or 0)
    return n


EXIT_INFRA = 3
EXIT_REFUSED = 2
EXIT_INCOMPLETE = 4


def main(argv: Optional[Sequence[str]] = None) -> Any:
    args = _parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)  # the arguments actually parsed (recorded in receipts)
    if args.command == "build-anchor":
        m = build_anchor(args.shard_manifest, args.out, languages=args.languages, chars_per_language=args.chars_per_language,
                         max_doc_chars=args.max_doc_chars, seed=args.seed)
        print(json.dumps({"anchor_id": m["anchor_id"], "docs_sha256": m["docs_sha256"], "n_docs": m["n_docs"]}, indent=2))
        return m
    if args.command == "compare":
        receipts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.receipts]
        result = compare_receipts(receipts, [f"{i}:{Path(p).name}" for i, p in enumerate(args.receipts)])
        text = json.dumps(result, indent=2) + "\n"
        if args.out is not None:
            _write_text_atomic(Path(args.out), text)
        print(text, end="")
        return result
    return _run(args)


def exit_code(args_command: str, result: Any) -> int:
    """0 = clean; ``EXIT_REFUSED`` (2) = ``compare`` refused a pair or found nothing comparable; ``EXIT_INFRA`` (3) = a run
    hit infrastructure errors; ``EXIT_INCOMPLETE`` (4) = a requested suite was not measured (dataset missing or failing its
    freeze check, or no toolchain while execution was permitted)."""
    if args_command == "compare":
        return EXIT_REFUSED if result.get("refused") or not result.get("comparable") else 0
    if args_command == "run" and isinstance(result, list):
        if any(int(r.get("infra_errors") or 0) for r in result):
            return EXIT_INFRA
        if any(r.get("suites_unavailable") for r in result):
            return EXIT_INCOMPLETE
    return 0


def cli(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    result = main(argv)
    command = next((a for a in argv if not a.startswith("-")), "")
    code = exit_code(command, result)
    if code == EXIT_INFRA:
        print("infrastructure errors occurred (see infra_errors in the receipts): exit 3", file=sys.stderr)
    elif code == EXIT_REFUSED:
        print(f"{result['refused']} comparison(s) refused, {result['comparable']} comparable: exit 2", file=sys.stderr)
    elif code == EXIT_INCOMPLETE:
        print("requested suite(s) not measured (see suites_unavailable in the receipts): exit 4", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(cli())
