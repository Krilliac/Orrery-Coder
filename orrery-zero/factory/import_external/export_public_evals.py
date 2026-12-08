"""Export the public eval sets that the DeconGate freezes (``evalsets:<name>/problems.jsonl``).

Run as ``python -m import_external.export_public_evals --root <dir>`` (or set ``ORRERY_PUBLIC_EVAL_ROOT``) from the
``orrery-zero/factory`` directory.  For every set in ``SPECS`` the script downloads the pinned revision of the official
Hugging Face dataset repo (data files only: parquet, jsonl, json-lines, csv; nothing from a repo is ever executed and no
dataset loading script is run), normalises the rows to one JSON object per line and writes ``<root>/<name>/problems.jsonl``
plus ``<root>/manifest.json`` (repo, revision, split, rows, licence as stated on the card, sha256 of every source file and
of the export).

* Idempotent: an export that already exists is only re-hashed and compared with the manifest, with no network access.  A
  file that differs from the manifest, a file with no manifest entry, or a manifest entry from another pin is an error
  (``--force`` re-exports).  Exports are byte-deterministic (sorted keys, fixed separators, LF), so a clean re-export
  reproduces the manifest sha256.
* Official non-Hub sources (a GitHub repo pinned to a commit sha, fetched as the codeload archive, or an official release
  asset pinned by sha256) use ``"source": "archive"`` specs, ``tar.gz`` only (no shipped spec needs zip, whose random-access
  reader cannot be bounded by actual bytes).  The archive is read in place: nothing is extracted to disk, path-traversal
  entries refuse the whole archive, links are never followed, only data files are read and nothing from the archive is
  executed or imported.  Size limits count real bytes: the compressed download, the decompressed stream (a counting reader,
  ``MAX_DECOMPRESSED_BYTES``), the bytes a tar header (pax / GNU long-name payload) may consume while the next member is
  located (``MAX_HEADER_BYTES``) and every selected member's length against its declared size; the declared-size sums
  (``MAX_UNPACKED_BYTES``, ``MAX_MEMBERS``) are an early guard only.
* Downloads follow redirects hop by hop: every hop must be https on an allowlisted host (default port only, no query,
  params or fragment, clean path) and, when the pinned url carries a 40-hex commit sha, every hop must keep the same
  ``owner/repo`` prefix on GitHub and match that exact sha in its path.
* Writes only below ``--root`` (downloads are staged in ``<root>/.staging`` and removed afterwards).
* Sets with no official Hugging Face source are listed in ``SKIPPED`` with the reason and are never replaced by an
  unofficial copy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import io
import re
import shutil
import sys
import functools
import gzip
import tarfile
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

ROOT_ENV = "ORRERY_PUBLIC_EVAL_ROOT"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = "orrery-public-evals-v1"
EXPORT_NAME = "problems.jsonl"
STAGING = ".staging"
_SHA_RX = re.compile(r"^[0-9a-f]{40}$")
_NAME_RX = re.compile(r"^[a-z0-9_]+$")
_SHA256_RX = re.compile(r"^[0-9a-f]{64}$")


class ExportError(Exception):
    """A set could not be exported or verified."""


# Each spec: ``repo`` (official HF dataset repo), ``revision`` (commit sha that is downloaded), optional ``card_revision``
# (the revision whose card states the licence, when ``revision`` is a derived branch), ``files`` (exact repo paths) or
# ``file_regex`` (matched against the repo file list at the pinned revision), ``split`` (what the export holds),
# optional ``keep`` / ``drop`` (top-level columns) and ``tag_source`` (add ``source_file`` to every row).
SPECS: dict[str, dict[str, Any]] = {
    # ---- public code sets (decon.PUBLIC_EVAL_SETS)
    "humaneval": {"repo": "openai/openai_humaneval", "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                  "files": ["openai_humaneval/test-00000-of-00001.parquet"], "split": "test"},
    "humaneval_plus": {"repo": "evalplus/humanevalplus", "revision": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
                       "files": ["data/test-00000-of-00001-5973903632b82d40.parquet"], "split": "test"},
    "mbpp": {"repo": "google-research-datasets/mbpp", "revision": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
             "files": ["full/prompt-00000-of-00001.parquet", "full/train-00000-of-00001.parquet",
                       "full/validation-00000-of-00001.parquet", "full/test-00000-of-00001.parquet"],
             "split": "full config, all splits (prompt+train+validation+test)"},
    "mbpp_plus": {"repo": "evalplus/mbppplus", "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
                  "files": ["data/test-00000-of-00001-d5781c9c51e02795.parquet"], "split": "test"},
    "multipl_e": {"repo": "nuprl/MultiPL-E", "revision": "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2",
                  "file_regex": r"^(humaneval|mbpp)-[a-z]+/test-\d+-of-\d+\.parquet$",
                  "split": "test, every humaneval-<lang> and mbpp-<lang> config"},
    "codecontests": {"repo": "deepmind/code_contests", "revision": "802411c3010cb00d1b05bad57ca77365a3c699d6",
                     "file_regex": r"^data/(valid|test)-\d+-of-\d+-[0-9a-f]+\.parquet$",
                     "keep": ["name", "description", "source", "difficulty", "cf_contest_id", "cf_index", "cf_points",
                              "cf_rating", "cf_tags", "public_tests", "solutions"],
                     "split": "validation+test (generated/private tests and incorrect solutions dropped)"},
    "livecodebench": {"repo": "livecodebench/code_generation_lite", "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
                      "file_regex": r"^test\d?\.jsonl$", "drop": ["private_test_cases"],
                      "split": "test, releases v1-v6 (private_test_cases dropped: compressed blobs)"},
    "ds1000": {"repo": "xlangai/DS-1000", "revision": "5971d92ccc491efd513c72e5f80e1e97a07a269b",
               "files": ["test.jsonl"], "split": "test"},
    "cruxeval": {"repo": "cruxeval-org/cruxeval", "revision": "b96af0450242eb4da433032b90998f25588a5d0f",
                 "files": ["test.jsonl"], "split": "test"},
    "bfcl": {"repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
             "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
             "file_regex": r"^(possible_answer/)?BFCL_v3_[a-z_]+\.json$", "tag_source": True,
             "split": "v3 question files plus possible_answer files"},
    "nl2sh_alfa": {"repo": "westenfelder/NL2SH-ALFA", "revision": "a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba",
                   "files": ["test.csv"], "split": "test"},
    # eval = the human-annotated test config (data/eval); GCS, UCS and NL2CMD are the training configs and are not read.
    "shio": {"repo": "jragsdale1/ShIO-bash-26.1", "revision": "874dab0b804daaf4334fc56f1062ad52338347d9",
             "files": ["data/eval/single.ndjson"], "split": "eval config, test split (data/eval/*.ndjson)"},
    # ---- English sets
    "hellaswag": {"repo": "Rowan/hellaswag", "revision": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
                  "files": ["data/validation-00000-of-00001.parquet"], "split": "validation"},
    "arc_easy": {"repo": "allenai/ai2_arc", "revision": "210d026faf9955653af8916fad021475a3f00453",
                 "files": ["ARC-Easy/test-00000-of-00001.parquet"], "split": "ARC-Easy test"},
    "arc_challenge": {"repo": "allenai/ai2_arc", "revision": "210d026faf9955653af8916fad021475a3f00453",
                      "files": ["ARC-Challenge/test-00000-of-00001.parquet"], "split": "ARC-Challenge test"},
    # ybisk/piqa ships only a loading script (piqa.py) whose data URLs are outside the Hub.  The Hub's own parquet
    # conversion of that repo (refs/convert/parquet, pinned by sha) holds the data files, so no script is run.
    "piqa": {"repo": "ybisk/piqa", "revision": "142c51238b3ca2bc61e9a075913871b8b600e8e1",
             "card_revision": "2e8ac2dffd59bac8c3c6714948f4c551a0848bb0",
             "files": ["plain_text/validation/0000.parquet"], "split": "validation (Hub parquet conversion)"},
    "winogrande": {"repo": "allenai/winogrande", "revision": "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
                   "files": ["winogrande_xl/validation-00000-of-00001.parquet"], "split": "winogrande_xl validation"},
    "lambada": {"repo": "EleutherAI/lambada_openai", "revision": "900124bf3b8235c6daf21033af9948b3f07346c4",
                "files": ["default/test/default.parquet"], "split": "test (OpenAI version)"},
    "boolq": {"repo": "google/boolq", "revision": "35b264d03638db9f4ce671b711558bf7ff0f80d5",
              "files": ["data/validation-00000-of-00001.parquet"], "split": "validation"},
}

# Official non-Hub sources.  GitHub specs are pinned to a commit sha (``revision``) and fetched from codeload; the APPS
# release asset is pinned by ``archive_sha256``.  ``strip`` removes the archive's top directory from member names.
_GH = "https://github.com/"
_CODELOAD = "https://codeload.github.com/"
_LICENSE_RX = r"^LICENSE(\.txt|\.md)?$"
SPECS.update({
    "apps": {"source": "archive", "repo_url": _GH + "hendrycks/apps",
             "url": "https://people.eecs.berkeley.edu/~hendrycks/APPS.tar.gz", "format": "tar.gz", "strip": 0,
             "archive_sha256": "6ef8e98ecca10b0159df0da4b524ecc1ca782a3b9473c57fc547ebccbbc2d0ca", "mode": "problem_dirs", "dir_regex": r"^APPS/test/(\d+)/",
             "dir_files": {"question.txt": "question", "solutions.json": "solutions",
                           "metadata.json": "metadata", "starter_code.py": "starter_code"},
             "license_url": _CODELOAD + "hendrycks/apps/tar.gz/362aedc3c71cd7d9bd2fc96a6c80e11dbc38c7a5",
             "license_format": "tar.gz", "license_strip": 1, "license_regex": _LICENSE_RX,
             "license_note": "LICENSE of hendrycks/apps at 362aedc3c71c (the release README links the archive)",
             "split": "test (5000 problems) of the official APPS.tar.gz release; input_output.json (1.1 GB of test I/O numbers) not exported"},
    "tau2": {"source": "archive", "repo_url": _GH + "sierra-research/tau2-bench",
             "revision": "65e418bb7cea9cbf546811ac9ec96e7f4468e6c4", "format": "tar.gz", "strip": 1, "mode": "files",
             "url": _CODELOAD + "sierra-research/tau2-bench/tar.gz/65e418bb7cea9cbf546811ac9ec96e7f4468e6c4",
             "member_regex": r"^data/tau2/domains/(airline|banking_knowledge|intake|mock|retail|telecom)/tasks\.json$",
             "license_regex": _LICENSE_RX, "tag_source": True,
             "split": "task definitions (domains/*/tasks.json; voice, db and result files not read)"},
    "mcp_universe": {"source": "archive", "repo_url": _GH + "SalesforceAIResearch/MCP-Universe",
                     "revision": "0df6c42717f2a618d34f5b271efd05be462b9e4d", "format": "tar.gz", "strip": 1, "mode": "files",
                     "url": _CODELOAD + "SalesforceAIResearch/MCP-Universe/tar.gz/0df6c42717f2a618d34f5b271efd05be462b9e4d",
                     "member_regex": r"^mcpuniverse/benchmark/configs/(mcpuniverse|mcpmark/configs)/.*\.json$",
                     "license_regex": r"^LICENSE(\.txt|\.md)?$", "tag_source": True,
                     "split": "benchmark task definitions (mcpuniverse/*/*.json, mcpmark/configs/**/*.json)"},
    "intercode": {"source": "archive", "repo_url": _GH + "princeton-nlp/intercode",
                  "revision": "c3e46d827cfc9d4c704ec078f7abf9f41e3191d8", "format": "tar.gz", "strip": 1, "mode": "files",
                  "url": _CODELOAD + "princeton-nlp/intercode/tar.gz/c3e46d827cfc9d4c704ec078f7abf9f41e3191d8",
                  "member_regex": r"^data/(nl2bash/[a-z0-9_]+\.json|sql/(bird/ic_bird|spider/ic_spider_dev|wikisql/ic_wikisql_dev)\.json)$",
                  "license_regex": r"^LICENSE(\.txt|\.md)?$", "tag_source": True,
                  "split": "bash (data/nl2bash) and sql (bird, spider dev, wikisql dev) task files"},
    "nl2bash": {"source": "archive", "repo_url": _GH + "TellinaTool/nl2bash",
                "revision": "d6b9f5bdff45621d190134e31ab63b7bf7002190", "format": "tar.gz", "strip": 1, "mode": "pairs",
                "url": _CODELOAD + "TellinaTool/nl2bash/tar.gz/d6b9f5bdff45621d190134e31ab63b7bf7002190",
                "pairs": [["data/bash/all.nl", "nl"], ["data/bash/all.cm", "cm"]],
                "license_regex": r"^(LICENSE|data/bash/LICENSE)$",
                "split": "data/bash/all.nl + all.cm (the whole corpus; repo GPL-3.0, data directory MIT; eval/decon use only)"},
})

# Public sets that are not exported, with the reason.  Never replaced by an unofficial copy.
SKIPPED: dict[str, str] = {}


class Hub:
    """The Hugging Face Hub, reduced to what the exporter needs.  Tests substitute a fake with the same three methods."""

    def card_license(self, repo: str, revision: str) -> Optional[str]:
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(repo, revision=revision)
        lic = getattr(getattr(info, "card_data", None), "license", None)
        if not lic:
            return None
        return ",".join(lic) if isinstance(lic, (list, tuple)) else str(lic)

    def list_files(self, repo: str, revision: str) -> list[str]:
        from huggingface_hub import HfApi
        return sorted(HfApi().list_repo_files(repo, repo_type="dataset", revision=revision))

    def download(self, repo: str, filename: str, revision: str, local_dir: Path) -> Path:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=revision,
                                    local_dir=str(local_dir)))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(v: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None, bytes refused (an export holds text only)."""
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (bytes, bytearray)):
        raise ExportError("binary value in a data file: an export holds text only")
    return v


def _read_parquet(p: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ExportError("pyarrow is required to read parquet files") from exc
    pf = pq.ParquetFile(str(p))
    for batch in pf.iter_batches(batch_size=256):
        yield from batch.to_pylist()


def _read_json_lines(p: Path) -> Iterator[Any]:
    with open(p, "r", encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ExportError(f"{p.name}: line {no} is not valid JSON") from exc


def _read_json(p: Path) -> Iterator[Any]:
    """``.json`` files: one document (array or object) or, as the BFCL files are, one JSON object per line."""
    text = p.read_text(encoding="utf-8")
    try:
        doc = json.loads(text)
    except ValueError:
        yield from _read_json_lines(p)
        return
    if isinstance(doc, list):
        yield from doc
    else:
        yield doc


def _read_csv(p: Path) -> Iterator[dict[str, Any]]:
    csv.field_size_limit(1 << 26)
    with open(p, "r", encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


def read_rows(p: Path) -> Iterator[Any]:
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return _read_parquet(p)
    if suffix in (".jsonl", ".ndjson"):
        return _read_json_lines(p)
    if suffix == ".json":
        return _read_json(p)
    if suffix == ".csv":
        return _read_csv(p)
    raise ExportError(f"unsupported data file type {p.name}: only parquet, jsonl, ndjson, json and csv are read")


def _validate_spec(name: str, spec: dict[str, Any]) -> None:
    if not _NAME_RX.match(name):
        raise ExportError(f"bad set name {name!r}")
    if spec.get("source") == "archive":
        _validate_archive_spec(name, spec)
        return
    for key in ("revision", "card_revision"):
        if key in spec and not _SHA_RX.match(spec[key]):
            raise ExportError(f"{name}: {key} must be a full 40-hex commit sha, not {spec[key]!r}")
    if ("files" in spec) == ("file_regex" in spec):
        raise ExportError(f"{name}: exactly one of files / file_regex is required")


def _validate_archive_spec(name: str, spec: dict[str, Any]) -> None:
    rev, sha = spec.get("revision"), spec.get("archive_sha256")
    if rev is None and sha is None:
        raise ExportError(f"{name}: an archive spec needs a 40-hex commit sha (revision) or an archive_sha256 pin")
    if rev is not None and not _SHA_RX.match(rev):
        raise ExportError(f"{name}: revision must be a full 40-hex commit sha, not {rev!r}")
    if sha is not None and not _SHA256_RX.match(sha):
        raise ExportError(f"{name}: archive_sha256 must be 64 hex digits")
    _check_url(
        spec["url"],
        pin=rev,
        repo_prefix=_url_repo_prefix(spec["repo_url"]) if (rev is not None and spec.get("repo_url")) else None,
    )
    if spec.get("license_url"):
        _check_url(spec["license_url"], pin=_url_pin(spec["license_url"]))
    if spec.get("format") != "tar.gz":
        raise ExportError(f"{name}: format must be tar.gz (zip is not supported)")
    if spec.get("license_url") and spec.get("license_format") != "tar.gz":
        raise ExportError(f"{name}: license_format must be tar.gz (zip is not supported)")
    mode = spec.get("mode")
    if mode == "files":
        need = "member_regex"
    elif mode == "pairs":
        need = "pairs"
    elif mode == "problem_dirs":
        need = "dir_files"
    else:
        raise ExportError(f"{name}: unknown archive mode {mode!r}")
    if need not in spec:
        raise ExportError(f"{name}: mode {mode} needs {need}")
    if not spec.get("license_regex"):
        raise ExportError(f"{name}: license_regex is required: the licence is recorded from the archive")


def _resolve_files(hub: Any, spec: dict[str, Any]) -> list[str]:
    if "files" in spec:
        return list(spec["files"])
    rx = re.compile(spec["file_regex"])
    found = [f for f in hub.list_files(spec["repo"], spec["revision"]) if rx.match(f)]
    if not found:
        raise ExportError(f"{spec['repo']}@{spec['revision'][:10]}: no file matches {spec['file_regex']}")
    return sorted(found)


def _shape(row: Any, spec: dict[str, Any], source_file: str) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ExportError(f"{source_file}: a record is not a JSON object")
    out = dict(row)
    keep, drop = spec.get("keep"), spec.get("drop")
    if keep is not None:
        out = {k: v for k, v in out.items() if k in keep}
    if drop:
        out = {k: v for k, v in out.items() if k not in drop}
    if spec.get("tag_source"):
        out["source_file"] = source_file
    return _clean(out)


def _line(row: dict[str, Any]) -> bytes:
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _drop_staging(root: Path, name: str) -> None:
    """Removes ``<root>/.staging/<name>`` and, when nothing else is staged, ``<root>/.staging`` itself (every exit path)."""
    shutil.rmtree(root / STAGING / name, ignore_errors=True)
    try:
        (root / STAGING).rmdir()
    except OSError:
        pass


def _export_one(hub: Any, fetcher: Any, name: str, spec: dict[str, Any], root: Path) -> tuple[dict[str, Any], Path]:
    """Downloads, writes ``<root>/<name>/problems.jsonl.tmp`` and returns (manifest entry, tmp path)."""
    if spec.get("source") == "archive":
        out_dir = root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / (EXPORT_NAME + ".tmp")
        try:
            return _export_archive(fetcher, name, spec, root, tmp), tmp
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        finally:
            _drop_staging(root, name)
    files = _resolve_files(hub, spec)
    stage = root / STAGING / name
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (EXPORT_NAME + ".tmp")
    sources: list[dict[str, Any]] = []
    rows = 0
    h = hashlib.sha256()
    try:
        with open(tmp, "wb") as fh:
            for f in files:
                stage.mkdir(parents=True, exist_ok=True)
                local = hub.download(spec["repo"], f, spec["revision"], stage)
                sources.append({"file": f, "sha256": sha256_file(local), "bytes": local.stat().st_size})
                for row in read_rows(local):
                    data = _line(_shape(row, spec, f))
                    fh.write(data)
                    h.update(data)
                    rows += 1
                os.remove(local)
        if rows == 0:
            raise ExportError(f"{name}: the data files held no rows")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        _drop_staging(root, name)
    lic = hub.card_license(spec["repo"], spec.get("card_revision", spec["revision"]))
    entry = {"hf_dataset": spec["repo"], "revision": spec["revision"], "split": spec["split"], "rows": rows,
             "license": lic if lic else "not stated on the dataset card",
             "sha256": h.hexdigest(), "path": f"{name}/{EXPORT_NAME}", "sources": sources}
    if "card_revision" in spec:
        entry["card_revision"] = spec["card_revision"]
    for key in ("keep", "drop"):
        if key in spec:
            entry[f"columns_{key}"] = list(spec[key])
    return entry, tmp


# --------------------------------------------------------------------------- archive sources

ALLOWED_HOSTS = ("codeload.github.com", "github.com", "people.eecs.berkeley.edu")
_GITHUB_HOSTS = frozenset({"codeload.github.com", "github.com"})
MAX_ARCHIVE_BYTES = 2 << 30     # compressed download
MAX_MEMBER_BYTES = 512 << 20    # one selected member
MAX_UNPACKED_BYTES = 8 << 30    # sum of every member's declared size (early tar-bomb guard)
MAX_MEMBERS = 500_000
MAX_DECOMPRESSED_BYTES = MAX_UNPACKED_BYTES + (256 << 20)  # real bytes out of the gzip stream (declared sizes + headers/padding)
MAX_HEADER_BYTES = 1 << 20      # bytes consumed locating one member beyond skipping the previous one (pax / GNU long-name payloads)
_PIN_RX = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])")


def _path_segments(path: str) -> list[str]:
    """Split a URL path into segments, refusing backslashes, empty segments, encoded slashes/delimiters, or dot-segments."""
    from urllib.parse import unquote
    if not path.startswith("/") or "\\" in path or "//" in path:
        raise ExportError(f"unsafe url path {path!r}")
    raw_segs = path.lstrip("/").split("/")
    if any(s in ("", ".", "..") for s in raw_segs):
        raise ExportError(f"unsafe url path {path!r}")
    decoded = path
    while True:
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    if any(ch in decoded for ch in ("?", "#", ";", "\\")) or "//" in decoded:
        raise ExportError(f"unsafe url path {path!r}")
    dec_segs = decoded.lstrip("/").split("/")
    if len(dec_segs) != len(raw_segs) or any(s in ("", ".", "..") for s in dec_segs):
        raise ExportError(f"unsafe url path {path!r}")
    return raw_segs


def _url_pin(url: str) -> Optional[str]:
    """The 40-hex commit sha a pinned download url carries in its path (None for a release asset pinned by archive_sha256)."""
    from urllib.parse import urlparse
    u = urlparse(url)
    path = u.path
    if (u.hostname or "") in _GITHUB_HOSTS:
        segs = [s for s in path.split("/") if s]
        path = "/".join(segs[2:])
    m = _PIN_RX.search(path)
    return m.group(0) if m else None


def _url_repo_prefix(url: str) -> Optional[tuple[str, str]]:
    """``(owner, repo)`` (casefolded) for a GitHub / codeload archive URL, else None."""
    from urllib.parse import urlparse
    u = urlparse(url)
    if (u.hostname or "") not in _GITHUB_HOSTS:
        return None
    segs = _path_segments(u.path)
    if len(segs) < 2:
        return None
    return (segs[0].casefold(), segs[1].casefold())


def _check_url(url: str, pin: Optional[str] = None, repo_prefix: Optional[tuple[str, str]] = None) -> None:
    """https only, default port, allowlisted host, no query/params/fragment/userinfo, clean path; with ``repo_prefix``
    the url must stay on GitHub under the same ``owner/repo`` prefix; with ``pin`` the path must end in that exact
    40-hex commit sha (or ``<sha>.tar.gz``) and carry no other sha."""
    from urllib.parse import urlparse
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ExportError(f"{url!r}: download urls may not contain whitespace or control characters")
    u = urlparse(url)
    try:
        port = u.port
    except ValueError:
        port = -1
    if (u.scheme != "https" or (u.hostname or "") not in ALLOWED_HOSTS or port not in (None, 443)
            or u.username is not None or u.password is not None):
        raise ExportError(f"{url}: only https downloads from {', '.join(ALLOWED_HOSTS)} are allowed")
    if u.query or u.fragment or u.params or "?" in url or "#" in url or ";" in url:
        raise ExportError(f"{url}: download urls and redirects may not carry a query, params or fragment")
    segs = _path_segments(u.path)
    if repo_prefix is not None:
        if (u.hostname or "") not in _GITHUB_HOSTS or len(segs) < 3 or (segs[0].casefold(), segs[1].casefold()) != repo_prefix:
            raise ExportError(f"{url}: redirect left the pinned owner/repo {repo_prefix[0]}/{repo_prefix[1]}")
    if pin is not None:
        tail_segs = segs[2:] if repo_prefix is not None else segs
        pins = _PIN_RX.findall("/".join(tail_segs))
        if pins != [pin] or not tail_segs or tail_segs[-1] not in (pin, f"{pin}.tar.gz"):
            raise ExportError(f"{url}: the url path does not match the pinned commit sha {pin}")


def _redirect_handler(pin: Optional[str], repo_prefix: Optional[tuple[str, str]] = None) -> Any:
    """A redirect handler that vets every hop with ``_check_url`` before it is followed (the default handler follows
    http, https and ftp redirects to any host)."""
    import urllib.request

    class CheckedRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
            for hdr in ("Location", "URI"):
                vals = headers.get_all(hdr) if hasattr(headers, "get_all") else ([headers.get(hdr)] if headers.get(hdr) else [])
                for loc in vals or ():
                    if any(ch in loc for ch in ("?", "#", ";")):
                        raise ExportError(f"{loc}: redirect Location may not carry a query, params or fragment")
            _check_url(newurl, pin, repo_prefix)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    return CheckedRedirects()


class Fetcher:
    """HTTPS download: allowlisted host, redirects vetted hop by hop, the final url re-checked, size cap.  Tests substitute a
    fake fetcher, or pass ``handlers`` (urllib handlers that stand in for the network) to exercise the real redirect logic."""

    def __init__(self, handlers: Iterable[Any] = ()):
        self._handlers = tuple(handlers)

    def fetch(self, url: str, dest: Path, max_bytes: int) -> None:
        import urllib.request
        _check_url(url)
        pin = _url_pin(url)
        repo_prefix = _url_repo_prefix(url)
        opener = urllib.request.build_opener(_redirect_handler(pin, repo_prefix), *self._handlers)
        req = urllib.request.Request(url, headers={"User-Agent": "orrery-export-public-evals"})
        total = 0
        with opener.open(req, timeout=120) as resp:
            _check_url(resp.geturl(), pin, repo_prefix)
            with open(dest, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ExportError(f"{url}: download exceeds the {max_bytes} byte cap")
                    fh.write(chunk)


def _safe_member_name(raw: str, strip: int) -> Optional[str]:
    """Normalised member name below the stripped top directory; None for the top directory itself.  An absolute path, a
    drive letter, a backslash or a ``..`` component anywhere in the archive refuses the whole archive."""
    if raw.startswith("/") or "\\" in raw or re.match(r"^[A-Za-z]:", raw):
        raise ExportError(f"unsafe archive member name {raw!r}: archive refused")
    parts = raw.split("/")
    if any(x == ".." for x in parts):
        raise ExportError(f"path-traversal archive member {raw!r}: archive refused")
    parts = [x for x in parts if x not in ("", ".")]
    parts = parts[strip:]
    return "/".join(parts) if parts else None


class _BoundedSource:
    """The gunzipped byte stream under ``tarfile.open(mode="r|")``, counted.  Two limits on real bytes: the total (a gzip bomb
    or a huge pax / GNU long-name payload cannot be read past it) and, while the next member is being located (``armed``), the
    bytes consumed beyond skipping the previous member (a header payload larger than ``MAX_HEADER_BYTES`` is refused before
    tarfile has buffered it)."""

    def __init__(self, raw: Any):
        self._raw = raw
        self.total = 0
        self._start = 0
        self._budget: Optional[int] = None

    def arm(self, budget: int) -> None:
        self._start, self._budget = self.total, budget

    def disarm(self) -> None:
        self._budget = None

    def read(self, n: int = -1) -> bytes:
        data = self._raw.read(n)
        self.total += len(data)
        if self.total > MAX_DECOMPRESSED_BYTES:
            raise ExportError("archive expands past the decompressed byte cap (compression bomb): archive refused")
        if self._budget is not None and self.total - self._start > self._budget:
            raise ExportError("archive member header (pax / GNU long-name payload) is oversized: archive refused")
        return data


def _read_member(tf: "tarfile.TarFile", m: "tarfile.TarInfo") -> bytes:
    """The bytes of one regular member; a stream that ends early is a refused (truncated) archive."""
    fh = tf.extractfile(m)
    if fh is None:
        raise ExportError(f"archive member {m.name} has no data: archive refused")
    try:
        return fh.read(m.size)
    except tarfile.TarError as exc:
        raise ExportError(f"archive member {m.name} is truncated ({exc}): archive refused") from exc


def _iter_archive(path: Path, fmt: str, strip: int) -> Iterator[tuple[str, str, int, Callable[[], bytes]]]:
    """Yields (name, kind, size, read) for every member; kind is file, link or other.  ``read`` must be called before
    advancing.  Nothing is extracted to disk.  Declared totals are checked as the archive is walked and real decompressed
    bytes are counted (``_BoundedSource``)."""
    if fmt != "tar.gz":
        raise ExportError(f"unsupported archive format {fmt!r}: tar.gz only")
    count = 0
    unpacked = 0
    with gzip.GzipFile(filename=str(path), mode="rb") as gz:
        src = _BoundedSource(gz)
        src.arm(MAX_HEADER_BYTES)
        try:
            tf = tarfile.open(fileobj=src, mode="r|")  # type: ignore[call-overload]
        except tarfile.TarError as exc:
            raise ExportError(f"unreadable archive: {exc}") from exc
        with tf:
            src.disarm()
            prev = 0
            while True:
                src.arm(((prev + 511) // 512) * 512 + MAX_HEADER_BYTES)
                try:
                    m = tf.next()
                except tarfile.TarError as exc:
                    raise ExportError(f"unreadable archive: {exc}") from exc
                src.disarm()
                if m is None:
                    return
                prev = max(m.size, 0)
                name = _safe_member_name(m.name, strip)
                count += 1
                unpacked += prev
                if count > MAX_MEMBERS or unpacked > MAX_UNPACKED_BYTES:
                    raise ExportError("archive has too many members or declares too much data (tar bomb guard): archive refused")
                if name is None:
                    continue
                kind = "link" if (m.issym() or m.islnk()) else "file" if m.isfile() else "other"
                yield name, kind, m.size, functools.partial(_read_member, tf, m)


def _select_members(path: Path, fmt: str, strip: int, rx: "re.Pattern[str]") -> Iterator[tuple[str, bytes]]:
    seen: set[str] = set()
    for name, kind, size, read in _iter_archive(path, fmt, strip):
        if not rx.search(name):
            continue
        if name in seen:  # a later member with the same name would silently replace the first one
            raise ExportError(f"archive member {name} occurs twice: archive refused")
        seen.add(name)
        if kind != "file":
            raise ExportError(f"archive member {name} is a {kind}, not a regular file: archive refused")
        if size > MAX_MEMBER_BYTES:
            raise ExportError(f"archive member {name} is {size} bytes, over the {MAX_MEMBER_BYTES} cap: archive refused")
        data = read()
        if len(data) != size:
            raise ExportError(f"archive member {name} is truncated: archive refused")
        yield name, data


def detect_license(text: str) -> str:
    low = text.casefold()
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0"
    if "gnu general public license" in low:
        return "GPL-3.0" if "version 3" in low else "GPL (version not detected)"
    if "mit license" in low or "permission is hereby granted, free of charge" in low:
        return "MIT"
    return "unrecognised licence text (see license_file_sha256)"


def _rows_from_member(name: str, data: bytes) -> Iterator[Any]:
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name.rsplit("/", 1)[-1] else ""
    text = data.decode("utf-8")
    if suffix == "json":
        doc = json.loads(text)
        if isinstance(doc, list):
            yield from doc
        else:
            yield doc
    elif suffix in ("jsonl", "ndjson"):
        for no, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ExportError(f"{name}: line {no} is not valid JSON") from exc
    elif suffix in ("csv", "tsv"):
        csv.field_size_limit(1 << 26)
        yield from csv.DictReader(io.StringIO(text, newline=""), delimiter="," if suffix == "csv" else "\t")
    elif suffix in ("txt", "yaml", "yml"):
        yield {"text": text}
    else:
        raise ExportError(f"unsupported archive data file {name}")


def _archive_licenses(path: Path, fmt: str, strip: int, regex: str) -> list[dict[str, str]]:
    out = []
    for name, data in _select_members(path, fmt, strip, re.compile(regex)):
        out.append({"file": name, "license": detect_license(data.decode("utf-8", "replace")),
                    "sha256": hashlib.sha256(data).hexdigest()})
    if not out:
        raise ExportError(f"no licence file matches {regex}: the licence must be recorded")
    return out


def _archive_row_stream(path: Path, spec: dict[str, Any], digest: "hashlib._Hash") -> Iterator[tuple[str, Any]]:
    """Yields (source_file, row) for the data members; ``digest`` accumulates (name, sha256) of every member read."""
    fmt, strip, mode = spec["format"], spec["strip"], spec["mode"]

    def note(name: str, data: bytes) -> None:
        digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())

    if mode == "files":
        found = sorted(_select_members(path, fmt, strip, re.compile(spec["member_regex"])))
        if not found:
            raise ExportError(f"no archive member matches {spec['member_regex']}")
        for name, data in found:
            note(name, data)
            for row in _rows_from_member(name, data):
                yield name, row
    elif mode == "pairs":
        files = dict(_select_members(path, fmt, strip, re.compile("^(" + "|".join(re.escape(f) for f, _ in spec["pairs"]) + ")$")))
        columns = []
        for fname, key in spec["pairs"]:
            if fname not in files:
                raise ExportError(f"archive member {fname} not found")
            note(fname, files[fname])
            columns.append((key, files[fname].decode("utf-8").split("\n")))
        for _k, lines in columns:
            if lines and lines[-1] == "":
                lines.pop()
        n = {len(lines) for _k, lines in columns}
        if len(n) != 1:
            raise ExportError(f"paired files have different line counts {sorted(n)}")
        for i in range(n.pop()):
            yield spec["pairs"][0][0], {key: lines[i] for key, lines in columns}
    else:  # problem_dirs: members of one problem directory are contiguous in the archive
        dir_rx = re.compile(spec["dir_regex"])
        wanted = spec["dir_files"]
        done: set[str] = set()
        cur: Optional[str] = None
        rec: dict[str, Any] = {}

        def flush() -> Optional[tuple[str, dict[str, Any]]]:
            if cur is None:
                return None
            done.add(cur)
            return cur, dict(rec, problem_id=cur)

        for name, kind, size, read in _iter_archive(path, fmt, strip):
            m = dir_rx.match(name)
            base = name.rsplit("/", 1)[-1]
            if not m or base not in wanted or name != m.group(0) + base:
                continue
            if kind != "file":
                raise ExportError(f"archive member {name} is a {kind}, not a regular file: archive refused")
            if size > MAX_MEMBER_BYTES:
                raise ExportError(f"archive member {name} is over the {MAX_MEMBER_BYTES} byte cap: archive refused")
            pid = m.group(1)
            if pid != cur:
                if pid in done:
                    raise ExportError(f"members of problem {pid} are not contiguous in the archive")
                out = flush()
                if out is not None:
                    yield out
                cur, rec = pid, {}
            data = read()
            if len(data) != size:
                raise ExportError(f"archive member {name} is truncated: archive refused")
            if wanted[base] in rec:
                raise ExportError(f"archive member {name} occurs twice in problem {pid}: archive refused")
            note(name, data)
            rec[wanted[base]] = json.loads(data) if base.endswith(".json") else data.decode("utf-8")
        out = flush()
        if out is not None:
            yield out


def _export_archive(fetcher: Any, name: str, spec: dict[str, Any], root: Path, tmp: Path) -> dict[str, Any]:
    stage = root / STAGING / name
    stage.mkdir(parents=True, exist_ok=True)
    arch = stage / "archive.bin"
    fetcher.fetch(spec["url"], arch, MAX_ARCHIVE_BYTES)
    arch_sha = sha256_file(arch)
    if "archive_sha256" in spec and arch_sha != spec["archive_sha256"]:
        raise ExportError(f"{name}: archive sha256 {arch_sha} does not match the pin {spec['archive_sha256']}")
    arch_bytes = arch.stat().st_size
    members = hashlib.sha256()
    rows = 0
    h = hashlib.sha256()
    with open(tmp, "wb") as fh:
        for source_file, row in _archive_row_stream(arch, spec, members):
            data = _line(_shape(row, spec, source_file))
            fh.write(data)
            h.update(data)
            rows += 1
    if rows == 0:
        raise ExportError(f"{name}: the archive held no rows")
    if spec.get("license_url"):
        lic_arch = stage / "license.bin"
        fetcher.fetch(spec["license_url"], lic_arch, MAX_ARCHIVE_BYTES)
        lics = _archive_licenses(lic_arch, spec["license_format"], spec["license_strip"], spec["license_regex"])
    else:
        lics = _archive_licenses(arch, spec["format"], spec["strip"], spec["license_regex"])
    lic_text = "; ".join(f"{x['license']} ({x['file']})" for x in lics)
    entry = {"source_type": "archive", "source_url": spec["repo_url"], "archive_url": spec["url"],
             "revision": spec.get("revision") or "sha256:" + spec["archive_sha256"],
             "archive_sha256": arch_sha, "archive_bytes": arch_bytes, "split": spec["split"], "rows": rows,
             "license": lic_text, "licenses": lics, "members_sha256": members.hexdigest(),
             "sha256": h.hexdigest(), "path": f"{name}/{EXPORT_NAME}"}
    if spec.get("license_note"):
        entry["license_note"] = spec["license_note"]
    for key in ("keep", "drop"):
        if key in spec:
            entry[f"columns_{key}"] = list(spec[key])
    return entry


def _pin_of_spec(spec: dict[str, Any]) -> tuple[str, str]:
    if spec.get("source") == "archive":
        return spec["repo_url"], spec.get("revision") or "sha256:" + spec["archive_sha256"]
    return spec["repo"], spec["revision"]


def _pin_of_entry(entry: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    return entry.get("source_url") or entry.get("hf_dataset"), entry.get("revision")


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema": MANIFEST_SCHEMA, "root_env": ROOT_ENV, "sets": {}, "skipped": {}}
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("schema") != MANIFEST_SCHEMA:
        raise ExportError(f"{path}: unknown manifest schema {m.get('schema')!r}")
    m.setdefault("sets", {})
    m.setdefault("skipped", {})
    return m


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["sets"] = dict(sorted(manifest["sets"].items()))
    manifest["skipped"] = dict(sorted(SKIPPED.items()))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii"))
    os.replace(tmp, path)


def export_all(root: Path, hub: Any = None, only: Optional[Iterable[str]] = None, force: bool = False,
               log: Any = print, fetcher: Any = None) -> dict[str, str]:
    """Exports/verifies every spec (or those in ``only``); returns ``{name: status}`` with status exported, verified or
    an ``ERROR: ...`` text.  Never raises for one bad set: the others still run."""
    root = Path(root)
    hub = hub if hub is not None else Hub()
    fetcher = fetcher if fetcher is not None else Fetcher()
    names = list(SPECS) if only is None else list(only)
    unknown = [n for n in names if n not in SPECS]
    if unknown:
        raise ExportError(f"unknown set(s) {unknown}; skipped sets cannot be exported: {sorted(SKIPPED)}")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / MANIFEST_NAME
    manifest = _load_manifest(manifest_path)
    status: dict[str, str] = {}
    for name in names:
        spec = SPECS[name]
        try:
            _validate_spec(name, spec)
            status[name] = _do_set(hub, fetcher, name, spec, root, manifest, force)
            _write_manifest(manifest_path, manifest)
        except Exception as exc:
            status[name] = f"ERROR: {type(exc).__name__}: {exc}"
        log(f"{name}: {status[name]}")
    _write_manifest(manifest_path, manifest)
    try:
        (root / STAGING).rmdir()
    except OSError:
        pass
    return status


def _do_set(hub: Any, fetcher: Any, name: str, spec: dict[str, Any], root: Path, manifest: dict[str, Any], force: bool) -> str:
    target = root / name / EXPORT_NAME
    known = manifest["sets"].get(name)
    if target.is_file() and not force:
        if known is None:
            raise ExportError(f"{target} exists but the manifest has no entry for {name}: refusing to adopt it (--force)")
        if _pin_of_entry(known) != _pin_of_spec(spec):
            raise ExportError(f"{name}: the manifest pins {_pin_of_entry(known)} but the script pins {_pin_of_spec(spec)} "
                              f"(--force re-exports)")
        got = sha256_file(target)
        if got != known["sha256"]:
            raise ExportError(f"{name}: {target} has sha256 {got}, the manifest says {known['sha256']}")
        return "verified"
    entry, tmp = _export_one(hub, fetcher, name, spec, root)
    if known is not None and not force and known.get("sha256") != entry["sha256"]:
        tmp.unlink(missing_ok=True)
        raise ExportError(f"{name}: a fresh export has sha256 {entry['sha256']}, the manifest says {known['sha256']}")
    os.replace(tmp, target)
    manifest["sets"][name] = entry
    return "exported"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="export_public_evals", description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", type=Path, default=None, help=f"export root (default: ${ROOT_ENV})")
    ap.add_argument("--only", nargs="*", default=None, help="export only these sets")
    ap.add_argument("--force", action="store_true", help="re-export even when a file or manifest entry exists")
    ap.add_argument("--list", action="store_true", help="print the sets and skipped sets, then exit")
    a = ap.parse_args(argv)
    if a.list:
        for n, s in SPECS.items():
            print(f"{n}: {_pin_of_spec(s)[0]}@{_pin_of_spec(s)[1]} [{s['split']}]")
        for n, why in sorted(SKIPPED.items()):
            print(f"{n}: SKIPPED ({why})")
        return 0
    root = a.root if a.root is not None else (Path(os.environ[ROOT_ENV]) if os.environ.get(ROOT_ENV) else None)
    if root is None:
        print(f"error: pass --root or set {ROOT_ENV}", file=sys.stderr)
        return 2
    try:
        status = export_all(root, only=a.only, force=a.force)
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    bad = {n: s for n, s in status.items() if s.startswith("ERROR")}
    for n, why in sorted(SKIPPED.items()):
        print(f"{n}: skipped ({why})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
