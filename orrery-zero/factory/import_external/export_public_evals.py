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
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

ROOT_ENV = "ORRERY_PUBLIC_EVAL_ROOT"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = "orrery-public-evals-v1"
EXPORT_NAME = "problems.jsonl"
STAGING = ".staging"
_SHA_RX = re.compile(r"^[0-9a-f]{40}$")
_NAME_RX = re.compile(r"^[a-z0-9_]+$")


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

# Public sets that are not exported, with the reason.  Never replaced by an unofficial copy.
SKIPPED: dict[str, str] = {
    "apps": "official release is the hendrycks/apps archive (not on the Hub); codeparrot/apps is a third-party copy "
            "(and a loading-script repo), so it is not substituted",
    "tau2": "official source is the sierra-research/tau2-bench GitHub repo; no official Hub dataset repo exists "
            "(HuggingFaceH4/tau2-bench-data and similar are third-party copies)",
    "mcp_universe": "official source is the SalesforceAIResearch/MCP-Universe GitHub repo; no official Hub dataset "
                    "repo exists (the Hub entries found are third-party)",
    "intercode": "official source is the princeton-nlp/intercode GitHub repo; no official Hub dataset repo exists "
                 "(the Hub entries found are third-party)",
    "nl2bash": "official source is the TellinaTool/nl2bash GitHub repo; jiacheng-ye/nl2bash on the Hub is a third-party "
               "loading-script copy",
    "shio": "no official source could be identified (no Hub dataset repo of that name; unverifiable), nothing exported",
}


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
    if suffix == ".jsonl":
        return _read_json_lines(p)
    if suffix == ".json":
        return _read_json(p)
    if suffix == ".csv":
        return _read_csv(p)
    raise ExportError(f"unsupported data file type {p.name}: only parquet, jsonl, json and csv are read")


def _validate_spec(name: str, spec: dict[str, Any]) -> None:
    if not _NAME_RX.match(name):
        raise ExportError(f"bad set name {name!r}")
    for key in ("revision", "card_revision"):
        if key in spec and not _SHA_RX.match(spec[key]):
            raise ExportError(f"{name}: {key} must be a full 40-hex commit sha, not {spec[key]!r}")
    if ("files" in spec) == ("file_regex" in spec):
        raise ExportError(f"{name}: exactly one of files / file_regex is required")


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


def _export_one(hub: Any, name: str, spec: dict[str, Any], root: Path) -> tuple[dict[str, Any], Path]:
    """Downloads, writes ``<root>/<name>/problems.jsonl.tmp`` and returns (manifest entry, tmp path)."""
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
        shutil.rmtree(root / STAGING / name, ignore_errors=True)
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
               log: Any = print) -> dict[str, str]:
    """Exports/verifies every spec (or those in ``only``); returns ``{name: status}`` with status exported, verified or
    an ``ERROR: ...`` text.  Never raises for one bad set: the others still run."""
    root = Path(root)
    hub = hub if hub is not None else Hub()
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
            status[name] = _do_set(hub, name, spec, root, manifest, force)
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


def _do_set(hub: Any, name: str, spec: dict[str, Any], root: Path, manifest: dict[str, Any], force: bool) -> str:
    target = root / name / EXPORT_NAME
    known = manifest["sets"].get(name)
    if target.is_file() and not force:
        if known is None:
            raise ExportError(f"{target} exists but the manifest has no entry for {name}: refusing to adopt it (--force)")
        if known.get("revision") != spec["revision"] or known.get("hf_dataset") != spec["repo"]:
            raise ExportError(f"{name}: the manifest pins {known.get('hf_dataset')}@{known.get('revision')} but the "
                              f"script pins {spec['repo']}@{spec['revision']} (--force re-exports)")
        got = sha256_file(target)
        if got != known["sha256"]:
            raise ExportError(f"{name}: {target} has sha256 {got}, the manifest says {known['sha256']}")
        return "verified"
    entry, tmp = _export_one(hub, name, spec, root)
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
            print(f"{n}: {s['repo']}@{s['revision']} [{s['split']}]")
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
