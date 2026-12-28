"""CLI for the v5 streaming source adapter.

  list-files  SOURCE            metadata only: files the spec would fetch (names, sizes when the Hub reports them)
  dry-run     SOURCE            list-files plus the plan (gated check, free-disk check); downloads nothing
  sample      SOURCE --out-dir  the ONLY command that downloads: stream the first N documents into a jsonl

SOURCE is a registry name (``sources/<name>.json``, checked first) or a path to a spec JSON.

``--max-docs`` is for SAMPLING.  The adapter does remember a resume offset per capped file, but each capped run
still re-downloads that file.

Exit codes: 0 ok, 2 usage/spec error, 3 gated dataset, 4 low disk space, 5 scratch dir in use, 6 source
disabled, 7 schema error (a configured field is missing from the data), 8 other data error (for example the
per-file download byte cap), 9 network / Hub HTTP error.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v5 import stream_source as ss  # noqa: E402


def _load(arg: str, revision: Optional[str]) -> ss.SourceSpec:
    registered = ss.default_sources_dir() / f"{arg}.json"
    return ss.load_spec(registered if registered.is_file() else Path(arg), revision=revision)


def _sizes(spec: ss.SourceSpec, files: list[str]) -> dict[str, Optional[int]]:
    from huggingface_hub import HfApi
    out: dict[str, Optional[int]] = {}
    for i in range(0, len(files), 100):
        for info in HfApi().get_paths_info(spec.dataset_id, files[i:i + 100], repo_type="dataset",
                                           revision=spec.revision):
            out[info.path] = getattr(info, "size", None)
    return out


def main(argv: Optional[list[str]] = None, lister=ss.hub_lister) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["list-files", "dry-run", "sample"])
    ap.add_argument("source")
    ap.add_argument("--revision", help="override the registry revision (40-hex SHA)")
    ap.add_argument("--max-docs", type=int, default=50)
    ap.add_argument("--max-files", type=int, default=None,
                    help="sample: files to read; overrides the spec's max_files, default 1 when neither is set")
    ap.add_argument("--smallest", action="store_true", help="sample: read only the smallest planned file")
    ap.add_argument("--out-dir", type=Path, default=None, help="sample: output dir (required)")
    ap.add_argument("--scratch-dir", type=Path, default=None, help="sample: download scratch (default: temp dir)")
    ap.add_argument("--min-free-gb", type=float, default=ss.DEFAULT_MIN_FREE_BYTES / 1024 ** 3)
    ap.add_argument("--no-sizes", action="store_true", help="skip the per-file size lookup")
    a = ap.parse_args(argv)
    try:
        spec = _load(a.source, a.revision)
        floor = int(a.min_free_gb * 1024 ** 3)
        if a.command in ("list-files", "dry-run"):
            files = ss.plan_files(spec, lister)
            sizes = {} if a.no_sizes else _sizes(spec, files)
            for f in files:
                print(f"{f}\t{sizes.get(f, '')}")
            print(f"# {spec.name}: {len(files)} files, family={spec.family}, provenance={spec.provenance}, "
                  f"revision={spec.revision}", file=sys.stderr)
            if a.command == "dry-run":
                import shutil
                free = shutil.disk_usage(a.scratch_dir or tempfile.gettempdir()).free
                print(f"# free disk {free / 1024 ** 3:.1f} GB, floor {a.min_free_gb:.1f} GB: "
                      f"{'ok' if free >= floor else 'WOULD REFUSE'}", file=sys.stderr)
            return 0
        if a.out_dir is None:
            ap.error("sample needs --out-dir")
        override: dict = {"max_files": a.max_files or spec.max_files or 1}
        if a.smallest:
            planned = ss.plan_files(spec, lister)
            sizes = _sizes(spec, planned)
            pick = min(planned, key=lambda f: (sizes.get(f) or 0, f))
            print(f"# smallest file: {pick} ({sizes.get(pick)} bytes)", file=sys.stderr)
            override = {"max_files": 1, "file_globs": ["".join(f"[{c}]" if c in "*?[" else c for c in pick)],
                        "exclude_globs": []}
        spec = ss.parse_spec({**spec.to_dict(), **override})
        a.out_dir.mkdir(parents=True, exist_ok=True)
        out = a.out_dir / f"{spec.name}.sample.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            scratch = a.scratch_dir or Path(tmp) / "scratch"
            state = Path(tmp) / "state.json"
            stats: dict = {}
            n = 0
            with open(out, "w", encoding="utf-8", newline="\n") as fh:
                for doc in ss.iter_documents(spec, scratch, state, lister=lister, min_free_bytes=floor,
                                             max_docs=a.max_docs, stats=stats):
                    fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    n += 1
            partial = ss.partial_files(state)
            partial_docs = sum(record["docs"] for record in partial.values())
            print(f"partial files={len(partial)}, emitted docs={partial_docs}", file=sys.stderr)
        print(f"wrote {n} docs to {out}; stats {stats}", file=sys.stderr)
        return 0
    except (ss.SpecError, ss.StateMismatchError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ss.SchemaError as exc:
        print(f"schema: {exc}", file=sys.stderr)
        return 7
    except ss.GatedError as exc:
        print(f"gated: {exc}", file=sys.stderr)
        return 3
    except ss.DiskLowError as exc:
        print(f"disk: {exc}", file=sys.stderr)
        return 4
    except ss.LockError as exc:
        print(f"lock: {exc}", file=sys.stderr)
        return 5
    except ss.SourceDisabledError as exc:
        print(f"disabled: {exc}", file=sys.stderr)
        return 6
    except ValueError as exc:  # download byte cap, malformed filename
        print(f"data: {exc}", file=sys.stderr)
        return 8
    except Exception as exc:  # Hub / network errors; anything else is a bug and propagates
        from fetch_multilang_corpus import _status_code, is_gated
        if is_gated(exc):
            print(f"gated: {exc}", file=sys.stderr)
            return 3
        if isinstance(exc, OSError) or _status_code(exc) is not None:
            print(f"network: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 9
        raise


if __name__ == "__main__":
    raise SystemExit(main())
