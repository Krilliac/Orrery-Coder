"""Train ``tok32k_mix_v3`` from a ``tok_sample`` directory (lane V5-E).

The tokenizer is built exactly like ``tok32k_ml_v2`` / ``tok32k_ml_v2r1`` and differs only in its training data:
``code_tokenizer.train_code_tokenizer`` (ByteLevel BPE, the 40 special tokens of ``formats`` at ids 0..39 plus all 256
byte symbols, no normalizer, ``min_frequency`` 2) with the ``llama3`` pre-tokenizer, then the post-processing
``train_multilang_tokenizer.run`` does for file_sep tokenizers (``post_processor`` null, so no automatic ``<bos>``;
``document_format`` in ``tokenizer_config.json``) plus ``add_bos_token: false``, as ``restamp_tokenizer`` wrote it
for v2r1. The result is checked against ``config/tok32k_ml_v2r1_specials.json`` (a copy of v2r1's special-token table,
normalizer, pre-tokenizer, decoder and BPE model options; any difference is an error) and by
``train_multilang_tokenizer.check_tokenizer`` (special ids, byte symbols, no BOS, >= 10,000 round trips, file_sep
framing, GGUF pre-tokenizer name ``llama-bpe``) on the sample's eval slices.

Determinism: the training texts are the sample's ``train/<family>.jsonl`` files in sorted family order, each in file
order; the files are verified against the sample manifest (size and sha256) first. BPE training has no random
component (merges are picked by count with a fixed tie-break on the pair ids), so the same sample gives a
byte-identical ``tokenizer.json``; ``--seed`` only seeds the round-trip checks. No pretrained tokenizer or model is
read: tok32k_ml_v2r1 enters only as the special-token template file. No synthetic text is trained on: the sample's
documents are the only input (``code_tokenizer``'s structural tool/chat templates, which v2 appended, are not used;
the provenance records ``structural_templates: false``).

Output (``--out-dir``, installed atomically: built in ``<out-dir>.tmp`` and swapped in only after every check passed):
``tokenizer.json``, ``tokenizer_config.json``, ``tokenizer_manifest.json`` (the v2r1 schema; ``sample_report`` carries
the sample manifest sha256) and ``tokenizer_provenance.json`` (tokenizer.json sha256, sample manifest sha256, train
file sha256s, template sha256, library versions, wall time, peak RSS, thread cap). Only the first three are the
tokenizer's on-disk format; the provenance file is outside ``TOKENIZER_SIDECAR_FILES``, so it does not enter
``tokenizer_sidecars_sha256``.

Memory: the texts are streamed from disk (one document at a time on the Python side); the ``tokenizers`` BPE trainer
holds the word counts and pair index, which grow with the number of distinct pre-tokens (measure on the smoke run).
CPU: the trainer uses the rayon pool; ``--threads N`` sets ``RAYON_NUM_THREADS`` before ``tokenizers`` starts it.
Thread affinity: single Python thread.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

_FACTORY = Path(__file__).resolve().parent.parent
_REPO = _FACTORY.parent.parent
for _p in (str(_FACTORY), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v5 import tok_sample as ts  # noqa: E402

TOKENIZER_NAME = "tok32k_mix_v3"
VOCAB_SIZE = 32_768
PRETOKENIZER = "llama3"
MIN_FREQUENCY = 2
PROVENANCE_NAME = "tokenizer_provenance.json"
PROVENANCE_SCHEMA = "orrery-tokenizer-provenance-v1"
TEMPLATE_PATH = Path(__file__).resolve().parent / "config" / "tok32k_ml_v2r1_specials.json"
DEFAULT_CHECK_EVAL_BYTES = 2_000_000
DEFAULT_SEED = 1337
MIN_ROUND_TRIP_CASES = 10_000
_TEMPLATE_SECTIONS = ("added_tokens", "normalizer", "pre_tokenizer", "decoder", "post_processor")
_TEMPLATE_MODEL_KEYS = ("type", "dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk",
                        "byte_fallback", "ignore_merges")


class TrainError(RuntimeError):
    """The sample is not usable or the trained tokenizer failed a check; nothing was installed."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    return ts.file_sha256(path)


def training_files(sample_dir: Path, manifest: dict[str, Any]) -> list[Path]:
    """The train files in sorted family order (the order is part of the determinism contract); each listed path is
    checked to be ``train/<family>.jsonl`` before it is joined."""
    return [ts.manifest_file(sample_dir, fam, "train", manifest["families"][fam]["files"]["train"])
            for fam in sorted(manifest["families"]) if manifest["families"][fam]["files"]["train"]["sha256"]]


def iter_training_texts(files: Sequence[Path]) -> Iterator[str]:
    """The sample's texts only: nothing synthetic is ever added (owner rule)."""
    for path in files:
        yield from ts.iter_sample_texts(path)


def load_eval_texts(sample_dir: Path, manifest: dict[str, Any], max_bytes: int) -> dict[str, dict[str, Any]]:
    """Per family, the first documents of the eval slice up to ``max_bytes`` UTF-8 bytes (file order)."""
    out: dict[str, dict[str, Any]] = {}
    for fam in sorted(manifest["families"]):
        info = manifest["families"][fam]["files"]["eval"]
        if not info["sha256"]:
            continue
        texts: list[str] = []
        n = 0
        for text in ts.iter_sample_texts(ts.manifest_file(sample_dir, fam, "eval", info)):
            texts.append(text)
            n += len(text.encode("utf-8"))
            if n >= max_bytes:
                break
        if texts:
            out[fam] = {"texts": texts, "bytes": n}
    if not out:
        raise TrainError("the sample has no eval documents to check the tokenizer on")
    return out


def load_template(path: Path = TEMPLATE_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def template_mismatches(tokenizer_dir: Path, template: dict[str, Any]) -> list[str]:
    """Differences from the special-token / pipeline template (empty: identical)."""
    tok = json.loads((Path(tokenizer_dir) / "tokenizer.json").read_text(encoding="utf-8"))
    cfg = json.loads((Path(tokenizer_dir) / "tokenizer_config.json").read_text(encoding="utf-8"))
    problems = [f"tokenizer.json {k} differs" for k in _TEMPLATE_SECTIONS if tok.get(k) != template.get(k)]
    if tok.get("added_tokens") != template.get("added_tokens"):
        got = {(t["id"], t["content"]) for t in tok.get("added_tokens") or []}
        want = {(t["id"], t["content"]) for t in template.get("added_tokens") or []}
        problems.append(f"added_tokens id/content diff: extra {sorted(got - want)[:5]}, missing {sorted(want - got)[:5]}")
    model = tok.get("model") or {}
    for key in _TEMPLATE_MODEL_KEYS:
        if model.get(key) != (template.get("model") or {}).get(key):
            problems.append(f"model.{key} is {model.get(key)!r}, template {(template.get('model') or {}).get(key)!r}")
    if len(model.get("vocab") or {}) != template.get("vocab_size"):
        problems.append(f"vocab size {len(model.get('vocab') or {})}, template {template.get('vocab_size')}")
    for key, want in (template.get("tokenizer_config") or {}).items():
        if cfg.get(key) != want:
            problems.append(f"tokenizer_config.{key} is {cfg.get(key)!r}, template {want!r}")
    return problems


def _versions() -> dict[str, str]:
    import tokenizers
    import transformers
    return {"tokenizers": tokenizers.__version__, "transformers": transformers.__version__,
            "python": sys.version.split()[0]}


def run(args: argparse.Namespace) -> dict[str, Any]:
    import train_multilang_tokenizer as tmt
    from orrery import code_tokenizer as _ct
    from restamp_tokenizer import DOCUMENT_FORMAT, _write_json

    sample_dir, out_dir = Path(args.sample_dir), Path(args.out_dir)
    manifest, manifest_sha = ts.load_manifest(sample_dir)
    if not manifest.get("complete") and not args.allow_incomplete:
        raise TrainError(f"sample manifest is incomplete (source failures {manifest.get('source_failures')}); "
                         "finish or repair the sample, or pass --allow-incomplete")
    ts.verify_sample_files(sample_dir, manifest)
    files = training_files(sample_dir, manifest)
    if not files:
        raise TrainError("the sample has no training files")
    template = load_template(Path(args.specials_template))
    eval_texts = load_eval_texts(sample_dir, manifest, args.check_eval_bytes)

    _recover = tmt._recover_replace
    _recover(out_dir)
    if out_dir.exists() and not args.force:
        raise FileExistsError(f"{out_dir} exists; pass --force to replace it")
    work_dir = out_dir.with_name(out_dir.name + ".tmp")
    if work_dir.exists():
        import shutil
        shutil.rmtree(work_dir)
    t0 = time.time()
    try:
        log(f"[train] {out_dir.name}: vocab {args.vocab_size}, {PRETOKENIZER}, {len(files)} train files, "
            f"{manifest['totals']['train_bytes']:,} B, threads={os.environ.get('RAYON_NUM_THREADS', 'default')}")
        fast = _ct.train_code_tokenizer(work_dir, iter_training_texts(files), vocab_size=args.vocab_size,
                                        min_frequency=MIN_FREQUENCY, pretokenizer=PRETOKENIZER)
        train_seconds = time.time() - t0
        if len(fast) != args.vocab_size:
            raise TrainError(f"trained vocab has {len(fast)} entries, wanted {args.vocab_size} (the sample is too "
                             "small to reach the vocab size with min_frequency 2)")
        fast.backend_tokenizer.post_processor = None
        fast.init_kwargs["document_format"] = DOCUMENT_FORMAT
        fast.save_pretrained(work_dir)
        config_path = work_dir / "tokenizer_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["document_format"] = DOCUMENT_FORMAT
        config["add_bos_token"] = False
        _write_json(config_path, config)
        log(f"[train] trained in {train_seconds:.0f}s; checking")
        problems = template_mismatches(work_dir, template) if args.vocab_size == VOCAB_SIZE else [
            p for p in template_mismatches(work_dir, template) if not p.startswith("vocab size")]
        if problems:
            raise TrainError(f"tokenizer differs from the v2r1 template: {problems}")
        per_family = tmt.measure_tokenizer(work_dir / "tokenizer.json", eval_texts)
        checks = tmt.check_tokenizer(work_dir, fast, eval_texts, args.seed, args.round_trip_cases, PRETOKENIZER)
        checks["specials_match_v2r1_template"] = True
        tok_sha = sha256_file(work_dir / "tokenizer.json")
        bpts = [m["bytes_per_token"] for m in per_family.values()]
        sample_report = {
            "sample_manifest_sha256": manifest_sha, "sample_schema": manifest["schema"],
            "totals": manifest["totals"], "params": manifest["params"],
            "per_family": {fam: {k: e[k] for k in ("share", "train_bytes", "train_chars", "train_docs",
                                                   "eval_bytes", "eval_docs", "gate_config_sha256")}
                           for fam, e in sorted(manifest["families"].items())},
            "structural_templates": False,  # no synthetic data: only the sample's documents are trained on
            "check_eval_bytes_per_family": args.check_eval_bytes,
        }
        tok_manifest = {
            "schema_version": 1, "tokenizer_name": args.name, "pretokenizer": PRETOKENIZER, "vocab_size": len(fast),
            "tokenizer_json_sha256": tok_sha,
            "special_tokens": _ct.build_special_tokens(_ct.CODE_NUM_SPECIAL_TOKENS),
            "sample_report": sample_report, "checks": checks,
            "per_family_bytes_per_token": {f: m["bytes_per_token"] for f, m in sorted(per_family.items())},
            "mean_bytes_per_token": sum(bpts) / len(bpts) if bpts else 0.0,
        }
        _write_json(work_dir / tmt.TOKENIZER_MANIFEST_NAME, tok_manifest)
        provenance = {
            "schema": PROVENANCE_SCHEMA, "tokenizer_name": args.name, "tokenizer_json_sha256": tok_sha,
            "tokenizer_config_sha256": sha256_file(config_path),
            "tokenizer_manifest_sha256": sha256_file(work_dir / tmt.TOKENIZER_MANIFEST_NAME),
            "sample_manifest_sha256": manifest_sha,
            "sample_dir": ts.portable_path(sample_dir, out_dir.parent),
            "train_files": [{"path": f"train/{p.name}", "sha256": manifest["families"][p.stem]["files"]["train"]["sha256"]}
                            for p in files],
            "specials_template": {"path": "v5/config/" + Path(args.specials_template).name,
                                  "sha256": sha256_file(Path(args.specials_template)),
                                  "copied_from": template.get("copied_from")},
            "params": {"vocab_size": args.vocab_size, "min_frequency": MIN_FREQUENCY, "pretokenizer": PRETOKENIZER,
                       "seed": args.seed, "round_trip_cases": args.round_trip_cases,
                       "structural_templates": False,
                       "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS")},
            "versions": _versions(),
            "from_scratch": "BPE trained on the sample only; no pretrained tokenizer or model was read. "
                            "tok32k_ml_v2r1 enters only through the special-token template file.",
            "train_seconds": round(train_seconds, 1), "wall_seconds": round(time.time() - t0, 1),
            "peak_rss_bytes": ts._peak_rss(),
        }
        _write_json(work_dir / PROVENANCE_NAME, provenance)
        tmt._replace_dir(work_dir, out_dir)
    except BaseException:
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    log(f"[train] installed {out_dir} (tokenizer.json sha256 {tok_sha})")
    return {"tokenizer_dir": str(out_dir), "tokenizer_json_sha256": tok_sha, "sample_manifest_sha256": manifest_sha,
            "per_family_bytes_per_token": tok_manifest["per_family_bytes_per_token"],
            "train_seconds": provenance["train_seconds"], "peak_rss_bytes": provenance["peak_rss_bytes"],
            "round_trip": checks["round_trip"]}


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = os.environ.get("ORRERY_DATA_ROOT")
    p = argparse.ArgumentParser(description="Train tok32k_mix_v3 on a tok_sample directory (deterministic).")
    p.add_argument("--sample-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path(root) / TOKENIZER_NAME if root else None,
                   help=f"tokenizer directory (default: $ORRERY_DATA_ROOT/{TOKENIZER_NAME})")
    p.add_argument("--name", default=TOKENIZER_NAME)
    p.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    p.add_argument("--threads", type=int, default=None, help="cap the tokenizers thread pool (RAYON_NUM_THREADS)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seeds the round-trip checks only")
    p.add_argument("--round-trip-cases", type=int, default=MIN_ROUND_TRIP_CASES)
    p.add_argument("--check-eval-bytes", type=int, default=DEFAULT_CHECK_EVAL_BYTES,
                   help="eval bytes per family used by the install checks")
    p.add_argument("--specials-template", type=Path, default=TEMPLATE_PATH)
    p.add_argument("--allow-incomplete", action="store_true", help="train on a sample with source failures")
    p.add_argument("--force", action="store_true", help="replace an existing tokenizer directory")
    a = p.parse_args(argv)
    if a.out_dir is None:
        p.error("--out-dir is required when ORRERY_DATA_ROOT is not set")
    if a.round_trip_cases < MIN_ROUND_TRIP_CASES:
        p.error(f"--round-trip-cases must be >= {MIN_ROUND_TRIP_CASES}")
    return a


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = _parse_args(argv)
    if a.threads:
        os.environ["RAYON_NUM_THREADS"] = str(a.threads)  # before the tokenizers pool starts
    try:
        out = run(a)
    except (TrainError, ts.SampleError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
