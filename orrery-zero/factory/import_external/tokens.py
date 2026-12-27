"""Measured token report and format-2 shards per source.

Documents are encoded exactly as v4 shards are (``build_multilang_shards.encode_documents``: ``<|file_sep|>`` id,
literal encoding of ``path\\ncode``, ``<eos>``). Reports and shards are written next to the generation (in the
family directory), never inside it, so the published generation stays byte-identical to its FAMILY-MANIFEST.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from . import GATE_VERSION, reuse

DOC_EXTS = ("md", "rst", "json", "yaml", "yml", "toml", "txt")


class TokenError(Exception):
    pass


def current_generation(family_dir: Path) -> Path:
    mp = Path(family_dir) / "FAMILY-MANIFEST.json"
    if not mp.is_file():
        raise TokenError(f"{family_dir} has no FAMILY-MANIFEST.json (not published)")
    return Path(family_dir) / json.loads(mp.read_text(encoding="utf-8"))["generation"]


def _iter_jsonl(p: Path) -> Iterator[dict[str, Any]]:
    with open(p, "rb") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


BATCH = 256


def _encode_all(tok: Any, sep_id: Optional[int], docs: list[tuple[str, str]]) -> list[np.ndarray]:
    bms = reuse.build_multilang_shards()
    out: list[np.ndarray] = []
    for i in range(0, len(docs), BATCH):
        out.extend(bms.encode_documents(tok, docs[i:i + BATCH], sep_id))
    return out


def _batched(rows: Iterator[dict[str, Any]], n: int = BATCH) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for r in rows:
        batch.append(r)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


def verify_generation_files(gen: Path, fam: dict[str, Any], prefixes: tuple[str, ...]) -> int:
    """The sha256 of every file of the generation under ``prefixes`` must equal FAMILY-MANIFEST ``files``: text edited
    after publication would otherwise be tokenised and sharded without question. Returns the number of files checked."""
    n = 0
    files = fam.get("files") or {}
    for rel, want in sorted(files.items()):
        if not rel.startswith(prefixes):
            continue
        p = gen / rel
        if not p.is_file():
            raise TokenError(f"{rel} is listed in FAMILY-MANIFEST but missing from {gen.name}")
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise TokenError(f"{rel} does not match its FAMILY-MANIFEST sha256: edited after publication")
        n += 1
    for prefix in prefixes:
        on_disk = {p.relative_to(gen).as_posix() for p in (gen / prefix.rstrip("/")).rglob("*") if p.is_file()}
        extra = sorted(on_disk - set(files))
        if extra:
            raise TokenError(f"{extra[:3]} are not listed in FAMILY-MANIFEST: added after publication")
    return n


def _ext(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""


def plan_source_manifest_selection(
    doc_items: list[tuple[str, int]],
    token_budget: int,
    *,
    source: str = "",
) -> dict[str, Any]:
    """Select documents deterministically for a source token budget using ``mixcap.select_docs``."""
    from .mixcap import select_source_docs_for_budget

    return select_source_docs_for_budget(doc_items, token_budget, source=source)


def token_report(family_dir: Path, tokenizer_dir: Path, *, v4_manifest: Optional[Path] = None,
                 mix_caps: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    from orrery.data_pipeline import compute_tokenizer_sha256
    bms = reuse.build_multilang_shards()
    gen = current_generation(family_dir)
    fam = json.loads((Path(family_dir) / "FAMILY-MANIFEST.json").read_text(encoding="utf-8"))
    tok = bms.load_tokenizer(tokenizer_dir)
    sep_id = bms.file_sep_token_id(tok)
    per_lang: dict[str, Any] = {}
    docs_cfg = 0
    total_kept = 0
    verify_generation_files(gen, fam, ("text/", "quarantine/"))
    for kind in ("text", "quarantine"):
        for p in sorted((gen / kind).glob("*.jsonl")):
            lang = p.stem
            ent = per_lang.setdefault(lang, {"kept": {"docs": 0, "utf8_bytes": 0, "tokens": 0}, "quarantine": {}})
            for rows in _batched(_iter_jsonl(p)):  # bounded memory: one batch of documents at a time
                arrs = _encode_all(tok, sep_id, [(r.get("path", ""), r["text"]) for r in rows])
                for r, a in zip(rows, arrs):
                    nb = len(r["text"].encode("utf-8", "surrogatepass"))
                    if kind == "text":
                        tgt = ent["kept"]
                        total_kept += len(a)
                        if _ext(r.get("path", "")) in DOC_EXTS:
                            docs_cfg += len(a)
                    else:
                        tgt = ent["quarantine"].setdefault(r.get("reason", "unknown"), {"docs": 0, "utf8_bytes": 0, "tokens": 0})
                    tgt["docs"] += 1
                    tgt["utf8_bytes"] += nb
                    tgt["tokens"] += int(len(a))
    gate_rep = json.loads((gen / "GATE-REPORT.json").read_text(encoding="utf-8"))
    drops: dict[str, dict[str, int]] = {}
    for lang_d in gate_rep["counters"]["gates"].get(fam["source"], {}).values():
        for gate, s in lang_d.items():
            d = drops.setdefault(gate, {"docs": 0, "bytes": 0})
            d["docs"] += sum(s["dropped"].values())
            d["bytes"] += s["dropped_bytes"]
    report: dict[str, Any] = {
        "schema": "orrery-import-token-report-v1", "gate_version": GATE_VERSION, "source": fam["source"], "family": fam["family"],
        "generation": gen.name, "measured": True, "tokenizer_json_sha256": compute_tokenizer_sha256(tokenizer_dir),
        "per_language": per_lang, "kept_tokens_total": total_kept, "docs_config_tokens": docs_cfg,
        "per_gate_drops": drops, "quarantine_tokens_total": sum(v["tokens"] for e in per_lang.values() for v in e["quarantine"].values())}
    if v4_manifest is not None:
        m = json.loads(Path(v4_manifest).read_text(encoding="utf-8"))
        v4 = {lang: int(d["actual_train_tokens"]) for lang, d in m["mix"]["per_language"].items()}
        report["v4_actual_train_tokens"] = v4
        if mix_caps:
            f = mix_caps["families"].get(fam["family"], {}).get("max_frac_of_language_tokens")
            if f:
                report["cap_headroom"] = {l: {"v4": v4.get(l, 0), "kept": e["kept"]["tokens"],
                                              "max_import_tokens": int(f / (1 - f) * v4.get(l, 0))}
                                          for l, e in per_lang.items()}
    reuse.atomic_write_json(Path(family_dir) / "TOKEN-REPORT.json", report)
    md = [f"# TOKEN-REPORT {fam['source']}", "", f"tokenizer sha256 `{report['tokenizer_json_sha256']}`", "",
          "| lang | kept docs | kept tokens | quarantine tokens |", "|---|---|---|---|"]
    for l, e in sorted(per_lang.items()):
        md.append(f"| {l} | {e['kept']['docs']} | {e['kept']['tokens']} | {sum(v['tokens'] for v in e['quarantine'].values())} |")
    (Path(family_dir) / "TOKEN-REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    return report


def _shard_record(cur: dict[str, Any], digest: Any, cursor: int) -> dict[str, Any]:
    return {"filename": cur["filename"], "num_tokens": cur["tokens"], "num_bytes": cur["tokens"] * 2, "sha256": digest.hexdigest(),
            "doc_range": [cur["start"], cursor], "raw_docs": cur["docs"], "nonempty_docs": cur["docs"]}


def build_shards(family_dir: Path, tokenizer_dir: Path, *, val_frac: float = 0.01, shard_tokens: int = 4_000_000,
                 seed: int = 1337) -> dict[str, Any]:
    """Format-2 uint16 shards (train + val) for the kept text of one family; manifest passes ``verify_manifest``."""
    from orrery.data_pipeline import compute_tokenizer_sha256
    bms = reuse.build_multilang_shards()
    gen = current_generation(family_dir)
    fam = json.loads((Path(family_dir) / "FAMILY-MANIFEST.json").read_text(encoding="utf-8"))
    tok = bms.load_tokenizer(tokenizer_dir)
    sep_id = bms.file_sep_token_id(tok)
    verify_generation_files(gen, fam, ("text/",))
    # Pass 1 reads every kept row once and keeps only (shuffle key, file, byte offset, is_val): a few dozen bytes per
    # document, never the text or the tokens. Pass 2 re-reads documents in shuffled order, a batch at a time, and writes
    # the packed uint16 tokens straight to the shard files.
    files = sorted((gen / "text").glob("*.jsonl"))
    keys, file_idx, offsets, val_flags = array("Q"), array("H"), array("Q"), array("B")
    for fi, p in enumerate(files):
        pos = 0
        with open(p, "rb") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    keys.append(bms._seeded_key(seed, "shard", r["prov_id"]))
                    file_idx.append(fi)
                    offsets.append(pos)
                    val_flags.append(1 if bms._unit_key(r["sha1"]) < val_frac else 0)
                pos += len(line)
    n_rows = len(keys)
    if n_rows == 0:
        raise TokenError("no kept rows to shard")
    order = np.lexsort((np.arange(n_rows, dtype=np.int64), np.frombuffer(keys, dtype=np.uint64)))
    flags = np.frombuffer(val_flags, dtype=np.uint8).astype(bool)
    if not flags.any():
        flags[order[0]] = True  # verify_manifest needs a non-empty validation range
    if flags.all() and n_rows > 1:
        flags[order[-1]] = False
    val_order = [int(i) for i in order[flags[order]]]
    train_order = [int(i) for i in order[~flags[order]]]
    if not train_order:
        raise TokenError(f"{n_rows} kept row(s) leave no training documents after the validation split: "
                         f"refusing to reuse validation documents as training data")
    handles = [open(p, "rb") for p in files]

    def read_batches(idxs: list[int]) -> Iterator[list[np.ndarray]]:
        for i in range(0, len(idxs), BATCH):
            docs: list[tuple[str, str]] = []
            for j in idxs[i:i + BATCH]:
                fh = handles[file_idx[j]]
                fh.seek(offsets[j])
                r = json.loads(fh.readline())
                docs.append((r["path"], r["text"]))
            yield bms.encode_documents(tok, docs, sep_id)

    shard_dir = Path(family_dir) / "shards"
    tmp = Path(family_dir) / f".shards-{gen.name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    n_val = len(val_order)
    val_hash = hashlib.sha256()
    val_tokens = 0
    with open(tmp / "val.bin", "wb") as vf:
        for arrs in read_batches(val_order):
            for a in arrs:
                raw = a.astype("<u2", copy=False).tobytes()
                vf.write(raw)
                val_hash.update(raw)
                val_tokens += len(a)
    records: list[dict[str, Any]] = []
    train_total = 0
    cursor = n_val
    cur_fh = None
    cur_hash = None
    cur: dict[str, Any] = {}
    for arrs in read_batches(train_order):
        for a in arrs:
            if cur_fh is not None and cur["tokens"] >= shard_tokens:   # same cut rule as build_pretrain_corpus._write_train_shards
                cur_fh.close()
                records.append(_shard_record(cur, cur_hash, cursor))
                cur_fh = None
            if cur_fh is None:
                fname = f"train_{len(records):03d}.bin"
                cur_fh, cur_hash = open(tmp / fname, "wb"), hashlib.sha256()
                cur = {"filename": fname, "tokens": 0, "docs": 0, "start": cursor}
            raw = a.astype("<u2", copy=False).tobytes()
            cur_fh.write(raw)
            cur_hash.update(raw)
            cur["tokens"] += len(a)
            cur["docs"] += 1
            train_total += len(a)
            cursor += 1
    if cur_fh is not None:
        cur_fh.close()
        records.append(_shard_record(cur, cur_hash, cursor))
    for fh in handles:
        fh.close()
    shard_dir.mkdir(exist_ok=True)
    for r in records:
        new = f"{gen.name}-{r['filename']}"
        shutil.move(str(tmp / r["filename"]), str(shard_dir / new))
        r["filename"] = new
    val_name = f"{gen.name}-val.bin"
    shutil.move(str(tmp / "val.bin"), str(shard_dir / val_name))
    shutil.rmtree(tmp)
    manifest = {
        "format_version": 2, "format": bms.FORMAT_MARKER, "dtype": "uint16", "dataset": f"orrery-import/{fam['source']}",
        "config": "import-gate", "split": "train", "text_field": "text", "document_format": "<|file_sep|>{path}\\n{code}<eos>",
        "file_sep_encoding": "special-token-id" if sep_id is not None else "literal-bytes", "file_sep_token_id": sep_id,
        "tokenizer_dir": Path(tokenizer_dir).name, "tokenizer_json_sha256": compute_tokenizer_sha256(tokenizer_dir),
        "vocab_size": len(tok), "bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id, "unk_token_id": tok.unk_token_id,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, n_val], "train": [n_val, n_val + len(train_order)]},
        "doc_counts": {"tokenizer_skip": 0, "val_raw_docs": n_val, "val_nonempty_docs": n_val,
                       "train_raw_docs": len(train_order), "train_nonempty_docs": len(train_order)},
        "token_counts": {"val": int(val_tokens), "train": int(train_total)}, "target_train_tokens": int(train_total),
        "shuffle": {"seed": seed, "scope": "global_train_docs"}, "complete": True,
        "shards": {"val": {"filename": val_name, "num_tokens": int(val_tokens), "num_bytes": int(val_tokens) * 2,
                           "sha256": val_hash.hexdigest()}, "train_shards": records},
        "import_gate": {"gate_version": GATE_VERSION, "generation": gen.name, "source": fam["source"], "family": fam["family"],
                        "revision": fam["revision"], "gate_config_sha256": fam["gate_config_sha256"],
                        "v4_index_sha256": fam.get("v4_index_sha256"), "eval_freeze_sha256": fam.get("eval_freeze_sha256")},
    }
    reuse.atomic_write_json(shard_dir / "manifest.json", manifest)
    return manifest
