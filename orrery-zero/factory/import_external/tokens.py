"""Measured token report and format-2 shards per source.

Documents are encoded exactly as v4 shards are (``build_multilang_shards.encode_documents``: ``<|file_sep|>`` id,
literal encoding of ``path\\ncode``, ``<eos>``). Reports and shards are written next to the generation (in the
family directory), never inside it, so the published generation stays byte-identical to its FAMILY-MANIFEST.
"""
from __future__ import annotations

import hashlib
import json
import shutil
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


def _encode_all(tok: Any, sep_id: Optional[int], docs: list[tuple[str, str]]) -> list[np.ndarray]:
    bms = reuse.build_multilang_shards()
    out: list[np.ndarray] = []
    for i in range(0, len(docs), 256):
        out.extend(bms.encode_documents(tok, docs[i:i + 256], sep_id))
    return out


def _ext(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""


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
    for kind in ("text", "quarantine"):
        for p in sorted((gen / kind).glob("*.jsonl")):
            lang = p.stem
            rows = list(_iter_jsonl(p))
            arrs = _encode_all(tok, sep_id, [(r.get("path", ""), r["text"]) for r in rows])
            ent = per_lang.setdefault(lang, {"kept": {"docs": 0, "utf8_bytes": 0, "tokens": 0}, "quarantine": {}})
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


def build_shards(family_dir: Path, tokenizer_dir: Path, *, val_frac: float = 0.01, shard_tokens: int = 4_000_000,
                 seed: int = 1337) -> dict[str, Any]:
    """Format-2 uint16 shards (train + val) for the kept text of one family; manifest passes ``verify_manifest``."""
    from orrery.data_pipeline import compute_tokenizer_sha256
    bms = reuse.build_multilang_shards()
    bpc = reuse.build_pretrain_corpus()
    gen = current_generation(family_dir)
    fam = json.loads((Path(family_dir) / "FAMILY-MANIFEST.json").read_text(encoding="utf-8"))
    tok = bms.load_tokenizer(tokenizer_dir)
    sep_id = bms.file_sep_token_id(tok)
    rows: list[dict[str, Any]] = []
    for p in sorted((gen / "text").glob("*.jsonl")):
        rows.extend(_iter_jsonl(p))
    if not rows:
        raise TokenError("no kept rows to shard")
    rows.sort(key=lambda r: (bms._seeded_key(seed, "shard", r["prov_id"]), r["prov_id"]))
    arrs = _encode_all(tok, sep_id, [(r["path"], r["text"]) for r in rows])
    is_val = [bms._unit_key(r["sha1"]) < val_frac for r in rows]
    if not any(is_val):
        is_val[0] = True  # verify_manifest needs a non-empty validation range
    if all(is_val) and len(rows) > 1:
        is_val[-1] = False
    val = [a for a, v in zip(arrs, is_val) if v]
    train = [a for a, v in zip(arrs, is_val) if not v]
    if not train:
        train, val = val, val[:1]
    shard_dir = Path(family_dir) / "shards"
    tmp = Path(family_dir) / f".shards-{gen.name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    n_val = len(val)
    records, train_total = bpc._write_train_shards(tmp, [({}, a.tolist()) for a in train], shard_tokens, n_val)
    val_raw = b"".join(bpc._pack_u16(a.tolist()) for a in val)
    (tmp / "val.bin").write_bytes(val_raw)
    shard_dir.mkdir(exist_ok=True)
    for r in records:
        new = f"{gen.name}-{r['filename']}"
        shutil.move(str(tmp / r["filename"]), str(shard_dir / new))
        r["filename"] = new
    val_name = f"{gen.name}-val.bin"
    shutil.move(str(tmp / "val.bin"), str(shard_dir / val_name))
    shutil.rmtree(tmp)
    val_tokens = sum(len(a) for a in val)
    manifest = {
        "format_version": 2, "format": bms.FORMAT_MARKER, "dtype": "uint16", "dataset": f"orrery-import/{fam['source']}",
        "config": "import-gate", "split": "train", "text_field": "text", "document_format": "<|file_sep|>{path}\\n{code}<eos>",
        "file_sep_encoding": "special-token-id" if sep_id is not None else "literal-bytes", "file_sep_token_id": sep_id,
        "tokenizer_dir": Path(tokenizer_dir).name, "tokenizer_json_sha256": compute_tokenizer_sha256(tokenizer_dir),
        "vocab_size": len(tok), "bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id, "unk_token_id": tok.unk_token_id,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, n_val], "train": [n_val, n_val + len(train)]},
        "doc_counts": {"tokenizer_skip": 0, "val_raw_docs": n_val, "val_nonempty_docs": n_val,
                       "train_raw_docs": len(train), "train_nonempty_docs": len(train)},
        "token_counts": {"val": int(val_tokens), "train": int(train_total)}, "target_train_tokens": int(train_total),
        "shuffle": {"seed": seed, "scope": "global_train_docs"}, "complete": True,
        "shards": {"val": {"filename": val_name, "num_tokens": int(val_tokens), "num_bytes": int(val_tokens) * 2,
                           "sha256": hashlib.sha256(val_raw).hexdigest()}, "train_shards": records},
        "import_gate": {"gate_version": GATE_VERSION, "generation": gen.name, "source": fam["source"], "family": fam["family"],
                        "revision": fam["revision"], "gate_config_sha256": fam["gate_config_sha256"],
                        "v4_index_sha256": fam.get("v4_index_sha256"), "eval_freeze_sha256": fam.get("eval_freeze_sha256")},
    }
    reuse.atomic_write_json(shard_dir / "manifest.json", manifest)
    return manifest
