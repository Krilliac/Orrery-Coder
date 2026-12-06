"""Family layout, v4-compatible text rows, quarantine/rejects/review samples, FAMILY-MANIFEST, publication.

Kept text rows have the v4 schema (``text, lang, repo, path, license, source, revision, sha1``) plus ``prov_id``,
so ``build_multilang_shards.tokenize_language`` reads them unchanged. No wall-clock values are written, so two runs
with the same inputs and seed produce byte-identical text and provenance files.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from . import GATE_VERSION, gate_bit, reuse
from .dedup import SortedDigestIndex
from .hygiene import finalize_pii
from .minhash import LSHBandIndex
from .provenance import build_record, prov_id, text_sha256


def _jline(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, ensure_ascii=True, default=str) + "\n").encode("ascii")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _gz_bytes(lines: list[bytes]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=6) as gz:
        for ln in lines:
            gz.write(ln)
    return buf.getvalue()


def license_label(row: dict[str, Any]) -> str:
    lm = row.get("licence_meta", {})
    scan = lm.get("file_scan", {})
    for cand in (scan.get("permissive_ids") or []) + (lm.get("detected_licenses") or []):
        return str(cand).lower()
    return str(lm.get("license_type") or "no_license")


class WriterError(RuntimeError):
    """The writer refused a row (for example one that skipped a required gate)."""


class FamilyWriter:
    """Writes one generation into ``<family_dir>/.staging-<uuid>`` and publishes it with an atomic rename."""

    def __init__(self, family_dir: Path, spec: Any, *, gate_config_sha256: str, v4_index_sha256: Optional[str],
                 eval_freeze_sha256: Optional[str], comment_map: Optional[dict[str, str]] = None,
                 required_gates: tuple[str, ...] = ()):
        self.family_dir = Path(family_dir)
        self.spec, self.cfg_sha = spec, gate_config_sha256
        self.v4_sha, self.freeze_sha, self.comment_map = v4_index_sha256, eval_freeze_sha256, comment_map
        self.required_gates = tuple(required_gates)
        self.gen_id = uuid.uuid4().hex[:12]
        self.staging = self.family_dir / f".staging-{self.gen_id}"
        self.gen_name = f"gen-{self.gen_id}"
        for sub in ("text", "quarantine", "provenance", "rejects", "review_sample"):
            (self.staging / sub).mkdir(parents=True, exist_ok=True)
        self._fh: dict[tuple[str, str], Any] = {}
        self.kept: dict[str, int] = defaultdict(int)
        self.kept_bytes: dict[str, int] = defaultdict(int)
        self.quarantined: dict[str, int] = defaultdict(int)
        self.k2_kept: list[bytes] = []
        self.sigs: list[np.ndarray] = []
        self.review: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.notice_rows: list[dict[str, Any]] = []
        self.date_buckets: dict[str, int] = defaultdict(int)  # join/provider coverage: pre_cutoff / post_cutoff / undated

    def abort(self) -> None:
        """Close and remove the staging directory of an unpublished generation."""
        for fh in self._fh.values():
            fh.close()
        self._fh.clear()
        shutil.rmtree(self.staging, ignore_errors=True)

    def _out(self, kind: str, lang: str):
        fh = self._fh.get((kind, lang))
        if fh is None:
            fh = open(self.staging / kind / f"{reuse.fm.validate_language(lang)}.jsonl", "wb")
            self._fh[(kind, lang)] = fh
        return fh

    def _count_date(self, row: dict[str, Any]) -> None:
        for t in row.get("tags", []):
            if t.startswith("date:"):
                self.date_buckets[t.split(":", 1)[1]] += 1

    def add_kept(self, row: dict[str, Any], sig: Optional[np.ndarray]) -> None:
        for g in self.required_gates:  # belt and braces next to the runner's pre-publication pass
            bit = 1 << gate_bit(g)
            if not (int(row["gates_evaluated"]) & bit and int(row["pass_bits"]) & bit):
                raise WriterError(f"{row['row_id']}: required gate {g!r} was not evaluated and passed; refusing to write it as kept")
        self._count_date(row)
        text, pii = finalize_pii(row["text"], self.comment_map)
        lang = row["lang"]
        rec = build_record(row, self.spec, text=text, gate_version=GATE_VERSION, gate_config_sha256=self.cfg_sha,
                           v4_index_sha256=self.v4_sha, eval_freeze_sha256=self.freeze_sha, pii=pii,
                           cutoff=self.spec.date_policy.cutoff.isoformat())
        rec["verdict"] = "keep"
        out = {"text": text, "lang": lang, "repo": row.get("repo") or "unknown", "path": row.get("path") or "",
               "license": license_label(row), "source": self.spec.name, "revision": self.spec.revision,
               "sha1": hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest(), "prov_id": rec["prov_id"]}
        self._out("text", lang).write(_jline(out))
        self._out("provenance", lang).write(_jline(rec))
        self.kept[lang] += 1
        self.kept_bytes[lang] += rec["utf8_bytes"]
        k2h = row.get("upstream", {}).get("k2")
        if k2h:
            self.k2_kept.append(bytes.fromhex(k2h))
        if sig is not None:
            self.sigs.append(sig)
        if rec["licence"]["notice_required"]:
            self.notice_rows.append({"repo": out["repo"], "path": out["path"], "licence_ids": rec["licence"]["file_scan"].get("permissive_ids", [])
                                     or rec["licence"]["detected_spdx"] or [rec["licence"]["dataset"]],
                                     "revision": self.spec.revision, "prov_id": rec["prov_id"]})
        if len(self.review[lang]) < 40:
            self.review[lang].append({"prov_id": rec["prov_id"], "lang": lang, "path": out["path"], "text": text[:4000]})

    def add_quarantined(self, row: dict[str, Any]) -> None:
        self._count_date(row)
        # Quarantined text is measured (tokens) and kept for a later decision, never trained on; it is PII-redacted
        # exactly like kept text so that nothing written under this generation carries an unredacted address.
        text, pii = finalize_pii(row["text"], self.comment_map)
        lang = row["lang"]
        rec = build_record(row, self.spec, text=text, gate_version=GATE_VERSION, gate_config_sha256=self.cfg_sha,
                           v4_index_sha256=self.v4_sha, eval_freeze_sha256=self.freeze_sha, pii=pii,
                           cutoff=self.spec.date_policy.cutoff.isoformat())
        rec["verdict"] = "quarantine"
        rec["reason"] = f"{row.get('gate')}:{row.get('reason')}"
        out = {"text": text, "lang": lang, "repo": row.get("repo") or "unknown", "path": row.get("path") or "",
               "source": self.spec.name, "revision": self.spec.revision, "prov_id": rec["prov_id"], "reason": rec["reason"]}
        self._out("quarantine", lang).write(_jline(out))
        self._out("provenance", lang).write(_jline(rec))
        self.quarantined[lang] += 1

    def write_rejects(self, rejects: Iterable[dict[str, Any]]) -> dict[str, int]:
        by_gate: dict[str, list[bytes]] = defaultdict(list)
        for r in rejects:
            by_gate[r["gate"]].append(_jline({"row_id": r["row_id"], "lang": r.get("lang"), "reason": r["reason"],
                                              "bytes": r.get("bytes", 0)}))
        for gate, lines in sorted(by_gate.items()):
            (self.staging / "rejects" / f"{gate}.jsonl.gz").write_bytes(_gz_bytes(lines))
        return {g: len(v) for g, v in by_gate.items()}

    def finish(self, *, report: dict[str, Any], report_md: str, canary_report: dict[str, Any]) -> Path:
        for fh in self._fh.values():
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
        self._fh.clear()
        sigs = np.stack(self.sigs) if self.sigs else np.zeros((0, 128), dtype=np.uint32)
        np.save(self.staging / "signatures.npy", sigs)
        LSHBandIndex.build(sigs).save(self.staging / "bands")
        SortedDigestIndex.from_digests(self.k2_kept).save(self.staging / "k2_kept.npy")
        rs = self.staging / "review_sample"
        flat = [r for lang in sorted(self.review) for r in self.review[lang]][:500]
        (rs / "survivors.jsonl").write_bytes(b"".join(_jline(r) for r in flat))
        (rs / "canaries.json").write_text(json.dumps(canary_report, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
        (self.staging / "per_file_attribution.jsonl.gz").write_bytes(_gz_bytes([_jline(r) for r in self.notice_rows]))
        (self.staging / "GATE-REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
        (self.staging / "GATE-REPORT.md").write_text(report_md, encoding="utf-8", newline="\n")
        final = self.family_dir / self.gen_name
        os.replace(self.staging, final)
        return final


def publish_manifest(family_dir: Path, gen_dir: Path, spec: Any, *, extra: dict[str, Any]) -> dict[str, Any]:
    """FAMILY-MANIFEST.json is the publication marker, written last and atomically."""
    files = {p.relative_to(gen_dir).as_posix(): sha256_file(p) for p in sorted(gen_dir.rglob("*")) if p.is_file()}
    manifest = {
        "schema": "orrery-import-family-v1", "gate_version": GATE_VERSION, "generation": gen_dir.name,
        "source": spec.name, "family": spec.family.value, "dataset_id": spec.dataset_id, "revision": spec.revision,
        "dataset_licence": spec.dataset_licence, "licence_class": spec.dataset_licence_class, "licence_url": spec.licence_url,
        "title": spec.title, "author": spec.author, "attribution_text": spec.attribution_text,
        "unverified_fields": list(spec.unverified_fields),
        "quarantine_policy": {"excluded_from_training": True, "pii_redacted": True,
                              "note": "quarantine/ rows are measured only; the shard builder reads text/ and nothing else"},
        "files": files, **extra,
    }
    reuse.atomic_write_json(Path(family_dir) / "FAMILY-MANIFEST.json", manifest)
    return manifest


def cleanup_unpublished(family_dir: Path) -> None:
    """Remove staging dirs and generations that no FAMILY-MANIFEST references (a crashed publication)."""
    fam = Path(family_dir)
    if not fam.is_dir():
        return
    current = None
    mp = fam / "FAMILY-MANIFEST.json"
    if mp.exists():
        current = json.loads(mp.read_text(encoding="utf-8")).get("generation")
    for p in fam.iterdir():
        if p.is_dir() and (p.name.startswith(".staging-") or (p.name.startswith("gen-") and p.name != current)):
            shutil.rmtree(p, ignore_errors=True)
