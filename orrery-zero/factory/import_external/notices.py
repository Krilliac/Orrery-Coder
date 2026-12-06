"""Notices and credits for every published family: per-source notice, licence file, CREDITS.json, per-file
attribution and the model-card fragment. A missing revision or licence URL is a hard error (exit 2)."""
from __future__ import annotations

import gzip
import json
import re
import shutil
from pathlib import Path
from typing import Any

from . import GATE_VERSION, reuse

_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
LICENCE_FILES = Path(__file__).resolve().parent / "licence_data" / "dataset_licences"


class NoticeError(Exception):
    pass


def _families(imports_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for mp in sorted(Path(imports_root).glob(f"*/*/{GATE_VERSION}/FAMILY-MANIFEST.json")):
        out.append((mp.parent, json.loads(mp.read_text(encoding="utf-8"))))
    return out


def write_notices(imports_root: Path, out_dir: Path, *, allow_unverified: bool = False) -> dict[str, Any]:
    fams = _families(imports_root)
    if not fams:
        raise NoticeError(f"no published families under {imports_root}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    credits: list[dict[str, Any]] = []
    for fam_dir, m in fams:
        src = m["source"]
        if not _HEX40.match(str(m.get("revision", ""))):
            raise NoticeError(f"{src}: revision is missing or not a 40-hex commit id")
        if not str(m.get("licence_url", "")).startswith(("http://", "https://")):
            raise NoticeError(f"{src}: licence_url is missing")
        if m.get("unverified_fields") and not allow_unverified:
            raise NoticeError(f"{src}: spec has UNVERIFIED fields {m['unverified_fields']}; verify them or pass --allow-unverified")
        lic = str(m["dataset_licence"])
        if m.get("licence_class") == "attribution" and lic.lower().startswith("cc-by"):
            for k in ("title", "author"):
                if not str(m.get(k, "")).strip() or str(m.get(k)).strip().lower() == "unverified":
                    raise NoticeError(f"{src}: CC-BY attribution needs {k} (TASL)")
        gen = fam_dir / m["generation"]
        counts: dict[str, int] = {}
        attr_gz = gen / "per_file_attribution.jsonl.gz"
        n_attr = 0
        if attr_gz.is_file():
            with gzip.open(attr_gz, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        n_attr += 1
                        for lid in json.loads(line).get("licence_ids", []):
                            counts[str(lid)] = counts.get(str(lid), 0) + 1
            shutil.copyfile(attr_gz, out / f"{src}-files.jsonl.gz")
        rows = m.get("counters", {})
        kept = sum(v["kept"] for v in rows.values())
        text_file = next(iter(sorted(LICENCE_FILES.glob(f"{lic}.txt"))), None) if LICENCE_FILES.is_dir() else None
        lic_path = out / f"{src}-LICENSE.txt"
        if text_file is not None:
            shutil.copyfile(text_file, lic_path)
            text_included = True
        else:
            lic_path.write_text(f"Dataset licence: {lic}\nCanonical text: {m['licence_url']}\n"
                                "The full licence text is not bundled in this tree; read it at the URL above.\n",
                                encoding="utf-8", newline="\n")
            text_included = False
        entry = {"source": src, "dataset_id": m["dataset_id"], "url": m["licence_url"], "revision": m["revision"],
                 "licence": lic, "licence_url": m["licence_url"], "attribution_text": m.get("attribution_text", ""),
                 "title": m.get("title", ""), "author": m.get("author", ""), "files_kept": kept,
                 "per_file_licence_counts": dict(sorted(counts.items())), "licence_text_included": text_included,
                 "gate_version": m["gate_version"], "unverified_fields": m.get("unverified_fields", [])}
        credits.append(entry)
        (out / f"{src}.md").write_text(
            f"# {src}\n\n- Dataset: {m['dataset_id']} at revision `{m['revision']}`\n- Licence: {lic} ({m['licence_url']})\n"
            f"- Attribution: {m.get('attribution_text', '')}\n- Gate version: {m['gate_version']}\n- Files kept: {kept}\n"
            f"- Files with a per-file notice: {n_attr}\n\n"
            "Verified by the gate: licence/copyleft scans on every file, dates, language, parse, dedup, decontamination.\n"
            "Not verified: the upstream dataset's own licence claims beyond the metadata read.\n"
            + (f"\nUNVERIFIED spec fields: {m['unverified_fields']}\n" if m.get("unverified_fields") else ""),
            encoding="utf-8", newline="\n")
    reuse.atomic_write_json(out / "CREDITS.json", {"schema": "orrery-import-credits-v1", "sources": credits})
    card = ["# Imported data sources", ""]
    for c in credits:
        card.append(f"- **{c['source']}** ({c['dataset_id']}), licence {c['licence']}, revision `{c['revision']}`: {c['attribution_text']}")
    (out / "MODEL-CARD-DATA.md").write_text("\n".join(card) + "\n", encoding="utf-8", newline="\n")
    return {"sources": [c["source"] for c in credits]}
