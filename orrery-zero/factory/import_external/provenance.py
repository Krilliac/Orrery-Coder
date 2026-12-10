"""Provenance sidecar records and pass-bit encoding. Provenance never enters the training text."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional

PROV_SCHEMA = "orrery-import-prov-v1"


def prov_id(row_id: str) -> str:
    return hashlib.sha256(row_id.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def bits_hex(v: int) -> str:
    return hex(int(v))


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def config_sha256(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def build_record(row: Mapping[str, Any], spec: Any, *, text: str, gate_version: str, gate_config_sha256: str,
                 v4_index_sha256: Optional[str], eval_freeze_sha256: Optional[str], pii: Mapping[str, int],
                 cutoff: str) -> dict[str, Any]:
    lm = row.get("licence_meta", {})
    scan = lm.get("file_scan", {"spdx_ids": [], "copyleft_hits": [], "no_training_hits": []})
    up = row.get("upstream", {})
    notice = bool(lm.get("notice_required")) or spec.notice_all_rows
    english = up.get("english", {})
    date = {"bucket": next((t.split(":", 1)[1] for t in row.get("tags", []) if t.startswith("date:")), None),
            "cutoff": cutoff, "upper_bound": up.get("date_bound"), "evidence": up.get("date_evidence")}
    dp = getattr(spec, "date_policy", None)
    if getattr(dp, "mode", None) == "window":  # window sources record the policy their bucket was judged under
        date.update(mode="window", not_before=dp.not_before.isoformat(),
                    not_after=dp.not_after.isoformat() if dp.not_after else None, allow_undated=dp.allow_undated)
    return {
        "schema": PROV_SCHEMA, "prov_id": prov_id(row["row_id"]), "row_id": row["row_id"], "source": spec.name,
        "config": row.get("config"), "family": spec.family.value, "provenance": spec.provenance.value,
        "selector": spec.selector, "generator": spec.generator,
        "upstream": {"dataset": spec.dataset_id, "revision": spec.revision, "repo": row.get("repo"), "path": row.get("path"),
                     **{k: v for k, v in up.items() if k in ("blob_id", "content_id", "uuid", "commit_sha", "sha256",
                                                              "sha1_git", "file_name", "problem_key", "src_encoding")}},
        "licence": {"dataset": spec.dataset_licence, "row_label": lm.get("license_type"),
                    "detected_spdx": lm.get("detected_licenses", []), "file_scan": scan,
                    "class": spec.dataset_licence_class, "notice_required": notice},
        "date": date,
        "lang": row.get("lang"), "english": english,
        "parse": {"tags": sorted(t for t in row.get("tags", []) if t.startswith("parse") or t == "parser_unavailable")},
        "dedup": {"k1": row.get("raw_k1"), "k2": up.get("k2"), "cluster": row.get("cluster")},
        "decon": {"eval_freeze_sha256": eval_freeze_sha256},
        "pii": dict(pii),
        "gate_version": gate_version, "gate_config_sha256": gate_config_sha256, "v4_index_sha256": v4_index_sha256,
        "gates_evaluated": bits_hex(row["gates_evaluated"]), "pass_bits": bits_hex(row["pass_bits"]),
        "text_sha256": text_sha256(text), "utf8_bytes": len(text.encode("utf-8", "surrogatepass")),
    }
