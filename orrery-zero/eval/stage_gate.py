"""Pass or fail between training stages: val bpb per language against a baseline, plus the quick-suite results.

Inputs (all JSON, standard library only):

* ``--config``      the bar (see ``CONFIG_KEYS``): per-language val bpb tolerance against the baseline, required
                    suites, a minimum suite total, optional per-suite minimums and absolute bpb ceilings.
* ``--suites``      one or more quick/full suite receipts written by ``orrery.quality_baseline`` (schema
                    ``orrery-quality-baseline-v1``: ``pass_at_1.suites.<suite>``). A suite named in two files is refused,
                    and so are receipts of different checkpoints.
* ``--val-json``    the output of ``orrery.eval_val_by_lang`` (``--val-checkpoint LABEL`` picks one when it holds several).
                    It must be the same checkpoint as the receipts: weights sha256 when both have one; receipts that pin a
                    sha256 against a val result without one are refused; with no sha256 on either side the receipt label
                    must equal the val label or the name of the directory above the checkpoint (never a generic ``hf``).
                    ``--checkpoint-alias RECEIPT_LABEL=VAL_LABEL`` states an equivalence explicitly and is recorded.
* ``--baseline``    the previous gate: a result written by this tool, or an ``eval_val_by_lang`` JSON.

Output: ``--out-json`` (verdict, every check with its reason, the numbers and the measurement identity) and ``--out-md``
(a short table). Exit status: 0 PASS, 1 FAIL, 2 the inputs could not be used (never 0 for those).

Rules that keep a broken measurement from reading as a result:

* A required suite that is missing, not ``status: ok``, not ``valid: true`` (its controls failed, or the flag is absent),
  ended any item in ``infra_error`` / ``skipped_toolchain`` (for example every C# item errored because the toolchain
  failed), or has no scored problems is **suite invalid** and FAILs. It is never scored as 0.
* A val result without a finite overall bpb, without the clean figure (when clean is the basis) or without a scored
  language is refused (exit 2). So is a baseline without usable numbers when a tolerance is configured, for example a
  suites-only previous gate.
* A configured tolerance needs a baseline (``require_baseline`` defaults to true when a tolerance is set), a language
  whose baseline number is missing FAILs, and a tolerance that compared nothing FAILs.
* The measurement must be the same one as the baseline's: val file sha256, ``seq_len``, ``val_tokens``, ``max_batches``, ``batch_size`` (with ``max_batches``), ``scored_tokens``,
  and the clean filter (hex token and threshold). A different val file is refused (exit 2) unless the config says
  ``"allow_val_change": "<reason>"``; a different slice or clean filter needs ``"allow_measurement_change": "<reason>"``.
  Both reasons are recorded in the output (a new val set on purpose).
* The overall regression check and the per-language checks use the ``clean`` figures (documents that are mostly hex-escape
  blobs left out, see ``eval_val_by_lang``) unless the config says ``"overall_basis": "raw"``; the raw overall figure is
  always reported (an ``info`` check and ``measured.val_bpb.overall_raw``).
* A gate in which no check ran FAILs. Unknown config keys are refused, so a typo cannot silently drop a check. A
  ``--val-json`` without a ``val_bpb`` config section is refused rather than ignored.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

RESULT_SCHEMA = "orrery-stage-gate-result-v1"
CONFIG_SCHEMA = "orrery-stage-gate-config-v1"
VAL_SCHEMA = "orrery-val-by-lang-v1"
RECEIPT_SCHEMA = "orrery-quality-baseline-v1"
EPS = 1e-12  # float slack for "exactly at the tolerance"

CONFIG_KEYS = {"schema", "name", "val_bpb", "required_suites", "min_suite_total", "suite_minimums", "allow_val_change", "allow_measurement_change"}
VAL_KEYS = {
    "per_language_tolerance", "language_tolerance", "overall_tolerance", "relative", "required_languages",
    "min_language_tokens", "overall_basis", "max_overall_bpb", "max_language_bpb", "require_baseline",
}
ERROR_STATUSES = ("infra_error", "skipped_toolchain")
RUN_FIELDS = ("val_sha256", "val_path", "seq_len", "val_tokens", "max_batches", "batch_size", "scored_tokens", "clean_hex_token", "clean_threshold")
# Caught around the whole run: a malformed field (a string where a count is expected, a list where an object is) is an
# unusable input, not a crash.
MALFORMED = (TypeError, ValueError, AttributeError, KeyError, OverflowError, IndexError)


class GateInputError(Exception):
    """An input file or the config cannot be used; the CLI exits 2."""


# ----------------------------------------------------------------------------- config
def load_json(path: str | Path, what: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GateInputError(f"cannot read {what} {path}: {exc}") from exc


def _num(v: Any, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < minimum:
        raise GateInputError(f"config {name} must be a finite number >= {minimum}, got {v!r}")
    return float(v)


def _basis(v: Any) -> str:
    if v not in ("clean", "raw"):
        raise GateInputError(f"config val_bpb.overall_basis must be 'clean' or 'raw', got {v!r}")
    return v


def _str_list(v: Any, name: str) -> list[str]:
    if not isinstance(v, list) or any(not isinstance(x, str) or not x for x in v):
        raise GateInputError(f"config {name} must be a list of non-empty strings, got {v!r}")
    return list(dict.fromkeys(v))


def _obj(v: Any, name: str) -> dict[str, Any]:
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise GateInputError(f"config {name} must be an object, got {type(v).__name__}")
    return v


def validate_config(cfg: Any) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        raise GateInputError("config must be a JSON object")
    unknown = set(cfg) - CONFIG_KEYS
    if unknown:
        raise GateInputError(f"unknown config key(s) {sorted(unknown)}; known: {sorted(CONFIG_KEYS)}")
    if cfg.get("schema", CONFIG_SCHEMA) != CONFIG_SCHEMA:
        raise GateInputError(f"config schema must be {CONFIG_SCHEMA!r}, got {cfg.get('schema')!r}")
    out: dict[str, Any] = {"name": str(cfg.get("name", "stage-gate"))}
    for key in ("allow_val_change", "allow_measurement_change"):
        allow = cfg.get(key)
        if allow is not None and (not isinstance(allow, str) or not allow.strip()):
            raise GateInputError(f"config {key} must be a non-empty string giving the reason")
        out[key] = allow
    val = cfg.get("val_bpb")
    if val is not None:
        if not isinstance(val, dict):
            raise GateInputError("config val_bpb must be an object")
        unknown = set(val) - VAL_KEYS
        if unknown:
            raise GateInputError(f"unknown val_bpb key(s) {sorted(unknown)}; known: {sorted(VAL_KEYS)}")
        v: dict[str, Any] = {
            "relative": bool(val.get("relative", False)),
            "overall_basis": _basis(val.get("overall_basis", "clean")),
            "min_language_tokens": int(_num(val.get("min_language_tokens", 0), "val_bpb.min_language_tokens")),
            "required_languages": _str_list(val.get("required_languages", []), "val_bpb.required_languages"),
            "language_tolerance": {
                str(k): _num(t, f"val_bpb.language_tolerance.{k}") for k, t in _obj(val.get("language_tolerance"), "val_bpb.language_tolerance").items()
            },
            "max_language_bpb": {
                str(k): _num(t, f"val_bpb.max_language_bpb.{k}") for k, t in _obj(val.get("max_language_bpb"), "val_bpb.max_language_bpb").items()
            },
        }
        for key in ("per_language_tolerance", "overall_tolerance", "max_overall_bpb"):
            v[key] = _num(val[key], f"val_bpb.{key}") if val.get(key) is not None else None
        wants = v["per_language_tolerance"] is not None or v["overall_tolerance"] is not None or bool(v["language_tolerance"])
        v["wants_baseline"] = wants
        # A tolerance is a comparison against a baseline: without one the check cannot run, so the default is to refuse.
        req = val.get("require_baseline", wants)
        if not isinstance(req, bool):
            raise GateInputError(f"config val_bpb.require_baseline must be true or false, got {req!r}")
        v["require_baseline"] = req
        out["val_bpb"] = v
    out["required_suites"] = _str_list(cfg.get("required_suites", []), "required_suites")
    out["min_suite_total"] = int(_num(cfg["min_suite_total"], "min_suite_total")) if cfg.get("min_suite_total") is not None else None
    out["suite_minimums"] = {str(k): int(_num(t, f"suite_minimums.{k}")) for k, t in _obj(cfg.get("suite_minimums"), "suite_minimums").items()}
    for s in out["suite_minimums"]:
        if s not in out["required_suites"]:
            raise GateInputError(f"suite_minimums names {s!r}, which is not in required_suites")
    if out["min_suite_total"] is not None and not out["required_suites"]:
        raise GateInputError("min_suite_total needs required_suites to count over")
    return out


# ----------------------------------------------------------------------------- suites
def collect_suites(receipts: Sequence[tuple[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """``({suite: entry}, checkpoint identity)`` from quality-baseline receipts.

    A suite found in two receipts is refused, and so are receipts of different checkpoints: every receipt must name its
    checkpoint (``checkpoint.label``), the labels must agree, and so must the weights sha256 when given."""
    out: dict[str, dict[str, Any]] = {}
    origin: dict[str, str] = {}
    ident: dict[str, Any] | None = None
    ident_from = ""
    for name, r in receipts:
        if not isinstance(r, dict) or r.get("schema") != RECEIPT_SCHEMA:
            raise GateInputError(f"{name} is not a {RECEIPT_SCHEMA} receipt (schema {r.get('schema') if isinstance(r, dict) else None!r})")
        ck = r.get("checkpoint")
        if not isinstance(ck, dict) or not isinstance(ck.get("label"), str) or not ck["label"]:
            raise GateInputError(f"{name} does not name its checkpoint (checkpoint.label): cannot tell whose results these are")
        sha = ck.get("weights_sha256")
        this = {
            "label": ck["label"], "name_hint": ck.get("name_hint") if isinstance(ck.get("name_hint"), str) else None,
            "weights_sha256": dict(sha) if isinstance(sha, dict) and sha else None,
        }
        if ident is None:
            ident, ident_from = this, name
        else:
            if this["label"] != ident["label"]:
                raise GateInputError(f"{name} is checkpoint {this['label']!r} but {ident_from} is {ident['label']!r}: receipts of different checkpoints")
            if this["weights_sha256"] != ident["weights_sha256"]:
                raise GateInputError(f"{name} and {ident_from} both say {this['label']!r} but carry different weights sha256")
        p1 = r.get("pass_at_1")
        if p1 is not None and not isinstance(p1, dict):
            raise GateInputError(f"{name}: pass_at_1 must be an object")
        suites = (p1 or {}).get("suites")
        if suites is None:
            suites = {}
        if not isinstance(suites, dict):
            raise GateInputError(f"{name}: pass_at_1.suites must be an object")
        for s, entry in suites.items():
            if s in out:
                raise GateInputError(f"suite {s!r} appears in both {origin[s]} and {name}; give one receipt per suite")
            out[s] = entry
            origin[s] = name
    return out, (ident or {})


def assess_suite(entry: Any) -> dict[str, Any]:
    """``{"valid", "reason", "passed", "n"}``. Invalid suites carry ``passed`` / ``n`` of None: they are not scores."""
    def bad(why: str) -> dict[str, Any]:
        return {"valid": False, "reason": f"suite invalid: {why}", "passed": None, "n": None}

    if not isinstance(entry, dict):
        return bad("not in the results")
    status = entry.get("status")
    if status != "ok":
        return bad(f"status {status!r}" + (f" ({entry['reason']})" if entry.get("reason") else ""))
    if "valid" not in entry:
        return bad("no valid flag in the receipt")
    if entry["valid"] is not True:
        return bad(str(entry.get("validity_reason") or "flagged valid=false"))
    if int(entry.get("infra_errors") or 0) > 0:
        return bad(f"{int(entry['infra_errors'])} item(s) ended in infra_error")
    if int(entry.get("toolchain_skipped") or 0) > 0:
        return bad(f"{int(entry['toolchain_skipped'])} item(s) skipped for a missing toolchain")
    if entry.get("incomplete"):
        return bad("flagged incomplete")
    counts = entry.get("counts")
    if counts is not None and not isinstance(counts, dict):
        raise GateInputError(f"malformed receipt: counts must be an object, got {type(counts).__name__}")
    if counts:
        total = sum(int(v) for v in counts.values())
        errored = sum(int(counts.get(k, 0)) for k in ERROR_STATUSES)
        if total > 0 and errored == total:
            return bad("every item errored")
    p1 = entry.get("pass_at_1")
    if not isinstance(p1, dict) or not isinstance(p1.get("n"), int) or isinstance(p1.get("n"), bool) or p1["n"] <= 0:
        return bad("no scored problems")
    passed = p1.get("passed")
    if not isinstance(passed, int) or isinstance(passed, bool) or not 0 <= passed <= p1["n"]:
        return bad(f"passed count {passed!r} is not a count of the {p1['n']} problems")
    return {"valid": True, "reason": "ok", "passed": passed, "n": p1["n"]}


# ----------------------------------------------------------------------------- val
def pick_val_checkpoint(doc: Any, label: str | None, name: str) -> dict[str, Any]:
    if not isinstance(doc, dict) or doc.get("schema") != VAL_SCHEMA:
        raise GateInputError(f"{name} is not an {VAL_SCHEMA} result")
    cks = doc.get("checkpoints") or []
    if not isinstance(cks, list) or any(not isinstance(c, dict) for c in cks):
        raise GateInputError(f"{name}: checkpoints must be a list of objects")
    if label is not None:
        hit = [c for c in cks if c.get("label") == label]
        if len(hit) != 1:
            raise GateInputError(f"{name} has no checkpoint labelled {label!r} (have {[c.get('label') for c in cks]})")
        return hit[0]
    if len(cks) != 1:
        raise GateInputError(f"{name} holds {len(cks)} checkpoints; choose one with --val-checkpoint")
    return cks[0]


def _finite(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def val_run_identity(doc: dict[str, Any]) -> dict[str, Any]:
    """What was measured: the val file, the slice and the clean filter of an ``eval_val_by_lang`` result."""
    v = doc.get("val") if isinstance(doc.get("val"), dict) else {}
    cf = doc.get("clean_filter") if isinstance(doc.get("clean_filter"), dict) else {}
    run = {
        "val_sha256": v.get("sha256"), "val_path": v.get("path"), "seq_len": v.get("seq_len"), "val_tokens": v.get("val_tokens"),
        "max_batches": v.get("max_batches"), "scored_tokens": v.get("scored_tokens"),
        # --max-batches selects N x batch_size rows, so there batch_size decides the slice; otherwise it does not.
        "batch_size": v.get("batch_size") if v.get("max_batches") is not None else None,
        "clean_hex_token": cf.get("hex_token"), "clean_threshold": cf.get("threshold"),
    }
    return {k: x for k, x in run.items() if x is not None}


def normalise_val(ck: dict[str, Any], doc: dict[str, Any] | None = None) -> dict[str, Any]:
    """The numbers of one ``eval_val_by_lang`` checkpoint block. A block without a finite overall bpb or without a single
    scored language is refused: it is not a measurement."""
    per: dict[str, dict[str, Any]] = {}
    for lang, v in (ck.get("per_language") or {}).items():
        clean = v.get("clean") if isinstance(v.get("clean"), dict) else {}
        per[lang] = {
            "bpb": _finite(v.get("bpb")), "tokens": int(v.get("tokens") or 0),
            "clean_bpb": _finite(clean.get("bpb")), "clean_tokens": int(clean.get("tokens") or 0),
        }
    overall = _finite((ck.get("overall") or {}).get("bpb"))
    label = ck.get("label")
    if overall is None:
        raise GateInputError(f"val result {label!r} has no finite overall bpb: nothing was measured")
    if not any(v["bpb"] is not None for v in per.values()):
        raise GateInputError(f"val result {label!r} scored no language (per_language empty or without a finite bpb)")
    src = ck.get("source") if isinstance(ck.get("source"), dict) else {}
    return {
        "label": label, "checkpoint_path": src.get("checkpoint"), "weights_sha256": src.get("weights_sha256"),
        "overall": overall, "overall_clean": _finite((ck.get("overall_clean") or {}).get("bpb")),
        "per_language": per, "run": val_run_identity(doc) if doc is not None else {},
    }


def baseline_val(doc: Any, name: str) -> dict[str, Any]:
    """The previous gate's val numbers: from a result of this tool, or from a single-checkpoint eval_val_by_lang JSON.
    A result of this tool without val numbers (a suites-only gate) gives an empty baseline."""
    if isinstance(doc, dict) and doc.get("schema") == RESULT_SCHEMA:
        m = (doc.get("measured") or {}).get("val_bpb")
        if not isinstance(m, dict):
            return {"overall": None, "overall_clean": None, "per_language": {}, "run": {}}
        return {
            "overall": _finite(m.get("overall_raw")), "overall_clean": _finite(m.get("overall_clean")),
            "per_language": {
                k: {"bpb": _finite(v.get("bpb")), "tokens": int(v.get("tokens") or 0),
                    "clean_bpb": _finite(v.get("clean_bpb")), "clean_tokens": int(v.get("clean_tokens") or 0)}
                for k, v in (m.get("per_language") or {}).items()
            },
            "run": dict(m.get("run") or {}),
        }
    if isinstance(doc, dict) and doc.get("schema") == VAL_SCHEMA:
        ck = pick_val_checkpoint(doc, None, name)
        try:
            return normalise_val(ck, doc)
        except GateInputError as exc:
            raise GateInputError(f"baseline {name}: {exc}") from exc
    raise GateInputError(f"{name} is neither a {RESULT_SCHEMA} nor an {VAL_SCHEMA} file")


# ----------------------------------------------------------------------------- identity
# Folder names that say nothing about WHICH checkpoint: never a match key on their own.
GENERIC_NAMES = frozenset({"hf", "model", "models", "ckpt", "checkpoint", "checkpoints", "export", "exports", "final", "latest", "best", "out", "output"})


def _parent_name(path: str | None) -> str | None:
    """Name of the directory that holds the checkpoint's last path component (the export name in ``<name>/hf``)."""
    if not path:
        return None
    p = PurePosixPath(str(path).replace("\\", "/"))
    return p.parent.name or None


def check_checkpoint_identity(receipt_id: dict[str, Any], val: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    """Refuse a val result that is not the receipts' checkpoint.

    * Both sides carry a weights sha256: it decides.
    * The receipts carry one and the val result does not: refused unless ``aliases`` declares the equivalence.
    * Neither carries one: the receipt label must equal the val label or the name of the directory above the val
      checkpoint (never its last path component, and never a generic name such as ``hf``)."""
    rsha = set((receipt_id.get("weights_sha256") or {}).values())
    vsha = val.get("weights_sha256")
    rlabel = str(receipt_id.get("label"))
    info: dict[str, Any] = {"receipt_label": rlabel, "val_label": val.get("label"), "val_checkpoint_path": val.get("checkpoint_path")}
    vnames = {n for n in (val.get("label"), _parent_name(val.get("checkpoint_path"))) if n and n.lower() not in GENERIC_NAMES}
    target = aliases.get(rlabel)
    if rsha and vsha:
        if vsha not in rsha:
            raise GateInputError(f"the val result's weights sha256 {vsha[:16]}... is not the receipts' checkpoint {rlabel!r} "
                                 f"({sorted(s[:16] + '...' for s in rsha)}): results of different checkpoints")
        return {**info, "match": "weights_sha256"}
    if target is not None and (target in vnames or target == val.get("label")):
        return {**info, "match": "alias", "alias": f"{rlabel}={target}"}
    if rsha:
        raise GateInputError(
            f"the receipts pin checkpoint {rlabel!r} by weights sha256 but the val result has none (val label "
            f"{val.get('label')!r}): a name is not enough to know it is the same weights. Re-run eval_val_by_lang on the "
            f"export directory (it records the sha256), or declare the equivalence with --checkpoint-alias {rlabel}=<val label>")
    if rlabel in vnames:
        return {**info, "match": "label"}
    raise GateInputError(
        f"the val result (label {val.get('label')!r}, checkpoint {val.get('checkpoint_path')!r}) is not the receipts' checkpoint "
        f"{rlabel!r}, and neither side has a weights sha256 to settle it. If they are the same checkpoint, say so with "
        f"--checkpoint-alias {rlabel}=<val label>")


FILE_FIELDS = ("val_sha256", "val_path")


def check_measurement_identity(cur: dict[str, Any], base: dict[str, Any], allow_val: str | None, allow_measurement: str | None = None) -> dict[str, Any]:
    """The baseline is only comparable when it measured the same thing. Returns what was compared and what changed.

    A different val FILE (sha256, else path) needs ``allow_val_change``; a different slice or clean filter (``seq_len``,
    ``val_tokens``, ``max_batches``, hex token, threshold) needs the separate ``allow_measurement_change``."""
    def key(run: dict[str, Any]) -> dict[str, Any]:
        r = {k: run.get(k) for k in RUN_FIELDS}
        if r["val_sha256"] is not None:
            r["val_path"] = None  # the file content decides; a path differs between machines
        return {k: v for k, v in r.items() if v is not None}

    c, b = key(cur), key(base)
    changed = sorted(k for k in set(c) | set(b) if c.get(k) != b.get(k))
    file_changed = [k for k in changed if k in FILE_FIELDS]
    meas_changed = [k for k in changed if k not in FILE_FIELDS]
    info: dict[str, Any] = {"compared": sorted(set(c) | set(b)), "changed": {k: {"current": c.get(k), "baseline": b.get(k)} for k in changed}}
    def describe(ks: list[str]) -> str:
        return "; ".join(f"{k}: {b.get(k)!r} -> {c.get(k)!r}" for k in ks)

    if file_changed and not allow_val:
        raise GateInputError("the baseline measured a different val file: " + describe(file_changed)
                             + ". If that is deliberate (a new val set) set \"allow_val_change\": \"<reason>\" in the config")
    if meas_changed and not allow_measurement:
        raise GateInputError("the baseline measured a different slice or clean filter: " + describe(meas_changed)
                             + ". Comparing them would be meaningless; if that is deliberate set "
                               "\"allow_measurement_change\": \"<reason>\" in the config")
    if file_changed:
        info["allow_val_change"] = allow_val
    if meas_changed:
        info["allow_measurement_change"] = allow_measurement
    return info


# ----------------------------------------------------------------------------- gate
def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.5f}"


def _allowed(base: float, tol: float, relative: bool) -> float:
    return base * (1.0 + tol) if relative else base + tol


def _check(name: str, status: str, reason: str, **detail: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "reason": reason, **detail}


def _lang_bpb(v: dict[str, Any] | None, basis: str) -> tuple[float | None, int]:
    if v is None:
        return None, 0
    return (v["bpb"], v["tokens"]) if basis == "raw" else (v.get("clean_bpb"), v.get("clean_tokens", 0))


def run_gate(
    cfg: dict[str, Any],
    suites: dict[str, Any] | None,
    val: dict[str, Any] | None,
    baseline: dict[str, Any] | None,
    *,
    checkpoint_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every configured check. ``cfg`` is ``validate_config`` output, ``val`` is ``normalise_val`` output,
    ``baseline`` is ``baseline_val`` output (or None). Raises ``GateInputError`` for inputs that cannot be used."""
    checks: list[dict[str, Any]] = []
    measured: dict[str, Any] = {"suites": {}, "val_bpb": None}
    identity: dict[str, Any] = {}
    if checkpoint_identity:
        identity["checkpoint"] = checkpoint_identity

    # ---- suites
    required = cfg["required_suites"]
    total_passed = 0
    all_valid = True
    for s in required:
        a = assess_suite((suites or {}).get(s))
        measured["suites"][s] = {"valid": a["valid"], "passed": a["passed"], "n": a["n"], "reason": a["reason"]}
        if not a["valid"]:
            all_valid = False
            checks.append(_check(f"suite:{s}", "fail", a["reason"]))
            continue
        total_passed += a["passed"]
        floor = cfg["suite_minimums"].get(s)
        if floor is None:
            checks.append(_check(f"suite:{s}", "pass", f"valid, {a['passed']}/{a['n']} passed"))
        elif a["passed"] >= floor:
            checks.append(_check(f"suite:{s}", "pass", f"{a['passed']}/{a['n']} passed >= minimum {floor}"))
        else:
            checks.append(_check(f"suite:{s}", "fail", f"{a['passed']}/{a['n']} passed < minimum {floor}"))
    if cfg["min_suite_total"] is not None:
        need = cfg["min_suite_total"]
        if not all_valid:
            checks.append(_check("suite_total", "fail", f"cannot total: a required suite is invalid (valid suites passed {total_passed}, need {need})"))
        elif total_passed >= need:
            checks.append(_check("suite_total", "pass", f"{total_passed} passed over {len(required)} required suites >= {need}"))
        else:
            checks.append(_check("suite_total", "fail", f"{total_passed} passed over {len(required)} required suites < {need}"))
    measured["suite_total_passed"] = total_passed if all_valid else None

    # ---- val bpb
    vcfg = cfg.get("val_bpb")
    if vcfg is None and val is not None:
        raise GateInputError("a val result was given but the config has no val_bpb section: it would be ignored")
    if vcfg is not None:
        if val is None:
            checks.append(_check("val_bpb", "fail", "val results missing (config has a val_bpb section)"))
        else:
            basis = vcfg["overall_basis"]
            if basis == "clean" and val.get("overall_clean") is None:
                raise GateInputError(f"val result {val.get('label')!r} has no clean figure but the config gates on it; "
                                     f"re-run eval_val_by_lang or set overall_basis to \"raw\"")
            measured["val_bpb"] = {
                "label": val.get("label"), "overall_basis": basis, "overall_raw": val["overall"],
                "overall_clean": val.get("overall_clean"), "per_language": val["per_language"], "run": val.get("run") or {},
            }
            if baseline is not None and vcfg["wants_baseline"]:
                _require_usable_baseline(vcfg, baseline)
                identity["val"] = check_measurement_identity(val.get("run") or {}, baseline.get("run") or {}, cfg.get("allow_val_change"), cfg.get("allow_measurement_change"))
            checks.extend(_val_checks(vcfg, val, baseline))
    result_checks = list(checks)
    ran = [c for c in result_checks if c["status"] not in ("skip", "info")]
    failed = [c for c in result_checks if c["status"] == "fail"]
    if not ran:
        failed = [_check("gate", "fail", "no check ran: the config and inputs left nothing to verify")]
        result_checks += failed
    verdict = "FAIL" if failed else "PASS"
    out = {"schema": RESULT_SCHEMA, "name": cfg["name"], "verdict": verdict, "checks": result_checks, "measured": measured}
    if identity:
        out["identity"] = identity
    return out


def _require_usable_baseline(vcfg: dict[str, Any], baseline: dict[str, Any]) -> None:
    basis = vcfg["overall_basis"]
    if not any(_lang_bpb(v, basis)[0] is not None for v in baseline["per_language"].values()):
        raise GateInputError("the baseline has no usable per-language val bpb (is it a suites-only previous gate?), "
                             "but the config sets a tolerance to compare against it")
    ob = baseline["overall"] if basis == "raw" else baseline.get("overall_clean")
    if vcfg["overall_tolerance"] is not None and ob is None:
        raise GateInputError(f"the baseline has no finite {basis} overall bpb, but the config sets an overall tolerance")


def _val_checks(vcfg: dict[str, Any], val: dict[str, Any], baseline: dict[str, Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cur = val["per_language"]
    rel = vcfg["relative"]
    basis = vcfg["overall_basis"]
    for lang in vcfg["required_languages"]:
        b, t = _lang_bpb(cur.get(lang), basis)
        if b is None:
            out.append(_check(f"val_bpb:{lang}:required", "fail", f"required language not scored (missing or no finite {basis} bpb)"))
        elif t < vcfg["min_language_tokens"]:
            out.append(_check(f"val_bpb:{lang}:required", "fail", f"only {t} scored tokens < min_language_tokens {vcfg['min_language_tokens']}"))
        else:
            out.append(_check(f"val_bpb:{lang}:required", "pass", f"scored, {t} tokens"))

    ov = val["overall"] if basis == "raw" else val.get("overall_clean")
    obase = None if baseline is None else (baseline["overall"] if basis == "raw" else baseline.get("overall_clean"))
    oname = f"val_bpb:overall:{basis}"
    raw_base = None if baseline is None else baseline["overall"]
    if basis == "clean":  # under "raw" the gated check below already reports it
        out.append(_check("val_bpb:overall:raw", "info",
                          f"raw overall {_fmt(val['overall'])} (baseline {_fmt(raw_base)}); the overall check uses the clean figure"))
    if vcfg["max_overall_bpb"] is not None:
        if ov is None:
            out.append(_check("val_bpb:overall:ceiling", "fail", f"{basis} overall bpb is missing or not finite"))
        elif ov <= vcfg["max_overall_bpb"] + EPS:
            out.append(_check("val_bpb:overall:ceiling", "pass", f"{ov:.5f} <= ceiling {vcfg['max_overall_bpb']:.5f}"))
        else:
            out.append(_check("val_bpb:overall:ceiling", "fail", f"{ov:.5f} > ceiling {vcfg['max_overall_bpb']:.5f}"))
    for lang, ceil in vcfg["max_language_bpb"].items():
        b, _ = _lang_bpb(cur.get(lang), basis)
        if b is None:
            out.append(_check(f"val_bpb:{lang}:ceiling", "fail", f"language not scored (missing or no finite {basis} bpb)"))
        elif b <= ceil + EPS:
            out.append(_check(f"val_bpb:{lang}:ceiling", "pass", f"{b:.5f} <= ceiling {ceil:.5f}"))
        else:
            out.append(_check(f"val_bpb:{lang}:ceiling", "fail", f"{b:.5f} > ceiling {ceil:.5f}"))

    default_tol = vcfg["per_language_tolerance"]
    overall_tol = vcfg["overall_tolerance"]
    if not vcfg["wants_baseline"]:
        return out
    if baseline is None:
        if vcfg["require_baseline"]:
            out.append(_check("val_bpb:baseline", "fail", "a baseline is required (a tolerance is configured) and none was given"))
        else:
            out.append(_check("val_bpb:baseline", "skip", "no baseline given and require_baseline is false: tolerance checks not run"))
        return out

    compared = 0
    if overall_tol is not None:
        b = obase
        if ov is None or b is None:
            out.append(_check(oname, "fail", f"{basis} overall bpb missing or not finite (current {ov}, baseline {b})"))
        else:
            lim = _allowed(b, overall_tol, rel)
            ok = ov <= lim + EPS
            compared += 1
            out.append(_check(oname, "pass" if ok else "fail",
                              f"current {ov:.5f} {'<=' if ok else '>'} baseline {b:.5f} + tolerance = {lim:.5f}",
                              current=ov, baseline=b, limit=lim))
    for lang, bv in sorted(baseline["per_language"].items()):
        tol = vcfg["language_tolerance"].get(lang, default_tol)
        if tol is None:
            continue
        b, _ = _lang_bpb(bv, basis)
        c, t = _lang_bpb(cur.get(lang), basis)
        name = f"val_bpb:{lang}"
        if b is None:
            out.append(_check(name, "fail", f"the baseline has no finite {basis} bpb for this language: cannot compare"))
        elif c is None:
            out.append(_check(name, "fail", f"language missing from the current results or without a finite {basis} bpb (baseline has it)"))
        elif t < vcfg["min_language_tokens"]:
            out.append(_check(name, "fail", f"only {t} scored tokens < min_language_tokens {vcfg['min_language_tokens']}"))
        else:
            lim = _allowed(b, tol, rel)
            ok = c <= lim + EPS
            compared += 1
            out.append(_check(name, "pass" if ok else "fail",
                              f"current {c:.5f} {'<=' if ok else '>'} baseline {b:.5f} + tolerance = {lim:.5f}",
                              current=c, baseline=b, limit=lim))
    for lang in sorted(set(cur) - set(baseline["per_language"])):
        if vcfg["language_tolerance"].get(lang, default_tol) is not None:
            out.append(_check(f"val_bpb:{lang}", "skip", "language not in the baseline: nothing to compare"))
    if compared == 0:
        out.append(_check("val_bpb:tolerance", "fail", "a tolerance is configured but no number was compared against the baseline"))
    return out


def render_markdown(result: dict[str, Any]) -> str:
    lines = [f"# Stage gate {result['name']}: **{result['verdict']}**", "", "| check | status | reason |", "|---|---|---|"]
    for c in result["checks"]:
        reason = str(c["reason"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {c['name']} | {c['status'].upper()} | {reason} |")
    notes = []
    val_id = (result.get("identity") or {}).get("val") or {}
    if val_id.get("allow_val_change"):
        notes.append(f"val file changed on purpose: {val_id['allow_val_change']}")
    if val_id.get("allow_measurement_change"):
        notes.append(f"measurement changed on purpose: {val_id['allow_measurement_change']}")
    ck = (result.get("identity") or {}).get("checkpoint") or {}
    if ck.get("match") == "alias":
        notes.append(f"checkpoint identity by explicit alias {ck['alias']}")
    return "\n".join(lines + [""] + [f"- {n}" for n in notes]) + "\n"


def _parse_aliases(items: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items:
        a, sep, b = it.partition("=")
        if not sep or not a or not b:
            raise GateInputError(f"--checkpoint-alias must be RECEIPT_LABEL=VAL_LABEL, got {it!r}")
        out[a] = b
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--suites", nargs="*", default=[], help="quality-baseline receipt JSON file(s)")
    ap.add_argument("--val-json", default=None, help="orrery.eval_val_by_lang output")
    ap.add_argument("--val-checkpoint", default=None, help="label of the checkpoint to gate when --val-json holds several")
    ap.add_argument("--checkpoint-alias", action="append", default=[], metavar="RECEIPT_LABEL=VAL_LABEL",
                    help="declare a receipt checkpoint label and a val label to be the same checkpoint (recorded in the output)")
    ap.add_argument("--baseline", default=None, help="previous gate result, or an eval_val_by_lang JSON")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ns = ap.parse_args(argv)
    try:
        cfg = validate_config(load_json(ns.config, "config"))
        aliases = _parse_aliases(ns.checkpoint_alias)
        suites, receipt_id = collect_suites([(p, load_json(p, "suite receipt")) for p in ns.suites]) if ns.suites else ({}, {})
        val = None
        ck_ident: dict[str, Any] | None = None
        if ns.val_json:
            val_doc = load_json(ns.val_json, "val result")
            val = normalise_val(pick_val_checkpoint(val_doc, ns.val_checkpoint, ns.val_json), val_doc)
            if receipt_id:
                ck_ident = check_checkpoint_identity(receipt_id, val, aliases)
        base_doc = load_json(ns.baseline, "baseline") if ns.baseline else None
        base = baseline_val(base_doc, ns.baseline) if base_doc is not None else None
        result = run_gate(cfg, suites, val, base, checkpoint_identity=ck_ident)
    except GateInputError as exc:
        print(f"stage_gate: {exc}", file=sys.stderr)
        return 2
    except MALFORMED as exc:
        print(f"stage_gate: malformed input ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 2
    result["inputs"] = {"config": ns.config, "suites": list(ns.suites), "val_json": ns.val_json, "baseline": ns.baseline}
    if ns.out_json:
        Path(ns.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(ns.out_json).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(result)
    if ns.out_md:
        Path(ns.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(ns.out_md).write_text(md, encoding="utf-8")
    print(md)
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
