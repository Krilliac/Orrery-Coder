"""Pass or fail between training stages: val bpb per language against a baseline, plus the quick-suite results.

Inputs (all JSON, standard library only):

* ``--config``      the bar (see ``CONFIG_KEYS``): per-language val bpb tolerance against the baseline, required
                    suites, a minimum suite total, optional per-suite minimums and absolute bpb ceilings.
* ``--suites``      one or more quick/full suite receipts written by ``orrery.quality_baseline`` (schema
                    ``orrery-quality-baseline-v1``: ``pass_at_1.suites.<suite>``). A suite named in two files is refused.
* ``--val-json``    the output of ``orrery.eval_val_by_lang`` (``--val-checkpoint LABEL`` picks one when it holds several).
* ``--baseline``    optional, the previous gate: a result written by this tool, or an ``eval_val_by_lang`` JSON.

Output: ``--out-json`` (verdict, every check with its reason, the numbers measured) and ``--out-md`` (a short table).
Exit status: 0 PASS, 1 FAIL, 2 the inputs could not be used (never 0 for those).

Rules that keep a broken measurement from reading as a result:

* A required suite that is missing, not ``status: ok``, flagged ``valid: false`` (its controls failed), ended any item in
  ``infra_error`` / ``skipped_toolchain`` (for example every C# item errored because the toolchain failed), or has no
  scored problems is **suite invalid** and FAILs. It is never scored as 0.
* A language in the baseline that the current val run did not score FAILs.
* The overall regression check uses the ``clean`` figure (documents that are mostly hex-escape blobs left out, see
  ``eval_val_by_lang``) unless the config says ``"overall_basis": "raw"``; the raw figure is always reported (an ``info``
  check and ``measured.val_bpb.overall_raw``). A val file without a clean figure FAILs the clean check.
* A gate in which no check ran (everything skipped or an empty config) FAILs.
* Unknown config keys are refused, so a typo cannot silently drop a check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

RESULT_SCHEMA = "orrery-stage-gate-result-v1"
CONFIG_SCHEMA = "orrery-stage-gate-config-v1"
VAL_SCHEMA = "orrery-val-by-lang-v1"
RECEIPT_SCHEMA = "orrery-quality-baseline-v1"
EPS = 1e-12  # float slack for "exactly at the tolerance"

CONFIG_KEYS = {"schema", "name", "val_bpb", "required_suites", "min_suite_total", "suite_minimums"}
VAL_KEYS = {
    "per_language_tolerance", "language_tolerance", "overall_tolerance", "relative", "required_languages",
    "min_language_tokens", "overall_basis", "max_overall_bpb", "max_language_bpb", "require_baseline",
}
ERROR_STATUSES = ("infra_error", "skipped_toolchain")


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


def validate_config(cfg: Any) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        raise GateInputError("config must be a JSON object")
    unknown = set(cfg) - CONFIG_KEYS
    if unknown:
        raise GateInputError(f"unknown config key(s) {sorted(unknown)}; known: {sorted(CONFIG_KEYS)}")
    if cfg.get("schema", CONFIG_SCHEMA) != CONFIG_SCHEMA:
        raise GateInputError(f"config schema must be {CONFIG_SCHEMA!r}, got {cfg.get('schema')!r}")
    out: dict[str, Any] = {"name": str(cfg.get("name", "stage-gate"))}
    val = cfg.get("val_bpb")
    if val is not None:
        if not isinstance(val, dict):
            raise GateInputError("config val_bpb must be an object")
        unknown = set(val) - VAL_KEYS
        if unknown:
            raise GateInputError(f"unknown val_bpb key(s) {sorted(unknown)}; known: {sorted(VAL_KEYS)}")
        v: dict[str, Any] = {
            "relative": bool(val.get("relative", False)),
            "require_baseline": bool(val.get("require_baseline", False)),
            "overall_basis": _basis(val.get("overall_basis", "clean")),
            "min_language_tokens": int(_num(val.get("min_language_tokens", 0), "val_bpb.min_language_tokens")),
            "required_languages": [str(x) for x in val.get("required_languages", [])],
            "language_tolerance": {
                str(k): _num(t, f"val_bpb.language_tolerance.{k}") for k, t in (val.get("language_tolerance") or {}).items()
            },
            "max_language_bpb": {
                str(k): _num(t, f"val_bpb.max_language_bpb.{k}") for k, t in (val.get("max_language_bpb") or {}).items()
            },
        }
        for key in ("per_language_tolerance", "overall_tolerance", "max_overall_bpb"):
            v[key] = _num(val[key], f"val_bpb.{key}") if val.get(key) is not None else None
        out["val_bpb"] = v
    req = cfg.get("required_suites", [])
    if not isinstance(req, list) or any(not isinstance(s, str) for s in req):
        raise GateInputError("config required_suites must be a list of suite names")
    out["required_suites"] = list(dict.fromkeys(req))
    out["min_suite_total"] = int(_num(cfg["min_suite_total"], "min_suite_total")) if cfg.get("min_suite_total") is not None else None
    out["suite_minimums"] = {str(k): int(_num(t, f"suite_minimums.{k}")) for k, t in (cfg.get("suite_minimums") or {}).items()}
    for s in out["suite_minimums"]:
        if s not in out["required_suites"]:
            raise GateInputError(f"suite_minimums names {s!r}, which is not in required_suites")
    if out["min_suite_total"] is not None and not out["required_suites"]:
        raise GateInputError("min_suite_total needs required_suites to count over")
    return out


# ----------------------------------------------------------------------------- suites
def collect_suites(receipts: Sequence[tuple[str, Any]]) -> dict[str, dict[str, Any]]:
    """``{suite: entry}`` from quality-baseline receipts; a suite found in two receipts is refused."""
    out: dict[str, dict[str, Any]] = {}
    origin: dict[str, str] = {}
    for name, r in receipts:
        if not isinstance(r, dict) or r.get("schema") != RECEIPT_SCHEMA:
            raise GateInputError(f"{name} is not a {RECEIPT_SCHEMA} receipt (schema {r.get('schema') if isinstance(r, dict) else None!r})")
        suites = ((r.get("pass_at_1") or {}).get("suites")) or {}
        for s, entry in suites.items():
            if s in out:
                raise GateInputError(f"suite {s!r} appears in both {origin[s]} and {name}; give one receipt per suite")
            out[s] = entry
            origin[s] = name
    return out


def assess_suite(entry: Any) -> dict[str, Any]:
    """``{"valid", "reason", "passed", "n"}``. Invalid suites carry ``passed`` / ``n`` of None: they are not scores."""
    def bad(why: str) -> dict[str, Any]:
        return {"valid": False, "reason": f"suite invalid: {why}", "passed": None, "n": None}

    if not isinstance(entry, dict):
        return bad("not in the results")
    status = entry.get("status")
    if status != "ok":
        return bad(f"status {status!r}" + (f" ({entry['reason']})" if entry.get("reason") else ""))
    if entry.get("valid") is False:
        return bad(str(entry.get("validity_reason") or "flagged valid=false"))
    if int(entry.get("infra_errors") or 0) > 0:
        return bad(f"{int(entry['infra_errors'])} item(s) ended in infra_error")
    if int(entry.get("toolchain_skipped") or 0) > 0:
        return bad(f"{int(entry['toolchain_skipped'])} item(s) skipped for a missing toolchain")
    if entry.get("incomplete"):
        return bad("flagged incomplete")
    counts = entry.get("counts")
    if isinstance(counts, dict) and counts:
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


def normalise_val(ck: dict[str, Any]) -> dict[str, Any]:
    """``{"overall": bpb|None, "per_language": {lang: {"bpb", "tokens"}}}`` from an eval_val_by_lang checkpoint block."""
    per = {
        lang: {"bpb": _finite(v.get("bpb")), "tokens": int(v.get("tokens") or 0)}
        for lang, v in (ck.get("per_language") or {}).items()
    }
    return {
        "label": ck.get("label"), "overall": _finite((ck.get("overall") or {}).get("bpb")),
        "overall_clean": _finite((ck.get("overall_clean") or {}).get("bpb")), "per_language": per,
    }


def baseline_val(doc: Any, name: str) -> dict[str, Any]:
    """The previous gate's val numbers: from a result of this tool, or from a single-checkpoint eval_val_by_lang JSON."""
    if isinstance(doc, dict) and doc.get("schema") == RESULT_SCHEMA:
        m = (doc.get("measured") or {}).get("val_bpb")
        if not isinstance(m, dict):
            return {"overall": None, "overall_clean": None, "per_language": {}}
        return {
            "overall": _finite(m.get("overall_raw")),
            "overall_clean": _finite(m.get("overall_clean")),
            "per_language": {k: {"bpb": _finite(v.get("bpb")), "tokens": int(v.get("tokens") or 0)} for k, v in (m.get("per_language") or {}).items()},
        }
    if isinstance(doc, dict) and doc.get("schema") == VAL_SCHEMA:
        return normalise_val(pick_val_checkpoint(doc, None, name))
    raise GateInputError(f"{name} is neither a {RESULT_SCHEMA} nor an {VAL_SCHEMA} file")


def baseline_suites(doc: Any) -> dict[str, Any]:
    if isinstance(doc, dict) and doc.get("schema") == RESULT_SCHEMA:
        return (doc.get("measured") or {}).get("suites") or {}
    return {}


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.5f}"


def _allowed(base: float, tol: float, relative: bool) -> float:
    return base * (1.0 + tol) if relative else base + tol


# ----------------------------------------------------------------------------- gate
def _check(name: str, status: str, reason: str, **detail: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "reason": reason, **detail}


def run_gate(
    cfg: dict[str, Any],
    suites: dict[str, Any] | None,
    val: dict[str, Any] | None,
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate every configured check. ``cfg`` is ``validate_config`` output, ``val`` is ``normalise_val`` output,
    ``baseline`` is ``baseline_val`` output (or None)."""
    checks: list[dict[str, Any]] = []
    measured: dict[str, Any] = {"suites": {}, "val_bpb": None}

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
    if vcfg is not None:
        if val is None:
            checks.append(_check("val_bpb", "fail", "val results missing (config has a val_bpb section)"))
        else:
            measured["val_bpb"] = {
                "label": val.get("label"), "overall_basis": vcfg["overall_basis"], "overall_raw": val["overall"],
                "overall_clean": val.get("overall_clean"), "per_language": val["per_language"],
            }
            checks.extend(_val_checks(vcfg, val, baseline))
    result_checks = [c for c in checks]
    ran = [c for c in result_checks if c["status"] not in ("skip", "info")]
    failed = [c for c in result_checks if c["status"] == "fail"]
    if not ran:
        failed = [_check("gate", "fail", "no check ran: the config and inputs left nothing to verify")]
        result_checks += failed
    verdict = "FAIL" if failed else "PASS"
    return {"schema": RESULT_SCHEMA, "name": cfg["name"], "verdict": verdict, "checks": result_checks, "measured": measured}


def _val_checks(vcfg: dict[str, Any], val: dict[str, Any], baseline: dict[str, Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cur = val["per_language"]
    rel = vcfg["relative"]
    for lang in vcfg["required_languages"]:
        v = cur.get(lang)
        if v is None or v["bpb"] is None:
            out.append(_check(f"val_bpb:{lang}:required", "fail", "required language not scored (missing or no finite bpb)"))
        elif v["tokens"] < vcfg["min_language_tokens"]:
            out.append(_check(f"val_bpb:{lang}:required", "fail", f"only {v['tokens']} scored tokens < min_language_tokens {vcfg['min_language_tokens']}"))
        else:
            out.append(_check(f"val_bpb:{lang}:required", "pass", f"scored, {v['tokens']} tokens"))

    basis = vcfg["overall_basis"]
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
        v = cur.get(lang)
        if v is None or v["bpb"] is None:
            out.append(_check(f"val_bpb:{lang}:ceiling", "fail", "language not scored (missing or no finite bpb)"))
        elif v["bpb"] <= ceil + EPS:
            out.append(_check(f"val_bpb:{lang}:ceiling", "pass", f"{v['bpb']:.5f} <= ceiling {ceil:.5f}"))
        else:
            out.append(_check(f"val_bpb:{lang}:ceiling", "fail", f"{v['bpb']:.5f} > ceiling {ceil:.5f}"))

    default_tol = vcfg["per_language_tolerance"]
    overall_tol = vcfg["overall_tolerance"]
    wants_baseline = default_tol is not None or overall_tol is not None or bool(vcfg["language_tolerance"])
    if not wants_baseline:
        return out
    if baseline is None:
        if vcfg["require_baseline"]:
            out.append(_check("val_bpb:baseline", "fail", "a baseline is required by the config and none was given"))
        else:
            out.append(_check("val_bpb:baseline", "skip", "no baseline given: tolerance checks not run"))
        return out

    if overall_tol is not None:
        b = obase
        if ov is None or b is None:
            out.append(_check(oname, "fail", f"{basis} overall bpb missing or not finite (current {ov}, baseline {b})"))
        else:
            lim = _allowed(b, overall_tol, rel)
            ok = ov <= lim + EPS
            out.append(_check(oname, "pass" if ok else "fail",
                              f"current {ov:.5f} {'<=' if ok else '>'} baseline {b:.5f} + tolerance = {lim:.5f}",
                              current=ov, baseline=b, limit=lim))
    for lang, bv in sorted(baseline["per_language"].items()):
        tol = vcfg["language_tolerance"].get(lang, default_tol)
        if tol is None:
            continue
        b = bv["bpb"]
        v = cur.get(lang)
        name = f"val_bpb:{lang}"
        if b is None:
            out.append(_check(name, "skip", "baseline has no finite bpb for this language"))
        elif v is None or v["bpb"] is None:
            out.append(_check(name, "fail", "language missing from the current results (baseline has it)"))
        elif v["tokens"] < vcfg["min_language_tokens"]:
            out.append(_check(name, "fail", f"only {v['tokens']} scored tokens < min_language_tokens {vcfg['min_language_tokens']}"))
        else:
            lim = _allowed(b, tol, rel)
            ok = v["bpb"] <= lim + EPS
            out.append(_check(name, "pass" if ok else "fail",
                              f"current {v['bpb']:.5f} {'<=' if ok else '>'} baseline {b:.5f} + tolerance = {lim:.5f}",
                              current=v["bpb"], baseline=b, limit=lim))
    for lang in sorted(set(cur) - set(baseline["per_language"])):
        if vcfg["language_tolerance"].get(lang, default_tol) is not None:
            out.append(_check(f"val_bpb:{lang}", "skip", "language not in the baseline: nothing to compare"))
    return out


def render_markdown(result: dict[str, Any]) -> str:
    lines = [f"# Stage gate {result['name']}: **{result['verdict']}**", "", "| check | status | reason |", "|---|---|---|"]
    for c in result["checks"]:
        reason = str(c["reason"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {c['name']} | {c['status'].upper()} | {reason} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--suites", nargs="*", default=[], help="quality-baseline receipt JSON file(s)")
    ap.add_argument("--val-json", default=None, help="orrery.eval_val_by_lang output")
    ap.add_argument("--val-checkpoint", default=None, help="label of the checkpoint to gate when --val-json holds several")
    ap.add_argument("--baseline", default=None, help="previous gate result, or an eval_val_by_lang JSON")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ns = ap.parse_args(argv)
    try:
        cfg = validate_config(load_json(ns.config, "config"))
        suites = collect_suites([(p, load_json(p, "suite receipt")) for p in ns.suites]) if ns.suites else {}
        val = None
        if ns.val_json:
            val = normalise_val(pick_val_checkpoint(load_json(ns.val_json, "val result"), ns.val_checkpoint, ns.val_json))
        base_doc = load_json(ns.baseline, "baseline") if ns.baseline else None
        base = baseline_val(base_doc, ns.baseline) if base_doc is not None else None
    except GateInputError as exc:
        print(f"stage_gate: {exc}", file=sys.stderr)
        return 2
    result = run_gate(cfg, suites, val, base)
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
