"""Per-language bytes/token (fertility) report with report-only alarms (plan C5-T3+, decision D7).

Measures a tokenizer on held-out text per language with ``train_multilang_tokenizer.measure_tokenizer`` (literal special
tokens, no BOS), optionally next to a reference tokenizer on the same bytes, and flags a language when

* its bytes/token is below ``min_pooled_ratio`` (0.80, proposed) x the pooled bytes/token, or
* it is more than ``max_below_reference`` (10%, proposed) below the reference tokenizer on the same bytes.

Rows: the named code languages (default PowerShell, batch, SQL, CSS, read from ``<split-dir>/heldout/<lang>.jsonl``, where ``--split-dir`` is the ``gen-<id>`` subdirectory, not its parent),
markdown as a second English-ish row, English (``--english-jsonl``: tldr / man / ``--help`` text, rows with ``text``),
and ``pooled`` over the rows measured only (a missing English row or reference is not in it; see ``missing_rows``). Indentation-run token counts (leading whitespace runs of >= 4 characters, encoded
alone) are reported per row. A requested row with no text is an error, never a pass. The report only reports: an alarm
is a decision item (a rebalanced tokenizer sample and a retrain), it does not fail the process unless ``--fail-on-alarm``.

Measured anchors (plan): pooled 3.600 bytes/token on ml_v2; markdown 3.184 vs Qwen 3.329.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_LANGS = ("powershell", "batch", "sql", "css")
ENGLISH_ROW = "english"
MARKDOWN_ROW = "markdown"
POOLED_ROW = "pooled"
MIN_POOLED_RATIO = 0.80
MAX_BELOW_REFERENCE = 0.10
INDENT_MIN_CHARS = 4
_INDENT_RE = re.compile(r"^([ \t]{%d,})" % INDENT_MIN_CHARS, re.MULTILINE)


class FertilityError(ValueError):
    """A requested row has no text or no tokens (an empty language is an error, not a pass)."""


def indentation_stats(raw_tok: Any, texts: Sequence[str]) -> dict[str, Any]:
    """Token cost of leading-whitespace runs: each run is encoded alone (``add_special_tokens=False``)."""
    runs = chars = tokens = 0
    for text in texts:
        for match in _INDENT_RE.finditer(text):
            run = match.group(1)
            runs += 1
            chars += len(run)
            tokens += len(raw_tok.encode(run, add_special_tokens=False).ids)
    return {"runs": runs, "chars": chars, "tokens": tokens,
            "tokens_per_run": (tokens / runs) if runs else 0.0, "chars_per_token": (chars / tokens) if tokens else 0.0}


def measure_rows(tokenizer_json: Path, rows: dict[str, list[str]]) -> dict[str, dict[str, Any]]:
    """Per-row measurements plus ``pooled`` (all rows' documents together) and indentation stats.

    ``measure_tokenizer`` of ``train_multilang_tokenizer`` supplies bytes/token; raises :class:`FertilityError` for an
    empty row or one that produced no tokens.
    """
    from tokenizers import Tokenizer

    import train_multilang_tokenizer as T

    empty = [name for name, texts in rows.items() if not texts]
    if empty or not rows:
        raise FertilityError(f"rows with no text: {empty or 'all (none given)'}")
    eval_texts = {name: {"texts": list(texts)} for name, texts in rows.items()}
    eval_texts[POOLED_ROW] = {"texts": [t for texts in rows.values() for t in texts]}
    measured = T.measure_tokenizer(Path(tokenizer_json), eval_texts)
    raw = Tokenizer.from_file(str(tokenizer_json))
    raw.encode_special_tokens = True
    for name, entry in eval_texts.items():
        if name not in measured or measured[name]["tokens"] <= 0:
            raise FertilityError(f"row {name!r} produced no tokens")
        measured[name]["indentation"] = indentation_stats(raw, entry["texts"])
    return measured


def evaluate_alarms(
    measured: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]] | None = None, *,
    min_pooled_ratio: float = MIN_POOLED_RATIO, max_below_reference: float = MAX_BELOW_REFERENCE,
) -> list[dict[str, Any]]:
    """Alarm records for rows below ``min_pooled_ratio`` x pooled, or more than ``max_below_reference`` below the reference."""
    if POOLED_ROW not in measured or measured[POOLED_ROW]["bytes_per_token"] <= 0:
        raise FertilityError("no pooled bytes/token to compare rows against")
    pooled = measured[POOLED_ROW]["bytes_per_token"]
    alarms: list[dict[str, Any]] = []
    for name, entry in measured.items():
        bpt = entry["bytes_per_token"]
        if name != POOLED_ROW and bpt < min_pooled_ratio * pooled:
            alarms.append({"row": name, "kind": "below_pooled", "bytes_per_token": bpt, "pooled": pooled,
                           "ratio": bpt / pooled, "threshold": min_pooled_ratio})
        ref = (reference or {}).get(name)
        if ref and ref["bytes_per_token"] > 0 and bpt < (1.0 - max_below_reference) * ref["bytes_per_token"]:
            alarms.append({"row": name, "kind": "below_reference", "bytes_per_token": bpt,
                           "reference_bytes_per_token": ref["bytes_per_token"], "ratio": bpt / ref["bytes_per_token"],
                           "threshold": 1.0 - max_below_reference})
    return alarms


def _read_texts(path: Path, max_bytes: int) -> list[str]:
    texts: list[str] = []
    total = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            text = json.loads(line).get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
                total += len(text.encode("utf-8"))
                if total >= max_bytes:
                    break
    return texts


def load_rows(split_dir: Path, langs: Sequence[str], english_jsonl: Sequence[Path], max_bytes_per_row: int,
              include_markdown: bool = True) -> dict[str, list[str]]:
    """Held-out text per row. A missing held-out file or an empty row raises (never silently skipped)."""
    rows: dict[str, list[str]] = {}
    names = list(langs) + ([MARKDOWN_ROW] if include_markdown and MARKDOWN_ROW not in langs else [])
    for lang in names:
        path = Path(split_dir) / "heldout" / f"{lang}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"no held-out data for {lang!r}: {path}")
        rows[lang] = _read_texts(path, max_bytes_per_row)
    if english_jsonl:
        rows[ENGLISH_ROW] = [t for path in english_jsonl for t in _read_texts(Path(path), max_bytes_per_row)]
    empty = [name for name, texts in rows.items() if not texts]
    if empty:
        raise FertilityError(f"rows with no usable documents: {empty}")
    return rows


def build_report(tokenizer_json: Path, rows: dict[str, list[str]], reference_json: Path | None = None) -> dict[str, Any]:
    measured = measure_rows(tokenizer_json, rows)
    reference = measure_rows(reference_json, rows) if reference_json is not None else None
    alarms = evaluate_alarms(measured, reference)
    missing_rows = [] if ENGLISH_ROW in rows else [ENGLISH_ROW]
    reference_state = "present" if reference_json is not None else "absent"
    not_run = [f"{name} row" for name in missing_rows] + ([] if reference_json is not None else ["reference comparison"])
    if alarms:
        decision = "ALARM: rebalanced tokenizer sample and retrain is a decision item"
        if not_run:
            decision += f" (check not run for: {', '.join(not_run)})"
    elif not_run:
        decision = f"no alarm on the rows measured; check NOT run for: {', '.join(not_run)}; do not record 'no retrain' in E2 yet"
    else:
        decision = "no alarm: record 'no retrain' in E2"
    return {
        "tokenizer_json": str(tokenizer_json), "reference_json": str(reference_json) if reference_json else None,
        "reference": reference_state, "missing_rows": missing_rows,
        "rule": {"min_pooled_ratio": MIN_POOLED_RATIO, "max_below_reference": MAX_BELOW_REFERENCE,
                 "status": "proposed (plan C5-T3+); report-only"},
        "rows": measured, "reference_rows": reference, "alarms": alarms,
        "decision": decision,
    }


def render_markdown(report: dict[str, Any]) -> str:
    ref = report.get("reference_rows") or {}
    lines = ["# Tokenizer fertility report", "", f"Decision: {report['decision']}", "",
             "| row | docs | bytes | bytes/token | ref bytes/token | indent tokens/run |", "|---|---|---|---|---|---|"]
    for name, m in report["rows"].items():
        r = ref.get(name)
        ref_cell = f"{r['bytes_per_token']:.3f}" if r else "-"
        lines.append(f"| {name} | {m['docs']} | {m['bytes']} | {m['bytes_per_token']:.3f} | {ref_cell} | "
                     f"{m['indentation']['tokens_per_run']:.2f} |")
    for alarm in report["alarms"]:
        lines.append(f"\nALARM {alarm['row']}: {alarm['kind']} ratio {alarm['ratio']:.3f} < {alarm['threshold']}")
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer directory or tokenizer.json")
    parser.add_argument("--reference-tokenizer", type=Path, default=None, help="reference tokenizer.json (e.g. the Qwen one)")
    parser.add_argument("--split-dir", type=Path, required=True, help="the gen-<id> subdirectory of the split (must contain heldout/<lang>.jsonl)")
    parser.add_argument("--langs", default=",".join(DEFAULT_LANGS))
    parser.add_argument("--english-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--max-bytes-per-row", type=int, default=8_000_000)
    parser.add_argument("--out", type=Path, default=None, help="write the JSON report here (a new file)")
    parser.add_argument("--fail-on-alarm", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    tok = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    langs = [x for x in args.langs.split(",") if x]
    rows = load_rows(args.split_dir, langs, args.english_jsonl, args.max_bytes_per_row)
    report = build_report(tok, rows, args.reference_tokenizer)
    if args.out is not None:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; refusing to overwrite")
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(render_markdown(report))
    return 1 if (args.fail_on_alarm and report["alarms"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
