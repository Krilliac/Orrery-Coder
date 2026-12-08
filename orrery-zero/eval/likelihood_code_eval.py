"""Likelihood / bits-per-byte code eval (plan C5-L1): gold-span NLL instead of pass@k.

Pass@k is nearly flat at 62M-1B scale; the likelihood of the *gold* completion is a much smoother signal
(2508.13144). For each gold item the document is ``<file_sep> path \\n context + gold`` (the training document
framing from ``orrery.document_prompts``, no end-of-document token) and only the gold span is scored:

    gold bpb = bpb(sum of gold-token NLL (nats), UTF-8 bytes of the scored gold tokens)

Gold sets (all offline):

* ``bash_suite`` / ``powershell_suite``  100 items each from ``eval/multilang/*.jsonl``: context = ``prompt``,
  gold = ``canonical`` (the reference function body).
* ``mbpp_sanitized_test``  257 rows (the local cache the E1 harness uses): context = the harness's ``# Task:`` header
  (plus test imports), gold = the reference ``code``.

MultiPL-E has no reference solutions, and HumanEval-X stays out until its licence and fields are verified.

Boundary token: the whole document is tokenized once (as training data is), so a BPE token can straddle the
context/gold boundary. Such a token belongs to neither side: it is excluded from the scored span and its bytes are not
counted (``boundary_excluded`` reports how many). Every other gold token and its byte length (from
``orrery.bpb.build_byte_length_table``) enter the metric exactly once.

Decontamination: ``decontamination_coverage`` asks a decontaminator (``OrreryZeroDecontaminator`` in production)
whether a corpus document equal to ``context + gold`` would be dropped. Plan C5-L1 requires that to be confirmed before
the numbers are used, so the real filter runs by default (``--no-decontamination-check`` opts out) and the result
carries ``uncovered_sets`` and ``numbers_usable`` (False while any set is not fully blocked). ``--decontamination-only``
runs just that check (CPU, no model). Recorded 2026-12-06 against ``OrreryZeroDecontaminator``: bash_suite 0/100 and
powershell_suite 0/100 blocked (``default_required_eval_files`` names neither suite), so L1 numbers on those sets are
NOT usable until the filter is extended (``orrery/wasi_factory.py``, outside lane D).

Ownership / threading: pure functions; scoring only reads the model under ``torch.no_grad`` (caller owns
``model.eval()`` and any autocast passed as ``amp``). ``encode_gold_item`` toggles
``encode_special_tokens`` on the shared tokenizer backend for the duration of a call (restored on error): do not
encode from another thread with the same tokenizer at the same time. No GPU is needed for the tests.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.bpb import bpb, build_byte_length_table  # noqa: E402
from orrery.document_prompts import document_prompt_body, resolve_doc_start  # noqa: E402

GOLD_SETS = ("bash_suite", "powershell_suite", "mbpp_sanitized_test")
_SUITE_FILES = {"bash_suite": ("bash_suite.jsonl", ".sh"), "powershell_suite": ("powershell_suite.jsonl", ".ps1")}
SCHEMA = "orrery-likelihood-code-eval-v1"


@dataclass(frozen=True)
class GoldItem:
    set_name: str
    name: str
    path: str  # the file path shown in the document header
    context: str
    gold: str


@dataclass(frozen=True)
class EncodedGold:
    ids: tuple[int, ...]
    scored: tuple[int, ...]  # positions in ``ids`` whose NLL counts (all >= 1)
    boundary_excluded: int


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_gold_items(set_name: str, *, path: Path | None = None, limit: int | None = None) -> list[GoldItem]:
    """Gold items of one set in file order. ``path`` overrides the default suite file / is required for MBPP."""
    if set_name not in GOLD_SETS:
        raise ValueError(f"unknown gold set {set_name!r}; known: {list(GOLD_SETS)}")
    items: list[GoldItem] = []
    if set_name in _SUITE_FILES:
        fname, ext = _SUITE_FILES[set_name]
        rows = _read_jsonl(Path(path) if path is not None else HERE / "multilang" / fname)
        for row in rows:
            gold = str(row["canonical"])
            if not gold.strip():
                raise ValueError(f"{set_name} item {row.get('name')!r} has an empty canonical solution")
            items.append(GoldItem(set_name, str(row["name"]), f"{row['name']}{ext}", str(row["prompt"]), gold))
    else:
        if path is None:
            raise ValueError("mbpp_sanitized_test needs an explicit path (the local mbpp_sanitized_test.jsonl cache)")
        eval_dir = str(HERE)
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        from run_e1_harness import _build_mbpp_prompt

        for row in _read_jsonl(Path(path)):
            _prompt, header, _entry = _build_mbpp_prompt(row)
            items.append(GoldItem(set_name, f"mbpp-sanitized-{row['task_id']}", f"mbpp-sanitized-{row['task_id']}.py",
                                  header, str(row["code"])))
    if not items:
        raise ValueError(f"gold set {set_name} is empty")
    return items[: int(limit)] if limit is not None else items


def encode_gold_item(tokenizer: Any, item: GoldItem, doc_start: tuple[int | None, str]) -> EncodedGold:
    """Tokenize the training-format document once and mark the gold-token positions (boundary token excluded)."""
    body = document_prompt_body(item.context + item.gold, doc_start, path=item.path)
    if not body.endswith(item.gold):
        raise ValueError(f"{item.name}: document framing does not end with the gold text")
    boundary = len(body) - len(item.gold)
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_special_tokens"):
        raise TypeError("encode_gold_item needs a fast tokenizer with encode_special_tokens (literal special-token text)")
    previous = bool(backend.encode_special_tokens)
    backend.encode_special_tokens = True
    try:
        enc = backend.encode_batch([body], add_special_tokens=False)[0]
    finally:
        backend.encode_special_tokens = previous
    start_id = doc_start[0]
    shift = 0 if start_id is None else 1
    ids = ([int(start_id)] if start_id is not None else []) + [int(t) for t in enc.ids]
    scored: list[int] = []
    excluded = 0
    for i, (lo, hi) in enumerate(enc.offsets):
        if hi <= lo:
            continue
        if lo >= boundary:
            scored.append(i + shift)
        elif hi > boundary:
            excluded += 1  # straddles context and gold: belongs to neither side
    if not scored:
        raise ValueError(f"{item.name}: no gold token survives the boundary exclusion")
    if scored[0] < 1:
        raise ValueError(f"{item.name}: the first gold token has no preceding context")
    return EncodedGold(tuple(ids), tuple(scored), excluded)


def score_gold_items(
    model: Any,
    tokenizer: Any,
    items: Sequence[GoldItem],
    *,
    device: Any,
    doc_start: tuple[int | None, str],
    window: int,
    batch_size: int = 4,
    amp: Callable[[], Any] | None = None,
    byte_table: Any = None,
) -> dict[str, Any]:
    """Per-set gold bpb of ``items``. An item longer than ``window`` raises (fails closed, never silently truncated)."""
    import torch

    if not items:
        raise ValueError("score_gold_items needs at least one item")
    table = byte_table if byte_table is not None else build_byte_length_table(tokenizer)
    encoded = [encode_gold_item(tokenizer, it, doc_start) for it in items]
    for it, enc in zip(items, encoded):
        if len(enc.ids) > int(window):
            raise ValueError(f"{it.name}: document of {len(enc.ids)} tokens is over the window {window}")
    order = sorted(range(len(items)), key=lambda i: len(encoded[i].ids))
    results: dict[int, tuple[float, int, int]] = {}
    ctx = amp if amp is not None else contextlib.nullcontext
    with torch.no_grad():
        for lo in range(0, len(order), int(batch_size)):
            chunk = order[lo: lo + int(batch_size)]
            width = max(len(encoded[i].ids) for i in chunk)
            x = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, i in enumerate(chunk):
                x[row, : len(encoded[i].ids)] = torch.tensor(encoded[i].ids, dtype=torch.long)
            with ctx():
                logits = model(input_ids=x.to(device), use_cache=False).logits
            for row, i in enumerate(chunk):
                enc = encoded[i]
                pos = torch.tensor(enc.scored, dtype=torch.long, device=logits.device)
                lp = torch.log_softmax(logits[row].index_select(0, pos - 1).float(), dim=-1)
                target = torch.tensor([enc.ids[p] for p in enc.scored], dtype=torch.long, device=lp.device)
                nll = float((-lp.gather(1, target[:, None]).squeeze(1)).sum().item())
                n_bytes = int(table[target.cpu()].sum().item())
                if not math.isfinite(nll):
                    raise ValueError(f"{items[i].name}: non-finite gold NLL")
                results[i] = (nll, n_bytes, len(enc.scored))
    by_set: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by_set.setdefault(it.set_name, []).append(i)
    sets: dict[str, Any] = {}
    for name, idx in by_set.items():
        nll = sum(results[i][0] for i in idx)
        n_bytes = sum(results[i][1] for i in idx)
        n_tok = sum(results[i][2] for i in idx)
        if n_bytes <= 0:
            raise ValueError(f"gold set {name} has no scored bytes")
        sets[name] = {
            "n_items": len(idx),
            "gold_tokens": n_tok,
            "gold_bytes": n_bytes,
            "nll_nats": nll,
            "mean_nll_per_token": nll / n_tok,
            "bpb": bpb(nll, n_bytes),
            "boundary_excluded": sum(encoded[i].boundary_excluded for i in idx),
            "per_item_bpb": {items[i].name: bpb(results[i][0], results[i][1]) for i in idx if results[i][1] > 0},
        }
    macro = sum(s["bpb"] for s in sets.values()) / len(sets)
    return {"schema": SCHEMA, "window": int(window), "doc_start": [doc_start[0], doc_start[1]], "sets": sets,
            "macro_bpb": macro}


def decontamination_coverage(items: Sequence[GoldItem], decontaminator: Any) -> dict[str, Any]:
    """Which gold documents the filter would drop. ``decontaminator.check_document(text)`` returns a reason string for a
    blocked document and ``None`` for a clean one (``OrreryZeroDecontaminator`` in production).

    A set whose gold is NOT blocked is not covered by the filter: the likelihood numbers on it could be contaminated.
    """
    out: dict[str, Any] = {}
    for it in items:
        row = out.setdefault(it.set_name, {"n_items": 0, "blocked": 0, "reasons": {}, "unblocked": []})
        row["n_items"] += 1
        reason = decontaminator.check_document(it.context + it.gold)
        if reason is None:
            row["unblocked"].append(it.name)
        else:
            row["blocked"] += 1
            row["reasons"][reason] = row["reasons"].get(reason, 0) + 1
    for row in out.values():
        row["blocked_fraction"] = row["blocked"] / row["n_items"]
        row["covered"] = row["blocked"] == row["n_items"]
        row["unblocked"] = row["unblocked"][:20]
    return out


def decontamination_verdict(coverage: dict[str, Any]) -> dict[str, Any]:
    """``{"sets": coverage, "uncovered_sets": [...], "numbers_usable": bool}``: usable only if every set is fully blocked."""
    uncovered = sorted(name for name, row in coverage.items() if not row["covered"])
    return {"sets": coverage, "uncovered_sets": uncovered, "numbers_usable": bool(coverage) and not uncovered}


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=None, help="Orrery release dir or training_state .pt (see run_e1_harness)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--data-manifest", type=Path, default=None, help="shard manifest.json naming the document format")
    ap.add_argument("--sets", nargs="+", default=list(GOLD_SETS), choices=GOLD_SETS)
    ap.add_argument("--mbpp-path", type=Path, default=None, help="mbpp_sanitized_test.jsonl (needed for that set)")
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="smoke only: first N items of every set")
    ap.add_argument("--decontamination-check", action=argparse.BooleanOptionalAction, default=True,
                    help="run the corpus decontaminator over the gold documents and record coverage (default on)")
    ap.add_argument("--decontamination-only", action="store_true",
                    help="only run the decontamination check (CPU, no model); --model is not needed")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.model is None and not args.decontamination_only:
        ap.error("--model is required unless --decontamination-only is given")
    if args.decontamination_only and not args.decontamination_check:
        ap.error("--decontamination-only conflicts with --no-decontamination-check")
    return args


def _load_items(args: argparse.Namespace) -> list[GoldItem]:
    items: list[GoldItem] = []
    for name in args.sets:
        items += load_gold_items(name, path=args.mbpp_path if name == "mbpp_sanitized_test" else None, limit=args.limit)
    return items


def _decontamination_only(args: argparse.Namespace) -> dict[str, Any]:
    from orrery.wasi_factory import OrreryZeroDecontaminator

    verdict = decontamination_verdict(decontamination_coverage(_load_items(args), OrreryZeroDecontaminator()))
    result = {"schema": SCHEMA + "-decontamination", "decontamination": verdict}
    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = _parse_args(argv)
    if args.decontamination_only:
        return _decontamination_only(args)
    import run_e1_harness as H

    device = H.resolve_device(args.device)
    dtype = H.resolve_dtype(args.dtype, device)
    model, tok, meta = H.load_eval_model_and_tokenizer(
        args.model, tokenizer_dir=args.tokenizer_dir, device=device, dtype=dtype, local_files_only=True)
    manifest = json.loads(Path(args.data_manifest).read_text(encoding="utf-8")) if args.data_manifest else None
    from orrery.document_prompts import resolve_checkpoint_doc_start

    doc_start = resolve_checkpoint_doc_start(tok, model.config, manifest=manifest, recorded=meta.get("document_start"))
    if doc_start is None:
        doc_start = resolve_doc_start({}, tok)
    items = _load_items(args)
    model.eval()
    result = score_gold_items(model, tok, items, device=device, doc_start=doc_start, window=args.window,
                              batch_size=args.batch_size)
    result["model"] = args.model
    if args.decontamination_check:
        from orrery.wasi_factory import OrreryZeroDecontaminator

        result["decontamination"] = decontamination_verdict(decontamination_coverage(items, OrreryZeroDecontaminator()))
        if not result["decontamination"]["numbers_usable"]:
            print(f"WARNING: gold not covered by the decontamination filter: {result['decontamination']['uncovered_sets']}; "
                  "do not use these likelihood numbers", file=sys.stderr)
    else:
        result["decontamination"] = "not checked (plan C5-L1 requires --decontamination-check before the numbers are used)"
    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return result


if __name__ == "__main__":
    main()
