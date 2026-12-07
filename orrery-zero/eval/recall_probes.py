"""Synthetic recall probes (plan C3-1 + C13-C eval hygiene): does the model use context it was given?

Each item is a small document in the training document format (optional ``<|file_sep|>`` + path header) that
defines ``N`` key/value pairs, optionally followed by neutral filler, and then asks for one key's value. The model is
scored teacher-forced on the value tokens:

* ``acc``           1.0 if the greedy argmax equals every value token, else 0.0 (per item).
* ``value_nll``     mean negative log-likelihood (nats/token) of the value tokens given the full context.
* ``nocontext_nll`` the same value tokens scored after the *same* header and query but with no definitions and no
                    filler (the model cannot know the value; this is the prior it falls back on).
* ``recall_gain``   ``nocontext_nll - value_nll`` (positive = the context helped).

Kinds: ``mqar_py`` (Python dict assignments), ``kv_json`` (a JSON object), ``kv_en`` (English sentences).
``N`` in {4, 16, 64} pairs; the values alternate 4-digit numbers and two-word strings. Every value is wrapped in
double quotes in the text, so the value tokens are tokenized standalone with no leading-space seam
(``tokenizer.decode(ids[value_start:value_end]) == value`` is asserted at generation time).

Filler grid: ``{0, 512, "fill"}`` tokens between the definitions and the query; ``"fill"`` packs the item to
``window - margin`` tokens (margin default 16), so every probe set contains full-context needles. The suite fails
closed over the window: an item longer than the window raises ``ValueError``, both at generation and when scoring.

Determinism: item ``j`` of a cell is drawn from ``random.Random(f"{seed}|{kind}|{n}|{fill}|{j}")``; the same seed,
tokenizer and parameters give the same ``probe_set_hash`` (sha256 over all ids and spans).

Ownership / threading: pure functions over immutable ``ProbeItem`` values; scoring only reads the model and puts it
through ``torch.no_grad`` (the caller owns ``model.eval()`` and any autocast context passed as ``amp``). Single
threaded. CPU is enough for the tests; no GPU is needed to import this module.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence

KINDS = ("mqar_py", "kv_json", "kv_en")
DEFAULT_N_VALUES = (4, 16, 64)
DEFAULT_FILLS = (0, 512, "fill")
DEFAULT_MARGIN = 16
SCHEMA = "orrery-recall-probes-v1"

_WORDS = (
    "amber", "basalt", "cedar", "dune", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp", "lagoon",
    "marble", "nectar", "onyx", "prairie", "quartz", "ridge", "sable", "tundra", "umber", "velvet", "willow", "xenon",
    "yarrow", "zephyr", "anchor", "beacon", "copper", "delta", "falcon", "glacier", "hollow", "island", "jasper",
    "lantern", "meadow", "nimbus", "orchid", "pebble",
)
_FILLER = {
    "mqar_py": (
        "# the build runs after the cache is warm and the lint pass is done",
        "# remember to rotate the logs before the weekly report is sent out",
        "# this section is generated and should not be edited by hand at all",
        "# keep the helper small and let the caller decide how to retry later",
    ),
    "kv_json": (
        '  "note": "the build runs after the cache is warm and the lint pass is done",',
        '  "memo": "remember to rotate the logs before the weekly report is sent out",',
        '  "info": "this section is generated and should not be edited by hand at all",',
        '  "text": "keep the helper small and let the caller decide how to retry later",',
    ),
    "kv_en": (
        "The weather stayed calm and the river moved slowly past the old mill.",
        "Nobody remembered who had painted the fence, but everyone liked the colour.",
        "A small bell rang twice before the market opened for the morning crowd.",
        "The train arrived late again, and the platform smelled of rain and bread.",
    ),
}
_PATHS = {"mqar_py": "recall/table.py", "kv_json": "recall/config.json", "kv_en": "recall/notes.txt"}


@dataclass(frozen=True)
class ProbeItem:
    """One probe. ``ids`` is the whole input sequence; ``ids[value_start:value_end]`` is the answer."""

    kind: str
    n_pairs: int
    fill: str  # "0", "512" or "fill"
    index: int  # item number inside its cell
    key: str
    value: str
    ids: tuple[int, ...]
    value_start: int
    value_end: int
    nocontext_ids: tuple[int, ...]
    nocontext_value_start: int
    nocontext_value_end: int
    filler_tokens: int

    @property
    def cell(self) -> tuple[str, int, str]:
        return (self.kind, self.n_pairs, self.fill)

    @property
    def cell_name(self) -> str:
        return f"{self.kind}|N={self.n_pairs}|fill={self.fill}"


def _enc(tokenizer: Any, text: str) -> list[int]:
    return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def _make_key(rng: random.Random, used: set[str]) -> str:
    while True:
        key = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))
        if key not in used:
            used.add(key)
            return key


def _make_value(rng: random.Random, i: int, used: set[str]) -> str:
    """Alternate 4-digit numbers (even ``i``) and two-word strings (odd ``i``); unique inside one item."""
    while True:
        if i % 2 == 0:
            value = str(rng.randint(1000, 9999))
        else:
            first, second = rng.sample(_WORDS, 2)
            value = f"{first} {second}"
        if value not in used:
            used.add(value)
            return value


def _layout(kind: str, key: str, pairs: Sequence[tuple[str, str]]) -> tuple[str, list[str], str, str, str]:
    """``(preamble, def_lines, tail, query_prefix, close)``; value text goes between ``query_prefix`` and ``close``."""
    if kind == "mqar_py":
        return ("T = {}\n", [f'T["{k}"] = "{v}"\n' for k, v in pairs], "", f'assert T["{key}"] == "', '"\n')
    if kind == "kv_json":
        return ("{\n", [f'  "{k}": "{v}",\n' for k, v in pairs], '  "end": null\n}\n',
                f'// value of "{key}": "', '"\n')
    if kind == "kv_en":
        return ("", [f'The code for {k} is "{v}".\n' for k, v in pairs], "",
                f'Q: what is the code for {key}? A: "', '".\n')
    raise ValueError(f"unknown probe kind {kind!r}; known: {list(KINDS)}")


def _filler_ids(tokenizer: Any, kind: str, count: int) -> list[int]:
    if count <= 0:
        return []
    pool = _enc(tokenizer, "\n".join(_FILLER[kind]) + "\n")
    out: list[int] = []
    while len(out) < count:
        out.extend(pool)
    return out[:count]


def _build_item(
    tokenizer: Any, *, kind: str, n_pairs: int, fill: Any, index: int, seed: int, window: int, margin: int,
    doc_start_id: int | None,
) -> ProbeItem:
    rng = random.Random(f"{seed}|{kind}|{n_pairs}|{fill}|{index}")
    used_keys: set[str] = set()
    used_values: set[str] = set()
    pairs = [(_make_key(rng, used_keys), _make_value(rng, i, used_values)) for i in range(n_pairs)]
    qi = rng.randrange(n_pairs)
    key, value = pairs[qi]
    preamble, def_lines, tail, query_prefix, close = _layout(kind, key, pairs)

    head = ([int(doc_start_id)] if doc_start_id is not None else []) + _enc(tokenizer, _PATHS[kind] + "\n")
    pre_ids = _enc(tokenizer, preamble)
    defs_ids = [i for line in def_lines for i in _enc(tokenizer, line)]
    tail_ids = _enc(tokenizer, tail)
    query_ids = _enc(tokenizer, query_prefix)
    value_ids = _enc(tokenizer, value)
    close_ids = _enc(tokenizer, close)
    if tokenizer.decode(value_ids) != value:
        raise ValueError(f"value {value!r} does not round-trip through the tokenizer (got {tokenizer.decode(value_ids)!r})")

    base = len(head) + len(pre_ids) + len(defs_ids) + len(tail_ids) + len(query_ids) + len(value_ids) + len(close_ids)
    limit = int(window) - int(margin)
    if fill == "fill":
        filler = limit - base
        fill_name = "fill"
    else:
        filler = int(fill)
        fill_name = str(int(fill))
    if filler < 0 or base + filler > limit:
        raise ValueError(
            f"probe item {kind} N={n_pairs} fill={fill_name} needs {base + max(filler, 0)} tokens, "
            f"over the window budget {limit} (window {window} - margin {margin}); the suite fails closed"
        )
    filler_ids = _filler_ids(tokenizer, kind, filler)
    prefix = head + pre_ids + defs_ids + filler_ids + tail_ids + query_ids
    ids = prefix + value_ids + close_ids
    nc_prefix = head + pre_ids + tail_ids + query_ids
    nc_ids = nc_prefix + value_ids + close_ids
    if len(ids) > int(window):  # unreachable given the budget check; kept as the explicit fail-closed guard
        raise ValueError(f"probe item of {len(ids)} tokens exceeds the window {window}")
    return ProbeItem(
        kind=kind, n_pairs=n_pairs, fill=fill_name, index=index, key=key, value=value, ids=tuple(ids),
        value_start=len(prefix), value_end=len(prefix) + len(value_ids), nocontext_ids=tuple(nc_ids),
        nocontext_value_start=len(nc_prefix), nocontext_value_end=len(nc_prefix) + len(value_ids),
        filler_tokens=filler,
    )


def generate_probe_set(
    tokenizer: Any,
    *,
    seed: int = 1337,
    kinds: Sequence[str] = KINDS,
    n_values: Sequence[int] = DEFAULT_N_VALUES,
    fills: Sequence[Any] = DEFAULT_FILLS,
    items_per_cell: int = 4,
    window: int = 2048,
    margin: int = DEFAULT_MARGIN,
    doc_start_id: int | None = None,
) -> list[ProbeItem]:
    """Build every item of the (kind x N x fill) grid, ``items_per_cell`` each, ordered by cell then index.

    ``doc_start_id`` (the shard builder's ``<|file_sep|>`` id) opens each document the way the training shards do.
    Raises ``ValueError`` for an unknown kind, an empty grid, or any item that does not fit ``window - margin``.
    """
    kinds, n_values, fills = tuple(kinds), tuple(int(n) for n in n_values), tuple(fills)
    if not kinds or not n_values or not fills or int(items_per_cell) < 1:
        raise ValueError("recall probe grid is empty (kinds, n_values, fills and items_per_cell must all be non-empty)")
    for kind in kinds:
        if kind not in KINDS:
            raise ValueError(f"unknown probe kind {kind!r}; known: {list(KINDS)}")
    for n in n_values:
        if n < 2:
            raise ValueError(f"n_values entries must be >= 2, got {n}")
    for fill in fills:
        if fill != "fill" and (isinstance(fill, bool) or not isinstance(fill, int) or fill < 0):
            raise ValueError(f"fills entries must be a non-negative int or 'fill', got {fill!r}")
    if int(margin) < 0:
        raise ValueError("margin must be >= 0")
    return [
        _build_item(tokenizer, kind=kind, n_pairs=n, fill=fill, index=j, seed=int(seed), window=int(window),
                    margin=int(margin), doc_start_id=doc_start_id)
        for kind in kinds for n in n_values for fill in fills for j in range(int(items_per_cell))
    ]


def probe_set_hash(items: Sequence[ProbeItem]) -> str:
    """sha256 over every item's ids, spans and cell: equal iff the probe set is token-for-token identical."""
    blob = json.dumps(
        [[it.kind, it.n_pairs, it.fill, it.index, list(it.ids), it.value_start, it.value_end,
          list(it.nocontext_ids), it.nocontext_value_start, it.nocontext_value_end] for it in items],
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def subset_per_cell(items: Sequence[ProbeItem], per_cell: int) -> list[ProbeItem]:
    """The first ``per_cell`` items of every cell, order kept (the cheap set scored at intermediate eval points)."""
    if int(per_cell) < 1:
        raise ValueError("per_cell must be >= 1")
    seen: dict[tuple[str, int, str], int] = {}
    out = []
    for it in items:
        count = seen.get(it.cell, 0)
        if count < int(per_cell):
            out.append(it)
            seen[it.cell] = count + 1
    return out


# --------------------------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------------------------
def _score_sequences(
    model: Any, seqs: Sequence[tuple[Sequence[int], int, int]], *, device: Any, batch_size: int, amp: Callable[[], Any] | None,
) -> list[tuple[float, float]]:
    """``[(acc, mean_nll_nats)]`` for ``(ids, value_start, value_end)`` rows, teacher-forced, right-padded batches.

    The model is causal, so right padding (id 0) never changes the logits at earlier positions.
    """
    import torch

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    out: list[tuple[float, float] | None] = [None] * len(seqs)
    ctx = amp if amp is not None else contextlib.nullcontext
    with torch.no_grad():
        for lo in range(0, len(order), int(batch_size)):
            chunk = order[lo: lo + int(batch_size)]
            width = max(len(seqs[i][0]) for i in chunk)
            x = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, i in enumerate(chunk):
                x[row, : len(seqs[i][0])] = torch.tensor(list(seqs[i][0]), dtype=torch.long)
            with ctx():
                logits = model(input_ids=x.to(device), use_cache=False).logits
            for row, i in enumerate(chunk):
                ids, start, end = seqs[i]
                if start < 1 or end <= start or end > len(ids):
                    raise ValueError(f"bad value span ({start}, {end}) for a {len(ids)}-token probe")
                lp = torch.log_softmax(logits[row, start - 1: end - 1].float(), dim=-1)
                target = torch.tensor(list(ids[start:end]), dtype=torch.long, device=lp.device)
                nll = -lp.gather(1, target[:, None]).squeeze(1)
                acc = bool((lp.argmax(dim=-1) == target).all().item())
                out[i] = (1.0 if acc else 0.0, float(nll.mean().item()))
    return [r for r in out if r is not None]


def _macro(cells: dict[str, dict[str, float]], field: str) -> float:
    return sum(c[field] for c in cells.values()) / len(cells)


def score_recall_probes(
    model: Any,
    items: Sequence[ProbeItem],
    *,
    device: Any,
    window: int | None = None,
    batch_size: int = 4,
    amp: Callable[[], Any] | None = None,
    bootstrap: int = 1000,
    ci_seed: int = 0,
) -> dict[str, Any]:
    """Score ``items``; returns per-cell means, the macro over cells and a bootstrap CI of the macro ``recall_gain``.

    ``window`` (the trained window): any item longer than it raises ``ValueError`` before the model is touched.
    ``amp`` is a zero-argument callable returning a context manager (the ladder's autocast); ``bootstrap`` resamples the
    items of every cell with a seeded ``random.Random`` (95% percentile interval).
    """
    if not items:
        raise ValueError("score_recall_probes needs at least one item")
    if window is not None:
        for it in items:
            if len(it.ids) > int(window):
                raise ValueError(f"probe item {it.cell_name}#{it.index} has {len(it.ids)} tokens, over the window {window}")
    with_ctx = _score_sequences(model, [(it.ids, it.value_start, it.value_end) for it in items],
                                device=device, batch_size=batch_size, amp=amp)
    no_ctx = _score_sequences(model, [(it.nocontext_ids, it.nocontext_value_start, it.nocontext_value_end) for it in items],
                              device=device, batch_size=batch_size, amp=amp)
    per_item: dict[str, list[tuple[float, float, float]]] = {}
    for it, (acc, nll), (_nc_acc, nc_nll) in zip(items, with_ctx, no_ctx):
        for v in (nll, nc_nll):
            if not math.isfinite(v):
                raise ValueError(f"non-finite probe NLL in cell {it.cell_name}")
        per_item.setdefault(it.cell_name, []).append((acc, nll, nc_nll))

    def cell_means(rows: Sequence[tuple[float, float, float]]) -> dict[str, float]:
        n = len(rows)
        acc = sum(r[0] for r in rows) / n
        nll = sum(r[1] for r in rows) / n
        nc = sum(r[2] for r in rows) / n
        return {"n": n, "acc": acc, "value_nll": nll, "nocontext_nll": nc, "recall_gain": nc - nll}

    cells = {name: cell_means(rows) for name, rows in per_item.items()}
    macro = {f: _macro(cells, f) for f in ("acc", "value_nll", "nocontext_nll", "recall_gain")}
    kinds = sorted({it.kind for it in items})
    per_kind = {
        kind: {f: _macro({k: v for k, v in cells.items() if k.startswith(kind + "|")}, f)
               for f in ("acc", "value_nll", "nocontext_nll", "recall_gain")}
        for kind in kinds
    }
    ci = None
    if int(bootstrap) > 0:
        rng = random.Random(int(ci_seed))
        draws = []
        for _ in range(int(bootstrap)):
            gains = []
            for rows in per_item.values():
                picked = [rows[rng.randrange(len(rows))] for _ in rows]
                gains.append(cell_means(picked)["recall_gain"])
            draws.append(sum(gains) / len(gains))
        draws.sort()
        ci = [draws[int(0.025 * (len(draws) - 1))], draws[int(math.ceil(0.975 * (len(draws) - 1)))]]
    macro["recall_gain_ci95"] = ci
    return {
        "schema": SCHEMA,
        "probe_set_hash": probe_set_hash(items),
        "n_items": len(items),
        "window": None if window is None else int(window),
        "cells": cells,
        "per_kind": per_kind,
        "macro": macro,
    }
