"""Signal-to-noise of ladder metrics (plan C5-L2, after 2508.13144).

A metric is only useful for a decision if the spread between the models being compared is large against the noise of
a single model's own measurement. For every metric ``m``:

* ``noise``   the root-mean-square, over (model, seed) runs, of the sample standard deviation (ddof=1) of that run's
              last-K tail evaluations (``final.tail_evals`` written by ``run_ladder`` with ``tail_evals`` on). This is the
              wobble of one training run near its end, so it needs no extra seeds.
* ``signal``  the range (max - min) over models of the model's mean final-point value (mean over seeds of the last tail
              point) = the dispersion across models.
* ``snr``     ``signal / noise``; ``None`` with ``zero_noise`` when the tails are exactly flat.
* ``seed_std``  reported separately and never mixed into the noise: the sample std across seeds of the final value, per
              model and averaged (RMS) over models.

Rule (proposed in the plan, not sourced): for each decision use the highest-SNR metric, and never a metric with
SNR < 1 (``choose_metric``).

All inputs are plain dicts / receipt JSON files; nothing here touches a GPU or a model. Pure functions, single threaded.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "orrery-snr-v1"
DEFAULT_METRICS = ("val_bpb", "heldout_primary_bpb", "lang_macro_bpb", "recall_gain_macro")
MIN_SNR = 1.0

# runs[model][seed] = {metric: [tail values, oldest first; the last one is the final eval]}
Runs = Mapping[str, Mapping[int, Mapping[str, Sequence[float | None]]]]


def _std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def compute_snr(runs: Runs, metrics: Sequence[str] = DEFAULT_METRICS) -> dict[str, Any]:
    """SNR table for ``runs``; a metric absent (or ``None``) anywhere is skipped with a reason, never guessed.

    Raises ``ValueError`` for fewer than 2 models (no cross-model dispersion), a run with fewer than 2 tail points (no
    noise estimate) or runs whose tail lengths differ.
    """
    if len(runs) < 2:
        raise ValueError(f"need at least 2 models to measure signal, got {len(runs)}")
    lengths: set[int] = set()
    out_metrics: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for metric in metrics:
        per_model: dict[str, Any] = {}
        reason = None
        for model, by_seed in sorted(runs.items()):
            if not by_seed:
                raise ValueError(f"model {model!r} has no runs")
            finals: dict[int, float] = {}
            stds: list[float] = []
            for seed, series in sorted(by_seed.items()):
                tail = series.get(metric)
                if tail is None or any(v is None for v in tail):
                    reason = f"{model} s{seed} has no {metric} tail values"
                    break
                if len(tail) < 2:
                    raise ValueError(f"{model} s{seed}: {metric} has {len(tail)} tail point(s); noise needs >= 2")
                if any(not math.isfinite(float(v)) for v in tail):
                    raise ValueError(f"{model} s{seed}: non-finite {metric} tail value")
                lengths.add(len(tail))
                finals[int(seed)] = float(tail[-1])
                stds.append(_std([float(v) for v in tail]))
            if reason:
                break
            seed_vals = list(finals.values())
            per_model[model] = {
                "seeds": sorted(finals),
                "final_by_seed": finals,
                "mean_final": statistics.fmean(seed_vals),
                "tail_std_by_seed": dict(zip(sorted(finals), stds)),
                "seed_std": _std(seed_vals),
            }
        if reason:
            skipped[metric] = reason
            continue
        means = [m["mean_final"] for m in per_model.values()]
        signal = max(means) - min(means)
        noise_terms = [s * s for m in per_model.values() for s in m["tail_std_by_seed"].values()]
        noise = math.sqrt(sum(noise_terms) / len(noise_terms))
        seed_sq = [m["seed_std"] ** 2 for m in per_model.values() if len(m["seeds"]) >= 2]
        out_metrics[metric] = {
            "signal": signal,
            "noise": noise,
            "snr": (signal / noise) if noise > 0 else None,
            "zero_noise": noise == 0,
            "seed_std": math.sqrt(sum(seed_sq) / len(seed_sq)) if seed_sq else None,
            "models": per_model,
        }
    if len(lengths) > 1:
        raise ValueError(f"tail lengths differ across runs ({sorted(lengths)}); SNR needs the same K everywhere")
    return {"schema": SCHEMA, "n_models": len(runs), "tail_points": next(iter(lengths)) if lengths else None,
            "metrics": out_metrics, "skipped": skipped}


def choose_metric(table: Mapping[str, Any], *, min_snr: float = MIN_SNR) -> dict[str, Any]:
    """The highest-SNR metric with ``snr >= min_snr`` (ties: alphabetical); ``chosen`` is ``None`` when none qualifies.

    A flat-tail metric (``snr`` is ``None``) with non-zero signal is infinitely clean and wins over any finite SNR; with
    zero signal it never qualifies.
    """
    ranked: list[tuple[float, str]] = []
    rejected: dict[str, str] = {}
    for name, row in sorted(table["metrics"].items()):
        snr = row["snr"]
        if snr is None:
            if row["signal"] > 0:
                ranked.append((math.inf, name))
            else:
                rejected[name] = "no signal and no noise"
        elif snr < min_snr:
            rejected[name] = f"SNR {snr:.3f} < {min_snr}"
        else:
            ranked.append((snr, name))
    if not ranked:
        return {"chosen": None, "min_snr": min_snr, "rejected": rejected,
                "reason": "no metric reaches the minimum SNR; the decision cannot rest on these runs"}
    ranked.sort(key=lambda t: (-t[0], t[1]))
    return {"chosen": ranked[0][1], "min_snr": min_snr, "rejected": rejected, "reason": "highest SNR"}


def runs_from_receipts(out_dir: Path, rungs: Sequence[str] | None = None) -> dict[str, dict[int, dict[str, list[float | None]]]]:
    """Tail series of MEASURED ladder receipts in ``out_dir`` (``final.tail_evals``), keyed by rung then seed."""
    runs: dict[str, dict[int, dict[str, list[float | None]]]] = {}
    for path in sorted(Path(out_dir).glob("*__s*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rung = rec.get("rung")
        if rec.get("status") != "MEASURED" or rung is None or (rungs is not None and rung not in rungs):
            continue
        tail = (rec.get("final") or {}).get("tail_evals")
        if not tail:
            raise ValueError(f"{path.name}: no final.tail_evals; re-run the rung with tail_evals on (plan C5-CK)")
        series: dict[str, list[float | None]] = {}
        for metric in DEFAULT_METRICS:
            series[metric] = [point.get(metric) for point in tail]
        runs.setdefault(str(rung), {})[int(rec["seed"])] = series
    if rungs is not None:
        missing = [r for r in rungs if r not in runs]
        if missing:
            raise ValueError(f"no MEASURED receipt with tail evals for rung(s) {missing} in {out_dir}")
    return runs


def format_table(table: Mapping[str, Any], choice: Mapping[str, Any]) -> str:
    lines = [f"SNR over {table['n_models']} models, {table['tail_points']} tail points per run"]
    for name, row in sorted(table["metrics"].items()):
        snr = "inf (flat tails)" if row["snr"] is None else f"{row['snr']:.2f}"
        seed = "n/a" if row["seed_std"] is None else f"{row['seed_std']:.5f}"
        lines.append(f"  {name:22s} signal={row['signal']:.5f} noise={row['noise']:.5f} SNR={snr} seed_std={seed}")
    for name, why in sorted(table["skipped"].items()):
        lines.append(f"  {name:22s} skipped: {why}")
    lines.append(f"  chosen: {choice['chosen']}  ({choice['reason']})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--receipts", type=Path, required=True, help="ladder out dir holding <rung>__s<seed>.json")
    ap.add_argument("--rungs", nargs="+", default=None, help="models to compare (default: every rung with tail evals)")
    ap.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    ap.add_argument("--min-snr", type=float, default=MIN_SNR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    runs = runs_from_receipts(args.receipts, args.rungs)
    table = compute_snr(runs, args.metrics)
    choice = choose_metric(table, min_snr=args.min_snr)
    result = {**table, "choice": choice}
    print(json.dumps(result, indent=2) if args.json else format_table(table, choice))
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
