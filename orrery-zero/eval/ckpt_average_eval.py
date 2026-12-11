"""Held-out bits per byte of several checkpoints on the same sequences, with a paired comparison.

Scores each model with the trainer's own CPU path (``orrery.train_lm.evaluate_val`` with the byte-length table of
``orrery.bpb``): one row per sequence, pure next-token cross-entropy, ``packed_doc_mask`` when the model trains with
the intra-document mask, bits per byte over the UTF-8 bytes of exactly the scored targets. The sequences are a
deterministic mixed-language sample of a held-out JSONL (``heldout_sample.py``) and identical for every model.

``compare`` pairs two models: per-sequence bpb difference, the number of sequences the first one wins, the mean
difference and its standard error (sample standard deviation / sqrt(n)), and the pooled (sum nll / sum bytes) bpb.

    python ckpt_average_eval.py --models avg=DIR_A newest=DIR_B --baseline newest --heldout H.jsonl --n-seqs 64 --out r.json

CPU only (``CUDA_VISIBLE_DEVICES=-1`` is forced before torch loads) and at most 4 threads; one model in memory.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def compare(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Paired comparison of per-sequence rows ``{"nll_nats", "bytes"}``; negative ``mean_diff`` means ``a`` is better."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError(f"need the same number (>= 2) of sequences, got {len(a)} and {len(b)}")
    ln2 = math.log(2.0)
    bpb_a = [r["nll_nats"] / (r["bytes"] * ln2) for r in a]
    bpb_b = [r["nll_nats"] / (r["bytes"] * ln2) for r in b]
    if any(x["bytes"] != y["bytes"] for x, y in zip(a, b)):
        raise ValueError("the two models scored different byte counts: not the same sequences")
    diff = [x - y for x, y in zip(bpb_a, bpb_b)]
    n = len(diff)
    mean = sum(diff) / n
    var = sum((d - mean) ** 2 for d in diff) / (n - 1)
    se = math.sqrt(var / n)
    return {
        "n": n,
        "a_wins": sum(1 for d in diff if d < 0),
        "b_wins": sum(1 for d in diff if d > 0),
        "ties": sum(1 for d in diff if d == 0),
        "mean_diff_bpb_a_minus_b": mean,
        "std_error": se,
        "z": (mean / se) if se > 0 else None,
        "pooled_bpb_a": sum(r["nll_nats"] for r in a) / (sum(r["bytes"] for r in a) * ln2),
        "pooled_bpb_b": sum(r["nll_nats"] for r in b) / (sum(r["bytes"] for r in b) * ln2),
    }


def score_model(model: torch.nn.Module, sequences: Sequence[Sequence[int]], byte_table: torch.Tensor) -> list[dict[str, Any]]:
    """One ``evaluate_val`` call per sequence (a ``[1, T]`` batch) -> ``{"nll_nats", "bytes", "tokens"}`` rows."""
    from orrery.train_lm import evaluate_val

    rows = []
    t0 = time.perf_counter()
    for k, seq in enumerate(sequences):
        if k % 8 == 0:
            print(f"  scoring sequence {k}/{len(sequences)} ({time.perf_counter() - t0:.0f}s)", flush=True)
        x = torch.tensor([list(seq)], dtype=torch.long)
        r = evaluate_val(model, [x], torch.device("cpu"), with_raw=True, byte_table=byte_table)
        rows.append({"nll_nats": float(r["_raw_val_nll"]), "bytes": int(r["val_bytes"]), "tokens": int(r["val_tokens"])})
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", required=True, help="NAME=DIR, each a HF export dir (tokenizer taken from the first)")
    ap.add_argument("--baseline", required=True, help="NAME every other model is compared against")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--n-seqs", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(4, ns.threads)))
    specs = [m.split("=", 1) for m in ns.models]
    if any(len(s) != 2 for s in specs) or ns.baseline not in {s[0] for s in specs}:
        ap.error("--models needs NAME=DIR entries and --baseline must be one of the names")

    from transformers import PreTrainedTokenizerFast
    from orrery.average_checkpoints import sha256_file
    from orrery.bpb import build_byte_length_table, check_byte_length_table
    from orrery.document_prompts import resolve_checkpoint_doc_start, resolve_doc_start
    from orrery.modeling_orrery import OrreryForCausalLM
    from heldout_sample import select_heldout_token_sequences

    first_dir = specs[0][1]
    tok = PreTrainedTokenizerFast.from_pretrained(first_dir, local_files_only=True)
    table = build_byte_length_table(tok)
    check_byte_length_table(tok, table)
    seqs = None
    results: dict[str, Any] = {}
    heldout_sha = sha256_file(Path(ns.heldout))
    ln2 = math.log(2.0)

    def build_output(complete: bool) -> dict[str, Any]:
        assert seqs is not None
        comparisons = {
            f"{name}_vs_{ns.baseline}": compare(results[name]["rows"], results[ns.baseline]["rows"])
            for name, _ in specs if name != ns.baseline and name in results and ns.baseline in results
        }
        return {
            "schema": "orrery-ckpt-average-eval-v1",
            "complete": complete,
            "heldout": ns.heldout,
            "heldout_sha256": heldout_sha,
            "baseline": ns.baseline,
            "n_sequences": len(seqs),
            "max_tokens": ns.max_tokens,
            "seed": ns.seed,
            "precision": "float32 (CPU)",
            "sequences": [{k: s[k] for k in ("lang", "repo", "path", "sha1")} | {"n_tokens": len(s["ids"])} for s in seqs],
            "models": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} | {"pooled_bpb": v["pooled_bpb"]} for k, v in results.items()},
            "per_sequence": {k: v["rows"] for k, v in results.items()},
            "comparisons": comparisons,
        }

    out_path = Path(ns.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for name, d in specs:
        t0 = time.perf_counter()
        model = OrreryForCausalLM.from_pretrained(d, torch_dtype=torch.float32, local_files_only=True).eval()
        if seqs is None:
            doc_start = resolve_checkpoint_doc_start(tok, model.config) or resolve_doc_start({}, tok)
            seqs = select_heldout_token_sequences(Path(ns.heldout), tok, doc_start, n=ns.n_seqs, max_tokens=ns.max_tokens, seed=ns.seed)
        if int(table.numel()) < int(model.config.vocab_size):
            table = torch.cat([table, torch.zeros(int(model.config.vocab_size) - int(table.numel()), dtype=table.dtype)])
        load_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        rows = score_model(model, [s["ids"] for s in seqs], table)
        results[name] = {
            "dir": d,
            "rows": rows,
            "pooled_bpb": sum(r["nll_nats"] for r in rows) / (sum(r["bytes"] for r in rows) * ln2),
            "load_seconds": round(load_s, 1),
            "score_seconds": round(time.perf_counter() - t1, 1),
        }
        print(f"{name}: pooled bpb {results[name]['pooled_bpb']:.5f} ({len(rows)} seqs, {results[name]['score_seconds']}s)", flush=True)
        del model
        gc.collect()
        out_path.write_text(json.dumps(build_output(False), indent=2) + "\n", encoding="utf-8")
    assert seqs is not None
    out = build_output(True)
    comparisons = out["comparisons"]
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparisons, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
