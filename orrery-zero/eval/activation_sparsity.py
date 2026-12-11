"""SwiGLU activation sparsity per layer: how much of ``silu(gate(x)) * up(x)`` is (nearly) silent?

The tensor is the input of ``down_proj`` (the same one the Neural Cathedral prompt mode records; the hook is the
one in ``orrery-zero/ops/neural_map/inference.py``, and its ``_trunk`` decides which layers qualify). For every
token and layer ``a`` is the intermediate vector; ``m = max_i |a_i|`` is that token's largest activation. Reported
per layer, over all measured tokens (every token weighs the same):

* ``below_1pct`` / ``below_5pct`` / ``below_10pct``: fraction of neurons with ``|a| < p * m`` (``m`` of that token),
* ``exact_zero``: fraction of neurons with ``a == 0`` exactly,
* ``neurons_for_90pct_energy``: median over tokens of the fraction of neurons (largest ``a^2`` first) that holds
  90% of the token's ``sum a^2``; a dense uniform spread gives 0.9, a brain-like sparse firing gives a small value.

This answers whether sparse firing already exists, i.e. whether a squared-ReLU or mixture-of-experts ablation
could be worth running. CPU only: the process forces ``CUDA_VISIBLE_DEVICES=-1`` before torch loads.

    python activation_sparsity.py --model-dir <hf dir> --heldout heldout_clean.jsonl --n-seqs 24 --out result.json
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
INFERENCE_PY = REPO_ROOT / "orrery-zero" / "ops" / "neural_map" / "inference.py"
FRACTIONS = (0.01, 0.05, 0.10)
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_inference_module() -> Any:
    """The neural map prompt-mode module (its directory name is not an importable package)."""
    name = "neural_map_inference_for_sparsity"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(INFERENCE_PY))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {INFERENCE_PY}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class LayerSparsity:
    """Running totals for one layer (counts, so sequences of any length combine exactly)."""

    def __init__(self, fractions: Sequence[float]) -> None:
        self.fractions = tuple(fractions)
        self.tokens = 0
        self.neurons = 0
        self.below = [0] * len(self.fractions)
        self.zero = 0
        self.energy_frac_sum = 0.0
        self.energy_fracs: list[torch.Tensor] = []

    def add(self, a: torch.Tensor) -> None:
        """``a``: [T, I] float32."""
        t, i = a.shape
        mag = a.abs()
        peak = mag.amax(dim=-1, keepdim=True)
        for k, frac in enumerate(self.fractions):
            self.below[k] += int((mag < frac * peak).sum().item())
        self.zero += int((a == 0).sum().item())
        sq = (a * a).sort(dim=-1, descending=True).values
        total = sq.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        cum = sq.cumsum(dim=-1) / total
        need = (cum < 0.9).sum(dim=-1).to(torch.float32) + 1.0     # neurons needed to reach 90% of the energy
        self.energy_fracs.append((need / i).clamp_max(1.0).cpu())
        self.tokens += t
        self.neurons += t * i

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"tokens": self.tokens}
        for frac, count in zip(self.fractions, self.below):
            out[f"below_{round(frac * 100):d}pct"] = count / self.neurons
        out["exact_zero"] = self.zero / self.neurons
        out["neurons_for_90pct_energy"] = float(torch.cat(self.energy_fracs).median().item())
        return out


@torch.no_grad()
def measure_sparsity(
    model: torch.nn.Module, sequences: Sequence[Sequence[int]], fractions: Sequence[float] = FRACTIONS
) -> list[dict[str, Any]]:
    """Per layer sparsity summary of ``sequences`` (lists of token ids) through ``model`` (eval mode, CPU)."""
    inf = load_inference_module()
    if model.training:
        raise ValueError("measure_sparsity needs model.eval()")
    blocks = inf._trunk(model)
    stats = [LayerSparsity(fractions) for _ in blocks]
    use_doc = bool(getattr(model.config, "intra_doc_mask", False))
    kwargs: dict[str, Any] = {"packed_doc_mask": True} if use_doc else {}

    def make_hook(layer: int) -> Any:
        def hook(_mod: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            stats[layer].add(args[0][0].float())
        return hook

    t0 = time.perf_counter()
    for k, seq in enumerate(sequences):
        print(f"  sequence {k + 1}/{len(sequences)} ({time.perf_counter() - t0:.0f}s)", file=sys.stderr, flush=True)
        handles = [b.ffn.ffn.down_proj.register_forward_pre_hook(make_hook(i)) for i, b in enumerate(blocks)]
        try:
            model(input_ids=torch.tensor([list(seq)], dtype=torch.long), **kwargs)
        finally:
            for h in handles:
                h.remove()
    rows = []
    for i, s in enumerate(stats):
        rows.append({"layer": i, **s.summary()})
    return rows


def overall(rows: Sequence[dict[str, Any]], fractions: Sequence[float] = FRACTIONS) -> dict[str, float]:
    """Token weighted mean over layers (every layer has the same width, so a plain mean is the pooled fraction)."""
    keys = [f"below_{round(f * 100):d}pct" for f in fractions] + ["exact_zero", "neurons_for_90pct_energy"]
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, help="HF format export dir (config.json, model.safetensors, tokenizer.json)")
    ap.add_argument("--heldout", required=True, help="held-out JSONL (text, lang, path, ...)")
    ap.add_argument("--n-seqs", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(4, ns.threads)))
    inf = load_inference_module()

    from transformers import PreTrainedTokenizerFast
    from orrery.average_checkpoints import sha256_file
    from orrery.document_prompts import resolve_checkpoint_doc_start, resolve_doc_start
    from heldout_sample import select_heldout_token_sequences

    t0 = time.perf_counter()
    cls = inf._import_model_class()
    model = cls.from_pretrained(ns.model_dir, torch_dtype=torch.float32, local_files_only=True).eval()
    tok = PreTrainedTokenizerFast.from_pretrained(ns.model_dir, local_files_only=True)
    doc_start = resolve_checkpoint_doc_start(tok, model.config) or resolve_doc_start({}, tok)
    seqs = select_heldout_token_sequences(Path(ns.heldout), tok, doc_start, n=ns.n_seqs, max_tokens=ns.max_tokens, seed=ns.seed)
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    rows = measure_sparsity(model, [s["ids"] for s in seqs])
    result = {
        "schema": "orrery-activation-sparsity-v1",
        "model_dir": ns.model_dir,
        "heldout": ns.heldout,
        "heldout_sha256": sha256_file(Path(ns.heldout)),
        "seed": ns.seed,
        "precision": "float32 (CPU)",
        "n_sequences": len(seqs),
        "max_tokens": ns.max_tokens,
        "tokens": rows[0]["tokens"],
        "languages": sorted({s["lang"] for s in seqs}),
        "sequences": [{k: s[k] for k in ("lang", "repo", "path", "sha1")} | {"n_tokens": len(s["ids"])} for s in seqs],
        "doc_start": list(doc_start),
        "thresholds": "fraction of neurons with |a| < p * (that token's max |a|)",
        "layers": rows,
        "overall": overall(rows),
        "load_seconds": round(load_s, 1),
        "measure_seconds": round(time.perf_counter() - t1, 1),
    }
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": result["overall"], "tokens": result["tokens"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
