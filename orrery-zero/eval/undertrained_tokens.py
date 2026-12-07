"""Under-trained-token check (plan C2-C5-C13, C5-U1; 2405.05417).

Indicator: cosine similarity of every embedding row to the mean of the never-trained rows, where "never trained" means
a zero count in the token histogram (``token_histogram.npy``, written by the shard scan) and the histogram path is
always an argument. Also lists the ordinary tokens (id >= 40) nearest to the structural rows 4, 5 and 16-21.

Embeddings are read from a checkpoint (release dir with safetensors, or a ``.safetensors``/``.pt`` file); running it
on a real checkpoint is a separate step, the functions here work on any ``[vocab, dim]`` array.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FIRST_ORDINARY_ID = 40
STRUCTURAL_IDS = (4, 5, 16, 17, 18, 19, 20, 21)
FIM_IDS = (10, 11, 12)  # inserted by the loader at train time, never present in shards
EMBED_KEY_SUFFIX = "embed_tokens.weight"


def never_trained_ids(histogram: np.ndarray, fim_rate: float = 0.0) -> np.ndarray:
    """Zero-count ids; when ``fim_rate > 0`` the loader-inserted FIM ids 10-12 are trained, so they are removed."""
    hist = np.asarray(histogram)
    if hist.ndim != 1:
        raise ValueError("token histogram must be one-dimensional")
    if fim_rate < 0:
        raise ValueError("fim_rate must be >= 0")
    ids = np.flatnonzero(hist == 0)
    if fim_rate > 0:
        ids = ids[~np.isin(ids, FIM_IDS)]
    return ids


def _unit(rows: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.maximum(norm, 1e-12)


def cosine_to_untrained_mean(embedding: np.ndarray, untrained: np.ndarray) -> np.ndarray:
    """Cosine of every row to the mean of the ``untrained`` rows (float64)."""
    emb = np.asarray(embedding, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError("embedding must be [vocab, dim]")
    ids = np.asarray(untrained, dtype=np.int64)
    if ids.size == 0:
        raise ValueError("no never-trained ids (no zero counts in the histogram)")
    if int(ids.max()) >= emb.shape[0]:
        raise ValueError("histogram has ids outside the embedding table")
    mean = emb[ids].mean(axis=0)
    if not np.linalg.norm(mean) > 0:
        raise ValueError("mean of the never-trained rows is zero; cosine is undefined")
    return _unit(emb) @ (mean / np.linalg.norm(mean))


def top_k_candidates(cosine: np.ndarray, k: int) -> list[int]:
    order = np.argsort(-cosine, kind="stable")
    return [int(i) for i in order[:k]]


def nearest_ordinary(embedding: np.ndarray, query_ids, k: int = 10) -> dict[int, list[tuple[int, float]]]:
    emb = np.asarray(embedding, dtype=np.float64)
    if emb.shape[0] <= FIRST_ORDINARY_ID:
        raise ValueError("embedding has no ordinary rows")
    unit = _unit(emb)
    ordinary = unit[FIRST_ORDINARY_ID:]
    out: dict[int, list[tuple[int, float]]] = {}
    for qid in query_ids:
        if not 0 <= qid < emb.shape[0]:
            continue
        sims = ordinary @ unit[qid]
        top = np.argsort(-sims, kind="stable")[:k]
        out[int(qid)] = [(int(i) + FIRST_ORDINARY_ID, float(sims[i])) for i in top]
    return out


def analyse(embedding: np.ndarray, histogram: np.ndarray, top_k: int = 50, neighbours: int = 10,
            fim_rate: float = 0.0) -> dict:
    emb = np.asarray(embedding)
    hist = np.asarray(histogram)
    if hist.shape[0] != emb.shape[0]:
        raise ValueError(f"histogram has {hist.shape[0]} ids but the embedding has {emb.shape[0]} rows")
    untrained = never_trained_ids(hist, fim_rate)
    cosine = cosine_to_untrained_mean(emb, untrained)
    top = top_k_candidates(cosine, top_k)
    untrained_set = {int(i) for i in untrained}
    return {
        "vocab": int(emb.shape[0]),
        "fim_rate": float(fim_rate),
        "fim_ids_treated_as_trained": bool(fim_rate > 0),
        "never_trained_count": int(untrained.size),
        "never_trained_ids": [int(i) for i in untrained],
        "top_k": [{"id": i, "cosine": float(cosine[i]), "never_trained": i in untrained_set} for i in top],
        "top_k_never_trained_hits": sum(1 for i in top if i in untrained_set),
        "ordinary_ids_ranked_in_top_k": [i for i in top if i >= FIRST_ORDINARY_ID and i not in untrained_set],
        "nearest_ordinary": {str(q): v for q, v in nearest_ordinary(emb, STRUCTURAL_IDS, neighbours).items()},
    }


def load_embedding(path: str | Path) -> np.ndarray:
    """Embedding table from a release dir, a ``.safetensors`` file or a state ``.pt`` file."""
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    for file in files:
        if file.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(file), framework="pt") as handle:  # "np" cannot read bfloat16
                for key in handle.keys():
                    if key.endswith(EMBED_KEY_SUFFIX):
                        return handle.get_tensor(key).float().cpu().numpy()
        else:
            from orrery.checkpointing import load_state_file
            state = load_state_file(file)
            for container in (state, state.get("model") if isinstance(state, dict) else None):
                if isinstance(container, dict):
                    for key, value in container.items():
                        if key.endswith(EMBED_KEY_SUFFIX):
                            return value.detach().float().cpu().numpy()
    raise ValueError(f"no *{EMBED_KEY_SUFFIX} tensor found under {path}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="release dir, .safetensors or state .pt file")
    p.add_argument("--histogram", required=True, help="token_histogram.npy from the shard scan")
    p.add_argument("--fim-rate", type=float, default=0.0,
                   help="FIM rate the checkpoint was trained with; > 0 removes loader-inserted ids 10-12 from the "
                        "never-trained set (they have zero shard counts but were trained)")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--neighbours", type=int, default=10)
    p.add_argument("--out", help="write the JSON report here (default: stdout)")
    args = p.parse_args(argv)
    report = analyse(load_embedding(args.checkpoint), np.load(args.histogram), args.top_k, args.neighbours,
                     args.fim_rate)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
