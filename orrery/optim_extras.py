"""Optional embedding-mean controls (C5-MU, arXiv 2601.02031): mu-centering and mu-loss. Both default off.

The mean is over the full vocabulary axis (dim 0), including rows of tokens that are never trained. With tied
embeddings centering also shifts the input-side rows (untested effect), so this is an arm to measure, not a free
change.

Both functions are CPU/GPU agnostic and allocate one (1, d) temporary. Thread affinity: call from the training thread.
"""
from __future__ import annotations

import torch


def apply_mu_centering(emb: torch.Tensor) -> torch.Tensor:
    """Subtract the mean row from ``emb`` (shape ``(vocab, d)``) in place, under ``no_grad``.

    ``emb`` is the embedding weight (an ``nn.Parameter`` is fine). Returns ``emb`` for chaining.
    """
    if emb.ndim != 2:
        raise ValueError(f"apply_mu_centering expects a 2-D (vocab, d) tensor, got shape {tuple(emb.shape)}")
    with torch.no_grad():
        emb.sub_(emb.mean(dim=0, keepdim=True))
    return emb


def mu_loss(emb: torch.Tensor, coef: float) -> torch.Tensor:
    """``coef * ||mean_v emb_v||^2`` (differentiable scalar, fp32). ``coef == 0`` returns a zero without a graph."""
    if emb.ndim != 2:
        raise ValueError(f"mu_loss expects a 2-D (vocab, d) tensor, got shape {tuple(emb.shape)}")
    if coef == 0.0:
        return emb.new_zeros((), dtype=torch.float32)
    mu = emb.float().mean(dim=0)
    return float(coef) * mu.pow(2).sum()
