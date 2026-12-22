"""C13-A2: train a one-step MTP draft head on a frozen trunk checkpoint.

Loads a trunk checkpoint (``OrreryForCausalLM.save_pretrained`` directory), attaches a freshly initialised
``MultiTokenPredictionHead`` (``mtp_steps=1``; any head the checkpoint already carries is discarded), freezes
every other parameter, trains only the head on the same shards in the same loader order for a token budget (default
10% of the trunk's training tokens), and saves the trunk plus head to ``--out`` (loadable by
``eval/mtp_speculative_bench.py``). The trunk is never modified: a sha256 over every non-head tensor is taken
before and after and the run fails if they differ; the receipt records both digests.

Ownership / threading: single thread; the loaded model and the shard loader are owned by ``main``. Training cost:
the frozen trunk forward still runs with the full-model loss path (no graph is built through it because no trunk
parameter requires grad), the head backward is tiny. Run on GPU for real budgets; tests use tiny CPU configs.
No path is hardcoded: checkpoint, shards and output come from flags.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BUDGET_FRAC = 0.10  # proposed in the C13 plan: head budget = 10% of the trunk's training tokens
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def attach_fresh_head(model: Any, seed: int) -> nn.Module:
    """Replace ``model.mtp_heads`` with one freshly initialised head and set ``config.mtp_steps = 1``."""
    from orrery.modeling_orrery import MultiTokenPredictionHead

    existing = getattr(model, "mtp_heads", None)
    if existing is not None and len(existing) > 1:
        raise ValueError(f"checkpoint has {len(existing)} MTP heads; the post-hoc trainer builds a single-step head")
    torch.manual_seed(int(seed))
    head = MultiTokenPredictionHead(model.config)
    first = next(model.parameters())
    head.to(device=first.device)  # parameters stay float32 (master weights); autocast handles the trunk dtype
    model.mtp_heads = nn.ModuleList([head])
    model.config.mtp_steps = 1
    return head


def freeze_all_but_head(model: Any) -> list[nn.Parameter]:
    """Set ``requires_grad`` True only on ``model.mtp_heads`` parameters; returns them."""
    for p in model.parameters():
        p.requires_grad_(False)
    head_params = list(model.mtp_heads.parameters())
    for p in head_params:
        p.requires_grad_(True)
    return head_params


def trunk_digest(model: Any) -> str:
    """sha256 over (name, dtype, shape, raw bytes) of every non-``mtp_heads`` tensor, in sorted name order."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        if name.startswith("mtp_heads."):
            continue
        c = t.detach().cpu().contiguous()
        h.update(f"{name}|{c.dtype}|{tuple(c.shape)}|".encode())
        h.update(c.reshape(-1).view(torch.uint8).numpy().tobytes() if c.numel() else b"")
    return h.hexdigest()


def head_lr(step: int, steps: int, base_lr: float, warmup_frac: float, min_ratio: float = 0.1) -> float:
    """Linear warmup then cosine decay to ``min_ratio * base_lr``."""
    warm = max(1, round(warmup_frac * steps))
    if step < warm:
        return base_lr * (step + 1) / warm
    t = (step - warm) / max(1, steps - warm)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t))))


def plan_steps(tokens: int, seq_len: int, batch_size: int, grad_accum: int) -> int:
    per_step = seq_len * batch_size * grad_accum
    if tokens < 1 or per_step < 1:
        raise ValueError("tokens and batch geometry must be positive")
    return max(1, math.ceil(tokens / per_step))


def train_head(
    model: Any,
    next_batch: Callable[[], torch.Tensor],
    *,
    steps: int,
    lr: float,
    weight_decay: float = 0.0,
    warmup_frac: float = 0.05,
    grad_accum: int = 1,
    grad_clip: float = 1.0,
    amp_bf16: bool = False,
    self_distill_alpha: float = 0.0,
    self_distill_temp: float = 1.0,
) -> list[float]:
    """Train only the MTP head for ``steps`` optimiser steps; returns the per-step MTP loss (mean over micro-batches).

    ``next_batch()`` returns a ``[B, T]`` long tensor on the model's device; labels equal inputs (the model shifts).
    The model is kept in eval mode so the frozen trunk is deterministic. When ``self_distill_alpha > 0``, blends
    ground-truth CE with MTP-D KL self-distillation against the frozen trunk's own shifted next-token distribution
    (arXiv:2603.23911), computed chunkwise without materialising ``[B, T, V]`` logits.
    """
    alpha = float(self_distill_alpha)
    temp = float(self_distill_temp)
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"self_distill_alpha must be in [0, 1], got {self_distill_alpha!r}")
    if not (math.isfinite(temp) and temp > 0.0):
        raise ValueError(f"self_distill_temp must be positive, got {self_distill_temp!r}")
    params = freeze_all_but_head(model)
    model.eval()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    device_type = next(model.parameters()).device.type
    chunk_size = max(1, int(getattr(model.config, "chunked_ce_size", 1024)))
    softcap = float(getattr(model.config, "logit_softcap", 0.0))
    inv_t = 1.0 / temp
    t2 = temp * temp
    losses: list[float] = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = head_lr(step, steps, lr, warmup_frac)
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for _ in range(grad_accum):
            x = next_batch()
            ctx = torch.autocast(device_type, dtype=torch.bfloat16) if amp_bf16 else contextlib.nullcontext()
            if alpha == 0.0:
                with ctx:
                    out = model(input_ids=x, labels=x, use_cache=False)
                if out.mtp_loss is None:
                    raise RuntimeError("model returned no mtp_loss (sequence too short for an MTP head?)")
                loss = out.mtp_loss.float() / grad_accum
                loss.backward()
                acc += float(loss.detach())
            else:
                if x.size(1) <= 2:
                    raise RuntimeError("sequence too short for an MTP head (need seq_len > 2)")
                if len(model.mtp_heads) != 1:
                    raise ValueError(f"self-distillation expects 1 MTP head, got {len(model.mtp_heads)}")
                head = model.mtp_heads[0]
                lm_w = model.lm_head.weight
                with torch.no_grad(), ctx:
                    h = model.model(input_ids=x, use_cache=False, return_dict=True).last_hidden_state
                    dim = h.size(-1)
                    cur_h = h[:, :-2, :].reshape(-1, dim).contiguous()
                    teacher_h = h[:, 1:-1, :].reshape(-1, dim).contiguous()
                    next_emb = model.model.embed_tokens(x[:, 1:-1]).reshape(-1, dim).contiguous()
                    tgt = x[:, 2:].reshape(-1).contiguous()
                n_tok = int(tgt.numel())
                denom = float(n_tok * grad_accum)
                for start in range(0, n_tok, chunk_size):
                    end = min(start + chunk_size, n_tok)
                    with ctx:
                        mtp_c = head(cur_h[start:end], next_emb[start:end])
                        s_logits = F.linear(mtp_c, lm_w).float()
                    if softcap > 0.0:
                        s_logits = softcap * torch.tanh(s_logits / softcap)
                    with torch.no_grad():
                        with ctx:
                            t_logits = F.linear(teacher_h[start:end], lm_w).float()
                        if softcap > 0.0:
                            t_logits = softcap * torch.tanh(t_logits / softcap)
                        p_t = F.softmax(t_logits * inv_t, dim=-1)
                    kl_sum = F.kl_div(F.log_softmax(s_logits * inv_t, dim=-1), p_t, reduction="sum") * t2
                    if alpha < 1.0:
                        ce_sum = F.cross_entropy(s_logits, tgt[start:end], reduction="sum")
                        chunk_loss = ((1.0 - alpha) * ce_sum + alpha * kl_sum) / denom
                    else:
                        chunk_loss = kl_sum / denom
                    chunk_loss.backward()
                    acc += float(chunk_loss.detach())
        if not math.isfinite(acc):
            raise FloatingPointError(f"non-finite MTP loss at step {step}")
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
        losses.append(acc)
    return losses


def resolve_shards(args: argparse.Namespace) -> tuple[list[Path], list[str] | None]:
    """Shard files and (when known from a verified manifest) their sha256s, same calls as ``run_ladder.DataContext``."""
    if args.shard:
        return [Path(s) for s in args.shard], None
    if not (args.data_dir and args.tokenizer_dir):
        raise SystemExit("give --shard (one or more files) or --data-dir with --tokenizer-dir")
    from orrery.data_pipeline import manifest_train_shards, verify_manifest

    manifest = verify_manifest(Path(args.data_dir), tokenizer_dir=Path(args.tokenizer_dir), use_cache=True)
    infos = manifest_train_shards(manifest)
    return [Path(args.data_dir) / i["filename"] for i in infos], [str(i["sha256"]) for i in infos]


def token_budget(args: argparse.Namespace) -> int:
    if (args.tokens is None) == (args.trunk_tokens is None):
        raise SystemExit("give exactly one of --tokens or --trunk-tokens")
    if args.tokens is not None:
        return int(args.tokens)
    if not 0.0 < args.budget_frac <= 1.0:
        raise SystemExit("--budget-frac must be in (0, 1]")
    return max(1, int(args.trunk_tokens * args.budget_frac))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trunk-checkpoint", required=True)
    ap.add_argument("--out", required=True, help="output directory (trunk + trained head, receipt)")
    ap.add_argument("--shard", action="append", help="uint16 train shard file; repeat for several (loader order)")
    ap.add_argument("--data-dir")
    ap.add_argument("--tokenizer-dir")
    ap.add_argument("--tokens", type=int, help="explicit head token budget")
    ap.add_argument("--trunk-tokens", type=int, help="tokens the trunk was trained on; budget = this x --budget-frac")
    ap.add_argument("--budget-frac", type=float, default=DEFAULT_BUDGET_FRAC)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0, help="head init seed and loader epoch seed (use the trunk's seed)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="trunk load dtype")
    ap.add_argument("--amp", default="none", choices=["none", "bf16"])
    ap.add_argument("--self-distill-alpha", type=float, default=0.0, help="MTP-D KL self-distillation weight in [0, 1]")
    ap.add_argument("--self-distill-temp", type=float, default=1.0, help="MTP-D KL self-distillation temperature (>0)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    from orrery.data_pipeline import PinnedShardLoader
    from orrery.modeling_orrery import OrreryForCausalLM

    if args.dtype == "bfloat16" and args.amp == "none":
        raise SystemExit("--dtype bfloat16 needs --amp bf16 (the head's float32 master weights need autocast)")
    budget = token_budget(args)
    steps = plan_steps(budget, args.seq_len, args.batch_size, args.grad_accum)
    shards, sha = resolve_shards(args)
    device = torch.device(args.device)
    t0 = time.perf_counter()
    model = OrreryForCausalLM.from_pretrained(args.trunk_checkpoint, dtype=getattr(torch, args.dtype)).to(device)
    had_head = getattr(model, "mtp_heads", None) is not None
    before = trunk_digest(model)
    attach_fresh_head(model, args.seed)
    loader = PinnedShardLoader(
        shards,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        pin_memory=device.type == "cuda",
        allow_epochs=True,
        epoch_seed=args.seed,
        randomize_first_epoch=True,
        known_sha256=sha,
    )
    try:
        losses = train_head(
            model,
            lambda: loader.next_batch(device)[0],
            steps=steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_frac=args.warmup_frac,
            grad_accum=args.grad_accum,
            amp_bf16=args.amp == "bf16",
            self_distill_alpha=args.self_distill_alpha,
            self_distill_temp=args.self_distill_temp,
        )
        shard_sha = list(loader.shard_sha256s)
    finally:
        loader.close()
    after = trunk_digest(model)
    if after != before:
        raise RuntimeError("trunk weights changed during head training; refusing to save")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    src = Path(args.trunk_checkpoint)
    for name in TOKENIZER_FILES:
        if (src / name).is_file():
            shutil.copyfile(src / name, out / name)
    k = min(10, len(losses))
    receipt = {
        "kind": "mtp_head_posthoc",
        "trunk_checkpoint": Path(args.trunk_checkpoint).name,  # names only: receipts carry no local paths
        "trunk_sha256_before": before,
        "trunk_sha256_after": after,
        "trunk_unchanged": True,
        "replaced_existing_head": had_head,
        "mtp_steps": 1,
        "token_budget": budget,
        "tokens_trained": steps * args.seq_len * args.batch_size * args.grad_accum,
        "steps": steps,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "seed": args.seed,
        "self_distill_alpha": float(args.self_distill_alpha),
        "self_distill_temp": float(args.self_distill_temp),
        "shards": [Path(s).name for s in shards],
        "shard_sha256": shard_sha,
        "mtp_loss_first": sum(losses[:k]) / k,
        "mtp_loss_last": sum(losses[-k:]) / k,
        "seconds": time.perf_counter() - t0,
    }
    (out / "posthoc_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


if __name__ == "__main__":
    main()
