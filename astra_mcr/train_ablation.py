"""Head-to-head ablation benchmark on Astra's exact-oracle symbolic/quantum tasks.

Compares on the SAME GPU, SAME seed, SAME token/step budget, SAME held-out oracle:
  1. Standard Dense Transformer (Llama-style RoPE + SwiGLU) + AdamW
  2. Astra-MCR (Recursive Hybrid 3:1 Gated DeltaNet + GQA + Engram Memory) + Hybrid Muon/AdamW

Also measures:
  - Peak GPU VRAM (allocated & reserved)
  - Optimizer state footprint (bytes)
  - Training throughput (examples/sec & tokens/sec)
  - Exact held-out accuracy per task family (`seq`, `sum97`, `prod97`, `qsim2`, `qsim3`)
  - Test-time compute scaling (evaluating trained Astra-MCR with extra recursion loops)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "trained1"))

import tasks  # noqa: E402
from astra_mcr.baseline import StandardDenseBaseline  # noqa: E402
from astra_mcr.configuration_astra_mcr import AstraMCRConfig  # noqa: E402
from astra_mcr.modeling_astra_mcr import AstraMCRForCausalLM  # noqa: E402
from astra_mcr.muon import HybridMuonAdamW  # noqa: E402


def collate(pairs, device: torch.device):
    length = max(len(p) + len(a) for p, a in pairs)
    ids = torch.full((len(pairs), length), tasks.PAD, dtype=torch.long)
    labels = torch.full((len(pairs), length), -100, dtype=torch.long)
    for i, (p, a) in enumerate(pairs):
        seq = p + a
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        # Standard HF causal LM convention: labels aligned with input_ids (shifted internally by 1)
        labels[i, len(p) : len(seq)] = torch.tensor(a, dtype=torch.long)
    return ids.to(device), labels.to(device)


def make_batch(rng, size: int, forbidden: set, device: torch.device):
    families, weights = zip(*tasks.MIX)
    pairs = []
    for fam_idx in rng.choice(len(families), size=size, p=weights):
        while True:
            p, a = tasks.sample(rng, families[fam_idx])
            if tuple(p) not in forbidden:
                break
        pairs.append((p, a))
    return collate(pairs, device)


@torch.no_grad()
def evaluate_exact(model, cases, device: torch.device, batch: int = 256, num_recursions: int | None = None):
    model.eval()
    by_cmd: dict[str, list[int]] = {}
    is_mcr = isinstance(model, AstraMCRForCausalLM)
    for i in range(0, len(cases), batch):
        chunk = cases[i : i + batch]
        ids, labels = collate(chunk, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if is_mcr:
                logits = model(input_ids=ids, num_recursions=num_recursions).logits
            else:
                logits, _ = model(ids)
        preds = logits[:, :-1, :].argmax(-1)
        tgt = labels[:, 1:]
        ok = ((preds == tgt) | (tgt == -100)).all(dim=1).tolist()
        for (prompt, _), good in zip(chunk, ok):
            stat = by_cmd.setdefault(tasks.TOKENS[prompt[1]], [0, 0])
            stat[0] += int(good)
            stat[1] += 1
    model.train()
    exact = sum(v[0] for v in by_cmd.values())
    total = sum(v[1] for v in by_cmd.values())
    return {
        "exact": exact,
        "cases": total,
        "accuracy_pct": round(100.0 * exact / max(1, total), 2),
        "by_command": {k: {"exact": v[0], "cases": v[1]} for k, v in sorted(by_cmd.items())},
    }


def run_one(
    name: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    base_lrs: list[float],
    held_out: list,
    forbidden: set,
    device: torch.device,
    steps: int,
    batch_size: int,
    warmup: int,
    seed: int,
    eval_every: int,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    is_mcr = isinstance(model, AstraMCRForCausalLM)
    params = sum(p.numel() for p in model.parameters())
    core_params = (
        model.parameter_summary()["core_vram_params"] if is_mcr else params
    )
    print(f"\n=== [{name}] total_params={params:,} core_vram_params={core_params:,} steps={steps} ===", flush=True)

    schedule = lambda s: min(1.0, (s + 1) / max(1, warmup)) * (
        0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, steps))))
    )

    t0 = time.perf_counter()
    total_tokens = 0
    history = []
    model.train()
    for step in range(steps):
        mult = schedule(step)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * mult

        ids, labels = make_batch(rng, batch_size, forbidden, device)
        total_tokens += int(ids.numel())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if is_mcr:
                loss = model(input_ids=ids, labels=labels).loss
            else:
                _, loss = model(ids, labels=labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % max(1, eval_every // 4) == 0 or step == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{name}] step {step + 1:4d}/{steps} | loss={loss.item():.4f} | "
                f"{total_tokens / max(elapsed, 1e-6):,.0f} tok/s | {elapsed:.1f}s",
                flush=True,
            )
        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            ev = evaluate_exact(model, held_out, device)
            history.append({"step": step + 1, "loss": round(float(loss.item()), 5), **ev})
            print(
                f"  [{name}] EVAL step {step + 1}: {ev['exact']}/{ev['cases']} ({ev['accuracy_pct']}%)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
    else:
        peak_alloc_mb, peak_res_mb = 0.0, 0.0

    elapsed = time.perf_counter() - t0
    opt_bytes = (
        optimizer.optimizer_state_bytes()
        if hasattr(optimizer, "optimizer_state_bytes")
        else sum(
            v.numel() * v.element_size()
            for st in optimizer.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
    )
    res = {
        "name": name,
        "total_params": params,
        "core_vram_params": core_params,
        "optimizer_state_mb": round(opt_bytes / (1024 ** 2), 2),
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_res_mb,
        "seconds": round(elapsed, 2),
        "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "final_eval": history[-1],
        "history": history,
    }
    if is_mcr:
        extra_r = model.config.num_recursions + 1
        res[f"test_time_scaling_R{extra_r}"] = evaluate_exact(
            model, held_out, device, num_recursions=extra_r
        )
        print(
            f"  [{name}] Test-time recursion R={extra_r}: "
            f"{res[f'test_time_scaling_R{extra_r}']['accuracy_pct']}%",
            flush=True,
        )
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--eval-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "astra_mcr" / "results" / "ablation_tasks.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")
    full_held = tasks.held_out_set()
    forbidden = {tuple(p) for p, _ in full_held}
    stride = max(1, len(full_held) // args.eval_count)
    held_eval = full_held[::stride]
    vocab = len(tasks.TOKENS)

    # 1. Standard Dense Baseline: 6 unique layers, d=384, ff=1024 -> ~10.8M params, AdamW
    torch.manual_seed(args.seed)
    dense = StandardDenseBaseline(
        vocab_size=vocab,
        hidden_size=384,
        num_layers=6,
        num_heads=6,
        num_kv_heads=2,
        intermediate_size=1024,
        max_position_embeddings=256,
    ).to(device)
    dense_opt = torch.optim.AdamW(dense.parameters(), lr=8e-4, betas=(0.9, 0.98), weight_decay=0.05)
    dense_res = run_one(
        "Dense-6L-AdamW",
        dense,
        dense_opt,
        [8e-4],
        held_eval,
        forbidden,
        device,
        args.steps,
        args.batch,
        warmup=max(50, args.steps // 10),
        seed=args.seed,
        eval_every=args.eval_every,
    )
    del dense, dense_opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Astra-MCR: 1 prelude + 2-layer shared hybrid trunk x 4 recursions + 1 coda = 10 effective layers
    #    ONLY 4 unique blocks (~7.8M core params — FEWER unique core weights than the 6-layer dense model!)
    #    plus compact Engram Conditional Memory + Hybrid Muon/AdamW!
    torch.manual_seed(args.seed)
    cfg = AstraMCRConfig(
        vocab_size=vocab,
        hidden_size=384,
        intermediate_size=1024,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=4,
        max_recursions=8,
        num_attention_heads=6,
        num_key_value_heads=2,
        deltanet_heads=6,
        deltanet_head_dim=64,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"],
        coda_layer_types=["gqa"],
        loop_lora_rank=16,
        use_engram=True,
        engram_num_buckets=32768,
        engram_dim=128,
        engram_num_heads=4,
        engram_device="auto",
        max_position_embeddings=256,
        bos_token_id=tasks.BOS,
        eos_token_id=tasks.EOS,
        pad_token_id=tasks.PAD,
    )
    mcr = AstraMCRForCausalLM(cfg).to(device)
    mcr_opt = HybridMuonAdamW.from_model(mcr, adam_lr=8e-4, muon_lr=4e-3, weight_decay=0.05)
    mcr_base_lrs = [g["lr"] for g in mcr_opt.param_groups]
    mcr_res = run_one(
        "Astra-MCR-4Unique-10Eff-Muon",
        mcr,
        mcr_opt,
        mcr_base_lrs,
        held_eval,
        forbidden,
        device,
        args.steps,
        args.batch,
        warmup=max(50, args.steps // 10),
        seed=args.seed,
        eval_every=args.eval_every,
    )

    out_data = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "steps": args.steps,
        "batch": args.batch,
        "eval_cases": len(held_eval),
        "baseline_dense": dense_res,
        "astra_mcr": mcr_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved ablation results to {args.out}")


if __name__ == "__main__":
    main()
