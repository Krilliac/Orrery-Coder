"""Multi-seed (seq=512) & Long-Context (seq=2048 / 4096) Finalist Shootout for Orrery.

Compares the Stage-2 untied finalists on the frozen, document-disjoint FineWeb-Edu shards
(`astra_mcr/data_cache/`) with identical Batched Muon optimizer, compiled BF16, FLA SRAM
kernels, Engram=off, MTP=0, and 8,192 tokens/optimizer step:
  - Part A (seq=512, 16x1, 3 seeds [42, 1337, 2026], 75s equal clock):
      All-SDPA (6x gqa) vs Hybrid-1:1 ([deltanet, gqa]x3)
  - Part B (seq=2048, 4x1, 2 seeds [42, 1337], 75s equal clock + positional loss buckets 0..511 / 512..1023 / 1024..2047):
      All-SDPA vs Hybrid-1:1 vs Hybrid-2:1 ([deltanet, deltanet, gqa]x2)
  - Part C (seq=4096, 2x1, 12 warm steps):
      Throughput & peak VRAM scaling crossover at 4096 context.

Each run executes in a fresh isolated subprocess for clean VRAM/allocator isolation.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_mcr.configuration_astra_mcr import AstraMCRConfig  # noqa: E402
from astra_mcr.data_pipeline import PinnedShardLoader, load_manifest, load_val_batches  # noqa: E402
from astra_mcr.modeling_astra_mcr import AstraMCRForCausalLM  # noqa: E402
from astra_mcr.muon import HybridMuonAdamW, core_parameters  # noqa: E402
from astra_mcr.train_lm import make_lr_schedule  # noqa: E402

DATA_DIR = ROOT / "astra_mcr" / "data_cache"
OUT_PATH = ROOT / "astra_mcr" / "results" / "experiments" / "finalists_report.json"

ARCHS = {
    "All-SDPA": ["gqa", "gqa", "gqa", "gqa", "gqa", "gqa"],
    "Hybrid-1:1": ["deltanet", "gqa", "deltanet", "gqa", "deltanet", "gqa"],
    "Hybrid-2:1": ["deltanet", "deltanet", "gqa", "deltanet", "deltanet", "gqa"],
}


def build_model(
    trunk_types: list[str],
    max_pos: int,
    seed: int,
    decay_mode: str = "mamba2",
) -> AstraMCRForCausalLM:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = AstraMCRConfig(
        vocab_size=16384,
        hidden_size=576,
        intermediate_size=1536,
        num_prelude_layers=0,
        num_trunk_layers=len(trunk_types),
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=9,
        num_key_value_heads=3,
        deltanet_heads=9,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode=decay_mode,
        prelude_layer_types=[],
        trunk_layer_types=trunk_types,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=True,
        mtp_steps=0,
        use_value_residual=False,
        max_position_embeddings=max_pos,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return AstraMCRForCausalLM(cfg)


@torch.no_grad()
def eval_val_detailed(
    model: AstraMCRForCausalLM,
    val_batches: list[torch.Tensor],
    device: torch.device,
    seq_len: int,
    positional_buckets: bool = False,
) -> dict:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    buckets = None
    if positional_buckets and seq_len >= 2048:
        buckets = {
            "pos_0_511": [0.0, 0],
            "pos_512_1023": [0.0, 0],
            "pos_1024_2047": [0.0, 0],
        }
    for xb_cpu in val_batches:
        xb = xb_cpu.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if buckets is None:
                out = model(input_ids=xb, labels=xb, return_pure_ce=True)
                n_t = xb.size(0) * (xb.size(1) - 1)
                total_nll += float(out.ce_loss.item()) * n_t
                total_toks += n_t
            else:
                out = model(input_ids=xb, return_logits=True)
                logits = out.logits[:, :-1, :].float()
                targets = xb[:, 1:]
                # Per-position CE: [B, T-1]
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="none",
                ).view_as(targets)
                total_nll += float(per_tok.sum().item())
                total_toks += int(per_tok.numel())
                for name, (lo, hi) in (
                    ("pos_0_511", (0, 511)),
                    ("pos_512_1023", (511, 1023)),
                    ("pos_1024_2047", (1023, per_tok.size(1))),
                ):
                    sl = per_tok[:, lo:hi]
                    buckets[name][0] += float(sl.sum().item())
                    buckets[name][1] += int(sl.numel())
    model.train()
    ce = total_nll / max(1, total_toks)
    res = {"val_ce": round(ce, 4), "val_ppl": round(math.exp(min(20.0, ce)), 2)}
    if buckets is not None:
        res["by_position"] = {
            k: round(v[0] / max(1, v[1]), 4) for k, v in buckets.items()
        }
    return res


def run_worker(spec_path: Path, result_path: Path):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    arch = spec["arch"]
    trunk_types = ARCHS[arch]
    seq_len = int(spec["seq_len"])
    batch_size = int(spec["batch_size"])
    seed = int(spec["seed"])
    max_seconds = float(spec["max_seconds"])
    max_pos = int(spec.get("max_pos", max(2048, seq_len)))
    mode = spec.get("mode", "train")
    decay_mode = str(spec.get("decay_mode", "mamba2"))

    model = build_model(trunk_types, max_pos=max_pos, seed=seed, decay_mode=decay_mode).to(device)
    p_summary = model.parameter_summary()
    gqa_layers = sum(1 for t in trunk_types if t == "gqa")
    dn_layers = sum(1 for t in trunk_types if t == "deltanet")
    # KV cache bytes per token per sequence (BF16: 2 bytes * 2 (K+V) * kv_heads * head_dim * gqa_layers)
    kv_bytes_per_tok = 2 * 2 * model.config.num_key_value_heads * model.config.head_dim * gqa_layers

    for i in range(len(model.model.trunk)):
        model.model.trunk[i] = torch.compile(model.model.trunk[i])

    opt = HybridMuonAdamW.from_model(
        model, adam_lr=6e-4, muon_lr=4e-3, weight_decay=0.05, batched_ns=True
    )
    clip_p = core_parameters(model)
    base_lrs = [g["lr"] for g in opt.param_groups]

    loader = PinnedShardLoader(
        DATA_DIR / "train.bin",
        seq_len=seq_len,
        batch_size=batch_size,
        worker_rank=0,
        world_size=1,
        ring_size=3,
        pin_memory=True,
    )

    if mode == "speed_only":
        # Part C: 4096-context throughput & peak VRAM measurement
        t_cold0 = time.perf_counter()
        for _ in range(3):
            x, y = loader.next_batch(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
            opt.step()
        torch.cuda.synchronize(device)
        cold_s = time.perf_counter() - t_cold0

        torch.cuda.reset_peak_memory_stats(device)
        steps = int(spec.get("steps", 12))
        t0 = time.perf_counter()
        for _ in range(steps):
            x, y = loader.next_batch(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
            opt.step()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        toks = steps * batch_size * seq_len
        out = {
            "arch": arch,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "gqa_layers": gqa_layers,
            "deltanet_layers": dn_layers,
            "core_params": p_summary["core_vram_params"],
            "kv_bytes_per_tok_bf16": kv_bytes_per_tok,
            "cold_s": round(cold_s, 2),
            "warm_tok_s": round(toks / max(dt, 1e-6), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        }
        loader.close()
        result_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"  [SPEED seq={seq_len}] {arch:10s} | {out['warm_tok_s']:>9,.0f} tok/s | "
              f"VRAM={out['peak_vram_mb']:>6.0f} MB | KV={kv_bytes_per_tok:,} B/tok", flush=True)
        return

    # Load deterministic held-out validation shard at exact target seq_len (196,608 tokens for both 512 and 2048)
    val_max_batches = 24
    val_batches = load_val_batches(
        DATA_DIR / "val.bin", seq_len=seq_len, batch_size=batch_size, max_batches=val_max_batches
    )

    # Cold compile warmup (3 steps NOT counted in equal-clock budget; then re-seed & re-init cleanly!)
    t_cold0 = time.perf_counter()
    for _ in range(3):
        x, y = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
        opt.step()
    torch.cuda.synchronize(device)
    cold_s = time.perf_counter() - t_cold0

    # Reset weights, optimizer, and shard cursor to exact step 0 so ALL runs start from identical compiled state!
    fresh = build_model(trunk_types, max_pos=max_pos, seed=seed, decay_mode=decay_mode)
    fresh_sd = fresh.state_dict()
    with torch.no_grad():
        for k, p in model.named_parameters():
            clean_k = k.replace("._orig_mod.", ".")
            p.copy_(fresh_sd[clean_k].to(device=p.device, dtype=p.dtype))
    del fresh, fresh_sd

    opt = HybridMuonAdamW.from_model(
        model, adam_lr=6e-4, muon_lr=4e-3, weight_decay=0.05, batched_ns=True
    )
    clip_p = core_parameters(model)
    base_lrs = [g["lr"] for g in opt.param_groups]
    loader.close()
    loader = PinnedShardLoader(
        DATA_DIR / "train.bin",
        seq_len=seq_len,
        batch_size=batch_size,
        worker_rank=0,
        world_size=1,
        ring_size=3,
        pin_memory=True,
    )

    # WSD schedule calibrated to expected steps (fixed horizon=2000 so equal-token curves are 100% comparable!)
    schedule = make_lr_schedule("wsd", steps=2000, warmup=60, decay_frac=0.15)
    token_milestones = list(spec.get("token_milestones", [2_000_000, 5_000_000, 8_000_000, 10_000_000]))
    next_m_idx = 0

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    train_elapsed = 0.0
    tokens_seen = 0
    step = 0
    eval_points = []
    milestone_evals = {}
    next_time_eval = 25.0

    model.train()
    while train_elapsed < max_seconds:
        t_step0 = time.perf_counter()
        mult = schedule(step)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        x, y = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
        opt.step()
        torch.cuda.synchronize(device)
        train_elapsed += time.perf_counter() - t_step0

        tokens_seen += batch_size * seq_len
        step += 1

        # Token-milestone evaluation (excluded from train_elapsed clock!)
        while next_m_idx < len(token_milestones) and tokens_seen >= token_milestones[next_m_idx]:
            m_tok = token_milestones[next_m_idx]
            ev = eval_val_detailed(model, val_batches, device, seq_len, positional_buckets=False)
            milestone_evals[str(m_tok)] = {
                "step": step,
                "tokens": tokens_seen,
                "train_s": round(train_elapsed, 2),
                **ev,
            }
            next_m_idx += 1

        if train_elapsed >= next_time_eval and train_elapsed < max_seconds - 5.0:
            ev = eval_val_detailed(model, val_batches, device, seq_len, positional_buckets=False)
            eval_points.append({
                "step": step,
                "tokens": tokens_seen,
                "train_s": round(train_elapsed, 2),
                **ev,
            })
            next_time_eval += 25.0

    final_ev = eval_val_detailed(
        model, val_batches, device, seq_len, positional_buckets=(seq_len >= 2048)
    )
    eval_points.append({
        "step": step,
        "tokens": tokens_seen,
        "train_s": round(train_elapsed, 2),
        **final_ev,
    })

    warm_tps = tokens_seen / max(train_elapsed, 1e-6)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    loader.close()

    out = {
        "arch": arch,
        "decay_mode": decay_mode,
        "trunk_types": trunk_types,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "seed": seed,
        "gqa_layers": gqa_layers,
        "deltanet_layers": dn_layers,
        "core_params": p_summary["core_vram_params"],
        "kv_bytes_per_tok_bf16": kv_bytes_per_tok,
        "cold_compile_s": round(cold_s, 2),
        "steps": step,
        "tokens_seen": tokens_seen,
        "train_seconds": round(train_elapsed, 2),
        "warm_tok_s": round(warm_tps, 1),
        "peak_vram_mb": peak_vram,
        "gpu_opt_mb": round(opt.optimizer_state_bytes("cuda") / (1024 ** 2), 1),
        "milestones": milestone_evals,
        "final_eval": final_ev,
        "eval_curve": eval_points,
    }
    result_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    pos_str = ""
    if "by_position" in final_ev:
        bp = final_ev["by_position"]
        pos_str = f" | pos[0..511]={bp['pos_0_511']} [512..1023]={bp['pos_512_1023']} [1024..2047]={bp['pos_1024_2047']}"
    m5 = milestone_evals.get("5000000", {}).get("val_ce", "-")
    m10 = milestone_evals.get("10000000", {}).get("val_ce", "-")
    print(
        f"  [seq={seq_len} seed={seed}] {arch:10s} | {warm_tps:>8,.0f} tok/s | "
        f"{tokens_seen/1e6:5.2f}M tok | @5M={m5} @10M={m10} | "
        f"FINAL={final_ev['val_ce']} (PPL {final_ev['val_ppl']}) | VRAM={peak_vram:.0f} MB{pos_str}",
        flush=True,
    )


def spawn_run(tag: str, spec: dict) -> dict:
    exp_dir = OUT_PATH.parent
    exp_dir.mkdir(parents=True, exist_ok=True)
    spec_p = exp_dir / f".fin_spec_{tag}.json"
    res_p = exp_dir / f".fin_res_{tag}.json"
    spec_p.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    if res_p.exists():
        res_p.unlink()
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-spec", str(spec_p), "--worker-out", str(res_p)]
    proc = subprocess.run(cmd, check=True)
    assert proc.returncode == 0
    data = json.loads(res_p.read_text(encoding="utf-8"))
    spec_p.unlink(missing_ok=True)
    res_p.unlink(missing_ok=True)
    return data


def summarize_group(runs: list[dict]) -> dict:
    def ms(vals):
        if len(vals) == 1:
            return {"mean": round(vals[0], 4), "std": 0.0}
        return {"mean": round(statistics.mean(vals), 4), "std": round(statistics.stdev(vals), 4)}

    out = {
        "n_seeds": len(runs),
        "core_params": runs[0]["core_params"],
        "kv_bytes_per_tok_bf16": runs[0]["kv_bytes_per_tok_bf16"],
        "warm_tok_s": ms([r["warm_tok_s"] for r in runs]),
        "tokens_seen_m": ms([r["tokens_seen"] / 1e6 for r in runs]),
        "peak_vram_mb": ms([r["peak_vram_mb"] for r in runs]),
        "final_val_ce": ms([r["final_eval"]["val_ce"] for r in runs]),
        "final_val_ppl": ms([r["final_eval"]["val_ppl"] for r in runs]),
    }
    for m_key in ("2000000", "5000000", "8000000", "10000000"):
        vals = [r["milestones"][m_key]["val_ce"] for r in runs if m_key in r["milestones"]]
        if vals:
            out[f"val_ce_at_{int(m_key)//1_000_000}M"] = ms(vals)
    if all("by_position" in r["final_eval"] for r in runs):
        out["by_position"] = {
            bk: ms([r["final_eval"]["by_position"][bk] for r in runs])
            for bk in ("pos_0_511", "pos_512_1023", "pos_1024_2047")
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-spec", type=Path, default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--seconds-512", type=float, default=75.0)
    parser.add_argument("--seconds-2048", type=float, default=75.0)
    parser.add_argument("--mamba2-ab", action="store_true", help="Run focused multi-scale Mamba-2 decay verification.")
    args = parser.parse_args()

    if args.worker_spec is not None:
        run_worker(args.worker_spec, args.worker_out)
        return

    manifest = load_manifest(DATA_DIR / "manifest.json")

    if args.mamba2_ab:
        ab_out = ROOT / "astra_mcr" / "results" / "experiments" / "mamba2_ab_report.json"
        ab_rep = {
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "data_manifest_val_sha256": manifest["shards"]["val"]["sha256"],
            "data_manifest_train_sha256": manifest["shards"]["train"]["sha256"],
            "seq2048_2seed": {"runs": [], "summary": {}},
            "seq512_2seed": {"runs": [], "summary": {}},
        }

        def save_ab():
            ab_out.parent.mkdir(parents=True, exist_ok=True)
            ab_out.write_text(json.dumps(ab_rep, indent=2) + "\n", encoding="utf-8")

        print("=== MAMBA-2 DECAY VERIFICATION: seq=2048 (4x1, 75s equal clock, 2 seeds) ===", flush=True)
        for seed in (42, 1337):
            for arch in ("Hybrid-1:1", "Hybrid-2:1"):
                r = spawn_run(f"m2_2048_{arch}_{seed}".replace(":", "-"), {
                    "arch": arch, "decay_mode": "mamba2", "seq_len": 2048, "batch_size": 4,
                    "seed": seed, "max_seconds": args.seconds_2048, "max_pos": 2048,
                    "token_milestones": [2_000_000, 5_000_000, 8_000_000],
                })
                ab_rep["seq2048_2seed"]["runs"].append(r)
                save_ab()
        for arch in ("Hybrid-1:1", "Hybrid-2:1"):
            grp = [r for r in ab_rep["seq2048_2seed"]["runs"] if r["arch"] == arch]
            ab_rep["seq2048_2seed"]["summary"][arch] = summarize_group(grp)
        save_ab()

        print("\n=== MAMBA-2 DECAY VERIFICATION: seq=512 (16x1, 75s equal clock, 2 seeds) ===", flush=True)
        for seed in (42, 1337):
            r = spawn_run(f"m2_512_Hybrid-1-1_{seed}", {
                "arch": "Hybrid-1:1", "decay_mode": "mamba2", "seq_len": 512, "batch_size": 16,
                "seed": seed, "max_seconds": args.seconds_512, "max_pos": 2048,
                "token_milestones": [2_000_000, 5_000_000, 8_000_000, 10_000_000],
            })
            ab_rep["seq512_2seed"]["runs"].append(r)
            save_ab()
        ab_rep["seq512_2seed"]["summary"]["Hybrid-1:1"] = summarize_group(ab_rep["seq512_2seed"]["runs"])
        save_ab()
        print(f"\nSaved Mamba-2 decay verification report to {ab_out}", flush=True)
        return

    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "data_manifest_val_sha256": manifest["shards"]["val"]["sha256"],
        "data_manifest_train_sha256": manifest["shards"]["train"]["sha256"],
        "part_a_seq512_3seed": {"runs": [], "summary": {}},
        "part_b_seq2048_2seed": {"runs": [], "summary": {}},
        "part_c_long_context_scaling": [],
    }

    def save():
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== PART A: 3-Seed Confirmation at seq=512 (16x1, 75s equal clock, Batched Muon, Engram=off) ===", flush=True)
    for seed in (42, 1337, 2026):
        for arch in ("All-SDPA", "Hybrid-1:1"):
            r = spawn_run(f"a_512_{arch}_{seed}".replace(":", "-"), {
                "arch": arch, "seq_len": 512, "batch_size": 16, "seed": seed,
                "max_seconds": args.seconds_512, "max_pos": 2048,
                "token_milestones": [2_000_000, 5_000_000, 8_000_000, 10_000_000],
            })
            report["part_a_seq512_3seed"]["runs"].append(r)
            save()

    for arch in ("All-SDPA", "Hybrid-1:1"):
        grp = [r for r in report["part_a_seq512_3seed"]["runs"] if r["arch"] == arch]
        report["part_a_seq512_3seed"]["summary"][arch] = summarize_group(grp)
    save()

    print("\n=== PART B: 2-Seed Long-Context Shootout at seq=2048 (4x1, 75s equal clock + positional loss) ===", flush=True)
    for seed in (42, 1337):
        for arch in ("All-SDPA", "Hybrid-1:1", "Hybrid-2:1"):
            r = spawn_run(f"b_2048_{arch}_{seed}".replace(":", "-"), {
                "arch": arch, "seq_len": 2048, "batch_size": 4, "seed": seed,
                "max_seconds": args.seconds_2048, "max_pos": 2048,
                "token_milestones": [2_000_000, 5_000_000, 8_000_000],
            })
            report["part_b_seq2048_2seed"]["runs"].append(r)
            save()

    for arch in ("All-SDPA", "Hybrid-1:1", "Hybrid-2:1"):
        grp = [r for r in report["part_b_seq2048_2seed"]["runs"] if r["arch"] == arch]
        report["part_b_seq2048_2seed"]["summary"][arch] = summarize_group(grp)
    save()

    print("\n=== PART C: Long-Context (seq=4096 & seq=8192) Throughput & Peak VRAM Scaling Crossover ===", flush=True)
    for seq_len, bsz in ((4096, 2), (8192, 1)):
        for arch in ("All-SDPA", "Hybrid-1:1", "Hybrid-2:1"):
            r = spawn_run(f"c_{seq_len}_{arch}".replace(":", "-"), {
                "mode": "speed_only", "arch": arch, "seq_len": seq_len, "batch_size": bsz,
                "seed": 42, "max_seconds": 0, "max_pos": seq_len, "steps": 12,
            })
            report["part_c_long_context_scaling"].append(r)
            save()

    print(f"\nSaved complete finalist report to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
