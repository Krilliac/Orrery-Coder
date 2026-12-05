"""A1 matched trunk ablation runner: dense GQA (`zero-core-150m-gqa`) vs 3:1 hybrid (`zero-core-150m-hybrid`).

Compares parameter-matched (<= 1.0%) dense GQA and 3:1 GatedDeltaNet:GQA trunks
from scratch with ALL add-ons disabled (`num_experts=1`, no Engram, no PKM, no
vault, no deliberation loop, no delta/span heads, no mental compiler, no MTP,
`logit_softcap=0.0`, `use_chunked_ce=True`), using `tok32k_code_v2`, identical
`PinnedShardLoader` streams per seed, and `HybridMuonAdamW(muon_lr=2e-3)` + WSD.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.artifact_paths import resolve_work_root  # noqa: E402
WORK_ROOT = resolve_work_root(REPO_ROOT)

from orrery.artifact_paths import portable_value
from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import PinnedShardLoader, manifest_train_shards, verify_manifest
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend, set_deltanet_backend
from orrery.muon import HybridMuonAdamW
from orrery.train_lm import PRESETS, make_lr_schedule
from orrery.v3_core import build_v3_hybrid_layer_types

DEFAULT_DATA_DIR = WORK_ROOT / "orrery-zero" / "pretrain_shards"
DEFAULT_TOKENIZER_DIR = WORK_ROOT / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
DEFAULT_HELDOUT_JSONL = DEFAULT_DATA_DIR / "heldout_repo_split.jsonl"
DEFAULT_RECEIPT_PATH = Path(__file__).resolve().with_name("A1-PILOT-AND-SCALING-RECEIPT.json")

_FORBIDDEN_ADDON_FLAGS = (
    ("use_engram", False),
    ("use_pkm_memory", False),
    ("use_key_ridge_vault", False),
    ("use_boundary_deliberation", False),
    ("use_adaptive_loop", False),
    ("use_delta_head", False),
    ("use_span_delta", False),
    ("use_mental_compiler", False),
    ("use_line_critic", False),
)


def _solve_matched_hybrid_intermediate(
    base_cfg_kwargs: dict[str, Any],
    hybrid_layer_types: list[str],
    target_params: int,
) -> int:
    """Choose a multiple-of-64 FFN intermediate size so hybrid params match GQA within <= 1%."""
    base_inter = int(base_cfg_kwargs["intermediate_size"])
    best_inter = base_inter
    best_rel = float("inf")
    lo = max(128, (int(base_inter * 0.65) // 64) * 64)
    hi = max(lo + 64, (int(base_inter * 1.15) // 64) * 64)
    for cand in range(lo, hi + 1, 64):
        kw = dict(base_cfg_kwargs)
        kw["trunk_layer_types"] = hybrid_layer_types
        kw["intermediate_size"] = cand
        with torch.device("meta"):
            p = sum(param.numel() for param in OrreryForCausalLM(OrreryConfig(**kw)).parameters())
        rel = abs(p - target_params) / max(1, target_params)
        if rel < best_rel:
            best_rel = rel
            best_inter = cand
    return best_inter


def build_matched_a1_configs(
    *,
    vocab_size: int = 32768,
    bos_token_id: int = 1,
    eos_token_id: int = 2,
    pad_token_id: int = 0,
    max_position_embeddings: int = 32768,
    tiny_smoke: bool = False,
) -> tuple[OrreryConfig, OrreryConfig, dict[str, Any]]:
    """Build parameter-matched (<= 1.0%) dense GQA and 3:1 hybrid `OrreryConfig` instances."""
    if tiny_smoke:
        gqa_kw: dict[str, Any] = dict(
            vocab_size=vocab_size,
            hidden_size=128,
            intermediate_size=384,
            num_prelude_layers=0,
            num_trunk_layers=4,
            num_coda_layers=0,
            num_recursions=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            deltanet_heads=4,
            deltanet_head_dim=32,
            deltanet_chunk_size=32,
            trunk_layer_types=["gqa"] * 4,
            num_experts=1,
            use_engram=False,
            use_pkm_memory=False,
            use_key_ridge_vault=False,
            use_boundary_deliberation=False,
            use_adaptive_loop=False,
            use_delta_head=False,
            use_span_delta=False,
            use_mental_compiler=False,
            use_line_critic=False,
            mtp_steps=0,
            logit_softcap=0.0,
            use_chunked_ce=True,
            tie_word_embeddings=True,
            max_position_embeddings=max_position_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        hybrid_types = build_v3_hybrid_layer_types(4, ratio=3)
        with torch.device("meta"):
            p_gqa = sum(param.numel() for param in OrreryForCausalLM(OrreryConfig(**gqa_kw)).parameters())
        hyb_kw = dict(gqa_kw)
        hyb_kw["trunk_layer_types"] = hybrid_types
        hyb_kw["intermediate_size"] = _solve_matched_hybrid_intermediate(gqa_kw, hybrid_types, p_gqa)
    elif "zero-core-150m-gqa" in PRESETS and "zero-core-150m-hybrid" in PRESETS:
        gqa_kw = dict(PRESETS["zero-core-150m-gqa"])
        hyb_kw = dict(PRESETS["zero-core-150m-hybrid"])
        for kw in (gqa_kw, hyb_kw):
            kw.update(
                vocab_size=vocab_size,
                bos_token_id=bos_token_id,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                max_position_embeddings=max(int(kw.get("max_position_embeddings", 2048)), max_position_embeddings),
                num_experts=1,
                use_engram=False,
                use_pkm_memory=False,
                use_key_ridge_vault=False,
                use_boundary_deliberation=False,
                use_adaptive_loop=False,
                use_delta_head=False,
                use_span_delta=False,
                use_mental_compiler=False,
                use_line_critic=False,
                mtp_steps=0,
                logit_softcap=0.0,
                use_chunked_ce=True,
                tie_word_embeddings=True,
            )
    else:
        gqa_kw = dict(
            vocab_size=vocab_size,
            hidden_size=768,
            intermediate_size=2304,
            num_prelude_layers=0,
            num_trunk_layers=16,
            num_coda_layers=0,
            num_recursions=1,
            num_attention_heads=12,
            num_key_value_heads=4,
            head_dim=64,
            deltanet_heads=12,
            deltanet_head_dim=64,
            deltanet_chunk_size=64,
            trunk_layer_types=["gqa"] * 16,
            num_experts=1,
            use_engram=False,
            use_pkm_memory=False,
            use_key_ridge_vault=False,
            use_boundary_deliberation=False,
            use_adaptive_loop=False,
            use_delta_head=False,
            use_span_delta=False,
            use_mental_compiler=False,
            use_line_critic=False,
            mtp_steps=0,
            logit_softcap=0.0,
            use_chunked_ce=True,
            tie_word_embeddings=True,
            max_position_embeddings=max_position_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        hybrid_types = build_v3_hybrid_layer_types(16, ratio=3)
        with torch.device("meta"):
            p_gqa = sum(param.numel() for param in OrreryForCausalLM(OrreryConfig(**gqa_kw)).parameters())
        hyb_kw = dict(gqa_kw)
        hyb_kw["trunk_layer_types"] = hybrid_types
        hyb_kw["intermediate_size"] = _solve_matched_hybrid_intermediate(gqa_kw, hybrid_types, p_gqa)

    cfg_gqa = OrreryConfig(**gqa_kw)
    cfg_hyb = OrreryConfig(**hyb_kw)

    for label, cfg in (("arm1_gqa", cfg_gqa), ("arm2_hybrid", cfg_hyb)):
        if int(cfg.num_experts) != 1:
            raise ValueError(f"{label} num_experts != 1")
        if int(cfg.mtp_steps) != 0:
            raise ValueError(f"{label} mtp_steps != 0")
        if float(cfg.logit_softcap) != 0.0:
            raise ValueError(f"{label} logit_softcap != 0.0")
        if not cfg.use_chunked_ce:
            raise ValueError(f"{label} use_chunked_ce != True")
        for field, expected in _FORBIDDEN_ADDON_FLAGS:
            if bool(getattr(cfg, field)) is not expected:
                raise ValueError(f"{label}.{field} must be {expected}")

    with torch.device("meta"):
        p_gqa_exact = sum(param.numel() for param in OrreryForCausalLM(cfg_gqa).parameters())
        p_hyb_exact = sum(param.numel() for param in OrreryForCausalLM(cfg_hyb).parameters())

    rel_diff = abs(p_hyb_exact - p_gqa_exact) / max(p_gqa_exact, p_hyb_exact)
    if rel_diff > 0.01:
        raise ValueError(f"A1 requires parameter counts matched within <= 1.0%; got gqa={p_gqa_exact:,} vs hybrid={p_hyb_exact:,} ({rel_diff * 100:.2f}%)")
    meta = {
        "arm1_gqa_params": int(p_gqa_exact),
        "arm2_hybrid_params": int(p_hyb_exact),
        "param_rel_diff": round(rel_diff, 6),
        "param_diff_pct": round(rel_diff * 100.0, 4),
        "arm1_intermediate_size": int(cfg_gqa.intermediate_size),
        "arm2_intermediate_size": int(cfg_hyb.intermediate_size),
        "trunk_layers": int(cfg_gqa.num_trunk_layers),
        "arm2_trunk_layer_types": list(cfg_hyb.trunk_layer_types or ()),
        "source_presets": (
            "train_lm.PRESETS" if (not tiny_smoke and "zero-core-150m-gqa" in PRESETS and "zero-core-150m-hybrid" in PRESETS) else "matched_core_fallback"
        ),
    }
    return cfg_gqa, cfg_hyb, meta


def theoretical_state_bytes_per_token(cfg: OrreryConfig, dtype_bytes: int = 2) -> dict[str, Any]:
    """Compute exact KV cache bytes/token + fixed DeltaNet recurrent state bytes."""
    layers = list(cfg.trunk_layer_types or (["gqa"] * cfg.num_trunk_layers))
    n_gqa = sum(1 for t in layers if t == "gqa")
    n_dn = sum(1 for t in layers if t == "deltanet")
    head_dim = int(cfg.head_dim or (cfg.hidden_size // cfg.num_attention_heads))
    kv_bytes_per_tok = 2 * n_gqa * int(cfg.num_key_value_heads) * head_dim * dtype_bytes
    dn_state_bytes = n_dn * int(cfg.deltanet_heads) * int(cfg.deltanet_head_dim) * int(cfg.deltanet_head_dim) * 4  # FP32 state
    return {
        "n_gqa_layers": n_gqa,
        "n_deltanet_layers": n_dn,
        "kv_bytes_per_token": kv_bytes_per_tok,
        "deltanet_fixed_state_bytes": dn_state_bytes,
    }


def _evaluate_val_shard_bpb(
    model: OrreryForCausalLM,
    val_loader: PinnedShardLoader,
    *,
    val_init_state: dict[str, Any],
    num_batches: int,
    device: torch.device,
    tokenizer: Any,
) -> dict[str, float]:
    """Score validation shard tokens in both pure CE nats and decoded UTF-8 bits-per-byte."""
    was_training = model.training
    model.eval()
    val_loader.load_state_dict(val_init_state)
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    with torch.no_grad():
        for _ in range(max(1, int(num_batches))):
            x, y = val_loader.next_batch(device)
            with amp_ctx:
                loss = model(input_ids=x, labels=y, use_cache=False, return_pure_ce=True).loss
            # y == x with next-token shift inside model (`x.shape[1] - 1` tokens per row)
            n_tok = int(x.shape[0] * max(1, x.shape[1] - 1))
            total_nll += float(loss.detach().item()) * n_tok
            total_tokens += n_tok
            for row in x[:, 1:].detach().cpu().tolist():
                txt = tokenizer.decode(row, skip_special_tokens=False)
                total_bytes += max(1, len(txt.encode("utf-8")))
    if was_training:
        model.train()
    mean_ce = total_nll / max(1, total_tokens)
    bpb = total_nll / max(1e-9, total_bytes * math.log(2.0))
    return {"val_shard_ce_nats": round(mean_ce, 6), "val_shard_bpb": round(bpb, 6), "val_tokens": total_tokens}


def measure_long_range_retrieval_probe(
    model: OrreryForCausalLM,
    tokenizer: Any,
    *,
    filler_texts: Sequence[str],
    device: torch.device,
    target_distance: int = 8400,
) -> dict[str, Any]:
    """Measure cross-entropy on an identifier whose definition sits `> target_distance` tokens back."""
    was_training = model.training
    model.eval()
    probe_name = "orrery_needle_compute_7f4b"
    probe_arg = "orrery_needle_seed_9182"
    defn = f"def {probe_name}({probe_arg}: int) -> int:\n    return ({probe_arg} * 37) ^ 19\n\n"
    usage = f"\n# final invocation\nresult_val = {probe_name}({probe_arg}=42)\n"

    def_ids = tokenizer.encode(defn, add_special_tokens=False)
    usage_prefix_ids = tokenizer.encode("\n# final invocation\nresult_val = ", add_special_tokens=False)
    target_ids = tokenizer.encode(f"{probe_name}({probe_arg}=42)\n", add_special_tokens=False)

    filler_ids: list[int] = []
    idx = 0
    while len(filler_ids) < target_distance and filler_texts:
        filler_ids.extend(tokenizer.encode(filler_texts[idx % len(filler_texts)] + "\n", add_special_tokens=False))
        idx += 1
    if len(filler_ids) < target_distance:
        unit = tokenizer.encode("def _filler_step(x):\n    return x + 1\n", add_special_tokens=False)
        while len(filler_ids) < target_distance:
            filler_ids.extend(unit)
    filler_ids = filler_ids[:target_distance]

    max_ctx = int(model.config.max_position_embeddings)
    avail_filler = max(16, max_ctx - len(def_ids) - len(usage_prefix_ids) - len(target_ids) - 1)
    used_filler = filler_ids[:avail_filler]
    bos_id = getattr(tokenizer, "bos_token_id", None)
    seq = ([int(bos_id)] if bos_id is not None else []) + def_ids + used_filler + usage_prefix_ids + target_ids
    seq = seq[-max_ctx:]

    x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    y = torch.full((1, len(seq) - 1), -100, dtype=torch.long, device=device)
    t_len = len(target_ids)
    y[0, -t_len:] = torch.tensor(seq[-t_len:], dtype=torch.long, device=device)

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    with torch.no_grad():
        with amp_ctx:
            out = model(input_ids=x, labels=y, use_cache=False, return_pure_ce=True)
    ce = float(out.loss.detach().item())
    if was_training:
        model.train()
    return {
        "distance_tokens": int(len(used_filler)),
        "sequence_len": int(len(seq)),
        "target_tokens": int(t_len),
        "retrieval_ce_nats": round(ce, 6),
        "retrieval_bpb": round(ce / math.log(2.0), 6),
    }


def benchmark_prefill_and_memory(
    cfg: OrreryConfig,
    *,
    lengths: Sequence[int],
    device: torch.device,
    warmup: int = 2,
    iters: int = 5,
) -> list[dict[str, Any]]:
    """Measure true median prefill latency and peak memory across context lengths `2k..32k`."""
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = OrreryForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    set_attention_backend(model, "auto")
    set_deltanet_backend(model, "auto")
    state_info = theoretical_state_bytes_per_token(cfg, dtype_bytes=2 if dtype == torch.bfloat16 else 4)

    rows: list[dict[str, Any]] = []
    for seq_len in lengths:
        if seq_len > int(cfg.max_position_embeddings):
            rows.append({"seq_len": int(seq_len), "status": "skipped_exceeds_max_pos"})
            continue
        ids = torch.randint(0, int(cfg.vocab_size), (1, int(seq_len)), device=device, dtype=torch.long)
        try:
            with torch.no_grad():
                for _ in range(max(1, int(warmup))):
                    _ = model(input_ids=ids, use_cache=True, return_logits=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                times_ms: list[float] = []
                cache_bytes = 0
                for _ in range(max(1, int(iters))):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    out = model(input_ids=ids, use_cache=True, return_logits=False)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                    cache = getattr(out, "past_key_values", None)
                    if cache is not None:
                        kv_b = sum(
                            (t.numel() * t.element_size() if t is not None else 0)
                            for pair in getattr(cache, "kv_cache", {}).values()
                            for t in (pair if isinstance(pair, (tuple, list)) else (pair,))
                        )
                        dn_b = sum(
                            st.numel() * st.element_size()
                            for st in getattr(cache, "delta_state", {}).values()
                            if st is not None
                        )
                        conv_b = sum(
                            st.numel() * st.element_size()
                            for st in getattr(cache, "conv_state", {}).values()
                            if st is not None
                        )
                        cache_bytes = max(cache_bytes, kv_b + dn_b + conv_b)

            peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
            theo_total_bytes = state_info["kv_bytes_per_token"] * int(seq_len) + state_info["deltanet_fixed_state_bytes"]
            rows.append(
                {
                    "seq_len": int(seq_len),
                    "status": "ok",
                    "iters": int(iters),
                    "prefill_median_ms": round(statistics.median(times_ms), 3),
                    "prefill_min_ms": round(min(times_ms), 3),
                    "peak_vram_mb": peak_mb,
                    "theoretical_cache_mb": round(theo_total_bytes / (1024 * 1024), 3),
                    "measured_cache_mb": round(cache_bytes / (1024 * 1024), 3),
                    "kv_bytes_per_token": state_info["kv_bytes_per_token"],
                    "deltanet_fixed_state_bytes": state_info["deltanet_fixed_state_bytes"],
                }
            )
        except torch.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            rows.append({"seq_len": int(seq_len), "status": "oom"})
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def _score_heldout_bpb(model, tokenizer, heldout_jsonl: Path, device: torch.device, max_docs: int | None):
    eval_dir = REPO_ROOT / "orrery-zero" / "eval"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    from run_e1_harness import score_bpb

    return score_bpb(model, tokenizer, heldout_jsonl, device=device, max_docs=max_docs)


def train_single_arm_seed(
    *,
    arm_name: str,
    cfg: OrreryConfig,
    seed: int,
    train_shards: Sequence[Path],
    val_shard: Path,
    heldout_jsonl: Path | None,
    tokenizer: Any,
    device: torch.device,
    tokens_per_arm: int,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    muon_lr: float = 2e-3,
    adam_lr: float = 6e-4,
    weight_decay: float = 0.05,
    eval_points: int = 4,
    max_bpb_docs: int | None = None,
    needle_distance: int = 8400,
) -> dict[str, Any]:
    """Train one `(arm, seed)` run on deterministic shards and return telemetry + final bpb."""
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
        torch.cuda.reset_peak_memory_stats(device)

    model = OrreryForCausalLM(cfg).to(device=device)
    set_attention_backend(model, "auto")
    set_deltanet_backend(model, "auto")
    model.train()

    opt = HybridMuonAdamW.from_model(
        model,
        adam_lr=float(adam_lr),
        muon_lr=float(muon_lr),
        weight_decay=float(weight_decay),
    )
    base_lrs = [float(g["lr"]) for g in opt.param_groups]

    tokens_per_micro = int(batch_size) * int(seq_len)
    tokens_per_step = tokens_per_micro * int(grad_accum)
    total_steps = max(1, math.ceil(int(tokens_per_arm) / tokens_per_step))
    total_tokens = total_steps * tokens_per_step
    warmup_tokens = max(tokens_per_step, int(0.05 * total_tokens))
    sched = make_lr_schedule("wsd", steps=total_tokens, warmup=warmup_tokens, decay_frac=0.15, min_lr_ratio=0.0, unit=tokens_per_step)

    train_loader = PinnedShardLoader(train_shards, seq_len=seq_len, batch_size=batch_size, allow_epochs=True, epoch_seed=int(seed))
    val_loader = PinnedShardLoader(val_shard, seq_len=seq_len, batch_size=batch_size, allow_epochs=True, epoch_seed=int(seed))
    val_init_state = val_loader.state_dict()

    filler_texts: list[str] = []
    if heldout_jsonl is not None and heldout_jsonl.is_file():
        with heldout_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                if len(filler_texts) >= 64:
                    break
                line = line.strip()
                if line:
                    row = json.loads(line)
                    txt = row.get("text") or row.get("code") or ""
                    if txt:
                        filler_texts.append(txt)

    eval_steps = sorted({max(1, round((i + 1) * total_steps / max(1, eval_points))) for i in range(max(1, eval_points))} | {total_steps})
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    trajectory: list[dict[str, Any]] = []
    tokens_seen = 0
    started = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            mult = sched(tokens_seen)
            for grp, base_lr in zip(opt.param_groups, base_lrs):
                grp["lr"] = base_lr * mult

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(int(grad_accum)):
                x, y = train_loader.next_batch(device)
                with amp_ctx:
                    out = model(input_ids=x, labels=y, use_cache=False, return_pure_ce=True)
                    loss = out.loss / float(grad_accum)
                loss.backward()
                step_loss += float(loss.detach().item())
                tokens_seen += tokens_per_micro

            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite loss at {arm_name} seed={seed} step={step}: {step_loss}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in eval_steps:
                val_stats = _evaluate_val_shard_bpb(
                    model, val_loader, val_init_state=val_init_state, num_batches=4, device=device, tokenizer=tokenizer
                )
                hb = (
                    _score_heldout_bpb(model, tokenizer, heldout_jsonl, device, max_docs=max_bpb_docs)
                    if (heldout_jsonl is not None and heldout_jsonl.is_file())
                    else None
                )
                trajectory.append(
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "train_ce": round(step_loss, 6),
                        "val_shard_bpb": val_stats["val_shard_bpb"],
                        "val_shard_ce_nats": val_stats["val_shard_ce_nats"],
                        "heldout_bpb": hb["bpb"] if hb is not None else None,
                    }
                )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
        retrieval = measure_long_range_retrieval_probe(
            model, tokenizer, filler_texts=filler_texts, device=device, target_distance=needle_distance
        )
        final_point = trajectory[-1]
        final_bpb = final_point["heldout_bpb"] if final_point["heldout_bpb"] is not None else final_point["val_shard_bpb"]
        return {
            "arm": arm_name,
            "seed": int(seed),
            "status": "MEASURED",
            "steps": total_steps,
            "tokens_seen": tokens_seen,
            "wall_seconds": round(elapsed, 2),
            "tokens_per_sec": round(tokens_seen / max(elapsed, 1e-6), 2),
            "peak_vram_mb": peak_mb,
            "final_bpb": float(final_bpb),
            "trajectory": trajectory,
            "long_range_retrieval": retrieval,
        }
    finally:
        train_loader.close()
        val_loader.close()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate_a1_decision(
    gqa_runs: Sequence[dict[str, Any]],
    hybrid_runs: Sequence[dict[str, Any]],
    scaling_gqa: Sequence[dict[str, Any]],
    scaling_hybrid: Sequence[dict[str, Any]],
    *,
    tokens_per_arm: int,
) -> dict[str, Any]:
    """Apply the pre-registered A1 decision rule comparing seed spread vs BPB delta and 32k KV savings."""
    gqa_bpbs = [float(r["final_bpb"]) for r in gqa_runs]
    hyb_bpbs = [float(r["final_bpb"]) for r in hybrid_runs]
    gqa_mean = sum(gqa_bpbs) / len(gqa_bpbs)
    hyb_mean = sum(hyb_bpbs) / len(hyb_bpbs)
    gqa_spread = max(gqa_bpbs) - min(gqa_bpbs)
    hyb_spread = max(hyb_bpbs) - min(hyb_bpbs)
    seed_spread = max(gqa_spread, hyb_spread)
    bpb_advantage = gqa_mean - hyb_mean  # positive = hybrid has lower bpb

    kv_32k_gqa = next((row for row in scaling_gqa if row.get("seq_len") == 32768 and row.get("status") == "ok"), None)
    kv_32k_hyb = next((row for row in scaling_hybrid if row.get("seq_len") == 32768 and row.get("status") == "ok"), None)
    cache_savings_32k_mb = (
        round(float(kv_32k_gqa["theoretical_cache_mb"]) - float(kv_32k_hyb["theoretical_cache_mb"]), 3)
        if (kv_32k_gqa and kv_32k_hyb)
        else None
    )

    is_full_gate = int(tokens_per_arm) >= 300_000_000 and len(gqa_runs) >= 2 and len(hybrid_runs) >= 2
    if not is_full_gate:
        verdict = "PROVISIONAL_PILOT_ONLY_KEEP_DENSE_GQA"
        rationale = (
            f"Run used {tokens_per_arm:,} tokens/arm (< 300M full Gate-1 threshold); dense GQA remains default until 300M x 2 seeds completes."
        )
    elif bpb_advantage > seed_spread:
        verdict = "ADOPT_HYBRID_BY_QUALITY"
        rationale = f"Hybrid bpb advantage ({bpb_advantage:.5f}) exceeds max seed spread ({seed_spread:.5f})."
    elif abs(bpb_advantage) <= seed_spread and (cache_savings_32k_mb or 0.0) > 0.0:
        verdict = "TIE_WITH_32K_MEMORY_WIN"
        rationale = (
            f"Quality tied within seed spread (|delta|={abs(bpb_advantage):.5f} <= {seed_spread:.5f}); "
            f"hybrid saves {cache_savings_32k_mb} MB KV+state cache at 32k."
        )
    else:
        verdict = "KEEP_DENSE_GQA"
        rationale = f"Hybrid did not beat dense GQA beyond seed spread ({bpb_advantage:.5f} <= {seed_spread:.5f})."

    return {
        "verdict": verdict,
        "full_gate_1_met": is_full_gate,
        "tokens_per_arm": int(tokens_per_arm),
        "gqa_mean_bpb": round(gqa_mean, 6),
        "hybrid_mean_bpb": round(hyb_mean, 6),
        "bpb_advantage_hybrid_over_gqa": round(bpb_advantage, 6),
        "gqa_seed_spread": round(gqa_spread, 6),
        "hybrid_seed_spread": round(hyb_spread, 6),
        "max_seed_spread": round(seed_spread, 6),
        "cache_savings_at_32k_mb": cache_savings_32k_mb,
        "rationale": rationale,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--heldout-jsonl", type=Path, default=DEFAULT_HELDOUT_JSONL)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 2027])
    parser.add_argument("--tokens-per-arm", type=int, default=300_000_000)
    parser.add_argument("--pilot-tokens", type=int, default=None, help="Override --tokens-per-arm (e.g., 5_000_000 for Wave 2 pilot)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--muon-lr", type=float, default=2e-3)
    parser.add_argument("--adam-lr", type=float, default=6e-4)
    parser.add_argument("--eval-points", type=int, default=4)
    parser.add_argument("--max-bpb-docs", type=int, default=200)
    parser.add_argument("--scaling-lengths", type=int, nargs="+", default=[2048, 8192, 16384, 32768])
    parser.add_argument("--needle-distance", type=int, default=8400)
    parser.add_argument("--tiny-smoke", action="store_true", help="Use tiny matched configs (CPU unit smoke verification only)")
    parser.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    from transformers import PreTrainedTokenizerFast

    dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {dev} while CUDA is unavailable")

    tok = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    manifest = verify_manifest(args.data_dir, tokenizer_dir=args.tokenizer_dir, use_cache=False)
    train_shards = [args.data_dir / info["filename"] for info in manifest_train_shards(manifest)]
    val_shard = args.data_dir / manifest["shards"]["val"]["filename"]

    max_pos = 512 if args.tiny_smoke else max(32768, max(args.scaling_lengths), args.seq_len)
    cfg_gqa, cfg_hyb, match_meta = build_matched_a1_configs(
        vocab_size=len(tok),
        bos_token_id=int(tok.bos_token_id if tok.bos_token_id is not None else 1),
        eos_token_id=int(tok.eos_token_id if tok.eos_token_id is not None else 2),
        pad_token_id=int(tok.pad_token_id if tok.pad_token_id is not None else 0),
        max_position_embeddings=max_pos,
        tiny_smoke=bool(args.tiny_smoke),
    )

    eff_tokens = int(args.pilot_tokens if args.pilot_tokens is not None else args.tokens_per_arm)
    gqa_runs: list[dict[str, Any]] = []
    hyb_runs: list[dict[str, Any]] = []
    for seed in args.seeds:
        gqa_runs.append(
            train_single_arm_seed(
                arm_name="arm1_gqa",
                cfg=cfg_gqa,
                seed=int(seed),
                train_shards=train_shards,
                val_shard=val_shard,
                heldout_jsonl=args.heldout_jsonl,
                tokenizer=tok,
                device=dev,
                tokens_per_arm=eff_tokens,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                muon_lr=args.muon_lr,
                adam_lr=args.adam_lr,
                eval_points=args.eval_points,
                max_bpb_docs=args.max_bpb_docs,
                needle_distance=args.needle_distance,
            )
        )
        hyb_runs.append(
            train_single_arm_seed(
                arm_name="arm2_hybrid",
                cfg=cfg_hyb,
                seed=int(seed),
                train_shards=train_shards,
                val_shard=val_shard,
                heldout_jsonl=args.heldout_jsonl,
                tokenizer=tok,
                device=dev,
                tokens_per_arm=eff_tokens,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                muon_lr=args.muon_lr,
                adam_lr=args.adam_lr,
                eval_points=args.eval_points,
                max_bpb_docs=args.max_bpb_docs,
                needle_distance=args.needle_distance,
            )
        )

    scaling_lengths = [64, 128] if args.tiny_smoke else args.scaling_lengths
    scaling_gqa = benchmark_prefill_and_memory(cfg_gqa, lengths=scaling_lengths, device=dev, warmup=1 if args.tiny_smoke else 2, iters=3 if args.tiny_smoke else 5)
    scaling_hyb = benchmark_prefill_and_memory(cfg_hyb, lengths=scaling_lengths, device=dev, warmup=1 if args.tiny_smoke else 2, iters=3 if args.tiny_smoke else 5)

    decision = evaluate_a1_decision(gqa_runs, hyb_runs, scaling_gqa, scaling_hyb, tokens_per_arm=eff_tokens)
    receipt = {
        "schema": "orrery-zero-a1-matched-ablation-v1",
        "device": str(dev),
        "tokenizer_dir": str(args.tokenizer_dir),
        "data_dir": str(args.data_dir),
        "tokens_per_arm": eff_tokens,
        "seeds": [int(s) for s in args.seeds],
        "optimizer": {"type": "HybridMuonAdamW", "muon_lr": args.muon_lr, "adam_lr": args.adam_lr, "schedule": "wsd"},
        "match_meta": match_meta,
        "arms": {"arm1_gqa": gqa_runs, "arm2_hybrid": hyb_runs},
        "context_scaling": {"arm1_gqa": scaling_gqa, "arm2_hybrid": scaling_hyb},
        "decision": decision,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt = portable_value(receipt, WORK_ROOT)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    main()
