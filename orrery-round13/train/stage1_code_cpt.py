"""Stage-1 Code Continual Pretraining (80% CPT + 20% SFT replay) on RTX 5070 Ti with HybridMuonAdamW."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)

import numpy as np
import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
WORK = R13.parent
REPO = WORK / "publish-orrery" / "repository"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend  # noqa: E402
from orrery.muon import HybridMuonAdamW  # noqa: E402
from orrery.posttrain_code import configure_chat_tokenizer, encode_conversation, encode_pair  # noqa: E402

SIDECAR_FILES = ("configuration_orrery.py", "modeling_orrery.py", "delta_core.py")


def save_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sft_replay_pool(jsonl_path: Path, tok, max_item_len: int = 1024, limit: int = 4500) -> list[dict]:
    rows_raw = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows_raw.append(json.loads(line))
    encoded: list[dict] = []
    for r in rows_raw:
        if len(encoded) >= limit:
            break
        fmt = r.get("target_format", "tool")
        is_tool = fmt == "tool"
        try:
            if "messages" in r:
                item = encode_conversation(tok, r["messages"], r["response"], max_item_len, tool_mode=is_tool)
            else:
                item = encode_pair(tok, r["prompt"], r["response"], max_item_len, tool_mode=is_tool)
        except Exception:
            item = None
        if item is not None:
            encoded.append({"input_ids": item["input_ids"], "labels": item["labels"]})
    return encoded


def sample_packed_sft_seq(pool: list[dict], rng: random.Random, seq_len: int, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids: list[int] = []
    lbls: list[int] = []
    while len(ids) < seq_len - 16:
        item = rng.choice(pool)
        it_ids = item["input_ids"]
        it_lbls = item["labels"]
        if len(ids) + len(it_ids) > seq_len:
            if not ids:
                ids.extend(it_ids[:seq_len])
                lbls.extend(it_lbls[:seq_len])
            break
        ids.extend(it_ids)
        lbls.extend(it_lbls)
    if len(ids) < seq_len:
        pad_n = seq_len - len(ids)
        ids.extend([pad_id] * pad_n)
        lbls.extend([-100] * pad_n)
    return (
        torch.tensor([ids], dtype=torch.long),
        torch.tensor([lbls], dtype=torch.long),
    )


@torch.no_grad()
def evaluate_cpt_and_sft(
    model: OrreryForCausalLM,
    val_arr: np.ndarray,
    val_offsets: list[int],
    sft_dev: list[dict],
    seq_len: int,
    device: torch.device,
) -> dict:
    was_train = model.training
    model.eval()
    cpt_nll_sum = 0.0
    cpt_tok_sum = 0
    sft_nll_sum = 0.0
    sft_tok_sum = 0
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for off in val_offsets:
            chunk = torch.from_numpy(val_arr[off : off + seq_len].astype(np.int64)).unsqueeze(0).to(device)
            out = model(input_ids=chunk, labels=chunk, use_cache=False, return_dict=True)
            n_t = seq_len - 1
            cpt_nll_sum += float(out.loss.item()) * n_t
            cpt_tok_sum += n_t
        for r in sft_dev[:64]:
            ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([r["labels"]], dtype=torch.long, device=device)
            n_sup = int((lbl[:, 1:] != -100).sum().item())
            if n_sup == 0:
                continue
            out = model(input_ids=ids, labels=lbl, use_cache=False, return_dict=True)
            sft_nll_sum += float(out.loss.item()) * n_sup
            sft_tok_sum += n_sup
    model.train(was_train)
    cpt_ce = cpt_nll_sum / max(1, cpt_tok_sum)
    sft_ce = sft_nll_sum / max(1, sft_tok_sum)
    return {
        "cpt_val_ce": round(cpt_ce, 5),
        "cpt_val_ppl": round(math.exp(min(20.0, cpt_ce)), 3),
        "sft_dev_ce": round(sft_ce, 5),
        "cpt_val_tokens": cpt_tok_sum,
        "sft_dev_tokens": sft_tok_sum,
    }


def save_clean_checkpoint(model: OrreryForCausalLM, tok, src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst_dir, safe_serialization=True)
    tok.save_pretrained(dst_dir)
    for fname in ("chat_template.jinja", "generation_config.json", "LICENSE"):
        sf = src_dir / fname
        if sf.is_file():
            shutil.copy2(sf, dst_dir / fname)
    for fname in SIDECAR_FILES:
        shutil.copy2(REPO / "orrery" / fname, dst_dir / fname)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=Path, default=WORK / "orrery-round12/rtx/selected-1b")
    ap.add_argument("--cpt-dir", type=Path, default=R13 / "data/cpt_mix")
    ap.add_argument("--sft-dir", type=Path, default=R13 / "data/sft_mix")
    ap.add_argument("--out-dir", type=Path, default=R13 / "checkpoints/stage1-cpt-1b")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--muon-lr", type=float, default=1.5e-4)
    ap.add_argument("--adam-lr", type=float, default=5.0e-5)
    ap.add_argument("--sft-prob", type=float, default=0.20)
    ap.add_argument("--max-minutes", type=float, default=28.0)
    ap.add_argument("--seed", type=int, default=1301)
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda")
    tok = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(args.base_model, local_files_only=True),
        True,
    )
    pad_id = int(tok.pad_token_id)

    train_arr = np.memmap(args.cpt_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.cpt_dir / "val.bin", dtype=np.uint16, mode="r")
    n_train_toks = int(train_arr.size)
    n_val_toks = int(val_arr.size)
    max_start = n_train_toks - args.seq_len - 1
    assert max_start > 1024

    val_stride = max(args.seq_len, (n_val_toks - args.seq_len - 1) // 48)
    val_offsets = [i * val_stride for i in range(48) if i * val_stride + args.seq_len < n_val_toks]

    print("[Stage1-CPT] loading SFT replay pool & dev probe...", flush=True)
    sft_replay = load_sft_replay_pool(args.sft_dir / "train.jsonl", tok, max_item_len=1024, limit=4500)
    sft_dev = load_sft_replay_pool(args.sft_dir / "dev.jsonl", tok, max_item_len=1024, limit=128)
    print(f"[Stage1-CPT] CPT train={n_train_toks:,}, val={n_val_toks:,} ({len(val_offsets)} windows); SFT replay={len(sft_replay)}", flush=True)

    model = OrreryForCausalLM.from_pretrained(args.base_model, local_files_only=True, dtype=torch.float32).to(device)
    model.tie_weights()
    softcap = float(getattr(model.config, "logit_softcap", 0.0))
    assert abs(softcap - 30.0) < 1e-6, f"Expected logit_softcap=30.0, got {softcap}"
    model.config.use_chunked_ce = True
    model.config.chunked_ce_size = 512
    model.activation_checkpointing_enable()
    set_attention_backend(model, "cudnn")

    opt = HybridMuonAdamW.from_model(
        model,
        adam_lr=args.adam_lr,
        muon_lr=args.muon_lr,
        weight_decay=0.02,
        batched_ns=False,
    )
    base_lrs = [float(g["lr"]) for g in opt.param_groups]
    clip_params = [p for p in model.parameters() if p.requires_grad]

    baseline_eval = evaluate_cpt_and_sft(model, val_arr, val_offsets, sft_dev, args.seq_len, device)
    torch.cuda.empty_cache()
    print(json.dumps({"stage": "baseline_eval", **baseline_eval}), flush=True)

    warmup = min(60, max(10, args.steps // 15))
    curve: list[dict] = []
    tokens_seen = 0
    cpt_micro_cnt = 0
    sft_micro_cnt = 0
    recent_loss: list[float] = []

    torch.cuda.reset_peak_memory_stats()
    stopped_reason = "completed_steps"
    last_step = 0

    for step in range(1, args.steps + 1):
        elapsed_min = (time.monotonic() - t0) / 60.0
        if elapsed_min >= args.max_minutes and step > 20:
            stopped_reason = f"wall_limit_{args.max_minutes}m"
            break

        if step <= warmup:
            lr_mult = step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * lr_mult

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if rng.random() < args.sft_prob and sft_replay:
                x, y = sample_packed_sft_seq(sft_replay, rng, args.seq_len, pad_id)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                sft_micro_cnt += 1
            else:
                off = rng.randrange(0, max_start)
                chunk = torch.from_numpy(train_arr[off : off + args.seq_len].astype(np.int64)).unsqueeze(0)
                x = chunk.to(device, non_blocking=True)
                y = x.clone()
                cpt_micro_cnt += 1
            tokens_seen += args.seq_len

            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = model(input_ids=x, labels=y, use_cache=False, return_dict=True)
                loss = out.loss / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(clip_params, 1.0, error_if_nonfinite=True))
        opt.step()
        opt.zero_grad(set_to_none=True)
        last_step = step
        recent_loss.append(step_loss)

        if step == 1 or step == 5 or step % 40 == 0 or step == args.steps:
            row = {
                "step": step,
                "lr_mult": round(lr_mult, 4),
                "loss": round(sum(recent_loss) / len(recent_loss), 4),
                "grad_norm": round(grad_norm, 3),
                "tokens_m": round(tokens_seen / 1e6, 2),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            recent_loss.clear()
            if step % 240 == 0:
                ev = evaluate_cpt_and_sft(model, val_arr, val_offsets, sft_dev, args.seq_len, device)
                torch.cuda.empty_cache()
                row.update(ev)
            curve.append(row)
            print(json.dumps(row), flush=True)

    opt.zero_grad(set_to_none=True)
    del opt
    torch.cuda.empty_cache()

    final_eval = evaluate_cpt_and_sft(model, val_arr, val_offsets, sft_dev, args.seq_len, device)
    print(json.dumps({"stage": "final_eval", **final_eval}), flush=True)

    save_clean_checkpoint(model, tok, args.base_model, args.out_dir)

    receipt = {
        "schema": "orrery-r13-stage1-cpt-receipt-v1",
        "base_model": str(args.base_model),
        "out_dir": str(args.out_dir),
        "steps_completed": last_step,
        "stopped_reason": stopped_reason,
        "tokens_seen": tokens_seen,
        "cpt_microbatches": cpt_micro_cnt,
        "sft_microbatches": sft_micro_cnt,
        "seq_len": args.seq_len,
        "grad_accum": args.grad_accum,
        "muon_lr": args.muon_lr,
        "adam_lr": args.adam_lr,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "baseline_eval": baseline_eval,
        "final_eval": final_eval,
        "curve": curve,
    }
    save_json(args.out_dir / "STAGE1-CPT-RECEIPT.json", receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
