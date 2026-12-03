"""Stage-2 Unified SFT (`Orrery-Delta-v2-1B`):
  1. Compare `stage1-cpt-1b` vs `stage1-cpt-1b + 0.25 * rx_r13_lora` on dev (MBPP-dev WASI + SFT dev CE).
  2. Losslessly upgrade the winner (`0.0` step-0 logit diff) to `Orrery-Delta v2`.
  3. Train Rank-64 all-linear trunk LoRA + all 4 Delta pillars with SparseCpuAdam on CPU PKM,
     weighted CE (`8x` edit diff tokens), and counterfactual margin losses.
  4. Merge Rank-64 LoRA, verify 128/128 greedy parity, export `R13/checkpoints/stage2-delta-v2-1b`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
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
)

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save as st_save
from transformers import PreTrainedTokenizerFast
import transformers.modeling_utils as tmu

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
WORK = R13.parent
REPO = WORK / "publish-orrery" / "repository"
R12_DELTA = WORK / "orrery-round12/delta"  # just note
EVAL_DIR = Path(r"D:\CodexScratch\orrery-coder-20261201\eval")
F03_EVAL = EVAL_DIR / "foundation-03"
WASI_RUNTIME = EVAL_DIR / "wasm/runtime"
WASM_SITE = EVAL_DIR / "wasm/runtime-env/Lib/site-packages"

for p in (str(REPO), str(WASM_SITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orrery.delta_core import upgrade_model_to_orrery_delta  # noqa: E402
from orrery.eval_coder import source_from_completion  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM, _delta_aux_terms_from_chunk, set_attention_backend  # noqa: E402
from orrery.posttrain_code import collate_examples, configure_chat_tokenizer, encode_conversation, encode_pair  # noqa: E402
from orrery.release_hygiene import audit_release_json, scrub_release_files  # noqa: E402
from orrery.sparse_lowrank import LowRankDownProjection  # noqa: E402
from orrery.tool_protocol import parse_action, wire  # noqa: E402
from orrery.wasm_python_eval import WasmPythonJudge  # noqa: E402

TARGET_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SIDECAR_FILES = ("configuration_orrery.py", "modeling_orrery.py", "delta_core.py")


def save_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SparseCpuAdam:
    """Sparse row-only Adam for CPU 65k PKM value table."""

    def __init__(self, param: nn.Parameter, pkm_mod, lr: float = 4e-4, betas=(0.9, 0.95), eps: float = 1e-8):
        self.param = param
        self.pkm = pkm_mod
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.step_count = 0
        self.exp_avg = torch.zeros_like(param.data, device="cpu", dtype=torch.float32)
        self.exp_avg_sq = torch.zeros_like(param.data, device="cpu", dtype=torch.float32)

    def zero_grad(self) -> None:
        self.param.grad = None

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    @torch.no_grad()
    def step(self) -> int:
        grad = self.param.grad
        touched = self.pkm.pop_touched_slots()
        if grad is None or touched is None or touched.numel() == 0:
            return 0
        idx = touched.to(device="cpu", dtype=torch.long)
        g = grad.index_select(0, idx).float().clamp_(-1.0, 1.0)
        if not bool(torch.isfinite(g).all()):
            raise RuntimeError("Non-finite gradient in CPU PKM value_embed")
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        m = self.exp_avg.index_select(0, idx).mul_(b1).add_(g, alpha=1.0 - b1)
        v = self.exp_avg_sq.index_select(0, idx).mul_(b2).addcmul_(g, g, value=1.0 - b2)
        self.exp_avg.index_copy_(0, idx, m)
        self.exp_avg_sq.index_copy_(0, idx, v)
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        step_size = self.lr * math.sqrt(bc2) / bc1
        denom = (v / bc2).sqrt().add_(self.eps)
        delta = (-step_size) * (m / denom)
        upd = (self.param.data.index_select(0, idx).float() + delta).to(self.param.dtype)
        self.param.data.index_copy_(0, idx, upd)
        return int(idx.numel())


def _import_r12_weights_helper():
    import importlib.util
    spec = importlib.util.spec_from_file_location("r12_train_delta_helper", REPO / "orrery-round12/delta/train_delta_1b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encode_r13_sft(jsonl_path: Path, tok, max_length: int, r12_helper) -> list[dict]:
    tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    rows_out: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            fmt = row.get("target_format", "tool")
            is_tool = fmt == "tool"
            if is_tool:
                try:
                    act = parse_action(row["response"])
                    if act["tool"] == "edit" and act["args"].get("old") == act["args"].get("new"):
                        continue
                except Exception:
                    continue
            try:
                if "messages" in row:
                    item = encode_conversation(tok, row["messages"], row["response"], max_length, tool_mode=is_tool)
                else:
                    item = encode_pair(tok, row["prompt"], row["response"], max_length, tool_mode=is_tool)
            except Exception:
                continue
            if item is None:
                continue
            first = next(i for i, x in enumerate(item["labels"]) if x != -100)
            pos_target = item["input_ids"][first:]
            answer_len = max(1, len(pos_target) - len(tail))
            stage = str(row.get("stage", row.get("category", "unknown")))
            try:
                weights, div_indices = r12_helper.compute_token_weights_and_div(
                    row["response"], stage, fmt, tok, answer_len, len(tail)
                )
            except Exception:
                weights = [1.0] * len(pos_target)
                div_indices = []
            negs = []
            try:
                negs = r12_helper.build_hard_negatives(row, pos_target, tail, tok)
            except Exception:
                negs = []
            # Ensure Turn-0 TOOL_SYSTEM:read also has extra weight on {"tool":"read"
            if stage in ("mt_read", "mt_read_doc") and fmt == "tool":
                for wi in range(min(8, len(weights))):
                    weights[wi] = max(weights[wi], 2.0)

            cat = str(row.get("category", ""))
            wasi_ok = bool(row.get("wasi_verified") or cat.startswith(("mt_", "wrong_", "missing_", "inverted_", "comprehension_", "off_by_", "slice_", "regex_", "working_")))
            rows_out.append({
                "id": row.get("id", ""),
                "category": cat,
                "stage": stage,
                "target_format": fmt,
                "input_ids": item["input_ids"],
                "labels": item["labels"],
                "answer_start": first,
                "target_tokens": len(pos_target),
                "weights": weights,
                "div_indices": div_indices,
                "negatives": negs,
                "wasi_verified": wasi_ok,
                "raw_row": row,
            })
    return rows_out


@torch.no_grad()
def eval_mbpp_dev_and_sft(model, tok, mbpp_tasks: list[dict], dev_items: list[dict], device: torch.device, max_tasks: int = 24) -> dict:
    was_train = model.training
    model.eval()
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    cap = float(getattr(model.config, "logit_softcap", 30.0))

    # 1. Pure CE on dev subset (synth, mt, se)
    ce_by_bucket: dict[str, list[float]] = defaultdict(list)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for r in dev_items[:120]:
            ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            first = int(r["answer_start"])
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, first - 1 : -1]
            logits = F.linear(h, model.lm_head.weight).float()
            if cap > 0:
                logits = cap * torch.tanh(logits / cap)
            nll = float(F.cross_entropy(logits, ids[0, first:]).item())
            cat = r["category"]
            b = "synth" if cat == "python_synthesis" else ("mt" if cat.startswith("mt_") else ("qa" if cat.startswith("qa_") else "se"))
            ce_by_bucket[b].append(nll)

    # 2. MBPP-dev WASI pass rate (greedy, unassisted)
    passed = 0
    leaks = 0
    judge = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=2048)
    try:
        for t in mbpp_tasks[:max_tasks]:
            prefix = tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], tokenize=True, add_generation_prompt=True, return_dict=False)
            ids = torch.tensor([prefix], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=384,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=stop,
                    pad_token_id=tok.pad_token_id,
                )
            txt = tok.decode(out[0, len(prefix) :].tolist(), skip_special_tokens=True).strip()
            if '{"tool"' in txt or '"tool":' in txt:
                leaks += 1
            try:
                src = source_from_completion(txt)
                imp = "\n".join(t.get("test_imports") or [])
                full_src = (imp + "\n" + src).strip() if imp else src
                res = judge.check(full_src, t["tests"])
                if res.get("passed") is True:
                    passed += 1
            except Exception:
                pass
    finally:
        judge.close()

    # 3. Quick Multi-turn Turn-0 read check + Single-edit exact-match check on dev_items
    mt_read_ok = 0
    mt_read_tot = 0
    se_edit_ok = 0
    se_edit_tot = 0
    mt_read_rows = [r for r in dev_items if r["stage"] in ("mt_read", "mt_read_doc")][:12]
    se_edit_rows = [r for r in dev_items if r["stage"] in ("single_edit", "mt_edit1")][:12]
    for lst, is_read in ((mt_read_rows, True), (se_edit_rows, False)):
        for r in lst:
            raw = r["raw_row"]
            prefix = tok.apply_chat_template(raw["messages"], tokenize=True, add_generation_prompt=True, return_dict=False)
            ids = torch.tensor([prefix], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=160,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=stop,
                    pad_token_id=tok.pad_token_id,
                )
            txt = tok.decode(out[0, len(prefix) :].tolist(), skip_special_tokens=True).strip()
            if is_read:
                mt_read_tot += 1
                try:
                    act = parse_action(txt)
                    if act["tool"] == "read":
                        mt_read_ok += 1
                except Exception:
                    pass
            else:
                se_edit_tot += 1
                try:
                    act = parse_action(txt)
                    if act["tool"] == "edit" and act["args"].get("old") != act["args"].get("new") and act["args"].get("old") == raw.get("old_line"):
                        se_edit_ok += 1
                except Exception:
                    pass

    model.train(was_train)
    mean_ce = {k: round(sum(v) / len(v), 4) for k, v in ce_by_bucket.items() if v}
    avg_ce = round(sum(sum(v) for v in ce_by_bucket.values()) / max(1, sum(len(v) for v in ce_by_bucket.values())), 4)
    return {
        "mbpp_dev_passed": passed,
        "mbpp_dev_total": min(max_tasks, len(mbpp_tasks)),
        "mbpp_dev_leaks": leaks,
        "mt_read_ok": mt_read_ok,
        "mt_read_total": mt_read_tot,
        "se_old_changed_ok": se_edit_ok,
        "se_old_changed_total": se_edit_tot,
        "sft_dev_ce_avg": avg_ce,
        "sft_dev_ce_buckets": mean_ce,
    }


def apply_rx_lora_in_memory(model: OrreryForCausalLM, lora_sd: dict[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    """Return original weights map after applying scaled LoRA delta weights in-place."""
    backup: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and name.startswith("model.trunk."):
                ka = f"{name}.lora_A"
                kb = f"{name}.lora_B"
                if ka in lora_sd and kb in lora_sd:
                    backup[name] = mod.weight.detach().clone()
                    la = lora_sd[ka].to(device=mod.weight.device, dtype=mod.weight.dtype)
                    lb = lora_sd[kb].to(device=mod.weight.device, dtype=mod.weight.dtype)
                    mod.weight.add_(alpha * (lb @ la))
    return backup


def save_clean_delta_checkpoint(model, tok, src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    net_cpu = model.to("cpu")
    net_cpu.tie_weights()

    orig_save = tmu.safe_save_file

    def _fast_save(tensors, filename, metadata=None):
        blob = st_save({k: v.contiguous() for k, v in tensors.items()}, metadata=metadata)
        tmp_f = f"{filename}.tmp"
        with open(tmp_f, "wb") as handle:
            handle.write(blob)
        os.replace(tmp_f, filename)

    tmu.safe_save_file = _fast_save
    try:
        net_cpu.save_pretrained(dst_dir, safe_serialization=True, max_shard_size="200MB")
    finally:
        tmu.safe_save_file = orig_save
    tok.save_pretrained(dst_dir)
    for fname in ("generation_config.json", "chat_template.jinja", "LICENSE"):
        sf = src_dir / fname
        if sf.is_file():
            shutil.copy2(sf, dst_dir / fname)
    for fname in SIDECAR_FILES:
        shutil.copy2(REPO / "orrery" / fname, dst_dir / fname)
    scrub_release_files(dst_dir)
    problems = audit_release_json(dst_dir)
    if problems:
        raise ValueError(f"Release hygiene problems: {problems}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-dir", type=Path, default=R13 / "checkpoints/stage1-cpt-1b")
    ap.add_argument("--rx-lora", type=Path, default=R13 / "node1/rx_r13_lora.safetensors")
    ap.add_argument("--sft-dir", type=Path, default=R13 / "data/sft_mix")
    ap.add_argument("--out-dir", type=Path, default=R13 / "checkpoints/stage2-delta-v2-1b")
    ap.add_argument("--work-dir", type=Path, default=R13 / "train/stage2_run")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--delta-lr", type=float, default=2.2e-4)
    ap.add_argument("--pkm-lr", type=float, default=3.5e-4)
    ap.add_argument("--max-length", type=int, default=1792)
    ap.add_argument("--eval-every", type=int, default=320)
    ap.add_argument("--max-minutes", type=float, default=31.0)
    ap.add_argument("--seed", type=int, default=1302)
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda")
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.stage1_dir, local_files_only=True), True)
    r12_helper = _import_r12_weights_helper()

    mbpp_dev = json.loads((F03_EVAL / "mbpp/development/suite.json").read_text(encoding="utf-8"))["tasks"]
    print("[Stage2] encoding R13 train & dev datasets...", flush=True)
    train_items = encode_r13_sft(args.sft_dir / "train.jsonl", tok, args.max_length, r12_helper)
    dev_items = encode_r13_sft(args.sft_dir / "dev.jsonl", tok, args.max_length, r12_helper)
    print(f"[Stage2] encoded train={len(train_items)}, dev={len(dev_items)}", flush=True)

    # Bucketed samplers
    b_synth = [r for r in train_items if r["category"] == "python_synthesis"]
    b_mt_read = [r for r in train_items if r["stage"] in ("mt_read", "mt_read_doc")]
    b_mt_other = [r for r in train_items if r["category"].startswith("mt_") and r["stage"] not in ("mt_read", "mt_read_doc")]
    b_se = [r for r in train_items if r["stage"] in ("single_edit", "single_final")]
    b_qa = [r for r in train_items if r["category"].startswith("qa_")]
    b_other = [r for r in train_items if r["category"].startswith(("multilang_", "assisted_", "plain_", "curious_"))]

    # Step 4.1: Evaluate Stage-1 CPT vs +0.25 * rx_r13_lora
    base_model = OrreryForCausalLM.from_pretrained(args.stage1_dir, local_files_only=True, dtype=torch.float32).to(device)
    base_model.tie_weights()
    set_attention_backend(base_model, "cudnn")

    eval_pure = eval_mbpp_dev_and_sft(base_model, tok, mbpp_dev, dev_items, device)
    selected_variant = "stage1_pure"
    selected_eval = eval_pure
    eval_rx_merge = None
    if args.rx_lora.is_file():
        lora_sd = load_file(str(args.rx_lora), device="cpu")
        backup = apply_rx_lora_in_memory(base_model, lora_sd, alpha=0.25)
        eval_rx_merge = eval_mbpp_dev_and_sft(base_model, tok, mbpp_dev, dev_items, device)
        key_pure = (eval_pure["mbpp_dev_passed"], eval_pure["mt_read_ok"] + eval_pure["se_old_changed_ok"], -eval_pure["sft_dev_ce_avg"])
        key_merge = (eval_rx_merge["mbpp_dev_passed"], eval_rx_merge["mt_read_ok"] + eval_rx_merge["se_old_changed_ok"], -eval_rx_merge["sft_dev_ce_avg"])
        if key_merge > key_pure:
            selected_variant = "stage1_plus_0.25_rx_lora"
            selected_eval = eval_rx_merge
        else:
            with torch.no_grad():
                for n, mod in base_model.named_modules():
                    if n in backup:
                        mod.weight.copy_(backup[n])
        del lora_sd, backup
        gc.collect()
    print(json.dumps({"selection_variant": selected_variant, "pure": eval_pure, "rx_merge": eval_rx_merge}), flush=True)

    # Capture base logits & greedy outputs for exact 0.0 step-0 parity verification
    probe_prompts = [
        tok.apply_chat_template([{"role": "user", "content": "def add(a, b): return a + b"}], tokenize=True, add_generation_prompt=True, return_dict=False),
        tok.apply_chat_template([{"role": "user", "content": "Inspect solution.py and fix bug."}], tokenize=True, add_generation_prompt=True, return_dict=False),
    ]
    base_model.eval()
    with torch.no_grad():
        ref_logits = [base_model(input_ids=torch.tensor([p], device=device), use_cache=False).logits.cpu() for p in probe_prompts]
        p0 = torch.tensor([probe_prompts[0]], device=device)
        ref_gen = base_model.generate(input_ids=p0, max_new_tokens=24, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id).cpu()

    base_cpu = base_model.to("cpu")
    del base_model
    torch.cuda.empty_cache()

    net = upgrade_model_to_orrery_delta(
        base_cpu,
        use_adaptive_loop=True,
        adaptive_loop_range=(6, 14),
        adaptive_max_passes=2,
        adaptive_msg_rank=64,
        adaptive_threshold=0.5,
        use_delta_head=True,
        delta_rank=64,
        delta_suppress_context_repeats=False,
        use_pkm_memory=True,
        pkm_subkeys=256,
        pkm_top_k=8,
        pkm_dim=128,
        pkm_device="cpu",
        use_mental_compiler=True,
        mental_compiler_hidden_dim=256,
        mc_min_margin=0.03,
        mc_uncertainty_threshold=1.01,
    )
    del base_cpu
    net = net.to(device)
    net.tie_weights()
    set_attention_backend(net, "cudnn")
    net.eval()

    step0_diff = 0.0
    with torch.no_grad():
        for p_ids, r_log in zip(probe_prompts, ref_logits):
            ld = net(input_ids=torch.tensor([p_ids], device=device), use_cache=False).logits.cpu()
            step0_diff = max(step0_diff, float((r_log - ld).abs().max().item()))
        p0 = torch.tensor([probe_prompts[0]], device=device)
        gd = net.generate(input_ids=p0, max_new_tokens=24, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id).cpu()
    step0_matches = int((ref_gen[0, len(probe_prompts[0]) :] == gd[0, len(probe_prompts[0]) :]).sum().item())
    if step0_diff != 0.0 or step0_matches != 24:
        raise RuntimeError(f"Step-0 Delta-v2 parity failed: diff={step0_diff}, matches={step0_matches}/24")
    print(json.dumps({"step0_parity": {"max_logit_diff": step0_diff, "greedy_matches": f"{step0_matches}/24"}}), flush=True)
    del ref_logits, ref_gen
    torch.cuda.empty_cache()

    # Freeze base & wrap 140 Rank-64 LoRA projections + unfreeze 4 Delta pillars
    net.requires_grad_(False)
    wrapped = 0
    for name, layer in list(net.named_modules()):
        if name.startswith("model.trunk.") and name.rsplit(".", 1)[-1] in TARGET_PROJECTIONS and isinstance(layer, nn.Linear):
            owner, leaf = name.rsplit(".", 1)
            setattr(net.get_submodule(owner), leaf, LowRankDownProjection(layer, args.rank))
            wrapped += 1
    assert wrapped == 140, f"Expected 140 wrapped layers, got {wrapped}"

    lora_params: list[nn.Parameter] = []
    delta_gpu_params: list[nn.Parameter] = []
    pkm_cpu_params: list[nn.Parameter] = []
    for n, p in net.named_parameters():
        if n.endswith((".lora_A", ".lora_B")):
            p.requires_grad_(True)
            lora_params.append(p)
        elif any(k in n for k in ("adaptive_loop.", "delta_head.", "mental_compiler_head.", "model.pkm.")):
            p.requires_grad_(True)
            if p.device.type == "cpu":
                pkm_cpu_params.append(p)
            else:
                delta_gpu_params.append(p)

    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt_gpu = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.03},
            {"params": delta_gpu_params, "lr": args.delta_lr, "weight_decay": 0.01},
        ],
        fused=True,
    )
    opt_pkm = SparseCpuAdam(pkm_cpu_params[0], net.model.pkm, lr=args.pkm_lr) if len(pkm_cpu_params) == 1 else None
    other_cpu = pkm_cpu_params[1:] if len(pkm_cpu_params) > 1 else []

    def compute_mb_loss(rows: list[dict]):
        batch = collate_examples(rows, tok.pad_token_id, device, causal_right_padding=True)
        cap = float(net.config.logit_softcap)
        ce_losses, marg_losses, surp_losses, copy_losses, mut_losses, mc_losses = [], [], [], [], [], []
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            m_out = net.model(input_ids=batch["input_ids"], attention_mask=None, use_cache=False, return_dict=True)
            hidden = m_out.last_hidden_state
            s_logits = m_out.surprise_logits
            mc_logits, _ = net.mental_compiler_head(hidden)
            lm_w = net.lm_head.weight
            h_norm, k_all, ids_all, kv_mask, _ = net.delta_head.prepare_copy_context(hidden, batch["input_ids"], use_cache=False)

            for i, row in enumerate(rows):
                first = int(row["answer_start"])
                end = len(row["input_ids"])
                w_t = torch.tensor(row["weights"], dtype=torch.float32, device=device)
                div_m = torch.zeros(end - first, dtype=torch.bool, device=device)
                for di in row["div_indices"]:
                    if 0 <= di < end - first:
                        div_m[di] = True
                has_div = row["stage"] in ("single_edit", "mt_edit1", "mt_edit2")

                k_i = k_all[i : i + 1, :end]
                ids_i = ids_all[i : i + 1, :end]
                kvm_i = kv_mask[i : i + 1, :end]

                w_nll = hidden.new_zeros((), dtype=torch.float32)
                s_sum = hidden.new_zeros((), dtype=torch.float32)
                c_sum = hidden.new_zeros((), dtype=torch.float32)
                c_cnt = hidden.new_zeros((), dtype=torch.float32)
                m_sum = hidden.new_zeros((), dtype=torch.float32)
                m_cnt = hidden.new_zeros((), dtype=torch.float32)

                for pos in range(0, end - first, 64):
                    p_end = min(pos + 64, end - first)
                    abs_s = first - 1 + pos
                    abs_e = first - 1 + p_end
                    q_abs = torch.arange(abs_s, abs_e, device=device, dtype=torch.long)
                    y_c = batch["input_ids"][i : i + 1, first + pos : first + p_end]
                    w_c = w_t[pos:p_end]
                    div_c = div_m[pos:p_end].unsqueeze(0) if has_div else None
                    s_c = s_logits[i : i + 1, abs_s:abs_e, 0]

                    def _chunk(hc, hnc, yc, wc, qac, kc, ic, mc, sc, dc):
                        logits_c, al_c, _, attn_c, _, vm_c = net.delta_head.forward_logits(
                            hc, hnc, lm_w, q_abs_positions=qac, k_all=kc, ids_all=ic, kv_mask=mc, softcap=cap
                        )
                        nll = F.cross_entropy(logits_c[0].float(), yc[0], reduction="none")
                        ws = (nll * wc).sum()
                        st = (nll.detach() / 3.0).clamp(0.0, 1.0)
                        if dc is not None:
                            st = torch.maximum(st, dc[0].to(torch.float32))
                        sb = F.binary_cross_entropy_with_logits(sc[0].float(), st, reduction="sum")
                        cs, cc, ms, mcnt = _delta_aux_terms_from_chunk(yc, al_c, attn_c, vm_c, ic, dc)
                        return ws, sb, cs, cc.detach(), ms, mcnt.detach()

                    ws, sb, cs, cc, ms, mcnt = checkpoint(
                        _chunk,
                        hidden[i : i + 1, abs_s:abs_e],
                        h_norm[i : i + 1, abs_s:abs_e],
                        y_c,
                        w_c,
                        q_abs,
                        k_i,
                        ids_i,
                        kvm_i,
                        s_c,
                        div_c,
                        use_reentrant=False,
                    )
                    w_nll = w_nll + ws
                    s_sum = s_sum + sb
                    c_sum = c_sum + cs
                    c_cnt = c_cnt + cc
                    m_sum = m_sum + ms
                    m_cnt = m_cnt + mcnt

                t_len = float(end - first)
                ce_losses.append(w_nll / t_len)
                surp_losses.append(s_sum / t_len)
                if float(c_cnt.item()) > 0.0:
                    copy_losses.append(c_sum / c_cnt.clamp(min=1.0))
                mut_losses.append(m_sum / m_cnt.clamp(min=1.0))

                mc_tgt = 1.0 if row["wasi_verified"] else 0.9
                mc_sl = mc_logits[i, first - 1 : end - 1, 0].float()
                mc_losses.append(F.binary_cross_entropy_with_logits(mc_sl, torch.full_like(mc_sl, mc_tgt), reduction="mean"))

                for nd in row["negatives"]:
                    d_pos = first + int(nd["first_d"]) - 1
                    q_d = torch.tensor([d_pos], device=device, dtype=torch.long)
                    tl, _, _, _, _, _ = net.delta_head.forward_logits(
                        hidden[i : i + 1, d_pos : d_pos + 1],
                        h_norm[i : i + 1, d_pos : d_pos + 1],
                        lm_w,
                        q_abs_positions=q_d,
                        k_all=k_i,
                        ids_all=ids_i,
                        kv_mask=kvm_i,
                        softcap=cap,
                    )
                    pl = tl[0, 0, [nd["good_tok"], nd["bad_tok"]]].float()
                    marg_losses.append(0.30 * F.relu(1.5 - (pl[0] - pl[1])))

        ce_m = torch.stack(ce_losses).mean()
        ma_m = torch.stack(marg_losses).mean() if marg_losses else ce_m.new_zeros(())
        su_m = torch.stack(surp_losses).mean()
        co_m = torch.stack(copy_losses).mean() if copy_losses else ce_m.new_zeros(())
        mu_m = torch.stack(mut_losses).mean()
        or_m = net.delta_head.subspace_orthogonality_loss()
        mc_m = torch.stack(mc_losses).mean()
        tot = ce_m + ma_m + 0.08 * su_m + 0.06 * co_m + 0.12 * mu_m + 0.01 * or_m + 0.10 * mc_m
        return tot, float(ce_m.detach()), float(ma_m.detach())

    def sample_batch() -> list[dict]:
        b = rng.choices(["synth", "mt_read", "mt_other", "se", "qa", "other"], weights=[34, 16, 16, 19, 10, 5])[0]
        pool = {"synth": b_synth, "mt_read": b_mt_read, "mt_other": b_mt_other, "se": b_se, "qa": b_qa, "other": b_other}[b]
        if not pool:
            pool = train_items
        rows = [rng.choice(pool), rng.choice(pool)]
        if sum(len(r["input_ids"]) for r in rows) > 2200:
            rows.pop()
        return rows

    args.work_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.work_dir / "best-trainable.safetensors"
    best_score = None
    best_eval = None
    curve = []
    recent_ce = []
    recent_ma = []
    torch.cuda.reset_peak_memory_stats()

    last_step = 0
    for step in range(1, args.steps + 1):
        if (time.monotonic() - t0) / 60.0 >= args.max_minutes - 2.0 and step > 64:
            break
        warmup = min(40, max(8, args.steps // 16))
        lr_mult = (step / warmup) if step <= warmup else (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        opt_gpu.param_groups[0]["lr"] = args.lr * lr_mult
        opt_gpu.param_groups[1]["lr"] = args.delta_lr * lr_mult
        if opt_pkm is not None:
            opt_pkm.set_lr(args.pkm_lr * lr_mult)

        net.train()
        opt_gpu.zero_grad(set_to_none=True)
        if opt_pkm is not None:
            opt_pkm.zero_grad()

        for _ in range(args.grad_accum):
            rows = sample_batch()
            loss, c_v, m_v = compute_mb_loss(rows)
            (loss / float(args.grad_accum)).backward()
            recent_ce.append(c_v)
            recent_ma.append(m_v)

        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params + delta_gpu_params, 1.0, error_if_nonfinite=True))
        opt_gpu.step()
        if opt_pkm is not None:
            opt_pkm.step()
        last_step = step

        if step == 1 or step % 40 == 0:
            print(json.dumps({
                "step": step,
                "ce": round(sum(recent_ce) / len(recent_ce), 4),
                "margin": round(sum(recent_ma) / len(recent_ma), 4),
                "grad_norm": round(gnorm, 3),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }), flush=True)
            recent_ce.clear()
            recent_ma.clear()

        if step % args.eval_every == 0 or step == args.steps or ((time.monotonic() - t0) / 60.0 >= args.max_minutes - 2.2):
            ev = eval_mbpp_dev_and_sft(net, tok, mbpp_dev, dev_items, device)
            sc = (ev["mbpp_dev_passed"] * 2 + ev["mt_read_ok"] + ev["se_old_changed_ok"], -ev["mbpp_dev_leaks"], -ev["sft_dev_ce_avg"])
            is_best = best_score is None or sc > best_score
            if is_best:
                best_score = sc
                best_eval = ev
                train_sd = {n: p.detach().cpu().contiguous() for n, p in net.named_parameters() if p.requires_grad}
                Path(str(best_path) + ".tmp").write_bytes(st_save(train_sd, metadata={"format": "pt"}))
                os.replace(str(best_path) + ".tmp", str(best_path))
            curve.append({"step": step, "is_best": is_best, **ev})
            print(json.dumps({"dev_eval": {"step": step, "is_best": is_best, **ev}}), flush=True)
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes - 2.2:
                break

    # Restore best trainable weights & verify 128/128 greedy parity across LoRA fold-in merge!
    if best_path.is_file():
        bsd = load_file(str(best_path), device="cpu")
        with torch.no_grad():
            for n, p in net.named_parameters():
                if n in bsd:
                    p.copy_(bsd[n].to(device=p.device, dtype=p.dtype))

    net.eval()
    parity_prompt = torch.tensor([tok.apply_chat_template([{"role": "user", "content": "Write `def sq(x):` returning x*x."}], tokenize=True, add_generation_prompt=True, return_dict=False)], device=device)
    with torch.no_grad():
        pre_merge_seq = net.generate(input_ids=parity_prompt, max_new_tokens=128, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id)

    with torch.no_grad():
        for name, mod in list(net.named_modules()):
            if isinstance(mod, LowRankDownProjection):
                owner, leaf = name.rsplit(".", 1)
                merged_w = mod.weight.data + (mod.lora_B.data.to(mod.weight.dtype) @ mod.lora_A.data.to(mod.weight.dtype)) * float(mod.scale)
                lin = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None), device=mod.weight.device, dtype=mod.weight.dtype)
                lin.weight.copy_(merged_w)
                if mod.bias is not None:
                    lin.bias.copy_(mod.bias.data)
                setattr(net.get_submodule(owner), leaf, lin)
    net.tie_weights()

    with torch.no_grad():
        post_merge_seq = net.generate(input_ids=parity_prompt, max_new_tokens=128, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id)
    merge_parity_tokens = int((pre_merge_seq[0, parity_prompt.shape[1] :] == post_merge_seq[0, parity_prompt.shape[1] :]).sum().item())
    if merge_parity_tokens != 128:
        raise RuntimeError(f"LoRA merge parity failed: {merge_parity_tokens}/128")

    final_dev = eval_mbpp_dev_and_sft(net, tok, mbpp_dev, dev_items, device)
    del opt_gpu, opt_pkm, lora_params, delta_gpu_params, pkm_cpu_params
    gc.collect()
    torch.cuda.empty_cache()

    save_clean_delta_checkpoint(net, tok, args.stage1_dir, args.out_dir)
    if best_path.is_file():
        best_path.unlink()

    receipt = {
        "schema": "orrery-r13-stage2-sft-receipt-v1",
        "stage1_selection": {"winner": selected_variant, "pure": eval_pure, "rx_merge": eval_rx_merge},
        "step0_parity": {"max_logit_diff": step0_diff, "greedy_matches": f"{step0_matches}/24"},
        "merge_parity_tokens": f"{merge_parity_tokens}/128",
        "steps_completed": last_step,
        "best_eval": best_eval,
        "final_dev": final_dev,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "curve": curve,
    }
    save_json(HERE / "STAGE2-SFT-RECEIPT.json", receipt)
    print(json.dumps({"stage2_done": True, "merge_parity": f"{merge_parity_tokens}/128", "final_dev": final_dev}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
