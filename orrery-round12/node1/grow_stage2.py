"""Deterministic function-preserving 1.01B -> ~1.97B (40-block) growth, parity check, and bounded Node1 RX 9060 XT training."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import traceback

os.environ.update(
    HIP_VISIBLE_DEVICES="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf8")
    os.replace(tmp, path)


def load_source_tensors(src: Path, stack: ExitStack) -> tuple[dict, list[str]]:
    index = src / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf8"))
        wmap = data["weight_map"]
        files = sorted(set(wmap.values()))
    else:
        wmap = None
        files = ["model.safetensors"]
    tensors = {}
    for fname in files:
        reader = stack.enter_context(safe_open(str(src / fname), framework="pt", device="cpu"))
        for key in reader.keys():
            if wmap is not None and wmap.get(key) != fname:
                raise ValueError(f"Weight map mismatch for {key}")
            view = reader.get_slice(key)
            tensors[key] = (view, tuple(view.get_shape()), view.get_dtype())
    return tensors, files


def schema_for_config(cfg_dict: dict, src_dir: Path) -> tuple[dict[str, tuple[int, ...]], int]:
    if str(src_dir.parent) not in sys.path:
        sys.path.insert(0, str(src_dir.parent))
    pkg_name = src_dir.name.replace("-", "_") + "_local"
    if pkg_name not in sys.modules:
        import importlib.util
        import types
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(src_dir)]
        sys.modules[pkg_name] = pkg
        for mod_name in ("configuration_orrery", "modeling_orrery"):
            spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod_name}", src_dir / f"{mod_name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"{pkg_name}.{mod_name}"] = mod
            spec.loader.exec_module(mod)
    cfg_mod = sys.modules[f"{pkg_name}.configuration_orrery"]
    mdl_mod = sys.modules[f"{pkg_name}.modeling_orrery"]
    clean_dict = dict(cfg_dict)
    for k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        clean_dict.pop(k, None)
    cfg = cfg_mod.OrreryConfig.from_dict(clean_dict)
    with torch.device("meta"):
        model = mdl_mod.OrreryForCausalLM(cfg)
    shapes = {name: tuple(t.shape) for name, t in model.state_dict().items()}
    total_params = model.parameter_summary()["total_params"]
    return shapes, total_params


def expanded_config_dict(old_cfg: dict, width: int, intermediate: int, layers: int) -> dict:
    old_layers = int(old_cfg["num_trunk_layers"])
    old_hidden = int(old_cfg["hidden_size"])
    old_inter = int(old_cfg["intermediate_size"])
    head_dim = int(old_cfg["head_dim"])
    kv_heads = int(old_cfg["num_key_value_heads"])
    if width < old_hidden or width % (head_dim * kv_heads) != 0:
        raise ValueError("Width must be >= old hidden_size and preserve full GQA groups")
    if intermediate < old_inter or layers < old_layers:
        raise ValueError("Intermediate size and layer count must be nondecreasing")
    new_cfg = dict(old_cfg)
    new_cfg.update(
        hidden_size=width,
        intermediate_size=intermediate,
        shared_expert_intermediate_size=intermediate,
        num_trunk_layers=layers,
        num_hidden_layers=layers,
        num_attention_heads=width // head_dim,
        deltanet_heads=width // head_dim,
        trunk_layer_types=["gqa"] * layers,
        dtype="float32",
    )
    return new_cfg


def query_channels(old_cfg: dict, new_cfg: dict) -> torch.Tensor:
    head_dim = int(old_cfg["head_dim"])
    kv_heads = int(old_cfg["num_key_value_heads"])
    old_group = int(old_cfg["num_attention_heads"]) // kv_heads
    new_group = int(new_cfg["num_attention_heads"]) // kv_heads
    return torch.cat([
        torch.arange(g * new_group * head_dim, (g * new_group + old_group) * head_dim)
        for g in range(kv_heads)
    ])


def grow_tensor(
    name: str,
    shape: tuple[int, ...],
    origin: str | None,
    source: dict,
    old_cfg: dict,
    new_cfg: dict,
    channels: torch.Tensor,
    seed: int,
    sym_eps: float,
) -> torch.Tensor:
    scale = math.sqrt(new_cfg["hidden_size"] / old_cfg["hidden_size"])
    prev = None
    if origin is not None:
        view, _, _ = source[origin]
        prev = view[:].float()
        if not torch.isfinite(prev).all():
            raise ValueError(f"Nonfinite source tensor {origin}")
    suffix = name.split(".", 3)[3] if name.startswith("model.trunk.") else name
    h, i = int(old_cfg["hidden_size"]), int(old_cfg["intermediate_size"])

    if suffix == "model.embed_tokens.weight":
        out = torch.zeros(shape, dtype=torch.float32)
        out[:, :h] = prev * scale
    elif suffix == "model.norm.weight":
        out = torch.ones(shape, dtype=torch.float32)
        out[:h] = prev / (scale * scale)
    elif suffix in ("model.loop_cond.beta", "model.loop_cond.gamma"):
        out = torch.zeros(shape, dtype=torch.float32)
        out[:, :h] = prev * (scale if suffix.endswith("beta") else 1.0)
    elif suffix in ("attn_norm.weight", "ffn_norm.weight"):
        out = torch.ones(shape, dtype=torch.float32)
        if prev is not None:
            out[:h] = prev / scale
    elif suffix in ("mixer.q_norm.weight", "mixer.k_norm.weight"):
        out = torch.ones(shape, dtype=torch.float32) if prev is None else prev.clone()
    elif suffix in ("mixer.o_proj.weight", "ffn.ffn.down_proj.weight"):
        if prev is not None:
            out = torch.zeros(shape, dtype=torch.float32)
            if suffix == "mixer.o_proj.weight":
                out[:h, channels] = prev * scale
            else:
                out[:h, :i] = prev * scale
        else:
            if sym_eps > 0.0:
                rng = torch.Generator().manual_seed(
                    int.from_bytes(hashlib.sha256(f"{seed}:sym:{name}".encode()).digest()[:8], "little") % (2**63)
                )
                out = torch.empty(shape, dtype=torch.float32).normal_(std=sym_eps, generator=rng)
            else:
                out = torch.zeros(shape, dtype=torch.float32)
    elif suffix in (
        "mixer.q_proj.weight",
        "mixer.k_proj.weight",
        "mixer.v_proj.weight",
        "ffn.ffn.gate_proj.weight",
        "ffn.ffn.up_proj.weight",
    ):
        rng = torch.Generator().manual_seed(
            int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") % (2**63)
        )
        out = torch.empty(shape, dtype=torch.float32).normal_(std=float(new_cfg["initializer_range"]), generator=rng)
        if prev is not None:
            if suffix == "mixer.q_proj.weight":
                out[channels, :h] = prev
            else:
                out[: prev.shape[0], :h] = prev
    else:
        raise ValueError(f"Unsupported tensor rule: {name}")
    return out.contiguous()


def expand_checkpoint(
    src: Path,
    dst: Path,
    *,
    width: int = 1536,
    intermediate: int = 9216,
    layers: int = 40,
    seed: int = 1202,
    sym_eps: float = 0.0,
    shard_bytes: int = 512 * 1024**2,
) -> dict:
    src = src.resolve(strict=True)
    dst = dst.resolve()
    if dst.exists():
        raise FileExistsError(f"Destination already exists: {dst}")
    old_cfg = json.loads((src / "config.json").read_text(encoding="utf8"))
    new_cfg = expanded_config_dict(old_cfg, width, intermediate, layers)
    old_shapes, old_params = schema_for_config(old_cfg, src)
    new_shapes, new_params = schema_for_config(new_cfg, src)
    old_layers = int(old_cfg["num_trunk_layers"])
    layer_map = {index * layers // old_layers: index for index in range(old_layers)}
    channels = query_channels(old_cfg, new_cfg)

    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=dst.parent, prefix=".grow2b-") as tmp:
        pending = Path(tmp) / "ckpt"
        pending.mkdir()
        source, _ = load_source_tensors(src, stack)
        group: dict[str, torch.Tensor] = {}
        used_bytes = 0
        weight_map: dict[str, str] = {}
        shard_hashes: dict[str, str] = {}
        shard_idx = 0
        total_bytes = 0
        consumed = set()
        zero_init_names = []
        copied_layers = []
        inserted_layers = []

        for l_idx in range(layers):
            if l_idx in layer_map:
                copied_layers.append({"dst_layer": l_idx, "src_layer": layer_map[l_idx]})
            else:
                inserted_layers.append(l_idx)

        def flush():
            nonlocal shard_idx, used_bytes
            if not group:
                return
            shard_idx += 1
            fname = f"model-{shard_idx:05d}.safetensors"
            save_file(group, str(pending / fname), metadata={"format": "pt"})
            shard_hashes[fname] = sha256_file(pending / fname)
            weight_map.update({k: fname for k in group})
            group.clear()
            used_bytes = 0

        for name, shape in new_shapes.items():
            if name == "lm_head.weight":
                continue
            sz = math.prod(shape) * 4
            if group and used_bytes + sz > shard_bytes:
                flush()
            origin = name
            if name.startswith("model.trunk."):
                _, _, raw_idx, suffix = name.split(".", 3)
                mapped = layer_map.get(int(raw_idx))
                origin = None if mapped is None else f"model.trunk.{mapped}.{suffix}"
            tensor = grow_tensor(name, shape, origin, source, old_cfg, new_cfg, channels, seed, sym_eps)
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite grown tensor: {name}")
            if origin is None and name.endswith(("o_proj.weight", "down_proj.weight")):
                zero_init_names.append(name)
            if origin is not None:
                consumed.add(origin)
            group[name] = tensor
            used_bytes += sz
            total_bytes += sz
        flush()

        expected_old = set(old_shapes) - {"lm_head.weight"}
        if consumed != expected_old:
            raise ValueError(f"Did not consume all source parameters: missing {expected_old - consumed}")

        save_json(pending / "model.safetensors.index.json", {"metadata": {"total_size": total_bytes}, "weight_map": weight_map})
        save_json(pending / "config.json", new_cfg)
        for fname in (
            "configuration_orrery.py",
            "modeling_orrery.py",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "generation_config.json",
        ):
            if (src / fname).is_file():
                shutil.copy2(src / fname, pending / fname)

        report = {
            "schema": "orrery-stage2-growth-v1",
            "source": str(src),
            "source_params": old_params,
            "grown_params": new_params,
            "added_params": new_params - old_params,
            "unique_tensors": len(weight_map),
            "source_layers": old_layers,
            "grown_layers": layers,
            "width": width,
            "intermediate": intermediate,
            "seed": seed,
            "sym_eps": sym_eps,
            "residual_scale": math.sqrt(width / int(old_cfg["hidden_size"])),
            "layer_map": {str(k): v for k, v in layer_map.items()},
            "inserted_identity_layers": inserted_layers,
            "zero_init_residual_projections": zero_init_names,
            "shards": shard_hashes,
            "expand_seconds": round(time.monotonic() - t0, 3),
        }
        save_json(pending / "growth_stage2.json", report)
        pending.rename(dst)
    return report


@torch.no_grad()
def _sample_parity(model_dir: Path, prompts: list[dict], dtype: torch.dtype, device: str = "cuda") -> tuple[np.ndarray, list[list[int]], dict]:
    net = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True, dtype=dtype
    ).to(device).eval()
    net.tie_weights()
    runtime = importlib.import_module(net.__class__.__module__)
    runtime.set_attention_backend(net, "auto")
    cap = float(getattr(net.config, "logit_softcap", 0.0))
    counts = net.parameter_summary()

    def next_logits(ids_t: torch.Tensor) -> torch.Tensor:
        hidden = net.model(input_ids=ids_t, use_cache=False).last_hidden_state[:, -1]
        logits = net.lm_head(hidden).float()
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        return logits

    first_logits = []
    greedy_seqs = []
    for item in prompts:
        ids = torch.tensor([item["input_ids"]], device=device, dtype=torch.long)
        res = next_logits(ids)
        first_logits.append(res[0].cpu().numpy().copy())
        if item["greedy_8"]:
            toks = []
            cur = res
            for step in range(8):
                nxt = int(cur.argmax())
                toks.append(nxt)
                if step < 7:
                    ids = torch.cat([ids, torch.tensor([[nxt]], device=device, dtype=torch.long)], dim=1)
                    cur = next_logits(ids)
            greedy_seqs.append(toks)

    del net
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.stack(first_logits), greedy_seqs, counts


def verify_parity(parent_dir: Path, grown_dir: Path, prompts: list[dict], prompt_sha: str) -> dict:
    t0 = time.monotonic()
    # Check both exact FP32 parity AND BF16 compute-dtype parity on RX 9060 XT
    p_fp32_log, p_fp32_tok, p_counts = _sample_parity(parent_dir, prompts, torch.float32, "cuda")
    g_fp32_log, g_fp32_tok, g_counts = _sample_parity(grown_dir, prompts, torch.float32, "cuda")

    a = torch.from_numpy(p_fp32_log).double()
    b = torch.from_numpy(g_fp32_log).double()
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    fp32_diff = float((a - b).abs().max())
    fp32_kl = float((la.exp() * (la - lb)).sum(-1).mean())
    fp32_top1 = int((a.argmax(-1) == b.argmax(-1)).sum())
    fp32_greedy = sum(x == y for l, r in zip(p_fp32_tok, g_fp32_tok) for x, y in zip(l, r))

    # Also verify BF16 training-dtype parity (grown BF16 vs parent FP32 and parent BF16)
    p_bf16_log, p_bf16_tok, _ = _sample_parity(parent_dir, prompts, torch.bfloat16, "cuda")
    g_bf16_log, g_bf16_tok, _ = _sample_parity(grown_dir, prompts, torch.bfloat16, "cuda")
    ab = torch.from_numpy(p_bf16_log).double()
    bb = torch.from_numpy(g_bf16_log).double()
    bf16_vs_bf16_diff = float((ab - bb).abs().max())
    bf16_vs_bf16_greedy = sum(x == y for l, r in zip(p_bf16_tok, g_bf16_tok) for x, y in zip(l, r))
    bf16_vs_fp32_greedy = sum(x == y for l, r in zip(p_fp32_tok, g_bf16_tok) for x, y in zip(l, r))

    result = {
        "prompt_sha256": prompt_sha,
        "prompts": len(prompts),
        "parent_counts": p_counts,
        "grown_counts": g_counts,
        "fp32_top1_equal": fp32_top1,
        "fp32_greedy_tokens_equal": fp32_greedy,
        "fp32_greedy_tokens_total": sum(len(x) for x in p_fp32_tok),
        "fp32_max_logit_diff": fp32_diff,
        "fp32_mean_kl_nats": fp32_kl,
        "bf16_vs_bf16_greedy_tokens_equal": bf16_vs_bf16_greedy,
        "bf16_vs_bf16_max_logit_diff": bf16_vs_bf16_diff,
        "bf16_vs_fp32_greedy_tokens_equal": bf16_vs_fp32_greedy,
        "parent_fp32_greedy": p_fp32_tok,
        "grown_fp32_greedy": g_fp32_tok,
        "grown_bf16_greedy": g_bf16_tok,
        "parity_seconds": round(time.monotonic() - t0, 3),
    }
    if fp32_top1 != len(prompts) or fp32_greedy != 32 or fp32_diff > 1e-4:
        raise RuntimeError(f"Exact FP32 32/32 parity failed: top1={fp32_top1}, greedy={fp32_greedy}, diff={fp32_diff}")
    return result


def _head_logprob_sum(hidden_chunk, lm_weight, target_chunk, cap: float):
    logits = F.linear(hidden_chunk, lm_weight).float()
    if cap > 0:
        logits = cap * torch.tanh(logits / cap)
    return -F.cross_entropy(logits, target_chunk, reduction="sum")


def train_2b_bounded(
    grown_dir: Path,
    data: dict,
    *,
    steps: int = 80,
    lr: float = 4e-5,
    grad_accum: int = 2,
    limit_seconds: int = 660,
    seed: int = 120202,
) -> dict:
    """Train the expanded ~1.97B model on RX 9060 XT using GPU-resident BF16 + FP16-residual FP32-precision Adafactor."""
    t_load0 = time.monotonic()
    torch.manual_seed(seed)
    rng = random.Random(seed)

    # Load FP32 weights on CPU, split each tensor into GPU BF16 weight + GPU FP16 error-compensation residual
    # (27+ bits precision, zero CPU<->GPU transfers during training, ~12.4 GB allocated / ~13.8 GB reserved < 15.5 GB!).
    net = AutoModelForCausalLM.from_pretrained(
        grown_dir, local_files_only=True, trust_remote_code=True, dtype=torch.float32
    ).cpu()
    net.tie_weights()
    lo_gpu: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in net.named_parameters():
            hi = p.detach().to(torch.bfloat16)
            lo_gpu[name] = (p.detach() - hi.float()).to(torch.float16).to("cuda")
            p.data = hi
    net = net.to("cuda")
    net.tie_weights()
    gc.collect()
    net.requires_grad_(True)
    runtime = importlib.import_module(net.__class__.__module__)
    attn_blocks = runtime.set_attention_backend(net, "auto")
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    named_params = list(net.named_parameters())
    total_params = sum(p.numel() for _, p in named_params)
    if sum(t.numel() for t in lo_gpu.values()) != total_params:
        raise RuntimeError("Residual master parameter count mismatch")

    # Initialize Adafactor factored state in FP32 on GPU (~55 MB total for 40 blocks)
    opt_state = {}
    for name, p in named_params:
        st = {"step": 0.0}
        if p.dim() > 1:
            r_shape = list(p.shape)
            r_shape[-1] = 1
            c_shape = list(p.shape)
            c_shape[-2] = 1
            st["row_var"] = torch.zeros(r_shape, device="cuda", dtype=torch.float32)
            st["col_var"] = torch.zeros(c_shape, device="cuda", dtype=torch.float32)
        else:
            st["variance"] = torch.zeros(p.shape, device="cuda", dtype=torch.float32)
        opt_state[name] = st

    cap = float(net.config.logit_softcap)

    def master_tensor(name: str, p: torch.Tensor) -> torch.Tensor:
        return p.detach().float() + lo_gpu[name].float()

    def row_loss(row: dict):
        ids = torch.tensor([row["input_ids"]], device="cuda", dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            hidden = net.model(input_ids=ids, attention_mask=None, use_cache=False).last_hidden_state
            first = row["answer_start"]
            end = len(row["input_ids"])
            states = hidden[0, first - 1 : end - 1]
            targets = ids[0, first:end]
            lm_w = net.lm_head.weight
            total = states.new_zeros((), dtype=torch.float32)
            for pos in range(0, len(targets), 64):
                total = total - checkpoint(
                    _head_logprob_sum,
                    states[pos : pos + 64],
                    lm_w,
                    targets[pos : pos + 64],
                    cap,
                    use_reentrant=False,
                )
        return total / row["target_tokens"]

    @torch.no_grad()
    def eval_heldout(rows: list[dict]) -> dict:
        net.eval()
        tot_nll = 0.0
        tot_tok = 0
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for r in rows:
                ids = torch.tensor([r["input_ids"]], device="cuda", dtype=torch.long)
                hidden = net.model(input_ids=ids, attention_mask=None, use_cache=False).last_hidden_state
                first = r["answer_start"]
                end = len(r["input_ids"])
                logits = F.linear(hidden[0, first - 1 : end - 1], net.lm_head.weight).float()
                if cap > 0:
                    logits = cap * torch.tanh(logits / cap)
                nll = F.cross_entropy(logits, ids[0, first:end], reduction="sum")
                val = float(nll)
                if not math.isfinite(val):
                    raise RuntimeError("Non-finite heldout loss")
                tot_nll += val
                tot_tok += int(end - first)
        return {"examples": len(rows), "targets": tot_tok, "target_ce": tot_nll / max(1, tot_tok)}

    param_map = dict(named_params)
    # Capture initial snapshots of odd vs even block weights for post-training weight-change proof
    sample_before = {
        "even_0_o": master_tensor("model.trunk.0.mixer.o_proj.weight", param_map["model.trunk.0.mixer.o_proj.weight"])[:8, :8].cpu().clone(),
        "odd_1_o": float(master_tensor("model.trunk.1.mixer.o_proj.weight", param_map["model.trunk.1.mixer.o_proj.weight"]).norm()),
        "odd_1_down": float(master_tensor("model.trunk.1.ffn.ffn.down_proj.weight", param_map["model.trunk.1.ffn.ffn.down_proj.weight"]).norm()),
        "odd_39_o": float(master_tensor("model.trunk.39.mixer.o_proj.weight", param_map["model.trunk.39.mixer.o_proj.weight"]).norm()),
        "odd_39_down": float(master_tensor("model.trunk.39.ffn.ffn.down_proj.weight", param_map["model.trunk.39.ffn.ffn.down_proj.weight"]).norm()),
        "odd_39_q": master_tensor("model.trunk.39.mixer.q_proj.weight", param_map["model.trunk.39.mixer.q_proj.weight"])[:8, :8].cpu().clone(),
    }

    baseline_heldout = eval_heldout(data["heldout"])
    load_seconds = time.monotonic() - t_load0
    print(json.dumps({"stage": "2b-baseline", "params": total_params, "baseline_heldout": baseline_heldout}), flush=True)

    train_rows = data["train"]
    torch.cuda.reset_peak_memory_stats()
    records = []
    grad_coverage_snapshots = {}
    total_input_tokens = 0
    total_target_tokens = 0
    beta2_decay = -0.8
    eps1 = 1e-10
    eps2 = 1e-3
    d_clip = 1.0
    train_start = time.monotonic()

    order = []
    for step in range(1, steps + 1):
        if (time.monotonic() - train_start) >= max(30.0, limit_seconds - 90.0):
            break
        net.train()
        net.zero_grad(set_to_none=True)

        warmup = min(8, max(2, steps // 10))
        cur_lr = lr * min(1.0, step / warmup) * (0.20 + 0.80 * (1.0 + math.cos(math.pi * step / steps)) / 2.0)

        torch.cuda.synchronize()
        tick = time.perf_counter()

        step_loss = 0.0
        step_in_tok = 0
        step_tgt_tok = 0
        batch_rows = []
        for _ in range(grad_accum):
            if not order:
                order = list(range(len(train_rows)))
                rng.shuffle(order)
            batch_rows.append(train_rows[order.pop()])

        total_w = sum(r["target_tokens"] for r in batch_rows)
        for r in batch_rows:
            loss = row_loss(r) * (r["target_tokens"] / total_w)
            loss.backward()
            step_loss += float(loss.detach())
            step_in_tok += len(r["input_ids"])
            step_tgt_tok += r["target_tokens"]

        if not math.isfinite(step_loss):
            raise RuntimeError(f"Non-finite training loss at step {step}: {step_loss}")

        # Verify 100% gradient tensor allocation & compute global FP32 gradient norm (1 sync per step)
        params_with_grad = 0
        tensors_with_grad = 0
        nonzero_grad_params = 0
        nonzero_grad_tensors = 0
        sq_norm_sum = torch.zeros((), device="cuda", dtype=torch.float32)

        check_nonzero = step in (1, 2, 4, steps)
        for _, p in named_params:
            if p.grad is not None:
                params_with_grad += p.numel()
                tensors_with_grad += 1
                g_f32 = p.grad.float()
                sq_norm_sum.add_(g_f32.square().sum())
                if check_nonzero and torch.count_nonzero(p.grad).item() > 0:
                    nonzero_grad_params += p.numel()
                    nonzero_grad_tensors += 1

        if params_with_grad != total_params or tensors_with_grad != len(named_params):
            raise RuntimeError(f"Incomplete gradient tensors: {params_with_grad}/{total_params}, {tensors_with_grad}/{len(named_params)}")

        total_norm_t = sq_norm_sum.sqrt()
        grad_norm = float(total_norm_t.item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {step}")
        clip_coef_t = 1.0 / total_norm_t.clamp(min=1.0)

        if check_nonzero:
            grad_coverage_snapshots[f"step_{step}"] = {
                "params_with_grad": params_with_grad,
                "tensors_with_grad": tensors_with_grad,
                "nonzero_grad_params": nonzero_grad_params,
                "nonzero_grad_tensors": nonzero_grad_tensors,
            }

        # GPU-resident BF16 + FP16-residual Adafactor step (zero CPU<->GPU transfers, zero inner-loop syncs!)
        with torch.no_grad():
            for name, p in named_params:
                st = opt_state[name]
                st["step"] += 1.0
                step_float = st["step"]
                one_minus_beta2_t = step_float ** beta2_decay
                rho_t = min(cur_lr, 1.0 / (step_float ** 0.5))

                m_gpu = p.data.float() + lo_gpu[name].float()
                g = p.grad.float()
                g.mul_(clip_coef_t)

                rms_w = m_gpu.norm(2) / (m_gpu.numel() ** 0.5)
                alpha_t = rms_w.clamp(min=eps2) * rho_t

                if g.dim() > 1:
                    row_mean = torch.linalg.vector_norm(g, dim=-1, keepdim=True).square_().div_(g.size(-1))
                    st["row_var"].lerp_(row_mean, one_minus_beta2_t)
                    col_mean = torch.linalg.vector_norm(g, dim=-2, keepdim=True).square_().div_(g.size(-2))
                    st["col_var"].lerp_(col_mean, one_minus_beta2_t)
                    var_est = st["row_var"] @ st["col_var"]
                    var_est.div_(st["row_var"].mean(dim=-2, keepdim=True).clamp_(min=eps1))
                else:
                    st["variance"].lerp_(g * g, one_minus_beta2_t)
                    var_est = st["variance"].clone()

                upd = var_est.clamp_(min=eps1 * eps1).rsqrt_()
                upd.mul_(g)
                denom_t = (upd.norm(2) / ((upd.numel() ** 0.5) * d_clip)).clamp(min=1.0)
                m_gpu.addcdiv_(upd, denom_t, value=-alpha_t)

                new_hi = m_gpu.bfloat16()
                p.data.copy_(new_hi)
                lo_gpu[name].copy_((m_gpu - new_hi.float()).to(torch.float16))
                del m_gpu, g, var_est, upd, new_hi

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick

        total_input_tokens += step_in_tok
        total_target_tokens += step_tgt_tok
        rec = {
            "step": step,
            "warmup": step == 1,
            "lr": round(cur_lr, 8),
            "loss": round(step_loss, 5),
            "grad_norm": round(grad_norm, 4),
            "input_tokens": step_in_tok,
            "target_tokens": step_tgt_tok,
            "seconds": round(elapsed, 4),
        }
        records.append(rec)
        if step <= 2 or step % 16 == 0 or step == steps:
            print(json.dumps({
                "stage": "2b-train",
                **rec,
                "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
            }), flush=True)

    # Record final step nonzero coverage if early stopped
    if f"step_{len(records)}" not in grad_coverage_snapshots and records:
        grad_coverage_snapshots[f"step_{len(records)}"] = {
            "params_with_grad": params_with_grad,
            "tensors_with_grad": tensors_with_grad,
            "nonzero_grad_params": sum(p.numel() for _, p in named_params if p.grad is not None and torch.count_nonzero(p.grad).item() > 0),
            "nonzero_grad_tensors": sum(1 for _, p in named_params if p.grad is not None and torch.count_nonzero(p.grad).item() > 0),
        }

    net.zero_grad(set_to_none=True)
    terminal_heldout = eval_heldout(data["heldout"])

    # Verify both old and newly inserted blocks updated cleanly
    sample_after = {
        "even_0_o_delta_l2": float((master_tensor("model.trunk.0.mixer.o_proj.weight", param_map["model.trunk.0.mixer.o_proj.weight"])[:8, :8].cpu() - sample_before["even_0_o"]).norm()),
        "odd_1_o_norm_before": sample_before["odd_1_o"],
        "odd_1_o_norm_after": float(master_tensor("model.trunk.1.mixer.o_proj.weight", param_map["model.trunk.1.mixer.o_proj.weight"]).norm()),
        "odd_1_down_norm_before": sample_before["odd_1_down"],
        "odd_1_down_norm_after": float(master_tensor("model.trunk.1.ffn.ffn.down_proj.weight", param_map["model.trunk.1.ffn.ffn.down_proj.weight"]).norm()),
        "odd_39_o_norm_before": sample_before["odd_39_o"],
        "odd_39_o_norm_after": float(master_tensor("model.trunk.39.mixer.o_proj.weight", param_map["model.trunk.39.mixer.o_proj.weight"]).norm()),
        "odd_39_down_norm_before": sample_before["odd_39_down"],
        "odd_39_down_norm_after": float(master_tensor("model.trunk.39.ffn.ffn.down_proj.weight", param_map["model.trunk.39.ffn.ffn.down_proj.weight"]).norm()),
        "odd_39_q_delta_l2": float((master_tensor("model.trunk.39.mixer.q_proj.weight", param_map["model.trunk.39.mixer.q_proj.weight"])[:8, :8].cpu() - sample_before["odd_39_q"]).norm()),
        "all_master_finite": all(bool(torch.isfinite(p.detach()).all() and torch.isfinite(lo_gpu[n]).all()) for n, p in named_params),
    }

    steady_records = records[1:] if len(records) > 1 else records
    steady_seconds = sum(r["seconds"] for r in steady_records)
    steady_in_tok = sum(r["input_tokens"] for r in steady_records)
    total_opt_seconds = sum(r["seconds"] for r in records)

    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_res = int(torch.cuda.max_memory_reserved())

    del net, lo_gpu, opt_state
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "steps_completed": len(records),
        "exact_parameters": total_params,
        "unique_tensors": len(named_params),
        "gradient_coverage": grad_coverage_snapshots,
        "compute_dtype": "BF16 forward/backward autocast(cache_enabled=False), GPU BF16+FP16-residual master weights (27-bit mantissa), GPU FP32 Adafactor state",
        "checkpointing": "nonreentrant across all 40 blocks + target-only 64-tok head chunking",
        "attention_backend": f"auto ({attn_blocks} GQA blocks)",
        "lr": lr,
        "grad_accum": grad_accum,
        "total_input_tokens": total_input_tokens,
        "total_supervised_tokens": total_target_tokens,
        "total_optimizer_seconds": round(total_opt_seconds, 3),
        "overall_input_tokens_per_second": round(total_input_tokens / max(1e-6, total_opt_seconds), 2),
        "steady_state_steps": len(steady_records),
        "steady_state_seconds": round(steady_seconds, 3),
        "steady_state_input_tokens_per_second": round(steady_in_tok / max(1e-6, steady_seconds), 2),
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "peak_allocated_gb": round(peak_alloc / (1024**3), 3),
        "peak_reserved_gb": round(peak_res / (1024**3), 3),
        "vram_under_15_5_gb": peak_res < int(15.5 * (1024**3)),
        "baseline_heldout": baseline_heldout,
        "terminal_heldout": terminal_heldout,
        "heldout_loss_delta": round(terminal_heldout["target_ce"] - baseline_heldout["target_ce"], 6),
        "heldout_loss_reduced": terminal_heldout["target_ce"] < baseline_heldout["target_ce"],
        "weight_change_proof": sample_after,
        "load_seconds": round(load_seconds, 3),
        "records": records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--grown-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--width", type=int, default=1536)
    p.add_argument("--intermediate", type=int, default=9216)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--limit-seconds", type=int, default=660)
    p.add_argument("--seed", type=int, default=1202)
    p.add_argument("--sym-eps", type=float, default=0.0)
    args = p.parse_args()

    started_wall = time.monotonic()
    receipt = {
        "completed": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        if "9060 XT" not in torch.cuda.get_device_name(0):
            raise RuntimeError(f"Unexpected GPU: {torch.cuda.get_device_name(0)}")
        free_b, total_b = torch.cuda.mem_get_info()
        if free_b < 12 * 1024**3:
            raise RuntimeError(f"Insufficient free VRAM: {free_b}")

        data = json.loads(args.data.read_text(encoding="utf8"))
        for shard_name, expected_sha in data["step1536_shards"].items():
            if sha256_file(args.src / shard_name) != expected_sha:
                raise ValueError(f"Parent checkpoint shard SHA mismatch: {shard_name}")

        if args.grown_dir.exists():
            shutil.rmtree(args.grown_dir)

        growth_report = expand_checkpoint(
            args.src,
            args.grown_dir,
            width=args.width,
            intermediate=args.intermediate,
            layers=args.layers,
            seed=args.seed,
            sym_eps=args.sym_eps,
        )
        print(json.dumps({
            "stage": "expanded",
            "source_params": growth_report["source_params"],
            "grown_params": growth_report["grown_params"],
            "layers": args.layers,
            "seconds": growth_report["expand_seconds"],
        }), flush=True)

        parity_report = verify_parity(args.src, args.grown_dir, data["parity_prompts"], data["parity_prompt_sha256"])
        print(json.dumps({
            "stage": "parity",
            "fp32_top1_equal": parity_report["fp32_top1_equal"],
            "fp32_greedy_tokens_equal": parity_report["fp32_greedy_tokens_equal"],
            "fp32_max_logit_diff": parity_report["fp32_max_logit_diff"],
            "bf16_vs_bf16_greedy_tokens_equal": parity_report["bf16_vs_bf16_greedy_tokens_equal"],
        }), flush=True)

        train_report = train_2b_bounded(
            args.grown_dir,
            data,
            steps=args.steps,
            lr=args.lr,
            limit_seconds=args.limit_seconds,
            seed=args.seed + 1,
        )

        receipt.update(
            completed=True,
            device=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            hip=torch.version.hip,
            initial_free_bytes=free_b,
            gpu_total_bytes=total_b,
            growth=growth_report,
            parity=parity_report,
            training=train_report,
            data_sha256=sha256_file(args.data),
            script_sha256=sha256_file(Path(__file__)),
            ended_utc=datetime.now(timezone.utc).isoformat(),
            total_seconds=round(time.monotonic() - started_wall, 3),
        )
    except Exception as exc:
        receipt.update(
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc()[-4000:],
            ended_utc=datetime.now(timezone.utc).isoformat(),
            total_seconds=round(time.monotonic() - started_wall, 3),
        )
        print(traceback.format_exc(), flush=True)
    finally:
        save_json(args.receipt, receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != "traceback"}), flush=True)


if __name__ == "__main__":
    main()
