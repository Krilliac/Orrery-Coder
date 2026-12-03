"""Upgrade Orrery-Delta v2 1B to Orrery-v3 (5-pillar), run MidTrain + LineExecutionCritic RL + threshold grid search.

Strictly uses decontaminated Round-13 datasets and RL pools (disjoint slice offsets vs Stage-3).
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

WORK = Path(r"C:\Users\Nathan\Documents\Codex\2026-12-01\https-chatgpt-com-share-6b0f0f01-e980")
REPO = WORK / "publish-orrery" / "repository"
R13 = WORK / "orrery-round13"
WASI_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")
MBPP_DEV_SUITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\foundation-03\mbpp\development\suite.json")

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if WASM_SITE.is_dir() and str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))

from orrery.configuration_orrery import normalize_v3_config
from orrery.eval_coder import source_from_completion
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend, unwrap_compiled_model
from orrery.posttrain_code import (
    collate_examples,
    configure_chat_tokenizer,
    conversation_token_ids,
    encode_conversation,
    encode_pair,
)
from orrery.release_hygiene import audit_release_json, scrub_release_files
from orrery.sparse_lowrank import LowRankDownProjection
from orrery.tool_protocol import TOOL_SYSTEM, observation_content, parse_action, wire
from orrery.v3_core import compute_line_critic_loss, upgrade_model_to_orrery_v3
from orrery.wasm_python_eval import WasmPythonJudge


def _fast_windows_save_file(tensors: dict[str, torch.Tensor], filename: str | Path, metadata: dict[str, str] | None = None) -> None:
    from safetensors.torch import save_file

    dst = Path(filename)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, dst)


class SparseCpuAdam:
    """Sparse row-wise AdamW for CPU PKM value embeddings (`pop_touched_slots`)."""

    def __init__(self, param: torch.nn.Parameter, lr: float = 2e-4, betas=(0.9, 0.99), eps: float = 1e-8):
        self.param = param
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_num = 0
        self.m = torch.zeros_like(param.data, dtype=torch.float32, device="cpu")
        self.v = torch.zeros_like(param.data, dtype=torch.float32, device="cpu")

    @torch.no_grad()
    def step(self, touched_ids: torch.Tensor | None) -> int:
        grad = self.param.grad
        if grad is None or touched_ids is None or touched_ids.numel() == 0:
            return 0
        idx = torch.unique(touched_ids.detach().to(device="cpu", dtype=torch.long))
        if idx.numel() == 0:
            return 0
        if grad.is_sparse:
            grad_dense = grad.to_dense()
            g = grad_dense[idx].float()
        else:
            g = grad.detach()[idx].float()
        self.step_num += 1
        self.m[idx].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
        self.v[idx].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
        bc1 = 1.0 - (self.beta1 ** self.step_num)
        bc2 = 1.0 - (self.beta2 ** self.step_num)
        m_hat = self.m[idx] / bc1
        v_hat = self.v[idx] / bc2
        self.param.data[idx] -= self.lr * m_hat / (v_hat.sqrt() + self.eps)
        return int(idx.numel())

    @torch.no_grad()
    def zero_grad(self) -> None:
        self.param.grad = None


def _strip_fences(text: str) -> str:
    s = text.strip()
    m = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", s, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else s


def _build_synthetic_span_patch_rows(train_path: Path, tok: PreTrainedTokenizerFast, max_length: int, seed: int = 130301) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    span_rows: list[dict[str, Any]] = []
    stats = {
        "train_lines_read": 0,
        "sft_encoded": 0,
        "sft_skipped_too_long": 0,
        "synth_candidates": 0,
        "span_patch_encoded": 0,
    }

    mutations = [
        (" == ", " != "),
        (" != ", " == "),
        (" <= ", " < "),
        (" < ", " <= "),
        (" >= ", " > "),
        (" > ", " >= "),
        (" + ", " - "),
        (" - ", " + "),
        ("True", "False"),
        ("False", "True"),
        (" and ", " or "),
        (" or ", " and "),
        (" += 1", " += 2"),
        (" -= 1", " -= 2"),
        ("range(len(", "range(1, len("),
    ]

    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats["train_lines_read"] += 1
            row = json.loads(line)
            fmt = row.get("target_format", "chat")
            tool_mode = fmt == "tool"
            if "messages" in row:
                enc = encode_conversation(tok, row["messages"], row["response"], max_length=max_length, truncate_response=False, tool_mode=tool_mode)
            else:
                enc = encode_pair(tok, row["prompt"], row["response"], max_length=max_length, truncate_response=False, tool_mode=False)
            if enc is None:
                stats["sft_skipped_too_long"] += 1
                continue
            sft_rows.append({
                "input_ids": enc["input_ids"],
                "answer_start": len(enc["input_ids"]) - enc["target_tokens"],
                "target_tokens": enc["target_tokens"],
            })
            stats["sft_encoded"] += 1

            if row.get("category") == "python_synthesis":
                code = _strip_fences(row["response"])
                lines = code.splitlines()
                if 6 <= len(lines) <= 45:
                    stats["synth_candidates"] += 1
                    variant_added = False
                    cand_indices = list(range(1, len(lines) - 1))
                    rng.shuffle(cand_indices)
                    for idx in cand_indices:
                        orig_line = lines[idx]
                        stripped = orig_line.lstrip()
                        if not stripped or stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                            continue
                        mut_list = list(mutations)
                        rng.shuffle(mut_list)
                        for src_op, dst_op in mut_list:
                            if src_op in orig_line:
                                broken = lines.copy()
                                broken[idx] = orig_line.replace(src_op, dst_op, 1)
                                prompt = (
                                    "Fix the single bug in this Python implementation and keep all unchanged lines verbatim. "
                                    "Return Python code only.\n\n" + "\n".join(broken)
                                )
                                s_enc = encode_pair(tok, prompt, code, max_length=max_length, truncate_response=False, tool_mode=False)
                                if s_enc is not None:
                                    span_rows.append({
                                        "input_ids": s_enc["input_ids"],
                                        "answer_start": len(s_enc["input_ids"]) - s_enc["target_tokens"],
                                        "target_tokens": s_enc["target_tokens"],
                                    })
                                    stats["span_patch_encoded"] += 1
                                    variant_added = True
                                    break
                        if variant_added:
                            break
                    if not variant_added and len(lines) >= 8:
                        mid = len(lines) // 2
                        masked = lines[:mid] + ["    # <SPAN_MISSING>"] + lines[mid + 2 :]
                        prompt = (
                            "Restore the complete Python implementation verbatim from this incomplete draft. "
                            "Return Python code only.\n\n" + "\n".join(masked)
                        )
                        s_enc = encode_pair(tok, prompt, code, max_length=max_length, truncate_response=False, tool_mode=False)
                        if s_enc is not None:
                            span_rows.append({
                                "input_ids": s_enc["input_ids"],
                                "answer_start": len(s_enc["input_ids"]) - s_enc["target_tokens"],
                                "target_tokens": s_enc["target_tokens"],
                            })
                            stats["span_patch_encoded"] += 1

    return sft_rows, span_rows, stats


def _load_dev_benchmarks() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    mbpp_data = json.loads(MBPP_DEV_SUITE.read_text(encoding="utf-8"))
    mbpp_tasks = mbpp_data["tasks"]

    mt_read_rows: list[dict[str, Any]] = []
    se_edit_rows: list[dict[str, Any]] = []
    dev_path = R13 / "data" / "sft_mix" / "dev.jsonl"
    with dev_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("target_format") != "tool":
                continue
            try:
                gt = json.loads(r["response"])
            except ValueError:
                continue
            if gt.get("tool") == "read" and len(mt_read_rows) < 12:
                mt_read_rows.append(r)
            elif r.get("category") == "mt_single_edit" and gt.get("tool") == "edit" and len(se_edit_rows) < 12:
                se_edit_rows.append(r)
            if len(mt_read_rows) >= 12 and len(se_edit_rows) >= 12:
                break
    return mbpp_tasks, mt_read_rows, se_edit_rows


@torch.no_grad()
def _generate_single(
    model: nn.Module,
    tok: PreTrainedTokenizerFast,
    prompt_ids: list[int],
    device: torch.device,
    *,
    max_new_tokens: int = 256,
    use_v3: bool = False,
    k: int = 1,
    newline_token_ids: list[int] | None = None,
    min_margin: float | None = None,
    uncertainty_threshold: float | None = None,
    fault_ceiling: float | None = None,
) -> str:
    eos_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
        if use_v3 and hasattr(model, "generate_v3"):
            out = model.generate_v3(
                input_ids=inp,
                attention_mask=attn,
                k=k,
                max_new_tokens=max_new_tokens,
                top_p=0.9,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
                newline_token_ids=newline_token_ids,
                min_margin=min_margin,
                uncertainty_threshold=uncertainty_threshold,
                fault_ceiling=fault_ceiling,
                seed=130405,
            )
        else:
            out = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
    gen_ids = out[0, len(prompt_ids) :].tolist()
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def _eval_mbpp_dev(
    model: nn.Module,
    tok: PreTrainedTokenizerFast,
    judge: WasmPythonJudge,
    mbpp_tasks: list[dict[str, Any]],
    device: torch.device,
    *,
    use_v3: bool = False,
    k: int = 1,
    newline_token_ids: list[int] | None = None,
    min_margin: float | None = None,
    uncertainty_threshold: float | None = None,
    fault_ceiling: float | None = None,
    wasi_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    passed = 0
    for t in mbpp_tasks:
        p_ids = conversation_token_ids(tok, [{"role": "user", "content": t["prompt"]}], tool_mode=False)
        comp = _generate_single(
            model,
            tok,
            p_ids,
            device,
            max_new_tokens=288,
            use_v3=use_v3,
            k=k,
            newline_token_ids=newline_token_ids,
            min_margin=min_margin,
            uncertainty_threshold=uncertainty_threshold,
            fault_ceiling=fault_ceiling,
        )
        src = source_from_completion(comp)
        cache_key = (str(t.get("id", "")), src)
        if wasi_cache is not None and cache_key in wasi_cache:
            res = wasi_cache[cache_key]
        else:
            res = judge.check(src, t["tests"], t.get("test_imports", []))
            if wasi_cache is not None:
                wasi_cache[cache_key] = res
        if res.get("passed"):
            passed += 1
    if was_training:
        model.train()
    return {"passed": passed, "total": len(mbpp_tasks)}


def _eval_tool_dev(
    model: nn.Module,
    tok: PreTrainedTokenizerFast,
    mt_read_rows: list[dict[str, Any]],
    se_edit_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    mt_read_ok = 0
    for r in mt_read_rows:
        p_ids = conversation_token_ids(tok, r["messages"], tool_mode=True)
        comp = _generate_single(model, tok, p_ids, device, max_new_tokens=96)
        try:
            act = parse_action(comp)
            if act["tool"] == "read":
                mt_read_ok += 1
        except ValueError:
            pass

    se_old_changed_ok = 0
    for r in se_edit_rows:
        p_ids = conversation_token_ids(tok, r["messages"], tool_mode=True)
        comp = _generate_single(model, tok, p_ids, device, max_new_tokens=160)
        file_content = ""
        for msg in r["messages"]:
            if msg["role"] == "tool":
                try:
                    obs = json.loads(msg["content"])
                    if obs.get("tool") == "read" and obs.get("ok"):
                        file_content = obs.get("stdout", "")
                except ValueError:
                    pass
        try:
            act = parse_action(comp)
            if act["tool"] == "edit":
                old = act["args"].get("old", "")
                new = act["args"].get("new", "")
                if isinstance(old, str) and isinstance(new, str) and old != new and old and old in file_content:
                    se_old_changed_ok += 1
        except ValueError:
            pass

    if was_training:
        model.train()
    return {
        "mt_read_ok": mt_read_ok,
        "mt_read_total": len(mt_read_rows),
        "se_old_changed_ok": se_old_changed_ok,
        "se_edit_total": len(se_edit_rows),
    }


def _attach_trunk_lora(model: OrreryForCausalLM, rank: int = 32) -> int:
    attached = 0
    for blk in model.model.trunk:
        if hasattr(blk.ffn, "ffn") and isinstance(blk.ffn.ffn.down_proj, nn.Linear):
            blk.ffn.ffn.down_proj = LowRankDownProjection(blk.ffn.ffn.down_proj, rank)
            attached += 1
        elif hasattr(blk.ffn, "experts"):
            for exp in blk.ffn.experts:
                if isinstance(exp.down_proj, nn.Linear):
                    exp.down_proj = LowRankDownProjection(exp.down_proj, rank)
                    attached += 1
        if isinstance(blk.mixer.o_proj, nn.Linear):
            blk.mixer.o_proj = LowRankDownProjection(blk.mixer.o_proj, rank)
            attached += 1
    return attached


@torch.no_grad()
def _unwrap_trunk_lora(model: OrreryForCausalLM, *, fold: bool) -> int:
    count = 0
    for blk in model.model.trunk:
        if hasattr(blk.ffn, "ffn") and isinstance(blk.ffn.ffn.down_proj, LowRankDownProjection):
            lr = blk.ffn.ffn.down_proj
            new_lin = nn.Linear(lr.in_features, lr.out_features, bias=(lr.bias is not None), dtype=lr.weight.dtype, device=lr.weight.device)
            w = lr.weight.data.float()
            if fold:
                w = w + (lr.lora_B.data.float() @ lr.lora_A.data.float()) * float(lr.scale)
            new_lin.weight.data.copy_(w.to(lr.weight.dtype))
            if lr.bias is not None and new_lin.bias is not None:
                new_lin.bias.data.copy_(lr.bias.data)
            blk.ffn.ffn.down_proj = new_lin
            count += 1
        elif hasattr(blk.ffn, "experts"):
            for exp in blk.ffn.experts:
                if isinstance(exp.down_proj, LowRankDownProjection):
                    lr = exp.down_proj
                    new_lin = nn.Linear(lr.in_features, lr.out_features, bias=(lr.bias is not None), dtype=lr.weight.dtype, device=lr.weight.device)
                    w = lr.weight.data.float()
                    if fold:
                        w = w + (lr.lora_B.data.float() @ lr.lora_A.data.float()) * float(lr.scale)
                    new_lin.weight.data.copy_(w.to(lr.weight.dtype))
                    if lr.bias is not None and new_lin.bias is not None:
                        new_lin.bias.data.copy_(lr.bias.data)
                    exp.down_proj = new_lin
                    count += 1
        if isinstance(blk.mixer.o_proj, LowRankDownProjection):
            lr = blk.mixer.o_proj
            new_lin = nn.Linear(lr.in_features, lr.out_features, bias=(lr.bias is not None), dtype=lr.weight.dtype, device=lr.weight.device)
            w = lr.weight.data.float()
            if fold:
                w = w + (lr.lora_B.data.float() @ lr.lora_A.data.float()) * float(lr.scale)
            new_lin.weight.data.copy_(w.to(lr.weight.dtype))
            if lr.bias is not None and new_lin.bias is not None:
                new_lin.bias.data.copy_(lr.bias.data)
            blk.mixer.o_proj = new_lin
            count += 1
    return count


def _parse_fault_token_pos(
    completion_text: str,
    res: dict[str, Any],
    tok: PreTrainedTokenizerFast,
    *,
    is_tool_edit: bool = False,
    edited_source: str | None = None,
    new_fragment: str | None = None,
) -> int | None:
    msg = "\n".join(str(res.get(k, "") or "") for k in ("detail", "output", "stderr", "error"))
    m = re.search(r'line\s+(\d+)', msg)
    if not m:
        return None
    line_no = max(1, int(m.group(1)))
    target_line = None
    if edited_source:
        src_lines = edited_source.splitlines()
        if 1 <= line_no <= len(src_lines):
            target_line = src_lines[line_no - 1].strip()
    comp_enc = tok(completion_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = comp_enc.get("offset_mapping", [])
    if not offsets:
        return None
    char_idx = -1
    if is_tool_edit and target_line:
        pos = completion_text.find(target_line)
        if pos >= 0:
            char_idx = pos
    elif is_tool_edit and new_fragment:
        pos = completion_text.find(new_fragment)
        if pos >= 0:
            char_idx = pos
    else:
        comp_lines = completion_text.splitlines(keepends=True)
        if 1 <= line_no <= len(comp_lines):
            char_idx = sum(len(l) for l in comp_lines[: line_no - 1])
    if char_idx < 0:
        return None
    for tok_idx, (a, b) in enumerate(offsets):
        if b > char_idx or a >= char_idx:
            return tok_idx
    return len(offsets) - 1


@torch.no_grad()
def _collect_line_critic_trajectories(
    model: nn.Module,
    tok: PreTrainedTokenizerFast,
    judge: WasmPythonJudge,
    device: torch.device,
    max_minutes: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    mt_all = [json.loads(l) for l in (R13 / "data" / "rl_pools" / "mt_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    se_all = [json.loads(l) for l in (R13 / "data" / "rl_pools" / "se_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sy_all = [json.loads(l) for l in (R13 / "data" / "rl_pools" / "synth_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Strictly disjoint from Stage-3 Phase 5a (mt[:18], se[:30], synth[:36]); bounded 36-task subset
    mt_slice = mt_all[18:26]
    se_slice = se_all[30:42]
    sy_slice = sy_all[36:52]

    work_items: list[dict[str, Any]] = []
    for t in mt_slice:
        orig_src = t["sandbox_files"][t["path"]]
        init_res = judge.check(orig_src, t["tests"], t.get("test_imports", []))
        fail_out = str(init_res.get("output") or init_res.get("stderr") or init_res.get("detail") or "Tests failed.")
        msgs = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": t["request"]},
            {"role": "assistant", "content": wire({"tool": "read", "args": {"path": t["path"]}})},
            {"role": "tool", "content": observation_content({"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": orig_src, "stderr": "", "changes": [], "truncated": False})},
            {"role": "assistant", "content": wire({"tool": "tests", "args": {}})},
            {"role": "tool", "content": observation_content({"tool": "tests", "ok": False, "status": "failed", "returncode": 1, "stdout": fail_out, "stderr": "", "changes": [], "truncated": False})},
        ]
        work_items.append({"kind": "mt", "task": t, "messages": msgs, "tool_mode": True, "orig_src": orig_src, "is_working": False})

    for t in se_slice:
        orig_src = t["source"]
        is_working = bool(t.get("is_working", False))
        if is_working:
            tests_obs = {"tool": "tests", "ok": True, "status": "ok", "returncode": 0, "stdout": "All assertions passed.", "stderr": "", "changes": [], "truncated": False}
        else:
            init_res = judge.check(orig_src, t["tests"], t.get("test_imports", []))
            fail_out = str(init_res.get("output") or init_res.get("stderr") or init_res.get("detail") or "Tests failed.")
            tests_obs = {"tool": "tests", "ok": False, "status": "failed", "returncode": 1, "stdout": fail_out, "stderr": "", "changes": [], "truncated": False}
        msgs = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": t["request"]},
            {"role": "assistant", "content": wire({"tool": "read", "args": {"path": t["path"]}})},
            {"role": "tool", "content": observation_content({"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": orig_src, "stderr": "", "changes": [], "truncated": False})},
            {"role": "assistant", "content": wire({"tool": "tests", "args": {}})},
            {"role": "tool", "content": observation_content(tests_obs)},
        ]
        work_items.append({"kind": "se", "task": t, "messages": msgs, "tool_mode": True, "orig_src": orig_src, "is_working": is_working})

    for t in sy_slice:
        work_items.append({
            "kind": "synth",
            "task": t,
            "messages": [{"role": "user", "content": t["prompt"]}],
            "tool_mode": False,
            "orig_src": "",
            "is_working": False,
        })

    eos_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    trajectories: list[dict[str, Any]] = []
    pass_count = 0
    noop_count = 0
    fault_localized_count = 0

    model.eval()
    for idx, item in enumerate(work_items):
        if (time.time() - t0) / 60.0 >= max_minutes:
            break
        p_ids = conversation_token_ids(tok, item["messages"], tool_mode=item["tool_mode"])
        if len(p_ids) > 800:
            continue
        inp = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).expand(4, -1).contiguous()
        attn = torch.ones_like(inp)
        torch.manual_seed(130500 + idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=240,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )

        seen_eval: dict[str, tuple[float, bool, int | None]] = {}
        seen_seq_tokens: set[tuple[int, ...]] = set()
        for g in range(4):
            full_ids = out[g].tolist()
            # trim after first eos/im_end/pad
            trimmed_comp: list[int] = []
            for tid in full_ids[len(p_ids) :]:
                if tid == tok.pad_token_id:
                    break
                trimmed_comp.append(tid)
                if tid in eos_ids:
                    break
            if not trimmed_comp:
                continue
            tok_sig = tuple(trimmed_comp)
            if tok_sig in seen_seq_tokens:
                continue
            seen_seq_tokens.add(tok_sig)
            comp_text = tok.decode(trimmed_comp, skip_special_tokens=True).strip()
            t = item["task"]
            if comp_text in seen_eval:
                passed, is_noop, fault_pos = seen_eval[comp_text]
            else:
                passed = 0.0
                is_noop = False
                fault_pos: int | None = None

                if item["kind"] == "synth":
                    try:
                        src = source_from_completion(comp_text)
                    except Exception:
                        src = ""
                    if not src.strip():
                        is_noop = True
                    else:
                        res = judge.check(src, t["tests"], t.get("test_imports", []))
                        passed = 1.0 if res.get("passed") else 0.0
                        if passed < 0.5:
                            fault_pos = _parse_fault_token_pos(comp_text, res, tok, is_tool_edit=False)
                else:
                    try:
                        act = parse_action(comp_text)
                    except ValueError:
                        act = None
                    if act is None:
                        passed = 0.0
                    elif item["is_working"]:
                        if act["tool"] == "final" and act["args"].get("status", "complete") == "complete":
                            passed = 1.0
                        else:
                            passed = 0.0
                            if act["tool"] == "edit" and act["args"].get("old") == act["args"].get("new"):
                                is_noop = True
                    elif act["tool"] == "edit":
                        old = act["args"].get("old", "")
                        new = act["args"].get("new", "")
                        orig = item["orig_src"]
                        if not isinstance(old, str) or not isinstance(new, str) or not old:
                            is_noop = True
                        elif old == new:
                            is_noop = True
                        elif old in orig:
                            patched = orig.replace(old, new, 1)
                            res = judge.check(patched, t["tests"], t.get("test_imports", []))
                            passed = 1.0 if res.get("passed") else 0.0
                            if passed < 0.5:
                                fault_pos = _parse_fault_token_pos(
                                    comp_text, res, tok, is_tool_edit=True, edited_source=patched, new_fragment=new
                                )
                    elif act["tool"] == "final":
                        passed = 0.0
                seen_eval[comp_text] = (passed, is_noop, fault_pos)

            if passed >= 0.5:
                pass_count += 1
            if is_noop:
                noop_count += 1
            if fault_pos is not None:
                fault_localized_count += 1

            seq_ids = p_ids + trimmed_comp
            if len(seq_ids) <= 1024:
                trajectories.append({
                    "ids": seq_ids,
                    "prompt_len": len(p_ids),
                    "passed": passed,
                    "fault_token_pos": fault_pos,
                    "is_noop": is_noop,
                })

    summary = {
        "tasks_attempted": len(work_items),
        "trajectories": len(trajectories),
        "passed": pass_count,
        "failed": len(trajectories) - pass_count,
        "noops": noop_count,
        "fault_localized": fault_localized_count,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return trajectories, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-dir", type=Path, default=R13 / "checkpoints" / "orrery-delta-v2-1b")
    parser.add_argument("--out-dir", type=Path, default=R13 / "checkpoints" / "orrery-v3-1b")
    parser.add_argument("--receipt", type=Path, default=R13 / "train" / "V3-1B-RECEIPT.json")
    parser.add_argument("--midtrain-steps", type=int, default=200)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--midtrain-minutes", type=float, default=7.5)
    parser.add_argument("--critic-steps", type=int, default=220)
    parser.add_argument("--critic-minutes", type=float, default=6.5)
    args = parser.parse_args()

    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required for train_v3_1b.py"
    device = torch.device("cuda:0")

    print(f"[v3-1B] Loading Orrery-Delta v2 checkpoint from {args.v2_dir}...")
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.v2_dir, local_files_only=True), True)
    nl_ids = sorted(set(x for s in ("\n", "\n\n", ":\n") for x in tok.encode(s, add_special_tokens=False)))

    base_v2 = OrreryForCausalLM.from_pretrained(args.v2_dir, local_files_only=True, dtype=torch.float32)
    base_v2.eval()
    set_attention_backend(base_v2, "auto")

    # Exact Step-0 lossless parity probe on CPU before in-place upgrade
    probe_texts = [
        conversation_token_ids(tok, [{"role": "user", "content": "Write `def add_one(x: int) -> int:` returning Python code only."}], tool_mode=False),
        conversation_token_ids(tok, [{"role": "user", "content": "Write `def is_even(n: int) -> bool:` returning Python code only."}], tool_mode=False),
        conversation_token_ids(tok, [{"role": "user", "content": "Write `def sq(x: int) -> int:` returning Python code only."}], tool_mode=False),
    ]
    probe_logits_base: list[torch.Tensor] = []
    probe_greedy_base: list[int] = []
    with torch.no_grad():
        for p in probe_texts:
            inp = torch.tensor([p], dtype=torch.long)
            probe_logits_base.append(base_v2(input_ids=inp, use_cache=False, return_logits=True).logits.detach().clone())
            gen = base_v2.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            probe_greedy_base.extend(gen[0, len(p) : len(p) + 8].tolist())

    print("[v3-1B] Upgrading losslessly to 5-pillar Orrery-v3...")
    model = upgrade_model_to_orrery_v3(
        base_v2,
        use_span_delta=True,
        span_max_len=64,
        use_boundary_deliberation=True,
        deliberation_max_steps=3,
        deliberation_boundary_ids=nl_ids,
        use_pkm_memory=True,
        use_key_ridge_vault=True,
        key_ridge_lambda=0.02,
        use_line_critic=True,
        mtp_steps=2,
    )
    del base_v2
    normalize_v3_config(model.config)
    model.eval()
    set_attention_backend(model, "auto")

    step0_max_diff = 0.0
    probe_greedy_v3: list[int] = []
    with torch.no_grad():
        for i, p in enumerate(probe_texts):
            inp = torch.tensor([p], dtype=torch.long)
            v3_l = model(input_ids=inp, use_cache=False, return_logits=True).logits
            step0_max_diff = max(step0_max_diff, float((v3_l.float() - probe_logits_base[i].float()).abs().max()))
            gen = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            probe_greedy_v3.extend(gen[0, len(p) : len(p) + 8].tolist())

    greedy_matches = sum(a == b for a, b in zip(probe_greedy_base, probe_greedy_v3))
    print(f"[v3-1B] Step-0 parity: max_logit_diff={step0_max_diff:.6g}, greedy_matches={greedy_matches}/24")
    assert step0_max_diff < 1e-5 and greedy_matches == 24, f"Step-0 upgrade parity failed: {step0_max_diff}, {greedy_matches}/24"
    del probe_logits_base, probe_greedy_base, probe_greedy_v3

    # Cast base backbone weights to bfloat16 for fast RTX 5070 Ti execution while preserving FP32 v3 heads & PKM CPU table
    for name, mod in list(model.model.named_children()):
        if name not in ("adaptive_loop", "pkm"):
            mod.to(dtype=torch.bfloat16)
    if model.config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    attached_lora = _attach_trunk_lora(model, rank=32)
    model.to(device)
    if model.model.pkm is not None:
        model.model.pkm.place_table_on_cpu()
    set_attention_backend(model, "cudnn")
    print(f"[v3-1B] Attached Rank-32 trunk LoRA to {attached_lora} linear modules; VRAM allocated={torch.cuda.memory_allocated()/1e9:.2f} GB")

    judge = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=4096)
    wasi_cache: dict[tuple[str, str], dict[str, Any]] = {}
    mbpp_tasks, mt_read_rows, se_edit_rows = _load_dev_benchmarks()

    # Baseline dev evaluation before Phase V3-MidTrain
    pre_mbpp = _eval_mbpp_dev(model, tok, judge, mbpp_tasks, device, wasi_cache=wasi_cache)
    pre_tool = _eval_tool_dev(model, tok, mt_read_rows, se_edit_rows, device)
    print(f"[v3-1B] Pre-MidTrain dev: mbpp={pre_mbpp['passed']}/{pre_mbpp['total']}, mt_read={pre_tool['mt_read_ok']}/{pre_tool['mt_read_total']}, se_edit={pre_tool['se_old_changed_ok']}/{pre_tool['se_edit_total']}")

    # Snapshot exact pre-midtrain v3 delta/loop/pkm scales & projections in case dev-gate reverts
    pre_delta_snap = {
        "copy_logit_scale": model.delta_head.copy_logit_scale.detach().cpu().clone(),
        "copy_suppress_scale": model.delta_head.copy_suppress_scale.detach().cpu().clone(),
        "span_cont_scale": model.delta_head.span_cont_scale.detach().cpu().clone(),
        "mut_up": model.delta_head.mut_up.weight.detach().cpu().clone(),
        "msg_up": model.model.adaptive_loop.msg_up.weight.detach().cpu().clone(),
        "boundary_msg_up": model.model.adaptive_loop.boundary_msg_up.weight.detach().cpu().clone(),
        "val_proj": model.model.pkm.val_proj.weight.detach().cpu().clone(),
    }

    # Build 50/50 SFT + synthetic span-patch data
    print("[v3-1B] Building decontaminated SFT + synthetic span-patch corpus...")
    sft_rows, span_rows, data_stats = _build_synthetic_span_patch_rows(R13 / "data" / "sft_mix" / "train.jsonl", tok, max_length=1024)
    print(f"[v3-1B] Corpus ready: {data_stats}")
    assert sft_rows and span_rows, "Both clean SFT and synthetic span-patch pools must be nonempty"

    # Configure trainable parameters for Phase V3-MidTrain
    for p in model.parameters():
        p.requires_grad_(False)
    lora_params: list[nn.Parameter] = []
    v3_head_params: list[nn.Parameter] = []
    mtp_params: list[nn.Parameter] = []
    pkm_cpu_param: nn.Parameter | None = None

    for name, p in model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            p.requires_grad_(True)
            lora_params.append(p)
        elif name.startswith("mtp_heads."):
            p.requires_grad_(True)
            mtp_params.append(p)
        elif name.startswith("delta_head.") or name.startswith("model.adaptive_loop."):
            p.requires_grad_(True)
            v3_head_params.append(p)
        elif name == "model.pkm.value_embed.weight":
            p.requires_grad_(True)
            pkm_cpu_param = p
        elif name.startswith("model.pkm."):
            p.requires_grad_(True)
            v3_head_params.append(p)

    gpu_opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 3e-5, "weight_decay": 0.0},
            {"params": v3_head_params, "lr": 1e-4, "weight_decay": 0.0},
            {"params": mtp_params, "lr": 1.5e-4, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )
    cpu_opt = SparseCpuAdam(pkm_cpu_param, lr=2e-4) if pkm_cpu_param is not None else None

    rng = random.Random(130302)
    rng.shuffle(sft_rows)
    rng.shuffle(span_rows)
    sft_idx, span_idx = 0, 0
    mid_t0 = time.time()
    mid_steps_done = 0
    mid_losses: list[float] = []
    touched_accum: list[torch.Tensor] = []

    model.train()
    print(f"[Phase V3-MidTrain] Running up to {args.midtrain_steps} steps (grad_accum={args.grad_accum}, budget={args.midtrain_minutes} min)...")
    for step in range(args.midtrain_steps):
        if (time.time() - mid_t0) / 60.0 >= args.midtrain_minutes:
            break
        gpu_opt.zero_grad(set_to_none=True)
        if cpu_opt is not None:
            cpu_opt.zero_grad()
        touched_accum.clear()
        step_loss = 0.0
        for micro in range(args.grad_accum):
            if micro % 2 == 0:
                row = sft_rows[sft_idx % len(sft_rows)]
                sft_idx += 1
            else:
                row = span_rows[span_idx % len(span_rows)]
                span_idx += 1
            batch = collate_examples([row], tok.pad_token_id, device, causal_right_padding=False, padding_multiple=8)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch, use_cache=False)
                loss = out.loss / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.detach())
            if model.model.pkm is not None:
                ts = model.model.pkm.pop_touched_slots()
                if ts.numel() > 0:
                    touched_accum.append(ts)

        torch.nn.utils.clip_grad_norm_(lora_params + v3_head_params + mtp_params, 1.0)
        gpu_opt.step()
        if cpu_opt is not None and touched_accum:
            cpu_opt.step(torch.cat(touched_accum))
        mid_losses.append(step_loss)
        mid_steps_done += 1
        if mid_steps_done % 25 == 0:
            avg_l = sum(mid_losses[-25:]) / len(mid_losses[-25:])
            print(f"  [MidTrain] step={mid_steps_done}/{args.midtrain_steps}, avg_loss={avg_l:.4f}, elapsed={(time.time()-mid_t0):.1f}s")

    mid_elapsed = time.time() - mid_t0
    del gpu_opt, cpu_opt, lora_params, v3_head_params, mtp_params
    torch.cuda.empty_cache()

    post_mbpp = _eval_mbpp_dev(model, tok, judge, mbpp_tasks, device, wasi_cache=wasi_cache)
    post_tool = _eval_tool_dev(model, tok, mt_read_rows, se_edit_rows, device)
    print(f"[v3-1B] Post-MidTrain dev: mbpp={post_mbpp['passed']}/{post_mbpp['total']}, mt_read={post_tool['mt_read_ok']}/{post_tool['mt_read_total']}, se_edit={post_tool['se_old_changed_ok']}/{post_tool['se_edit_total']}")

    # Strict dev-gate for Rank-32 LoRA + delta/loop deltas
    pre_tool_sum = pre_tool["mt_read_ok"] + pre_tool["se_old_changed_ok"]
    post_tool_sum = post_tool["mt_read_ok"] + post_tool["se_old_changed_ok"]
    regressed = (post_mbpp["passed"] < pre_mbpp["passed"]) or (
        post_mbpp["passed"] == pre_mbpp["passed"] and post_tool_sum < pre_tool_sum
    )
    if regressed:
        print("[v3-1B] Dev-gate REVERTING trunk LoRA + delta_head/loop scales to pre-midtrain baseline!")
        _unwrap_trunk_lora(model, fold=False)
        with torch.no_grad():
            model.delta_head.copy_logit_scale.copy_(pre_delta_snap["copy_logit_scale"].to(model.delta_head.copy_logit_scale.device))
            model.delta_head.copy_suppress_scale.copy_(pre_delta_snap["copy_suppress_scale"].to(model.delta_head.copy_suppress_scale.device))
            model.delta_head.span_cont_scale.copy_(pre_delta_snap["span_cont_scale"].to(model.delta_head.span_cont_scale.device))
            model.delta_head.mut_up.weight.copy_(pre_delta_snap["mut_up"].to(model.delta_head.mut_up.weight.device))
            model.model.adaptive_loop.msg_up.weight.copy_(pre_delta_snap["msg_up"].to(model.model.adaptive_loop.msg_up.weight.device))
            model.model.adaptive_loop.boundary_msg_up.weight.copy_(pre_delta_snap["boundary_msg_up"].to(model.model.adaptive_loop.boundary_msg_up.weight.device))
            model.model.pkm.val_proj.weight.copy_(pre_delta_snap["val_proj"].to(model.model.pkm.val_proj.weight.device))
        midtrain_decision = "reverted"
    else:
        print("[v3-1B] Dev-gate ACCEPTED MidTrain weights; folding Rank-32 LoRA into base trunk weights...")
        _unwrap_trunk_lora(model, fold=True)
        midtrain_decision = "folded"
    del pre_delta_snap

    # Phase V3-LineCritic: collect G=4 WASI rollouts and train mental_compiler_head
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.mental_compiler_head.parameters():
        p.requires_grad_(True)

    critic_t0 = time.time()
    print(f"[Phase V3-LineCritic] Collecting G=4 WASI rollouts (budget <= {min(3.5, args.critic_minutes * 0.6):.1f} min)...")
    rollout_budget = min(3.5, args.critic_minutes * 0.6)
    trajectories, rollout_stats = _collect_line_critic_trajectories(model, tok, judge, device, rollout_budget)
    print(f"[Phase V3-LineCritic] Rollouts: {rollout_stats}")

    pass_trajs = [tr for tr in trajectories if tr["passed"] >= 0.5]
    fail_trajs = [tr for tr in trajectories if tr["passed"] < 0.5]
    critic_opt = torch.optim.AdamW(list(model.mental_compiler_head.parameters()), lr=3e-4, weight_decay=0.01)
    critic_rng = random.Random(130601)
    critic_losses: list[float] = []
    critic_steps_done = 0

    model.eval()
    model.mental_compiler_head.train()
    print(f"[Phase V3-LineCritic] Training LineExecutionCritic for up to {args.critic_steps} steps...")
    for step in range(args.critic_steps):
        if not trajectories or (time.time() - critic_t0) / 60.0 >= args.critic_minutes * 0.8:
            break
        if pass_trajs and fail_trajs:
            tr = critic_rng.choice(pass_trajs if step % 2 == 0 else fail_trajs)
        else:
            tr = critic_rng.choice(trajectories)
        inp = torch.tensor([tr["ids"]], dtype=torch.long, device=device)
        attn = torch.ones_like(inp)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
        critic_opt.zero_grad(set_to_none=True)
        loss = compute_line_critic_loss(
            model.mental_compiler_head,
            hs.detach().float(),
            tr["prompt_len"],
            passed=tr["passed"],
            fault_token_pos=tr["fault_token_pos"],
            is_noop=tr["is_noop"],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.mental_compiler_head.parameters()), 1.0)
        critic_opt.step()
        critic_losses.append(float(loss.detach()))
        critic_steps_done += 1

    model.mental_compiler_head.eval()
    critic_avg_loss = sum(critic_losses[-40:]) / max(1, len(critic_losses[-40:]))
    print(f"[Phase V3-LineCritic] Trained {critic_steps_done} steps, final avg loss={critic_avg_loss:.4f}")

    # Grid-search (critic_min_margin, critic_uncertainty_threshold, critic_fault_ceiling) on mbpp_dev (>= greedy)
    greedy_baseline = _eval_mbpp_dev(model, tok, judge, mbpp_tasks, device, use_v3=False, k=1, wasi_cache=wasi_cache)
    grid = [
        (0.05, 0.45, 0.55),
        (0.04, 0.55, 0.45),
        (0.03, 0.65, 0.40),
        (0.08, 0.35, 0.65),
        (0.15, 0.20, 0.80),
    ]
    grid_results: list[dict[str, Any]] = []
    best_cfg = grid[0]
    best_passed = -1
    for mm, ut, fc in grid:
        if (time.time() - t_start) / 60.0 >= 19.0:
            break
        res = _eval_mbpp_dev(
            model,
            tok,
            judge,
            mbpp_tasks,
            device,
            use_v3=True,
            k=4,
            newline_token_ids=nl_ids,
            min_margin=mm,
            uncertainty_threshold=ut,
            fault_ceiling=fc,
            wasi_cache=wasi_cache,
        )
        rec = {"min_margin": mm, "uncertainty_threshold": ut, "fault_ceiling": fc, **res}
        grid_results.append(rec)
        print(f"  [Grid] (mm={mm}, ut={ut}, fc={fc}) -> mbpp_dev {res['passed']}/{res['total']}")
        if res["passed"] > best_passed:
            best_passed = res["passed"]
            best_cfg = (mm, ut, fc)

    if best_passed < greedy_baseline["passed"]:
        # Conservative fallback: only branch on severe fault prediction with >= 0.50 survival margin
        best_cfg = (0.50, 0.05, 0.95)
        fallback_res = _eval_mbpp_dev(
            model,
            tok,
            judge,
            mbpp_tasks,
            device,
            use_v3=True,
            k=4,
            newline_token_ids=nl_ids,
            min_margin=best_cfg[0],
            uncertainty_threshold=best_cfg[1],
            fault_ceiling=best_cfg[2],
            wasi_cache=wasi_cache,
        )
        grid_results.append({"min_margin": best_cfg[0], "uncertainty_threshold": best_cfg[1], "fault_ceiling": best_cfg[2], "fallback": True, **fallback_res})
        best_passed = fallback_res["passed"]

    model.config.critic_min_margin = float(best_cfg[0])
    model.config.critic_uncertainty_threshold = float(best_cfg[1])
    model.config.critic_fault_ceiling = float(best_cfg[2])
    normalize_v3_config(model.config)

    # Save portable float32 HuggingFace checkpoint cleanly with all 4 sidecars
    print(f"[v3-1B] Saving portable FP32 checkpoint to {args.out_dir}...")
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").float()
    if model.config.tie_word_embeddings:
        model.tie_weights()
    if model.model.pkm is not None:
        model.model.pkm.place_table_on_cpu()
    set_attention_backend(model, "auto")
    torch.cuda.empty_cache()

    import transformers.modeling_utils as _tmu
    orig_safe_save = _tmu.safe_save_file
    _tmu.safe_save_file = _fast_windows_save_file
    try:
        model.save_pretrained(args.out_dir, safe_serialization=True, max_shard_size="200MB")
    finally:
        _tmu.safe_save_file = orig_safe_save

    tok.save_pretrained(args.out_dir)
    for sc in ("configuration_orrery.py", "modeling_orrery.py", "delta_core.py", "v3_core.py"):
        shutil.copy2(REPO / "orrery" / sc, args.out_dir / sc)
    lic = args.v2_dir / "LICENSE"
    if lic.is_file():
        shutil.copy2(lic, args.out_dir / "LICENSE")

    scrub_release_files(args.out_dir)
    hygiene_issues = audit_release_json(args.out_dir)
    assert hygiene_issues == [], f"Release hygiene failed: {hygiene_issues}"

    # Verify fresh AutoModelForCausalLM reload parity on CPU
    print("[v3-1B] Verifying AutoModelForCausalLM(..., trust_remote_code=True) reload parity...")
    reloaded = AutoModelForCausalLM.from_pretrained(args.out_dir, trust_remote_code=True, local_files_only=True, dtype=torch.float32)
    reloaded.eval()
    model.eval()
    probe = torch.tensor([probe_texts[0]], dtype=torch.long)
    with torch.no_grad():
        l1 = model(input_ids=probe, use_cache=False, return_logits=True).logits
        l2 = reloaded(input_ids=probe, use_cache=False, return_logits=True).logits
        reload_max_diff = float((l1 - l2).abs().max())
    del reloaded, l1, l2
    assert reload_max_diff < 1e-5, f"Reload parity mismatch: {reload_max_diff}"

    receipt = {
        "stage": "orrery-v3-1b",
        "source_v2": str(args.v2_dir),
        "out_dir": str(args.out_dir),
        "step0_parity": {"max_logit_diff": step0_max_diff, "greedy_matches": f"{greedy_matches}/24"},
        "data_stats": data_stats,
        "midtrain": {
            "steps_done": mid_steps_done,
            "grad_accum": args.grad_accum,
            "final_avg_loss": round(sum(mid_losses[-25:]) / max(1, len(mid_losses[-25:])), 6),
            "pre_dev": {"mbpp": pre_mbpp, "tool": pre_tool},
            "post_dev": {"mbpp": post_mbpp, "tool": post_tool},
            "gate_decision": midtrain_decision,
            "elapsed_s": round(mid_elapsed, 2),
        },
        "line_critic": {
            "rollouts": rollout_stats,
            "steps_done": critic_steps_done,
            "final_avg_loss": round(critic_avg_loss, 6),
            "greedy_mbpp_dev": greedy_baseline,
            "grid_results": grid_results,
            "selected_thresholds": {
                "critic_min_margin": model.config.critic_min_margin,
                "critic_uncertainty_threshold": model.config.critic_uncertainty_threshold,
                "critic_fault_ceiling": model.config.critic_fault_ceiling,
                "best_v3_mbpp_dev": best_passed,
            },
            "elapsed_s": round(time.time() - critic_t0, 2),
        },
        "release_hygiene": hygiene_issues,
        "reload_parity_max_diff": reload_max_diff,
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[v3-1B] COMPLETE in {receipt['total_elapsed_s']}s. Receipt written to {args.receipt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
