"""Stage-3 On-Policy WASI Execution RL, Real-Rollout MentalCompiler Calibration & F16 GGUF Export.

Phases:
  5a. Collect G=4 on-policy rollouts graded in WasmPythonJudge across mt_pool, se_pool, synth_pool.
  5b. Rank-32 Execution DPO (in-place LoRA bypass ref) + 0.25*SFT(y_w) + 25% replay; dev-gate merge.
  5c. Freeze trunk; train MentalCompilerHead on real post-DPO WASI rollout labels; calibrate
      (mc_min_margin, mc_uncertainty_threshold) on dev so K=4 >= K=1; save orrery-delta-v2-1b.
  5d. Export F16 GGUF of dense trunk weights with logit_softcap=30.0 + audit parity -> FIDELITY-R13.json.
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
import tempfile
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
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save as st_save
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
import transformers.modeling_utils as tmu

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
WORK = R13.parent
REPO = WORK / "publish-orrery" / "repository"
EVAL_DIR = Path(r"D:\CodexScratch\orrery-coder-20261201\eval")
F03_EVAL = EVAL_DIR / "foundation-03"
WASI_RUNTIME = EVAL_DIR / "wasm/runtime"
WASM_SITE = EVAL_DIR / "wasm/runtime-env/Lib/site-packages"

for p in (str(REPO), str(WASM_SITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orrery import export_gguf  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.delta_core import _score_candidate_sequence  # noqa: E402
from orrery.eval_coder import source_from_completion  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.posttrain_code import TOOL_CHAT_TEMPLATE, configure_chat_tokenizer, encode_conversation, encode_pair  # noqa: E402
from orrery.release_hygiene import audit_release_json, scrub_release_files  # noqa: E402
from orrery.sparse_lowrank import LowRankDownProjection  # noqa: E402
from orrery.tool_protocol import TOOL_SYSTEM, observation_content, parse_action, wire  # noqa: E402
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


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


@torch.no_grad()
def gen_text(model, tok, messages: list[dict], *, max_new_tokens: int, do_sample: bool, temperature: float = 0.5, seed: int = 42, device: torch.device) -> tuple[str, list[int], list[int]]:
    prefix = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    gen_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        if do_sample:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sample_kw = {"temperature": float(temperature), "top_p": 0.9} if do_sample else {}
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                use_cache=True,
                eos_token_id=eos,
                pad_token_id=tok.pad_token_id,
                **sample_kw,
            )
    finally:
        torch.random.set_rng_state(gen_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    resp_ids = out[0, len(prefix) :].tolist()
    txt = tok.decode(resp_ids, skip_special_tokens=True).strip()
    return txt, prefix, resp_ids


def check_wasi_tests(judge: WasmPythonJudge, code: str, tests: list[str], imports: list[str] | None = None) -> tuple[bool, dict]:
    imp = "\n".join(imports or [])
    full = (imp + "\n" + code).strip() if imp else code
    try:
        res = judge.check(full, tests)
        return bool(res.get("passed") is True), res
    except Exception as exc:
        return False, {"passed": False, "detail": str(exc)}


def collect_synth_rollouts(model, tok, judge: WasmPythonJudge, synth_pool: list[dict], device: torch.device, rng: random.Random) -> tuple[list[dict], list[dict], dict]:
    dpo_pairs: list[dict] = []
    mc_records: list[dict] = []
    passed_any = 0
    greedy_pass = 0
    temps = [None, 0.35, 0.55, 0.75]
    eos_tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]

    for idx, task in enumerate(synth_pool):
        msgs = [{"role": "user", "content": task["prompt"]}]
        cands = []
        for g_i, t in enumerate(temps):
            txt, prefix, resp_ids = gen_text(
                model, tok, msgs, max_new_tokens=300, do_sample=(t is not None),
                temperature=(t or 1.0), seed=13000 + idx * 17 + g_i, device=device,
            )
            leak = ('{"tool"' in txt or '"tool":' in txt)
            ok = False
            if not leak:
                try:
                    src = source_from_completion(txt)
                    ok, _ = check_wasi_tests(judge, src, task["tests"])
                except Exception:
                    ok = False
            rew = -1.0 if leak else (1.0 if ok else -0.5)
            # Ensure target ends with eos_tail
            clean_resp = [x for x in resp_ids if x != tok.pad_token_id]
            if not clean_resp or clean_resp[-1] not in eos_tail:
                clean_resp = clean_resp + eos_tail
            cands.append({"txt": txt, "ok": ok, "leak": leak, "rew": rew, "prefix": prefix, "resp_ids": clean_resp})
            if len(prefix) + len(clean_resp) <= 1536:
                mc_records.append({"full_ids": prefix + clean_resp, "prompt_len": len(prefix), "passed": 1.0 if ok else 0.0})

        if cands[0]["ok"]:
            greedy_pass += 1
        wins = [c for c in cands if c["ok"]]
        losses = [c for c in cands if not c["ok"]]
        if wins:
            passed_any += 1
        # Always include verified reference teacher as y_w if no sampled winner!
        if wins and losses:
            y_w = wins[0]["resp_ids"]
            y_l = sorted(losses, key=lambda c: c["rew"])[0]["resp_ids"]
            dpo_pairs.append({"bucket": "synth_onpolicy", "prefix": cands[0]["prefix"], "y_w": y_w, "y_l": y_l})
        elif not wins and losses:
            ref_ids = tok.encode(task["reference"].rstrip(), add_special_tokens=False) + eos_tail
            if len(cands[0]["prefix"]) + len(ref_ids) <= 1536:
                dpo_pairs.append({"bucket": "synth_teacher", "prefix": cands[0]["prefix"], "y_w": ref_ids, "y_l": losses[0]["resp_ids"]})
                mc_records.append({"full_ids": cands[0]["prefix"] + ref_ids, "prompt_len": len(cands[0]["prefix"]), "passed": 1.0})

    return dpo_pairs, mc_records, {"total": len(synth_pool), "greedy_pass": greedy_pass, "any4_pass": passed_any}


def collect_se_rollouts(model, tok, judge: WasmPythonJudge, se_pool: list[dict], device: torch.device) -> tuple[list[dict], list[dict], dict]:
    dpo_pairs: list[dict] = []
    mc_records: list[dict] = []
    passed_any = 0
    greedy_pass = 0
    temps = [None, 0.35, 0.55, 0.75]
    eos_tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]

    for idx, task in enumerate(se_pool):
        path = task["path"]
        src = task["source"]
        is_working = bool(task["is_working"])
        ok_src, _ = check_wasi_tests(judge, src, task["tests"])
        test_obs = observation_content({"tool": "tests", "ok": ok_src, "status": "passed" if ok_src else "failed", "returncode": 0 if ok_src else 1, "stdout": ""})
        msgs = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": f"Inspect {path}. If already correct, finish; otherwise apply minimal edit.\n{task['request']}"},
            {"role": "assistant", "content": wire({"tool": "read", "args": {"path": path}})},
            {"role": "tool", "content": observation_content({"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": src})},
            {"role": "assistant", "content": wire({"tool": "tests", "args": {}})},
            {"role": "tool", "content": test_obs},
        ]
        cands = []
        for g_i, t in enumerate(temps):
            txt, prefix, resp_ids = gen_text(
                model, tok, msgs, max_new_tokens=192, do_sample=(t is not None),
                temperature=(t or 1.0), seed=23000 + idx * 17 + g_i, device=device,
            )
            ok = False
            rew = -1.0
            try:
                act = parse_action(txt)
                if is_working:
                    ok = act["tool"] == "final"
                    rew = 1.0 if ok else -1.0
                else:
                    if act["tool"] == "edit" and act["args"].get("old") and act["args"].get("old") != act["args"].get("new") and act["args"].get("old") in src:
                        edited = src.replace(act["args"]["old"], act["args"]["new"], 1)
                        ok, _ = check_wasi_tests(judge, edited, task["tests"])
                        rew = 1.0 if ok else -0.4
                    else:
                        rew = -1.0
            except Exception:
                ok = False
                rew = -1.0
            clean_resp = [x for x in resp_ids if x != tok.pad_token_id]
            if not clean_resp or clean_resp[-1] not in eos_tail:
                clean_resp = clean_resp + eos_tail
            cands.append({"ok": ok, "rew": rew, "prefix": prefix, "resp_ids": clean_resp})
            if len(prefix) + len(clean_resp) <= 1536:
                mc_records.append({"full_ids": prefix + clean_resp, "prompt_len": len(prefix), "passed": 1.0 if ok else 0.0})

        if cands[0]["ok"]:
            greedy_pass += 1
        wins = [c for c in cands if c["ok"]]
        losses = [c for c in cands if not c["ok"]]
        if wins:
            passed_any += 1
        if wins and losses:
            dpo_pairs.append({"bucket": "se_onpolicy", "prefix": cands[0]["prefix"], "y_w": wins[0]["resp_ids"], "y_l": sorted(losses, key=lambda c: c["rew"])[0]["resp_ids"]})
        elif not wins and losses:
            if is_working:
                teacher_str = wire({"tool": "final", "args": {"answer": "Already correct; tests pass.", "confidence": "high", "status": "complete"}})
            else:
                teacher_str = wire({"tool": "edit", "args": {"path": path, "old": task["old_line"], "new": task["new_line"]}})
            t_ids = tok.encode(teacher_str, add_special_tokens=False) + eos_tail
            if len(cands[0]["prefix"]) + len(t_ids) <= 1536:
                dpo_pairs.append({"bucket": "se_teacher", "prefix": cands[0]["prefix"], "y_w": t_ids, "y_l": losses[0]["resp_ids"]})
                mc_records.append({"full_ids": cands[0]["prefix"] + t_ids, "prompt_len": len(cands[0]["prefix"]), "passed": 1.0})

    return dpo_pairs, mc_records, {"total": len(se_pool), "greedy_pass": greedy_pass, "any4_pass": passed_any}


def run_one_mt_episode(model, tok, judge: WasmPythonJudge, task: dict, *, do_sample: bool, temp: float, seed: int, device: torch.device) -> dict:
    files = dict(task["sandbox_files"])
    path = task["path"]
    msgs = [
        {"role": "system", "content": TOOL_SYSTEM},
        {"role": "user", "content": task["request"]},
    ]
    seen_read = False
    edited = False
    tests_after_edit = False
    premature_final = False
    bad_json = False
    called_final = False
    t0_prefix = None
    t0_resp = None
    eos_tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]

    for turn in range(5):
        txt, prefix, resp_ids = gen_text(
            model, tok, msgs, max_new_tokens=160, do_sample=do_sample,
            temperature=temp, seed=seed + turn * 31, device=device,
        )
        clean_resp = [x for x in resp_ids if x != tok.pad_token_id]
        if not clean_resp or clean_resp[-1] not in eos_tail:
            clean_resp = clean_resp + eos_tail
        if turn == 0:
            t0_prefix = prefix
            t0_resp = clean_resp
        try:
            act = parse_action(txt)
        except Exception:
            bad_json = True
            break
        tool = act["tool"]
        args = act["args"]
        if tool == "final":
            called_final = True
            if not seen_read or (edited and not tests_after_edit):
                premature_final = True
            break
        if tool == "read":
            p = str(args.get("path", ""))
            if p in files:
                if p == path:
                    seen_read = True
                obs = {"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": files[p]}
            else:
                obs = {"tool": "read", "ok": False, "status": "not_found", "returncode": 1, "stdout": "", "stderr": "missing"}
        elif tool == "docs":
            q = str(args.get("query", ""))
            rm = files.get("README.md", "")
            if rm and any(w in rm.lower() for w in q.lower().split()[:2]):
                obs = {"tool": "docs", "ok": True, "status": "ok", "returncode": 0, "stdout": rm[:600]}
            else:
                obs = {"tool": "docs", "ok": False, "status": "not_found", "returncode": 1, "stdout": "", "stderr": "not_found"}
        elif tool == "tests":
            ok_t, res_t = check_wasi_tests(judge, files[path], task["tests"])
            if edited and ok_t:
                tests_after_edit = True
            obs = {"tool": "tests", "ok": ok_t, "status": "passed" if ok_t else "failed", "returncode": 0 if ok_t else 1, "stdout": res_t.get("detail") or ("passed" if ok_t else "failed")}
        elif tool == "edit":
            ep = str(args.get("path", ""))
            old_s = str(args.get("old", ""))
            new_s = str(args.get("new", ""))
            if ep == path and old_s and old_s != new_s and files[ep].count(old_s) == 1:
                files[ep] = files[ep].replace(old_s, new_s, 1)
                edited = True
                tests_after_edit = False
                obs = {"tool": "edit", "ok": True, "status": "ok", "returncode": 0, "stdout": ""}
            else:
                obs = {"tool": "edit", "ok": False, "status": "failed", "returncode": 1, "stdout": "", "stderr": "no_unique_match"}
        else:
            obs = {"tool": "shell", "ok": True, "status": "ok", "returncode": 0, "stdout": "\n".join(sorted(files.keys()))}
        msgs.append({"role": "assistant", "content": wire(act)})
        msgs.append({"role": "tool", "content": observation_content(obs)})

    final_ok, _ = check_wasi_tests(judge, files[path], task["tests"])
    if bad_json or premature_final:
        rew = -1.0
    elif final_ok and seen_read and tests_after_edit and called_final:
        rew = 1.0
    elif final_ok:
        rew = 0.5
    else:
        rew = -0.5

    # Tokenize final trajectory snippet for MC calibration
    if len(msgs) >= 3:
        last_asst = msgs[-1]["content"] if msgs[-1]["role"] == "assistant" else wire({"tool": "final", "args": {"answer": "done", "confidence": "high", "status": "complete"}})
        ctx = msgs[:-1] if msgs[-1]["role"] == "assistant" else msgs
        last_p = tok.apply_chat_template(ctx, tokenize=True, add_generation_prompt=True, return_dict=False)
        last_r = tok.encode(last_asst, add_special_tokens=False) + eos_tail
    else:
        last_p = t0_prefix or []
        last_r = t0_resp or []

    return {
        "ok": final_ok and rew > 0.0,
        "rew": rew,
        "t0_prefix": t0_prefix,
        "t0_resp": t0_resp,
        "full_ids": (last_p + last_r) if (last_p and len(last_p) + len(last_r) <= 1536) else None,
        "prompt_len": len(last_p) if last_p else 0,
    }


def collect_mt_rollouts(model, tok, judge: WasmPythonJudge, mt_pool: list[dict], device: torch.device) -> tuple[list[dict], list[dict], dict]:
    dpo_pairs: list[dict] = []
    mc_records: list[dict] = []
    greedy_pass = 0
    any4_pass = 0
    temps = [None, 0.35, 0.55, 0.75]
    eos_tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]

    for idx, task in enumerate(mt_pool):
        eps = []
        for g_i, t in enumerate(temps):
            ep = run_one_mt_episode(
                model, tok, judge, task, do_sample=(t is not None), temp=(t or 1.0),
                seed=33000 + idx * 47 + g_i, device=device,
            )
            eps.append(ep)
            if ep["full_ids"] is not None:
                mc_records.append({"full_ids": ep["full_ids"], "prompt_len": ep["prompt_len"], "passed": 1.0 if ep["ok"] else 0.0})

        if eps[0]["ok"]:
            greedy_pass += 1
        wins = [e for e in eps if e["ok"]]
        losses = [e for e in eps if not e["ok"]]
        if wins:
            any4_pass += 1

        path = task["path"]
        broken = task["sandbox_files"][path]
        t0_p = eps[0]["t0_prefix"]
        t0_read = tok.encode(wire({"tool": "read", "args": {"path": path}}), add_special_tokens=False) + eos_tail
        if wins and losses:
            if eps[0]["rew"] < 0.0 and eps[0]["t0_resp"] != t0_read:
                dpo_pairs.append({"bucket": "mt_t0_read", "prefix": t0_p, "y_w": t0_read, "y_l": eps[0]["t0_resp"]})
        elif losses:
            # Teach BOTH Turn-0 read AND edit turn!
            worst_l = sorted(losses, key=lambda e: e["rew"])[0]
            if worst_l["t0_resp"] and worst_l["t0_resp"] != t0_read:
                dpo_pairs.append({"bucket": "mt_teacher_t0", "prefix": t0_p, "y_w": t0_read, "y_l": worst_l["t0_resp"]})
            edit_msgs = [
                {"role": "system", "content": TOOL_SYSTEM},
                {"role": "user", "content": task["request"]},
                {"role": "assistant", "content": wire({"tool": "read", "args": {"path": path}})},
                {"role": "tool", "content": observation_content({"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": broken})},
                {"role": "assistant", "content": wire({"tool": "tests", "args": {}})},
                {"role": "tool", "content": observation_content({"tool": "tests", "ok": False, "status": "failed", "returncode": 1, "stdout": ""})},
            ]
            ed_p = tok.apply_chat_template(edit_msgs, tokenize=True, add_generation_prompt=True, return_dict=False)
            ed_w = tok.encode(wire({"tool": "edit", "args": {"path": path, "old": task["old_line"], "new": task["new_line"]}}), add_special_tokens=False) + eos_tail
            ed_bad = tok.encode(wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}}), add_special_tokens=False) + eos_tail
            if len(ed_p) + len(ed_w) <= 1536:
                dpo_pairs.append({"bucket": "mt_teacher_edit", "prefix": ed_p, "y_w": ed_w, "y_l": ed_bad})

    return dpo_pairs, mc_records, {"total": len(mt_pool), "greedy_pass": greedy_pass, "any4_pass": any4_pass}


def seq_logprob(model, full_ids: torch.Tensor, prompt_len: int, cap: float) -> torch.Tensor:
    keep = int(full_ids.shape[1] - (prompt_len - 1))
    logits = model(input_ids=full_ids, logits_to_keep=keep, use_cache=False).logits[0, :-1].float()
    targets = full_ids[0, prompt_len:]
    return -F.cross_entropy(logits, targets, reduction="sum")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-dir", type=Path, default=R13 / "checkpoints/stage2-delta-v2-1b")
    ap.add_argument("--rl-dir", type=Path, default=R13 / "data/rl_pools")
    ap.add_argument("--sft-dir", type=Path, default=R13 / "data/sft_mix")
    ap.add_argument("--out-dir", type=Path, default=R13 / "checkpoints/orrery-delta-v2-1b")
    ap.add_argument("--gguf-out", type=Path, default=R13 / "runtime/orrery-1b-r13-f16.gguf")
    ap.add_argument("--dpo-steps", type=int, default=260)
    ap.add_argument("--mc-steps", type=int, default=340)
    ap.add_argument("--max-minutes", type=float, default=29.0)
    ap.add_argument("--seed", type=int, default=1303)
    ap.add_argument("--phase5d-only", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    if args.phase5d_only:
        tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.out_dir, local_files_only=True), True)
        net_cpu = AutoModelForCausalLM.from_pretrained(args.out_dir, local_files_only=True, trust_remote_code=True, dtype=torch.float32)
        net_cpu.eval()
        net_cpu.tie_weights()
        return _run_phase5d(args, tok, net_cpu)

    device = torch.device("cuda")
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.stage2_dir, local_files_only=True), True)
    cap = 30.0

    # 1. Load model
    net = AutoModelForCausalLM.from_pretrained(args.stage2_dir, local_files_only=True, trust_remote_code=True, dtype=torch.float32).to(device)
    net.tie_weights()
    net.eval()
    pkm = getattr(getattr(net, "model", None), "pkm", None)
    if pkm is not None:
        pkm.place_table_on_cpu()
    mod_obj = sys.modules[net.__class__.__module__]
    mod_obj.set_attention_backend(net, "cudnn")

    mt_pool = load_jsonl(args.rl_dir / "mt_pool.jsonl")
    se_pool = load_jsonl(args.rl_dir / "se_pool.jsonl")
    synth_pool = load_jsonl(args.rl_dir / "synth_pool.jsonl")
    mbpp_dev = json.loads((F03_EVAL / "mbpp/development/suite.json").read_text(encoding="utf-8"))["tasks"]
    sft_train_raw = load_jsonl(args.sft_dir / "train.jsonl")
    sft_dev_raw = load_jsonl(args.sft_dir / "dev.jsonl")

    replay_items: list[dict] = []
    for r in sft_train_raw:
        if len(replay_items) >= 400:
            break
        if r.get("category") in ("working_control", "qa_project", "mt_working", "python_synthesis"):
            is_tool = r.get("target_format", "tool") == "tool"
            try:
                it = encode_conversation(tok, r["messages"], r["response"], 1024, tool_mode=is_tool) if "messages" in r else encode_pair(tok, r["prompt"], r["response"], 1024, tool_mode=is_tool)
                if it is not None:
                    first = next(i for i, x in enumerate(it["labels"]) if x != -100)
                    replay_items.append({"ids": it["input_ids"], "first": first})
            except Exception:
                pass

    # Phase 5a: Collect G=4 on-policy WASI rollouts
    print("[Phase 5a] Collecting G=4 WASI-graded on-policy rollouts...", flush=True)
    judge = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=2048)
    try:
        mt_dpo, _, mt_stat = collect_mt_rollouts(net, tok, judge, mt_pool[:18], device)
        se_dpo, _, se_stat = collect_se_rollouts(net, tok, judge, se_pool[:30], device)
        sy_dpo, _, sy_stat = collect_synth_rollouts(net, tok, judge, synth_pool[:36], device, rng)
    finally:
        judge.close()

    all_dpo = mt_dpo + se_dpo + sy_dpo
    rng.shuffle(all_dpo)
    print(json.dumps({
        "phase5a_done": True,
        "mt_stat": mt_stat,
        "se_stat": se_stat,
        "synth_stat": sy_stat,
        "total_dpo_pairs": len(all_dpo),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }), flush=True)

    # Measure pre-DPO dev score (MBPP-dev WASI + R13 dev read/edit probes)
    def eval_rl_dev(model) -> dict:
        was_t = model.training
        model.eval()
        ok_mbpp = 0
        leaks = 0
        j_ev = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=2048)
        try:
            for t in mbpp_dev:
                txt, _, _ = gen_text(model, tok, [{"role": "user", "content": t["prompt"]}], max_new_tokens=360, do_sample=False, device=device)
                if '{"tool"' in txt or '"tool":' in txt:
                    leaks += 1
                try:
                    ok_t, _ = check_wasi_tests(j_ev, source_from_completion(txt), t["tests"], t.get("test_imports"))
                    if ok_t:
                        ok_mbpp += 1
                except Exception:
                    pass
        finally:
            j_ev.close()

        mt_r_ok = 0
        se_e_ok = 0
        mt_probe = [r for r in sft_dev_raw if r.get("stage") == "mt_read"][:12]
        se_probe = [r for r in sft_dev_raw if r.get("stage") in ("single_edit", "mt_edit1")][:12]
        for r in mt_probe:
            txt, _, _ = gen_text(model, tok, r["messages"], max_new_tokens=120, do_sample=False, device=device)
            try:
                if parse_action(txt)["tool"] == "read":
                    mt_r_ok += 1
            except Exception:
                pass
        for r in se_probe:
            txt, _, _ = gen_text(model, tok, r["messages"], max_new_tokens=160, do_sample=False, device=device)
            try:
                act = parse_action(txt)
                if act["tool"] == "edit" and act["args"].get("old") == r.get("old_line") and act["args"].get("old") != act["args"].get("new"):
                    se_e_ok += 1
            except Exception:
                pass
        model.train(was_t)
        return {"mbpp_dev_passed": ok_mbpp, "mbpp_dev_leaks": leaks, "mt_read_ok": mt_r_ok, "se_edit_ok": se_e_ok}

    pre_dpo_dev = eval_rl_dev(net)
    print(json.dumps({"pre_dpo_dev": pre_dpo_dev}), flush=True)

    # Phase 5b: Execution DPO (Rank-32 LoRA, using scale=0.0 bypass as exact pi_ref!)
    dpo_accepted = False
    if all_dpo:
        net.requires_grad_(False)
        lora_mods: list[LowRankDownProjection] = []
        for name, layer in list(net.named_modules()):
            if name.startswith("model.trunk.") and name.rsplit(".", 1)[-1] in TARGET_PROJECTIONS and isinstance(layer, nn.Linear):
                owner, leaf = name.rsplit(".", 1)
                wrap = LowRankDownProjection(layer, rank=32)
                setattr(net.get_submodule(owner), leaf, wrap)
                lora_mods.append(wrap)
        lora_params = [p for m in lora_mods for p in (m.lora_A, m.lora_B)]
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        opt_dpo = torch.optim.AdamW(lora_params, lr=1.0e-5, betas=(0.9, 0.95), weight_decay=0.01)
        grad_accum = 4
        beta = 0.1
        dpo_t0 = time.monotonic()
        for step in range(1, args.dpo_steps + 1):
            if step > 120 and (time.monotonic() - dpo_t0) / 60.0 >= 9.0:
                break
            net.train()
            opt_dpo.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                if rng.random() < 0.25 and replay_items:
                    rp = rng.choice(replay_items)
                    ids = torch.tensor([rp["ids"]], dtype=torch.long, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        lp = seq_logprob(net, ids, rp["first"], cap)
                        loss = (-lp / max(1, len(rp["ids"]) - rp["first"])) / float(grad_accum)
                    loss.backward()
                else:
                    dp = rng.choice(all_dpo)
                    w_ids = torch.tensor([dp["prefix"] + dp["y_w"]], dtype=torch.long, device=device)
                    l_ids = torch.tensor([dp["prefix"] + dp["y_l"]], dtype=torch.long, device=device)
                    plen = len(dp["prefix"])
                    # Reference logprobs with LoRA bypassed (scale=0.0, no_grad)
                    for lm in lora_mods:
                        lm.scale = 0.0
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        ref_w = seq_logprob(net, w_ids, plen, cap).detach()
                        ref_l = seq_logprob(net, l_ids, plen, cap).detach()
                    for lm in lora_mods:
                        lm.scale = 1.0
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        pol_w = seq_logprob(net, w_ids, plen, cap)
                        pol_l = seq_logprob(net, l_ids, plen, cap)
                        dpo_loss = -F.logsigmoid(beta * ((pol_w - ref_w) - (pol_l - ref_l)))
                        sft_anc = -pol_w / max(1, len(dp["y_w"]))
                        loss = (dpo_loss + 0.25 * sft_anc) / float(grad_accum)
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0, error_if_nonfinite=True)
            opt_dpo.step()
            opt_dpo.zero_grad(set_to_none=True)

        post_dpo_dev = eval_rl_dev(net)
        print(json.dumps({"post_dpo_dev": post_dpo_dev}), flush=True)
        pre_key = (pre_dpo_dev["mbpp_dev_passed"] * 2 + pre_dpo_dev["mt_read_ok"] + pre_dpo_dev["se_edit_ok"], -pre_dpo_dev["mbpp_dev_leaks"])
        post_key = (post_dpo_dev["mbpp_dev_passed"] * 2 + post_dpo_dev["mt_read_ok"] + post_dpo_dev["se_edit_ok"], -post_dpo_dev["mbpp_dev_leaks"])
        dpo_accepted = post_key >= pre_key

        with torch.no_grad():
            for name, mod in list(net.named_modules()):
                if isinstance(mod, LowRankDownProjection):
                    owner, leaf = name.rsplit(".", 1)
                    if dpo_accepted:
                        w_new = mod.weight.data + (mod.lora_B.data.to(mod.weight.dtype) @ mod.lora_A.data.to(mod.weight.dtype)) * float(mod.scale)
                    else:
                        w_new = mod.weight.data
                    lin = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None), device=mod.weight.device, dtype=mod.weight.dtype)
                    lin.weight.copy_(w_new)
                    if mod.bias is not None:
                        lin.bias.copy_(mod.bias.data)
                    setattr(net.get_submodule(owner), leaf, lin)
        del opt_dpo, lora_params, lora_mods
        net.tie_weights()
        gc.collect()
        torch.cuda.empty_cache()

    # Phase 5c: Real-Rollout MentalCompilerHead Calibration on post-DPO model!
    print("[Phase 5c] Collecting fresh post-DPO rollouts for MentalCompilerHead calibration...", flush=True)
    j_mc = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=2048)
    try:
        _, mc_mt, _ = collect_mt_rollouts(net, tok, j_mc, mt_pool[:14], device)
        _, mc_se, _ = collect_se_rollouts(net, tok, j_mc, se_pool[:20], device)
        _, mc_sy, _ = collect_synth_rollouts(net, tok, j_mc, synth_pool[:28], device, rng)
    finally:
        j_mc.close()

    mc_data = mc_mt + mc_se + mc_sy
    rng.shuffle(mc_data)
    mc_train = mc_data[: int(0.8 * len(mc_data))]
    mc_val = mc_data[int(0.8 * len(mc_data)) :]
    pos_cnt = sum(1 for x in mc_train if x["passed"] > 0.5)
    neg_cnt = len(mc_train) - pos_cnt

    net.requires_grad_(False)
    for p in net.mental_compiler_head.parameters():
        p.requires_grad_(True)
    opt_mc = torch.optim.AdamW(list(net.mental_compiler_head.parameters()), lr=3e-4, weight_decay=0.01)

    mc_t0 = time.monotonic()
    for step in range(1, args.mc_steps + 1):
        if not mc_train or (step > 160 and (time.monotonic() - mc_t0) / 60.0 >= 5.0):
            break
        item = rng.choice(mc_train)
        ids = torch.tensor([item["full_ids"]], dtype=torch.long, device=device)
        plen = int(item["prompt_len"])
        tgt = float(item["passed"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            h = net.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state.detach()
        net.mental_compiler_head.train()
        opt_mc.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            mc_logits, _ = net.mental_compiler_head(h)
        resp_l = mc_logits[0, plen - 1 : -1, 0].float()
        if resp_l.numel() == 0:
            continue
        loss_all = F.binary_cross_entropy_with_logits(resp_l, torch.full_like(resp_l, tgt))
        tail_l = resp_l[-min(4, resp_l.numel()) :]
        loss_tail = F.binary_cross_entropy_with_logits(tail_l, torch.full_like(tail_l, tgt))
        loss = 0.4 * loss_all + 0.6 * loss_tail
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(net.mental_compiler_head.parameters()), 1.0)
        opt_mc.step()
    opt_mc.zero_grad(set_to_none=True)
    net.eval()

    # Evaluate MentalCompiler discrimination on held-out real rollout validation split
    val_pos_scores, val_neg_scores = [], []
    with torch.no_grad():
        for it in mc_val:
            ids = torch.tensor([it["full_ids"]], dtype=torch.long, device=device)
            sc = _score_candidate_sequence(net, ids, int(it["prompt_len"]), pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            if it["passed"] > 0.5:
                val_pos_scores.append(sc["mc_score"])
            else:
                val_neg_scores.append(sc["mc_score"])

    # Grid-search (mc_min_margin, mc_uncertainty_threshold) once on cached K=4 dev rollouts
    cached_dev_candidates = []
    j_cal = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=2048)
    try:
        for idx, t in enumerate(mbpp_dev):
            msgs = [{"role": "user", "content": t["prompt"]}]
            row_c = []
            for d_i, temp in enumerate((None, 0.25, 0.45, 0.65)):
                txt, prefix, resp_ids = gen_text(
                    net, tok, msgs, max_new_tokens=360, do_sample=(temp is not None),
                    temperature=(temp or 1.0), seed=43000 + idx * 17 + d_i, device=device,
                )
                ok = False
                if '{"tool"' not in txt and '"tool":' not in txt:
                    try:
                        ok, _ = check_wasi_tests(j_cal, source_from_completion(txt), t["tests"], t.get("test_imports"))
                    except Exception:
                        ok = False
                full_ids = torch.tensor([prefix + resp_ids], dtype=torch.long, device=device)
                sc_info = _score_candidate_sequence(net, full_ids, len(prefix), pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                row_c.append({"mc_score": sc_info["mc_score"], "passed": ok})
            cached_dev_candidates.append(row_c)
    finally:
        j_cal.close()

    k1_dev_pass = sum(1 for row_c in cached_dev_candidates if row_c[0]["passed"])
    best_cfg = (0.04, 0.85)
    best_grid_score = (-1, 0)
    for mm in (0.01, 0.02, 0.04, 0.06, 0.10):
        for ut in (0.65, 0.75, 0.85, 0.95, 1.01):
            wins = 0
            early_exits = 0
            for row_c in cached_dev_candidates:
                c0 = row_c[0]
                if c0["mc_score"] >= ut:
                    chosen = c0
                    early_exits += 1
                else:
                    best_alt = max(row_c[1:], key=lambda x: x["mc_score"])
                    chosen = best_alt if (best_alt["mc_score"] - c0["mc_score"]) >= mm else c0
                if chosen["passed"]:
                    wins += 1
            key = (wins, early_exits, mm)
            if key > best_grid_score:
                best_grid_score = key
                best_cfg = (mm, ut)

    net.config.mc_min_margin = float(best_cfg[0])
    net.config.mc_uncertainty_threshold = float(best_cfg[1])

    mc_receipt = {
        "schema": "orrery-r13-mc-calibration-v1",
        "mc_train_count": len(mc_train),
        "mc_train_pos": pos_cnt,
        "mc_train_neg": neg_cnt,
        "mc_val_count": len(mc_val),
        "val_pos_mean": round(sum(val_pos_scores) / max(1, len(val_pos_scores)), 4),
        "val_neg_mean": round(sum(val_neg_scores) / max(1, len(val_neg_scores)), 4),
        "k1_mbpp_dev_pass": k1_dev_pass,
        "k4_calibrated_mbpp_dev_pass": int(best_grid_score[0]),
        "k4_early_exits": int(best_grid_score[1]),
        "calibrated_mc_min_margin": float(net.config.mc_min_margin),
        "calibrated_mc_uncertainty_threshold": float(net.config.mc_uncertainty_threshold),
    }
    print(json.dumps({"mc_calibration": mc_receipt}), flush=True)

    # Save final Checkpoint + Sidecars + Receipts
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    net_cpu = net.to("cpu")
    del net
    gc.collect()
    torch.cuda.empty_cache()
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
        net_cpu.save_pretrained(args.out_dir, safe_serialization=True, max_shard_size="200MB")
    finally:
        tmu.safe_save_file = orig_save
    tok.save_pretrained(args.out_dir)
    for fn in ("generation_config.json", "chat_template.jinja", "LICENSE"):
        sf = args.stage2_dir / fn
        if sf.is_file():
            shutil.copy2(sf, args.out_dir / fn)
    for fn in SIDECAR_FILES:
        shutil.copy2(REPO / "orrery" / fn, args.out_dir / fn)
    scrub_release_files(args.out_dir)
    problems = audit_release_json(args.out_dir)
    if problems:
        raise ValueError(f"Release hygiene problems: {problems}")

    save_json(HERE / "MC-CALIBRATION-RECEIPT.json", mc_receipt)
    save_json(HERE / "STAGE3-RL-RECEIPT.json", {
        "schema": "orrery-r13-stage3-rl-receipt-v1",
        "phase5a_rollouts": {"mt": mt_stat, "se": se_stat, "synth": sy_stat, "total_dpo_pairs": len(all_dpo)},
        "dpo_accepted": dpo_accepted,
        "pre_dpo_dev": pre_dpo_dev,
        "mc_calibration": mc_receipt,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    })

    return _run_phase5d(args, tok, net_cpu)


def _run_phase5d(args, tok, net_cpu) -> int:
    import transformers.modeling_utils as tmu
    from safetensors.torch import save as st_save

    def _fast_save(tensors, filename, metadata=None):
        blob = st_save({k: v.contiguous() for k, v in tensors.items()}, metadata=metadata)
        tmp_f = f"{filename}.tmp"
        with open(tmp_f, "wb") as handle:
            handle.write(blob)
        os.replace(tmp_f, filename)

    # Phase 5d: Export F16 GGUF from merged dense trunk weights + Fidelity audit!
    print("[Phase 5d] Exporting F16 GGUF and verifying header + parity...", flush=True)
    args.gguf_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.gguf_out.parent, prefix=".gguf-stage-") as stage_tmp:
        dense_dir = Path(stage_tmp) / "dense_trunk"
        from orrery.configuration_orrery import OrreryConfig
        from orrery.modeling_orrery import OrreryForCausalLM

        dense_cfg = OrreryConfig(
            **{
                **{k: v for k, v in net_cpu.config.to_dict().items() if k not in ("num_hidden_layers", "transformers_version", "_name_or_path")},
                "use_adaptive_loop": False,
                "use_loop_cond": False,
                "use_delta_head": False,
                "use_pkm_memory": False,
                "use_mental_compiler": False,
                "use_span_delta": False,
                "use_boundary_deliberation": False,
                "use_line_critic": False,
                "use_key_ridge_vault": False,
                "mtp_steps": 0,
            }
        )
        dense_model = OrreryForCausalLM(dense_cfg)
        trunk_sd = {
            k: v.detach().cpu()
            for k, v in net_cpu.state_dict().items()
            if k.startswith(("model.embed_tokens.", "model.trunk.", "model.norm.", "lm_head."))
        }
        missing, unexpected = dense_model.load_state_dict(trunk_sd, strict=True)
        assert not missing and not unexpected
        dense_model.tie_weights()
        orig_save = tmu.safe_save_file
        tmu.safe_save_file = _fast_save
        try:
            dense_model.save_pretrained(dense_dir, safe_serialization=True, max_shard_size="200MB")
        finally:
            tmu.safe_save_file = orig_save
        tok.save_pretrained(dense_dir)
        for fn in ("generation_config.json", "chat_template.jinja"):
            sf = args.out_dir / fn
            if sf.is_file():
                shutil.copy2(sf, dense_dir / fn)

        orig_tokens = export_gguf._load_tokenizer_payload
        orig_writer = export_gguf.GGUFWriter

        def _load_tok(*vals, **kw):
            pl = orig_tokens(*vals, **kw)
            pl["chat_template"] = TOOL_CHAT_TEMPLATE.replace("{{ bos_token }}", "", 1) if pl["add_bos_token"] else TOOL_CHAT_TEMPLATE
            return pl

        class _OrreryGGUFWriter(orig_writer):
            def __init__(self, *vals, **kw):
                super().__init__(*vals, **kw)
                self.add_float32("orrery.required_final_logit_softcap", 30.0)
                self.add_string("orrery.runtime_contract", "Apply float32 30*tanh(raw_logits/30) before sampling.")

        export_gguf.GGUFWriter = _OrreryGGUFWriter
        export_gguf._load_tokenizer_payload = _load_tok
        try:
            exp_info = export_gguf.export_orrery_to_gguf(
                dense_dir, args.gguf_out, outtype="f16", model_name="Orrery-Delta-v2 1.0B Round-13 Dense Trunk", allow_softcap_drop=True
            )
        finally:
            export_gguf.GGUFWriter = orig_writer
            export_gguf._load_tokenizer_payload = orig_tokens

        header = export_gguf.read_gguf_header(args.gguf_out)
        meta = header["metadata"]
        assert meta.get("general.architecture") == "qwen3"
        assert abs(float(meta.get("orrery.required_final_logit_softcap", 0.0)) - 30.0) < 1e-6

        # Probe dense_model CPU FP32 vs F16 cast logits parity across 4 prompts
        probe_txts = [
            "def add(a, b): return a + b",
            "Repair solution.py where idx is off by one.",
            "Inspect pkg/parser.py",
            '{"tool":"read","args":{"path":"solution.py"}}',
        ]
        max_f16_err = 0.0
        dense_model.eval()
        dense_f16 = OrreryForCausalLM.from_pretrained(dense_dir, local_files_only=True, dtype=torch.float16)
        dense_f16.eval()
        top1_matches = 0
        with torch.no_grad():
            for pt in probe_txts:
                p_ids = torch.tensor([tok.apply_chat_template([{"role": "user", "content": pt}], tokenize=True, add_generation_prompt=True, return_dict=False)], dtype=torch.long)
                l32 = dense_model(input_ids=p_ids, use_cache=False, return_logits=True).logits[:, -1, :].float()
                l16 = dense_f16(input_ids=p_ids, use_cache=False, return_logits=True).logits[:, -1, :].float()
                max_f16_err = max(max_f16_err, float((l32 - l16).abs().max().item()))
                if int(l32.argmax(dim=-1)) == int(l16.argmax(dim=-1)):
                    top1_matches += 1
        del dense_model, dense_f16

    fidelity = {
        "schema": "orrery-r13-fidelity-v1",
        "gguf_path": str(args.gguf_out),
        "gguf_sha256": sha256_file(args.gguf_out),
        "file_size_bytes": exp_info["file_size_bytes"],
        "logit_softcap": 30.0,
        "header_verified": {
            "general.architecture": meta.get("general.architecture"),
            "qwen3.block_count": meta.get("qwen3.block_count"),
            "orrery.required_final_logit_softcap": meta.get("orrery.required_final_logit_softcap"),
            "tensor_count": header["tensor_count"],
        },
        "fp32_vs_f16_last_logit_max_diff": round(max_f16_err, 5),
        "fp32_vs_f16_top1_matches": f"{top1_matches}/{len(probe_txts)}",
    }
    save_json(args.gguf_out.parent / "FIDELITY-R13.json", fidelity)
    print(json.dumps({"stage3_complete": True, "fidelity": fidelity}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
