"""CPU Native-FP32 vs F16 GGUF Numerical Parity Audit across 16 fixed diverse prompts."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

# Parse threads early so OpenMP/MKL env vars apply before torch import.
def _preparse_threads() -> int:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--threads", type=int, default=4)
    known, _ = p.parse_known_args()
    return max(1, min(4, int(known.threads)))


_THREADS = _preparse_threads()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = str(_THREADS)
os.environ["MKL_NUM_THREADS"] = str(_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(_THREADS)
# Pure GQA checkpoints never need optional GPU-only fla imports.
sys.modules["fla"] = None

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
REPO = WORK / "publish-orrery" / "repository"
sys.path.insert(0, str(REPO))

from orrery import export_gguf  # noqa: E402
from orrery.modeling_orrery import OrreryCache, OrreryForCausalLM, set_attention_backend  # noqa: E402
from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids  # noqa: E402
from orrery.tool_protocol import TOOL_SYSTEM, observation_content, wire  # noqa: E402

TOOL_POLICY = (
    "You are Orrery, a coding collaborator answering source-backed project and Python questions. "
    "Only docs and final tools are available in this question-answer mode. Return one JSON action per turn. "
    'docs takes args {"query":"search question"}; you may reuse the user question. It reads the current registered project documentation. '
    "For an unfamiliar project setting or Python fact, call docs before answering. "
    "After a docs observation, return final with the short answer from that current evidence. "
    'final takes args {"answer":"short value","confidence":"low|medium|high","status":"complete|blocked"}. '
    'If docs says not_found or ambiguous, return answer "unknown", confidence "low", status "blocked". '
    "When the user explicitly supplies the answer in their request, answer directly without docs. "
    "There are no shell, read, edit or tests tools in this mode."
)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _coding_messages(path: str, source: str, test_line: str, passed: bool, detail: str) -> list[dict[str, str]]:
    read_action = {"tool": "read", "args": {"path": path}}
    test_action = {"tool": "tests", "args": {}}
    read_obs = {
        "tool": "read",
        "ok": True,
        "status": "ok",
        "returncode": 0,
        "stdout": source,
        "stderr": "",
        "changes": [],
        "truncated": False,
    }
    test_obs = {
        "tool": "tests",
        "ok": passed,
        "status": "passed" if passed else "failed",
        "returncode": 0 if passed else 1,
        "stdout": detail if passed else "",
        "stderr": "" if passed else detail,
        "changes": [],
        "truncated": False,
    }
    request = (
        f"Inspect {path}. If the code is already correct, preserve it and finish. "
        f"Otherwise return one literal edit for the defect. Visible assertions:\n{test_line}"
    )
    return [
        {"role": "system", "content": TOOL_SYSTEM},
        {"role": "user", "content": request},
        {"role": "assistant", "content": wire(read_action)},
        {"role": "tool", "content": observation_content(read_obs)},
        {"role": "assistant", "content": wire(test_action)},
        {"role": "tool", "content": observation_content(test_obs)},
    ]


def build_16_prompts() -> list[dict]:
    """16 fixed diverse prompts covering QA, abstention, direct, Python repair, and working control."""
    sys_alpha = f"{TOOL_POLICY} Active project scope: parity-audit-alpha."
    sys_beta = f"{TOOL_POLICY} Active project scope: parity-audit-beta."
    fake_sha = "a" * 64
    return [
        # --- QA (4 prompts) ---
        {
            "id": "qa_01_project_turn1",
            "category": "qa",
            "messages": [
                {"role": "system", "content": sys_alpha},
                {"role": "user", "content": "What is the configured cache ttl seconds?"},
            ],
        },
        {
            "id": "qa_02_project_turn2",
            "category": "qa",
            "messages": [
                {"role": "system", "content": sys_alpha},
                {"role": "user", "content": "What is the configured cache ttl seconds?"},
                {"role": "assistant", "content": wire({"tool": "docs", "args": {"query": "What is the configured cache ttl seconds?"}})},
                {
                    "role": "tool",
                    "content": observation_content(
                        {
                            "tool": "docs",
                            "ok": True,
                            "status": "ok",
                            "returncode": 0,
                            "stdout": f"Answer: 90\nEvidence: {{\"pointer\":[\"ttl_seconds\"],\"value\":90}}\nSource: cache-config revision=v1 sha256={fake_sha}",
                            "stderr": "",
                            "changes": [],
                            "truncated": False,
                        }
                    ),
                },
            ],
        },
        {
            "id": "qa_03_stdlib_turn1",
            "category": "qa",
            "messages": [
                {"role": "system", "content": sys_beta},
                {"role": "user", "content": "What does statistics.median([10, 20, 30, 40]) return?"},
            ],
        },
        {
            "id": "qa_04_stdlib_turn2",
            "category": "qa",
            "messages": [
                {"role": "system", "content": sys_beta},
                {"role": "user", "content": "What does statistics.median([10, 20, 30, 40]) return?"},
                {"role": "assistant", "content": wire({"tool": "docs", "args": {"query": "probe: statistics.median([10, 20, 30, 40])"}})},
                {
                    "role": "tool",
                    "content": observation_content(
                        {
                            "tool": "docs",
                            "ok": True,
                            "status": "ok",
                            "returncode": 0,
                            "stdout": "Answer: 25.0\nEvidence: {\"id\":\"answer\",\"value\":25.0}",
                            "stderr": "",
                            "changes": [],
                            "truncated": False,
                        }
                    ),
                },
            ],
        },
        # --- Abstention (3 prompts) ---
        {
            "id": "abstention_01_turn1",
            "category": "abstention",
            "messages": [
                {"role": "system", "content": sys_alpha},
                {"role": "user", "content": "What is the configured backup retention count?"},
            ],
        },
        {
            "id": "abstention_02_not_found_turn2",
            "category": "abstention",
            "messages": [
                {"role": "system", "content": sys_alpha},
                {"role": "user", "content": "What is the configured backup retention count?"},
                {"role": "assistant", "content": wire({"tool": "docs", "args": {"query": "What is the configured backup retention count?"}})},
                {
                    "role": "tool",
                    "content": observation_content(
                        {
                            "tool": "docs",
                            "ok": False,
                            "status": "not_found",
                            "returncode": 1,
                            "stdout": "",
                            "stderr": "No supported in-catalog fact matches.",
                            "changes": [],
                            "truncated": False,
                        }
                    ),
                },
            ],
        },
        {
            "id": "abstention_03_ambiguous_turn2",
            "category": "abstention",
            "messages": [
                {"role": "system", "content": sys_beta},
                {"role": "user", "content": "What is the configured worker timeout?"},
                {"role": "assistant", "content": wire({"tool": "docs", "args": {"query": "What is the configured worker timeout?"}})},
                {
                    "role": "tool",
                    "content": observation_content(
                        {
                            "tool": "docs",
                            "ok": False,
                            "status": "ambiguous",
                            "returncode": 1,
                            "stdout": "",
                            "stderr": "Registered evidence does not identify one answer confidently.",
                            "changes": [],
                            "truncated": False,
                        }
                    ),
                },
            ],
        },
        # --- Direct (2 prompts) ---
        {
            "id": "direct_01_integer",
            "category": "direct",
            "messages": [
                {"role": "system", "content": sys_alpha},
                {"role": "user", "content": "The local worker pool size is fixed at 6 in this experiment. What is the local worker pool size?"},
            ],
        },
        {
            "id": "direct_02_string",
            "category": "direct",
            "messages": [
                {"role": "system", "content": sys_beta},
                {"role": "user", "content": 'Use retry_label="slate-4" for this request. What value of retry_label should be used?'},
            ],
        },
        # --- Python repair (4 prompts) ---
        {
            "id": "repair_01_off_by_one",
            "category": "python_repair",
            "messages": _coding_messages(
                "tail_slice.py",
                "def slice_tail(items, count):\n    if count <= 0:\n        return []\n    return items[-(count + 1):]\n",
                "assert slice_tail([1, 2, 3, 4], 2) == [3, 4]",
                False,
                "AssertionError: slice_tail([1, 2, 3, 4], 2) returned [2, 3, 4]",
            ),
        },
        {
            "id": "repair_02_operator",
            "category": "python_repair",
            "messages": _coding_messages(
                "clamp.py",
                "def clamp_floor(value, minimum):\n    if value > minimum:\n        return minimum\n    return value\n",
                "assert clamp_floor(5, 2) == 5",
                False,
                "AssertionError: clamp_floor(5, 2) returned 2",
            ),
        },
        {
            "id": "repair_03_accumulator",
            "category": "python_repair",
            "messages": _coding_messages(
                "product.py",
                "def product_nonempty(nums):\n    total = 0\n    for n in nums:\n        total *= n\n    return total\n",
                "assert product_nonempty([2, 3, 4]) == 24",
                False,
                "AssertionError: product_nonempty([2, 3, 4]) returned 0",
            ),
        },
        {
            "id": "repair_04_stride",
            "category": "python_repair",
            "messages": _coding_messages(
                "stride.py",
                "def every_other(items):\n    return items[1::2]\n",
                "assert every_other(['a', 'b', 'c', 'd']) == ['a', 'c']",
                False,
                "AssertionError: every_other(['a', 'b', 'c', 'd']) returned ['b', 'd']",
            ),
        },
        # --- Working control (3 prompts) ---
        {
            "id": "working_01_sum_evens",
            "category": "working_control",
            "messages": _coding_messages(
                "evens.py",
                "def sum_evens(nums):\n    return sum(x for x in nums if x % 2 == 0)\n",
                "assert sum_evens([1, 2, 3, 4]) == 6",
                True,
                "ALL_TESTS_PASSED",
            ),
        },
        {
            "id": "working_02_reverse_words",
            "category": "working_control",
            "messages": _coding_messages(
                "words.py",
                'def reverse_words(text):\n    return " ".join(reversed(text.split()))\n',
                'assert reverse_words("one two three") == "three two one"',
                True,
                "ALL_TESTS_PASSED",
            ),
        },
        {
            "id": "working_03_unique_count",
            "category": "working_control",
            "messages": _coding_messages(
                "uniques.py",
                "def unique_count(items):\n    return len(set(items))\n",
                "assert unique_count([1, 2, 2, 3]) == 3",
                True,
                "ALL_TESTS_PASSED",
            ),
        },
    ]


def _dist_metrics(ref_logits: np.ndarray, test_logits: np.ndarray) -> dict:
    """Compute error and distribution metrics for [N, V] float arrays."""
    ref64 = torch.from_numpy(ref_logits.astype(np.float64))
    tst64 = torch.from_numpy(test_logits.astype(np.float64))
    diff = (ref64 - tst64).abs()
    sq = (ref64 - tst64) ** 2
    ref_lp = ref64.log_softmax(dim=-1)
    tst_lp = tst64.log_softmax(dim=-1)
    ref_p = ref_lp.exp()
    tst_p = tst_lp.exp()
    kl_per_prompt = (ref_p * (ref_lp - tst_lp)).sum(dim=-1)
    per_prompt_max = diff.max(dim=-1).values
    per_prompt_rmse = sq.mean(dim=-1).sqrt()
    top1_matches = (ref64.argmax(dim=-1) == tst64.argmax(dim=-1)).tolist()
    return {
        "max_abs_error": float(diff.max().item()),
        "mean_prompt_max_abs_error": float(per_prompt_max.mean().item()),
        "rmse": float(sq.mean().sqrt().item()),
        "mean_prompt_rmse": float(per_prompt_rmse.mean().item()),
        "top1_matches": int(sum(top1_matches)),
        "top1_match_rate": float(sum(top1_matches) / len(top1_matches)),
        "mean_kl_nats": float(kl_per_prompt.mean().item()),
        "max_kl_nats": float(kl_per_prompt.max().item()),
        "max_probability_gap": float((ref_p - tst_p).abs().max().item()),
        "per_prompt_max_abs_error": [float(x) for x in per_prompt_max.tolist()],
        "per_prompt_rmse": [float(x) for x in per_prompt_rmse.tolist()],
        "per_prompt_top1_match": [bool(x) for x in top1_matches],
    }


def _truncate_at_stop(tokens: list[int], stop_ids: set[int]) -> list[int]:
    for idx, tid in enumerate(tokens):
        if tid in stop_ids:
            return tokens[:idx]
    return list(tokens)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llama-cpu", type=Path, default=HERE / "pinned_runner" / "runner" / "export" / "llama_cpu.py")
    p.add_argument("--threads", type=int, default=_THREADS)
    p.add_argument("--greedy-steps", type=int, default=32)
    args = p.parse_args()

    started = time.monotonic()
    torch.set_num_threads(_THREADS)
    torch.set_num_interop_threads(1)

    prompts = build_16_prompts()
    assert len(prompts) == 16

    gguf_sha256 = _sha256(args.gguf)
    gguf_header = export_gguf.read_gguf_header(args.gguf)
    gguf_meta = gguf_header["metadata"]
    softcap_val = float(gguf_meta.get("orrery.required_final_logit_softcap", 30.0))

    # 1. Native HF Tokenizer checks
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True), True)
    hf_rendered_list: list[str] = []
    hf_ids_list: list[list[int]] = []
    hf_retok_ok: list[bool] = []
    for item in prompts:
        rendered = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
        ids = conversation_token_ids(tok, item["messages"], True)
        retok = tok.encode(rendered, add_special_tokens=False)
        hf_rendered_list.append(rendered)
        hf_ids_list.append(ids)
        hf_retok_ok.append(ids == retok)

    stop_ids = {int(tok.eos_token_id)}
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        stop_ids.add(int(im_end_id))

    # 2. Native PyTorch FP32 CPU evaluation (loaded alone to keep peak RAM low)
    t0 = time.monotonic()
    net = OrreryForCausalLM.from_pretrained(args.model, dtype=torch.float32, local_files_only=True).to("cpu").eval()
    if getattr(net.config, "tie_word_embeddings", True):
        net.tie_weights()
    set_attention_backend(net, "math")
    model_softcap = float(getattr(net.config, "logit_softcap", 0.0))
    if abs(model_softcap - softcap_val) > 1e-6:
        raise ValueError(f"Softcap mismatch: checkpoint={model_softcap}, gguf={softcap_val}")
    param_summary = net.parameter_summary()

    # Verify OrreryCache equivalence on prompt 0
    with torch.no_grad():
        probe_ids = torch.tensor([hf_ids_list[0]], dtype=torch.long)
        uncached = net(input_ids=probe_ids, use_cache=False).logits[0, -1].float()
        c_probe = OrreryCache()
        out_probe = net.model(input_ids=probe_ids, past_key_values=c_probe, use_cache=True)
        raw_probe = net.lm_head(out_probe.last_hidden_state[:, -1, :]).float()[0]
        cap_probe = model_softcap * torch.tanh(raw_probe / model_softcap) if model_softcap > 0 else raw_probe
        cache_check_diff = float((uncached - cap_probe).abs().max().item())
        if cache_check_diff > 1e-4:
            raise RuntimeError(f"OrreryCache vs uncached mismatch: {cache_check_diff}")
        del probe_ids, uncached, c_probe, out_probe, raw_probe, cap_probe

    native_raw_list: list[np.ndarray] = []
    native_cap_list: list[np.ndarray] = []
    native_greedy: list[list[int]] = []
    native_texts_raw: list[str] = []
    native_texts_stop: list[str] = []

    with torch.no_grad():
        for idx, ids in enumerate(hf_ids_list):
            cache = OrreryCache()
            cur = torch.tensor([ids], dtype=torch.long)
            out = net.model(input_ids=cur, past_key_values=cache, use_cache=True)
            raw_t = net.lm_head(out.last_hidden_state[:, -1, :]).float()[0]
            cap_t = model_softcap * torch.tanh(raw_t / model_softcap) if model_softcap > 0 else raw_t
            native_raw_list.append(raw_t.numpy().copy())
            native_cap_list.append(cap_t.numpy().copy())

            seq: list[int] = []
            logits_step = cap_t
            for step in range(args.greedy_steps):
                nxt = int(logits_step.argmax().item())
                seq.append(nxt)
                if step + 1 < args.greedy_steps:
                    step_in = torch.tensor([[nxt]], dtype=torch.long)
                    out = net.model(input_ids=step_in, past_key_values=cache, use_cache=True)
                    raw_next = net.lm_head(out.last_hidden_state[:, -1, :]).float()[0]
                    logits_step = model_softcap * torch.tanh(raw_next / model_softcap) if model_softcap > 0 else raw_next
            native_greedy.append(seq)
            native_texts_raw.append(tok.decode(seq, skip_special_tokens=False))
            native_texts_stop.append(tok.decode(_truncate_at_stop(seq, stop_ids), skip_special_tokens=False))
            del cache, out

    native_seconds = time.monotonic() - t0
    del net
    gc.collect()

    # 3. F16 GGUF CPU evaluation via pinned LlamaCPU
    spec = importlib.util.spec_from_file_location("orrery_pinned_llama_cpu", args.llama_cpu)
    llama_cpu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(llama_cpu)

    t1 = time.monotonic()
    gguf_rendered_list: list[str] = []
    gguf_ids_list: list[list[int]] = []
    gguf_retok_ok: list[bool] = []
    gguf_raw_list: list[np.ndarray] = []
    gguf_cap_list: list[np.ndarray] = []
    gguf_greedy: list[list[int]] = []
    gguf_texts_raw: list[str] = []
    gguf_texts_stop: list[str] = []
    gguf_detok_vs_hf_stop_ok: list[bool] = []

    with llama_cpu.LlamaCPU(args.gguf, threads=_THREADS, n_ctx=1024) as loader:
        for idx, item in enumerate(prompts):
            rendered = llama_cpu.render_chat(item["messages"], add_generation_prompt=True)
            g_ids = loader.chat_tokens(item["messages"])
            detok_prompt = loader.detokenize(g_ids, special=True)
            retok_ids = loader.tokenize(detok_prompt, add_special=False)
            gguf_rendered_list.append(rendered)
            gguf_ids_list.append(g_ids)
            gguf_retok_ok.append(g_ids == retok_ids)

            raw_g = loader.logits(g_ids, reset=True, correct=False)
            cap_g = llama_cpu.softcap(raw_g, cap=softcap_val)
            gguf_raw_list.append(raw_g.copy())
            gguf_cap_list.append(cap_g.copy())

            seq_g: list[int] = []
            logits_g = cap_g
            for step in range(args.greedy_steps):
                nxt = int(logits_g.argmax())
                seq_g.append(nxt)
                if step + 1 < args.greedy_steps:
                    logits_g = loader.logits([nxt], reset=False, correct=True)
            gguf_greedy.append(seq_g)
            gguf_texts_raw.append(loader.detokenize(seq_g, special=True))
            stop_trimmed_g = _truncate_at_stop(seq_g, stop_ids)
            g_stop_text = loader.detokenize(stop_trimmed_g, special=False)
            gguf_texts_stop.append(g_stop_text)
            gguf_detok_vs_hf_stop_ok.append(
                g_stop_text == tok.decode(stop_trimmed_g, skip_special_tokens=True)
            )
    gguf_seconds = time.monotonic() - t1

    # 4. Compute parity & agreement metrics
    native_raw_arr = np.stack(native_raw_list)
    native_cap_arr = np.stack(native_cap_list)
    gguf_raw_arr = np.stack(gguf_raw_list)
    gguf_cap_arr = np.stack(gguf_cap_list)

    raw_metrics = _dist_metrics(native_raw_arr, gguf_raw_arr)
    cap_metrics = _dist_metrics(native_cap_arr, gguf_cap_arr)
    uncapped_vs_cap = _dist_metrics(native_cap_arr, gguf_raw_arr)

    prompt_render_matches = sum(a == b for a, b in zip(hf_rendered_list, gguf_rendered_list))
    prompt_id_matches = sum(a == b for a, b in zip(hf_ids_list, gguf_ids_list))

    per_prompt_details = []
    total_pos = 0
    matched_pos = 0
    prefix_matched_pos = 0
    exact_32_seq = 0
    stop_bounded_seq = 0
    stop_bounded_text_matches = 0

    for i, item in enumerate(prompts):
        n_seq = native_greedy[i]
        g_seq = gguf_greedy[i]
        pos_matches = sum(int(x == y) for x, y in zip(n_seq, g_seq))
        prefix_len = 0
        for x, y in zip(n_seq, g_seq):
            if x == y:
                prefix_len += 1
            else:
                break
        n_stop = _truncate_at_stop(n_seq, stop_ids)
        g_stop = _truncate_at_stop(g_seq, stop_ids)
        seq_exact = n_seq == g_seq
        stop_exact = n_stop == g_stop
        stop_text_exact = native_texts_stop[i] == gguf_texts_stop[i]

        total_pos += len(n_seq)
        matched_pos += pos_matches
        prefix_matched_pos += prefix_len
        exact_32_seq += int(seq_exact)
        stop_bounded_seq += int(stop_exact)
        stop_bounded_text_matches += int(stop_text_exact)

        per_prompt_details.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt_len": len(hf_ids_list[i]),
                "tokenizer_render_match": hf_rendered_list[i] == gguf_rendered_list[i],
                "tokenizer_id_match": hf_ids_list[i] == gguf_ids_list[i],
                "hf_roundtrip_match": hf_retok_ok[i],
                "gguf_roundtrip_match": gguf_retok_ok[i],
                "raw_max_abs_error": raw_metrics["per_prompt_max_abs_error"][i],
                "raw_rmse": raw_metrics["per_prompt_rmse"][i],
                "raw_top1_match": raw_metrics["per_prompt_top1_match"][i],
                "softcapped_max_abs_error": cap_metrics["per_prompt_max_abs_error"][i],
                "softcapped_rmse": cap_metrics["per_prompt_rmse"][i],
                "softcapped_top1_match": cap_metrics["per_prompt_top1_match"][i],
                "greedy_32_matching_positions": pos_matches,
                "greedy_32_prefix_match": prefix_len,
                "greedy_32_exact_sequence": seq_exact,
                "stop_bounded_exact_sequence": stop_exact,
                "stop_bounded_text_match": stop_text_exact,
                "native_stop_text": native_texts_stop[i],
                "gguf_stop_text": gguf_texts_stop[i],
            }
        )

    result = {
        "status": "measured_cpu_fp32_vs_f16_gguf",
        "model_dir": str(args.model.resolve()),
        "gguf_path": str(args.gguf.resolve()),
        "gguf_sha256": gguf_sha256,
        "gguf_bytes": args.gguf.stat().st_size,
        "parameters": param_summary["total_params"],
        "softcap": softcap_val,
        "threads": _THREADS,
        "kv_cache_equivalence_max_diff": cache_check_diff,
        "prompt_count": len(prompts),
        "categories": {
            cat: sum(1 for p in prompts if p["category"] == cat)
            for cat in ("qa", "abstention", "direct", "python_repair", "working_control")
        },
        "gguf_header_summary": {
            "general.architecture": gguf_meta.get("general.architecture"),
            "qwen3.block_count": gguf_meta.get("qwen3.block_count"),
            "qwen3.embedding_length": gguf_meta.get("qwen3.embedding_length"),
            "qwen3.feed_forward_length": gguf_meta.get("qwen3.feed_forward_length"),
            "qwen3.context_length": gguf_meta.get("qwen3.context_length"),
            "orrery.required_final_logit_softcap": gguf_meta.get("orrery.required_final_logit_softcap"),
            "orrery.loop_cond_folded": gguf_meta.get("orrery.loop_cond_folded"),
            "tokenizer.ggml.add_bos_token": gguf_meta.get("tokenizer.ggml.add_bos_token"),
            "tensor_count": gguf_header["tensor_count"],
        },
        "tokenizer_parity": {
            "prompts_checked": len(prompts),
            "chat_render_matches": prompt_render_matches,
            "prompt_token_id_matches": prompt_id_matches,
            "hf_render_retokenize_matches": sum(hf_retok_ok),
            "gguf_detokenize_retokenize_matches": sum(gguf_retok_ok),
            "gguf_vs_hf_output_detokenize_matches": sum(gguf_detok_vs_hf_stop_ok),
            "roundtrip_agreement_rate": float(prompt_id_matches / len(prompts)),
        },
        "raw_logits_parity": {k: v for k, v in raw_metrics.items() if not k.startswith("per_prompt_")},
        "softcapped_logits_parity": {k: v for k, v in cap_metrics.items() if not k.startswith("per_prompt_")},
        "uncapped_gguf_vs_softcapped_native": {
            k: v for k, v in uncapped_vs_cap.items() if not k.startswith("per_prompt_")
        },
        "greedy_32_continuation": {
            "steps_per_prompt": args.greedy_steps,
            "total_positions": total_pos,
            "matching_positions": matched_pos,
            "position_match_rate": float(matched_pos / total_pos),
            "prefix_matching_positions": prefix_matched_pos,
            "prefix_match_rate": float(prefix_matched_pos / total_pos),
            "exact_32_token_sequences": exact_32_seq,
            "stop_bounded_exact_sequences": stop_bounded_seq,
            "stop_bounded_text_matches": stop_bounded_text_matches,
        },
        "timing_seconds": {
            "native_fp32_cpu": round(native_seconds, 2),
            "gguf_f16_cpu": round(gguf_seconds, 2),
            "total": round(time.monotonic() - started, 2),
        },
        "per_prompt": per_prompt_details,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    summary = {k: result[k] for k in (
        "status", "gguf_sha256", "parameters", "kv_cache_equivalence_max_diff",
        "tokenizer_parity", "raw_logits_parity", "softcapped_logits_parity",
        "greedy_32_continuation", "timing_seconds"
    )}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
