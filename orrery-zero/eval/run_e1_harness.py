"""Unified E1 benchmark & held-out bits-per-byte evaluation harness for Orrery-Zero.

Supports both Hugging Face open causal LMs (``AutoModelForCausalLM``) and Orrery
checkpoints (release dirs or ``training_state.pt`` files). Executes all HumanEval
(164) and MBPP-sanitized (>=257) tasks inside the CPython WASI sandbox
(``WasiJudgePool``) with deduplicated candidate execution, Wilson 95% intervals,
unbiased ``pass@1`` / ``pass@10`` (n=20, T=0.8, top_p=0.95), and held-out
bits-per-byte (``bpb``) scoring.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import math
import os
import re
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

from orrery.document_prompts import (  # noqa: E402
    document_prompt_body,
    encode_document_prompt,
    resolve_checkpoint_doc_start,
    resolve_doc_start,
    restore_release_document_start,
    shuffled_document_id,
)

_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
DEFAULT_WASI_RUNTIME = _SCRATCH_DIR / "eval" / "wasm" / "runtime"
DEFAULT_HUMANEVAL_PATH = _SCRATCH_DIR / "data" / "raw" / "humaneval.jsonl"
DEFAULT_MBPP_CACHE_PATH = WORK_ROOT / "orrery-zero" / "eval_cache" / "mbpp_sanitized_test.jsonl"
DEFAULT_HELDOUT_BPB_PATH = WORK_ROOT / "orrery-zero" / "pretrain_shards" / "heldout_repo_split.jsonl"
DEFAULT_RECEIPT_PATH = Path(__file__).resolve().with_name("E1-CONTROL-TRACK-RECEIPT.json")

DEFAULT_CONTROL_MODELS = (
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-360M",
    "Qwen/Qwen2.5-Coder-0.5B",
    "Qwen/Qwen2.5-Coder-1.5B",
)

STOP_MARKERS = (
    "\ndef ",
    "\nclass ",
    "\nif __name__",
    "\nassert ",
    "\nprint(",
    "\n```",
    "\n<|endoftext|>",
    "\n<|im_end|>",
)

PROMPT_FORMATS = {
    "humaneval": "raw_humaneval_prompt_continuation (signature + docstring prompt -> Python body/function continuation, stopped at top-level def/class/if __name__/assert/fence)",
    "mbpp_sanitized": "module_header_docstring_and_signature (imports + triple-quoted task prompt + sorted tested function signatures -> Python body/function continuation, stopped at top-level def/class/if __name__/assert/fence)",
}

# Exact prompt templates recorded verbatim in the receipt. With ``strip_prompt_tail`` the generation
# prompt is ``task.prompt.rstrip()`` and the model's continuation starts with its own newline+indent.
PROMPT_TEMPLATES = {
    "humaneval": {
        "generation_prompt": "prompt.rstrip()  # HumanEval `prompt` verbatim minus trailing whitespace/newlines",
        "candidate_source": "prompt.rstrip() + completion  # '\\n' inserted only when the completion does not begin with a newline",
        "legacy_generation_prompt": "prompt  # verbatim, ends with '\\n' (used when strip_prompt_tail is false)",
    },
    "mbpp_sanitized": {
        "generation_prompt": "{test_imports joined by '\\n' + '\\n\\n' if any}# Task: {prompt text}\\n{'def name(args):' per tested function, sorted, joined by '\\n'}\\n  # then .rstrip()",
        "candidate_source": "prompt.rstrip() + completion  # '\\n' inserted only when the completion does not begin with a newline",
        "legacy_generation_prompt": "same text without .rstrip() (ends with '\\n')",
    },
}


def generation_prompt(task: dict[str, Any], strip_prompt_tail: bool = False) -> str:
    """Prompt text fed to the tokenizer: trailing whitespace/newlines removed when ``strip_prompt_tail``.

    Tokenizers that merge newline+indent into one token (SmolLM2, tok32k_code_v2) otherwise see a
    prompt ending in a bare newline, a boundary they never saw in training.
    """
    prompt = str(task["prompt"])
    return prompt.rstrip() if strip_prompt_tail else prompt


E2_PUBLISHED_REFERENCES = [
    {
        "model": "DeepSeek-Coder 1.3B",
        "params": "1.3B",
        "training_tokens": "~2T",
        "status": "PUBLISHED",
        "notes": "Published code-pretrained baseline budget; contrast with consumer GPU budget.",
    },
    {
        "model": "Qwen2.5-Coder 1.5B",
        "params": "1.5B",
        "training_tokens": "~5.5T",
        "status": "PUBLISHED",
        "notes": "Published Qwen2.5-Coder training corpus scale.",
    },
    {
        "model": "StarCoder2-3B",
        "params": "3B",
        "training_tokens": ">3T",
        "status": "PUBLISHED",
        "notes": "Published StarCoder2-3B training token budget.",
    },
    {
        "model": "phi-1",
        "params": "1.3B",
        "training_tokens": "~7B unique / >50B seen",
        "status": "PUBLISHED",
        "humaneval_published": "50.6%",
        "notes": "Published curated textbook-quality synthetic/filtered code scale.",
    },
]


def wilson_interval(passed: int, n: int, z: float = 1.959963984540054) -> dict[str, Any]:
    """Return exact counts, proportion, and Wilson 95% confidence interval."""
    if n <= 0:
        return {"passed": 0, "n": 0, "rate": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    p = passed / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return {
        "passed": int(passed),
        "n": int(n),
        "rate": round(p, 6),
        "ci_lo": round(max(0.0, center - half), 6),
        "ci_hi": round(min(1.0, center + half), 6),
    }


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased pass@k estimator."""
    if k <= 0 or n <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def load_humaneval_tasks(path: Path = DEFAULT_HUMANEVAL_PATH) -> list[dict[str, Any]]:
    """Load all 164 HumanEval tasks."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"HumanEval JSONL not found: {p}")
    tasks: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ep = row["entry_point"]
            prompt = row["prompt"]
            canonical_src = prompt + row["canonical_solution"]
            tests = [row["test"].rstrip() + f"\ncheck({ep})\n"]
            tasks.append(
                {
                    "id": str(row["task_id"]),
                    "benchmark": "humaneval",
                    "prompt": prompt,
                    "prompt_prefix": prompt,
                    "entry_point": ep,
                    "tests": tests,
                    "imports": [],
                    "canonical_source": canonical_src,
                }
            )
    if len(tasks) != 164:
        raise ValueError(f"Expected 164 HumanEval problems, loaded {len(tasks)} from {p}")
    return tasks


def _build_mbpp_prompt(row: dict[str, Any]) -> tuple[str, str, str]:
    """Construct `(full_prompt, header_prefix, entry_point)` matching tested MBPP functions without leaking assertions."""
    code = str(row["code"])
    test_list = list(row["test_list"])
    test_imports = [str(x).strip() for x in (row.get("test_imports") or []) if str(x).strip()]
    tree = ast.parse(code)
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    referenced: set[str] = set()
    for test in test_list:
        for node in ast.walk(ast.parse(test)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in defs:
                referenced.add(node.func.id)
    sig_names = sorted(referenced) if referenced else sorted(defs)[:1]
    if not sig_names:
        raise ValueError(f"MBPP task {row.get('task_id')} has no function definitions")

    signatures: list[str] = []
    for name in sig_names:
        fn = defs[name]
        args_src = ast.unparse(fn.args)
        signatures.append(f"def {name}({args_src}):")

    import_block = ("\n".join(test_imports) + "\n\n") if test_imports else ""
    doc = str(row["prompt"]).strip().replace('"""', '\\"\\"\\"')
    header = f'{import_block}# Task: {doc}\n'
    prompt = header + "\n".join(signatures) + "\n"
    return prompt, header, sig_names[0]


def load_mbpp_sanitized_tasks(
    cache_path: Path = DEFAULT_MBPP_CACHE_PATH,
    *,
    allow_download: bool = True,
) -> list[dict[str, Any]]:
    """Load all >=257 MBPP-sanitized test tasks (cached locally outside REPO)."""
    cp = Path(cache_path)
    raw_rows: list[dict[str, Any]] = []
    if cp.is_file():
        with cp.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))
    else:
        if not allow_download:
            raise FileNotFoundError(f"MBPP-sanitized cache missing at {cp} and allow_download=False")
        from datasets import load_dataset

        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        raw_rows = [dict(row) for row in ds]
        cp.parent.mkdir(parents=True, exist_ok=True)
        with cp.open("w", encoding="utf-8", newline="\n") as handle:
            for row in raw_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    if len(raw_rows) < 257:
        raise ValueError(f"Expected >= 257 MBPP-sanitized problems (never <100!), got {len(raw_rows)}")

    tasks: list[dict[str, Any]] = []
    for row in raw_rows:
        prompt, header, ep = _build_mbpp_prompt(row)
        test_imports = [str(x).strip() for x in (row.get("test_imports") or []) if str(x).strip()]
        tasks.append(
            {
                "id": f"mbpp-sanitized-{row['task_id']}",
                "benchmark": "mbpp_sanitized",
                "prompt": prompt,
                "prompt_prefix": prompt,
                "header_prefix": header,
                "entry_point": ep,
                "tests": list(row["test_list"]),
                "imports": test_imports,
                "canonical_source": str(row["code"]),
            }
        )
    return tasks


def _truncate_at_stop_markers(
    text: str, stop_markers: Sequence[str] = STOP_MARKERS, *, skip_leading_newlines: bool = False
) -> str:
    """Cut ``text`` at the earliest stop marker.

    With ``skip_leading_newlines`` the leading newline run is not searched, so a completion that
    begins with its own newline (stripped-prompt mode) is treated like one that began on a fresh line.
    """
    start = (len(text) - len(text.lstrip("\n"))) if skip_leading_newlines else 0
    earliest = len(text)
    for marker in stop_markers:
        idx = text.find(marker, start)
        if idx >= 0 and idx < earliest:
            earliest = idx
    return text[:earliest]


def assemble_candidate_source(task: dict[str, Any], raw_completion: str, *, strip_prompt_tail: bool = False) -> str:
    """Turn a raw model continuation into executable Python source for WASI.

    ``strip_prompt_tail`` must match the flag used to build the generation prompt: the completion then
    continues ``prompt.rstrip()`` and a newline is re-added when it does not start with one.
    """
    from orrery.eval_coder import source_from_completion

    cleaned = raw_completion.replace("\r\n", "\n")
    cleaned = _truncate_at_stop_markers(cleaned, skip_leading_newlines=strip_prompt_tail)
    # In strip mode the model's own leading newline run precedes a fenced block; test and extract past it.
    fence_probe = cleaned.lstrip("\n") if strip_prompt_tail else cleaned
    fence_source = raw_completion.replace("\r\n", "\n").lstrip("\n") if strip_prompt_tail else raw_completion
    if "```" in raw_completion and fence_probe.startswith("```"):
        extracted = source_from_completion(fence_source)
    else:
        extracted = cleaned

    ep = task["entry_point"]
    if re.search(rf"(?m)^def\s+{re.escape(ep)}\s*\(", extracted):
        header = task.get("header_prefix", "")
        if header and task["benchmark"] == "mbpp_sanitized":
            return header + extracted.lstrip()
        return extracted

    # Normal continuation immediately after `prompt` (`def ep(...):\n` or docstring end)
    prompt = task["prompt"]
    body = extracted
    # In strip mode the model's own leading newline run is kept and the indent heuristic applies after it.
    lead = body[: len(body) - len(body.lstrip("\n"))] if strip_prompt_tail else ""
    rest = body[len(lead):]
    if rest and not rest[0].isspace() and rest[0] not in ('"', "'"):
        # Model omitted leading 4-space indentation right after prompt
        indented_lines = [("    " + ln if ln.strip() else ln) for ln in rest.splitlines(keepends=True)]
        rest = "".join(indented_lines)
    body = lead + rest
    if strip_prompt_tail:
        prompt = prompt.rstrip()
        if body and not body.startswith("\n"):
            body = "\n" + body
    return prompt + body


def _make_stop_criteria(
    tokenizer: Any, prompt_len: int, stop_markers: Sequence[str] = STOP_MARKERS, *, skip_leading_newlines: bool = False
):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _FunctionBoundaryStop(StoppingCriteria):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
            if input_ids.shape[1] <= prompt_len + 2:
                return False
            # Stop early only when EVERY active sequence in the batch has reached a boundary marker or EOS.
            eos_id = getattr(tokenizer, "eos_token_id", None)
            for row_idx in range(input_ids.shape[0]):
                gen_ids = input_ids[row_idx, prompt_len:]
                if eos_id is not None and (gen_ids == eos_id).any():
                    continue
                tail_text = tokenizer.decode(gen_ids.tolist(), skip_special_tokens=False)
                search_from = (len(tail_text) - len(tail_text.lstrip("\n"))) if skip_leading_newlines else 0
                if any(tail_text.find(m, search_from) >= 0 for m in stop_markers):
                    continue
                return False
            return True

    return StoppingCriteriaList([_FunctionBoundaryStop()])


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {spec!r} while torch.cuda.is_available() is False")
    return dev


def resolve_dtype(spec: str, device: torch.device) -> torch.dtype:
    if spec == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16}
    if spec not in mapping:
        raise ValueError(f"Unsupported dtype {spec!r}")
    return mapping[spec]


def load_eval_model_and_tokenizer(
    model_spec: str,
    *,
    tokenizer_dir: Path | None = None,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load either an HF AutoModelForCausalLM, an Orrery release dir, or a `.pt` training state."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    p = Path(model_spec)
    meta: dict[str, Any] = {"model_spec": model_spec, "source_kind": "hf_hub", "device": str(device), "dtype": str(dtype)}

    if p.is_file() and p.suffix == ".pt":
        from orrery.checkpointing import load_clean_model_state_dict, load_state_file
        from orrery.configuration_orrery import OrreryConfig
        from orrery.modeling_orrery import OrreryForCausalLM

        if tokenizer_dir is None:
            raise ValueError(f"--tokenizer-dir is required when loading training state {p}")
        tok = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
        state = load_state_file(p)
        extra = state.get("extra") or {}
        run_cfg = extra.get("run_config") or {}
        model_cfg_dict = run_cfg.get("model_config")
        if not isinstance(model_cfg_dict, dict):
            raise ValueError(f"State file {p} does not carry extra.run_config.model_config")
        cfg = OrreryConfig(**model_cfg_dict)
        model = OrreryForCausalLM(cfg)
        weights = state.get("model_state_dict", state.get("model"))
        if weights is None:
            raise ValueError(f"State file {p} does not carry model weights")
        load_clean_model_state_dict(model, weights, strict=True)
        model = model.to(device=device, dtype=dtype).eval()
        meta["source_kind"] = "orrery_state_pt"
        meta["param_count"] = sum(param.numel() for param in model.parameters())
        if extra.get("document_start") is not None:
            meta["document_start"] = extra["document_start"]
        elif (shuffled_id := shuffled_document_id(state)) is not None:
            start = resolve_checkpoint_doc_start(tok, cfg, shuffled_start_id=shuffled_id)
            if start is not None:
                meta["document_start"] = {"id": start[0], "kind": start[1]}
        return model, tok, meta

    is_orrery_dir = False
    if p.is_dir():
        cfg_file = p / "config.json"
        if cfg_file.is_file():
            try:
                cfg_json = json.loads(cfg_file.read_text(encoding="utf-8"))
                is_orrery_dir = cfg_json.get("model_type") == "orrery"
            except Exception:
                is_orrery_dir = False

    tok_src = str(tokenizer_dir) if tokenizer_dir is not None else model_spec
    if is_orrery_dir and not trust_remote_code:
        # In-package tokenizer class: a checkpoint's config.json must never opt itself into remote code.
        tok = PreTrainedTokenizerFast.from_pretrained(tok_src, local_files_only=local_files_only)
    else:
        tok = AutoTokenizer.from_pretrained(
            tok_src,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
    if is_orrery_dir:
        from orrery.modeling_orrery import OrreryForCausalLM

        model = OrreryForCausalLM.from_pretrained(str(p), dtype=dtype, local_files_only=True)
        meta["source_kind"] = "orrery_release_dir"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_spec,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        meta["source_kind"] = "hf_local" if p.exists() else "hf_hub"

    restore_release_document_start(model.config, model_spec, local_files_only=local_files_only)
    model = model.to(device=device).eval()
    if getattr(tok, "pad_token_id", None) is None:
        if getattr(tok, "eos_token_id", None) is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.pad_token_id = 0
    meta["param_count"] = int(sum(param.numel() for param in model.parameters()))
    meta["vocab_size"] = int(len(tok))
    return model, tok, meta


def find_heldout_manifest(path: Path) -> dict[str, Any] | None:
    for directory in (path.parent, path.parent.parent):
        manifest = directory / "manifest.json"
        if manifest.is_file():
            return json.loads(manifest.read_text(encoding="utf-8"))
    return None


def score_bpb(
    model: Any,
    tokenizer: Any,
    docs_jsonl: Path,
    *,
    device: torch.device,
    max_seq_len: int | None = None,
    max_docs: int | None = None,
    exact_window: bool = False,
    strict_window: bool = False,
    manifest: dict[str, Any] | None = None,
    doc_start: tuple[int | None, str] | None = None,
) -> dict[str, Any]:
    """Score exact bits-per-byte (`total_nll_nats / (total_utf8_bytes * ln(2))`) across held-out docs.

    ``max_seq_len`` is the requested model-input window. By default the model sees at most
    ``window - 1`` input tokens per forward (legacy behaviour); ``exact_window=True`` feeds exactly
    ``window`` input tokens (``window + 1`` token chunks), matching a training ``seq_len``.
    The window is clamped to the model's ``max_position_embeddings``; ``strict_window=True`` raises
    instead of clamping. The result reports ``requested_max_seq_len``, ``window_clamped`` and
    ``max_input_len_used`` (the longest input actually passed to the model).

    ``doc_start`` or ``manifest`` selects the training document opener. By default, load ``manifest.json``
    beside the held-out file or one directory above it. Pass ``{}`` for a control model's
    legacy BOS convention. File-format path headers are scored and counted as UTF-8 bytes.
    """
    p = Path(docs_jsonl)
    if not p.is_file():
        raise FileNotFoundError(f"Held-out BPB JSONL not found: {p}")

    cfg = getattr(model, "config", None)
    cfg_ctx = int(getattr(cfg, "max_position_embeddings", 2048) or 2048)
    requested_win = int(max_seq_len or 2048)
    win = min(requested_win, cfg_ctx)
    if strict_window and win != requested_win:
        raise ValueError(f"Requested window {requested_win} exceeds model context {cfg_ctx} (strict_window=True)")
    if win < 4:
        raise ValueError(f"Context window must be >= 4, got {win}")
    stride = max(1, win // 2)
    chunk_len = win + 1 if exact_window else win
    max_input_len_used = 0

    if doc_start is None:
        doc_start = resolve_checkpoint_doc_start(tokenizer, getattr(model, "config", None), manifest=manifest)
        if doc_start is None:
            doc_start = resolve_doc_start(find_heldout_manifest(p) or {}, tokenizer)
    start_id, start_kind = doc_start
    docs_scored = 0
    total_nll_nats = 0.0
    total_scored_tokens = 0
    total_utf8_bytes = 0
    started = time.perf_counter()

    orig_max_len = getattr(tokenizer, "model_max_length", None)
    try:
        if orig_max_len is not None:
            tokenizer.model_max_length = 10_000_000
        with torch.no_grad():
            with p.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if max_docs is not None and docs_scored >= max_docs:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    text = row.get("text") or row.get("code") or row.get("content") or row.get("source")
                    if not isinstance(text, str) or not text:
                        continue

                    path = row.get("path") or ""
                    if not isinstance(path, str):
                        raise ValueError(f"Held-out document path must be a string in {p}")
                    seq = encode_document_prompt(tokenizer, text, doc_start, path=path)
                    if len(seq) < 2:
                        continue

                    if start_id is not None:
                        body = document_prompt_body(text, doc_start, path=path)
                        doc_bytes = len(body.encode("utf-8"))
                    else:
                        scored_text = tokenizer.decode(seq[1:], skip_special_tokens=False)
                        doc_bytes = max(1, len(scored_text.encode("utf-8")))

                    pos = 1
                    doc_nll = 0.0
                    doc_tokens = 0
                    n_seq = len(seq)
                    while pos < n_seq:
                        end = min(n_seq, pos + stride) if pos > 1 else min(n_seq, chunk_len)
                        begin = max(0, end - chunk_len)
                        chunk = seq[begin:end]
                        inp = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
                        tgt = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
                        pred_start_global = begin + 1
                        ignore_prefix = max(0, pos - pred_start_global)
                        if ignore_prefix > 0:
                            tgt[:, :ignore_prefix] = -100

                        max_input_len_used = max(max_input_len_used, int(inp.shape[1]))
                        out = model(input_ids=inp, use_cache=False)
                        raw_logits = out.logits
                        # Compute FP32 CE in small token slices to avoid allocating giant [1, T, V] FP32 tensors on 150k+ vocab models
                        n_valid = 0
                        loss_val = 0.0
                        t_total = tgt.shape[1]
                        for t0 in range(0, t_total, 256):
                            t1 = min(t_total, t0 + 256)
                            sub_tgt = tgt[:, t0:t1].reshape(-1)
                            sub_valid = int((sub_tgt != -100).sum().item())
                            if sub_valid == 0:
                                continue
                            sub_logits = raw_logits[:, t0:t1, :].reshape(-1, raw_logits.shape[-1]).float()
                            loss_val += float(F.cross_entropy(sub_logits, sub_tgt, ignore_index=-100, reduction="sum").item())
                            n_valid += sub_valid
                        doc_nll += loss_val
                        doc_tokens += n_valid
                        pos = end

                    total_nll_nats += doc_nll
                    total_scored_tokens += doc_tokens
                    total_utf8_bytes += doc_bytes
                    docs_scored += 1
    finally:
        if orig_max_len is not None:
            tokenizer.model_max_length = orig_max_len

    elapsed = time.perf_counter() - started
    if total_utf8_bytes == 0 or total_scored_tokens == 0:
        raise ValueError(f"No scoreable documents/tokens found in {p}")

    bpb = total_nll_nats / (total_utf8_bytes * math.log(2.0))
    return {
        "dataset": str(p),
        "docs_scored": docs_scored,
        "total_scored_tokens": total_scored_tokens,
        "total_utf8_bytes": total_utf8_bytes,
        "mean_ce_nats": round(total_nll_nats / total_scored_tokens, 6),
        "bpb": round(bpb, 6),
        "elapsed_seconds": round(elapsed, 2),
        "max_seq_len": win,
        "requested_max_seq_len": requested_win,
        "window_clamped": win != requested_win,
        "exact_window": bool(exact_window),
        "max_input_len_used": max_input_len_used,
        "bos_prepended": start_kind == "bos" and start_id is not None,
        "doc_start_id": start_id,
        "doc_start_kind": start_kind,
    }


def score_bpb_subsets(
    jsonl_paths: dict[str, Path],
    model: Any,
    tokenizer: Any,
    *,
    device: torch.device,
    max_seq_len: int | None = None,
    max_docs: int | None = None,
    exact_window: bool = False,
    strict_window: bool = False,
    manifest: dict[str, Any] | None = None,
    doc_start: tuple[int | None, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run ``score_bpb`` per named held-out subset; returns ``{name: score_bpb result}``.

    Each result carries ``bpb`` and ``total_scored_tokens`` (plus docs, bytes, window info).
    """
    return {
        str(name): score_bpb(
            model,
            tokenizer,
            Path(path),
            device=device,
            max_seq_len=max_seq_len,
            max_docs=max_docs,
            exact_window=exact_window,
            strict_window=strict_window,
            manifest=manifest,
            doc_start=doc_start,
        )
        for name, path in jsonl_paths.items()
    }


def generation_inputs(
    tokenizer: Any, prompt: str, *, device: torch.device,
    doc_start: tuple[int | None, str] | None, path: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if doc_start is not None:
        ids = torch.tensor([encode_document_prompt(tokenizer, prompt, doc_start, path=path)], dtype=torch.long, device=device)
        return ids, torch.ones_like(ids)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    ids = encoded["input_ids"].to(device)
    mask = encoded.get("attention_mask")
    return ids, torch.ones_like(ids) if mask is None else mask.to(device)


def plan_new_tokens(ctx: int, prompt_len: int, requested: int) -> int:
    """Strict generation budget: ``min(requested, ctx - prompt_len)``, or 0 when no position is left (over window).

    There is deliberately no minimum: the former ``max(8, ...)`` asked for eight new tokens even when fewer positions
    remained or fewer were requested. A result of 0 means the prompt fills the window: the caller must not generate and
    must report the sample as ``over_window`` (a failure in the pass@k denominator, listed separately).
    """
    if int(requested) < 1:
        raise ValueError(f"requested new tokens must be >= 1, got {requested}")
    remaining = int(ctx) - int(prompt_len)
    if remaining <= 0:
        return 0
    return min(int(requested), remaining)


class Completions(list):
    """List of completion strings; ``over_window`` is True when the prompt left no room to generate (the list then holds
    None placeholders, one per requested sample, and nothing was generated)."""

    over_window: bool = False


def _generate_completions(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int,
    do_sample: bool,
    n_samples: int,
    temperature: float,
    top_p: float,
    gen_batch_size: int,
    seed: int,
    strip_prompt_tail: bool = False,
    doc_start: tuple[int | None, str] | None = None,
    path: str = "",
) -> list[str]:
    input_ids, attn_mask = generation_inputs(tokenizer, prompt, device=device, doc_start=doc_start, path=path)

    prompt_len = int(input_ids.shape[1])
    max_ctx = int(getattr(getattr(model, "config", None), "max_position_embeddings", 2048) or 2048)
    eff_new = plan_new_tokens(max_ctx, prompt_len, max_new_tokens)
    if eff_new == 0:
        over = Completions([None] * int(n_samples))
        over.over_window = True
        return over
    stop_criteria = _make_stop_criteria(tokenizer, prompt_len, skip_leading_newlines=strip_prompt_tail)

    outputs: list[str] = Completions()
    remaining = int(n_samples)
    cur_bs = max(1, min(int(gen_batch_size), remaining))
    round_idx = 0
    while remaining > 0:
        take = min(cur_bs, remaining)
        try:
            torch.manual_seed(int(seed) + round_idx)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed) + round_idx)
            gen_kw: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": eff_new,
                "use_cache": True,
                "pad_token_id": tokenizer.pad_token_id,
                "stopping_criteria": stop_criteria,
            }
            if getattr(tokenizer, "eos_token_id", None) is not None:
                gen_kw["eos_token_id"] = tokenizer.eos_token_id
            if do_sample:
                gen_kw.update(
                    {
                        "do_sample": True,
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "num_return_sequences": take,
                    }
                )
            else:
                gen_kw["do_sample"] = False
            with torch.no_grad():
                seq = model.generate(**gen_kw)
            for row_i in range(seq.shape[0]):
                txt = tokenizer.decode(seq[row_i, prompt_len:].tolist(), skip_special_tokens=True)
                outputs.append(txt)
            remaining -= take
            round_idx += 1
        except torch.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
    return outputs


def evaluate_code_benchmark(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[dict[str, Any]],
    pool: Any,
    *,
    device: torch.device,
    max_new_tokens: int = 256,
    n_samples: int = 20,
    temperature: float = 0.8,
    top_p: float = 0.95,
    gen_batch_size: int = 20,
    seed: int = 1337,
    skip_sampling: bool = False,
    strip_prompt_tail: bool = False,
    sample_sink: list[dict[str, Any]] | None = None,
    doc_start: tuple[int | None, str] | None = None,
) -> dict[str, Any]:
    """Run greedy pass@1 plus optional n=20 sampled pass@1/pass@10 through WasiJudgePool.

    ``strip_prompt_tail`` feeds ``prompt.rstrip()`` to the model and re-adds the newline when
    assembling candidates. ``sample_sink``, if given, receives one dict per executed sample
    (task id, kind, sample index, raw completion, pass).
    """
    t0 = time.perf_counter()
    greedy_candidates: list[str | None] = []
    greedy_raw: list[str | None] = []
    greedy_over: list[str] = []  # task ids whose prompt left no room to generate (never executed as a pass)
    for t_idx, task in enumerate(tasks):
        comps = _generate_completions(
            model,
            tokenizer,
            generation_prompt(task, strip_prompt_tail),
            device=device,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            n_samples=1,
            temperature=0.0,
            top_p=1.0,
            gen_batch_size=1,
            seed=seed + t_idx,
            strip_prompt_tail=strip_prompt_tail,
            doc_start=doc_start,
            path=f"{task['id'].replace('/', '_')}.py",
        )
        greedy_raw.append(comps[0])
        if getattr(comps, "over_window", False):
            greedy_over.append(task["id"])
        # an over-window task has no completion: its prompt-only candidate is never built or executed
        greedy_candidates.append(None if comps[0] is None
                                 else assemble_candidate_source(task, comps[0], strip_prompt_tail=strip_prompt_tail))

    over_set = set(greedy_over)
    run_idx = [i for i in range(len(tasks)) if greedy_candidates[i] is not None]
    run_res = pool.check_batch([(greedy_candidates[i], tasks[i]["tests"], tasks[i]["imports"]) for i in run_idx])
    greedy_results = [{"passed": False} for _ in tasks]
    for i, res in zip(run_idx, run_res):
        greedy_results[i] = res
    greedy_passed = sum(1 for r, t in zip(greedy_results, tasks) if r["passed"] and t["id"] not in over_set)
    if sample_sink is not None:
        for t_idx, task in enumerate(tasks):
            sample_sink.append(
                {
                    "task_id": task["id"],
                    "benchmark": task["benchmark"],
                    "kind": "greedy",
                    "sample_idx": 0,
                    "completion": greedy_raw[t_idx],
                    "over_window": task["id"] in over_set,
                    "pass": bool(greedy_results[t_idx]["passed"]) and task["id"] not in over_set,
                }
            )
    greedy_ci = wilson_interval(greedy_passed, len(tasks))

    result: dict[str, Any] = {
        "benchmark": tasks[0]["benchmark"] if tasks else "unknown",
        "num_problems": len(tasks),
        "greedy_pass_at_1": greedy_ci,
        "max_new_tokens": int(max_new_tokens),
        "prompt_format": PROMPT_FORMATS.get(tasks[0]["benchmark"], "custom") if tasks else "unknown",
        "stop_markers": list(STOP_MARKERS),
        "strip_prompt_tail": bool(strip_prompt_tail),
        "prompt_template": PROMPT_TEMPLATES.get(tasks[0]["benchmark"]) if tasks else None,
        "first_generation_prompt_repr": repr(generation_prompt(tasks[0], strip_prompt_tail)) if tasks else None,
        "doc_start_id": doc_start[0] if doc_start is not None else None,
        "doc_start_kind": doc_start[1] if doc_start is not None else None,
    }

    if not skip_sampling and n_samples > 0:
        per_task_c: list[int] = []
        unique_total = 0
        raw_total = 0
        any_pass_count = 0
        sampling_over: list[str] = []
        for t_idx, task in enumerate(tasks):
            raw_comps = _generate_completions(
                model,
                tokenizer,
                generation_prompt(task, strip_prompt_tail),
                device=device,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                n_samples=n_samples,
                temperature=temperature,
                top_p=top_p,
                gen_batch_size=gen_batch_size,
                seed=seed + 10_000 + t_idx * 97,
                strip_prompt_tail=strip_prompt_tail,
                doc_start=doc_start,
                path=f"{task['id'].replace('/', '_')}.py",
            )
            if getattr(raw_comps, "over_window", False):
                sampling_over.append(task["id"])
                per_task_c.append(0)  # over-window: a failure that stays in the pass@k denominator, nothing is executed
                if sample_sink is not None:
                    sample_sink.append({"task_id": task["id"], "benchmark": task["benchmark"], "kind": "sample",
                                        "sample_idx": 0, "completion": None, "over_window": True, "pass": False})
                continue
            sources = [assemble_candidate_source(task, c, strip_prompt_tail=strip_prompt_tail) for c in raw_comps]
            raw_total += len(sources)
            unique_sources: list[str] = list(dict.fromkeys(sources))
            unique_total += len(unique_sources)

            wasi_out = pool.check_batch([(src, task["tests"], task["imports"]) for src in unique_sources])
            passed_map = {src: bool(res["passed"]) for src, res in zip(unique_sources, wasi_out)}
            c = sum(1 for src in sources if passed_map.get(src, False))
            if sample_sink is not None:
                for s_idx, (raw_c, src) in enumerate(zip(raw_comps, sources)):
                    sample_sink.append(
                        {
                            "task_id": task["id"],
                            "benchmark": task["benchmark"],
                            "kind": "sample",
                            "sample_idx": s_idx,
                            "completion": raw_c,
                            "over_window": False,
                            "pass": bool(passed_map.get(src, False)),
                        }
                    )
            per_task_c.append(c)
            if c > 0:
                any_pass_count += 1

        p1_list = [unbiased_pass_at_k(n_samples, c, 1) for c in per_task_c]
        p10_list = [unbiased_pass_at_k(n_samples, c, min(10, n_samples)) for c in per_task_c]
        result["sampling"] = {
            "n_samples": int(n_samples),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "raw_candidates_total": raw_total,
            "unique_wasi_executed_total": unique_total,
            "dedup_savings_ratio": round(1.0 - (unique_total / max(1, raw_total)), 4),
            "pass_at_1_unbiased": round(sum(p1_list) / max(1, len(p1_list)), 6),
            "pass_at_10_unbiased": round(sum(p10_list) / max(1, len(p10_list)), 6),
            "any_pass_at_n": wilson_interval(any_pass_count, len(tasks)),
        }
        if sampling_over:
            result["sampling"]["over_window_task_ids"] = sampling_over

    if greedy_over:
        result["over_window"] = {"greedy_task_ids": greedy_over, "count": len(greedy_over),
                                 "denominator": "counted as a failure in pass@1 (stays in the denominator); not generated"}
    result["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return result


def verify_canonical_oracles(
    pool: Any,
    humaneval_tasks: Sequence[dict[str, Any]],
    mbpp_tasks: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Run official canonical solutions through WasiJudgePool to verify test oracle integrity."""
    he_res = pool.check_batch([(t["canonical_source"], t["tests"], t["imports"]) for t in humaneval_tasks])
    mb_res = pool.check_batch([(t["canonical_source"], t["tests"], t["imports"]) for t in mbpp_tasks])
    he_pass = sum(1 for r in he_res if r["passed"])
    mb_pass = sum(1 for r in mb_res if r["passed"])
    return {
        "humaneval_canonical": wilson_interval(he_pass, len(humaneval_tasks)),
        "mbpp_sanitized_canonical": wilson_interval(mb_pass, len(mbpp_tasks)),
    }


TOKENIZER_TAG_AUTO_BOS = "v2-bos"
TOKENIZER_TAG_NO_AUTO_BOS = "no-auto-bos"
TOKENIZER_TAG_OTHER = "other-post-processor"


def _post_processor_tag(post_processor: Any) -> str:
    """Tag a tokenizer.json ``post_processor`` by whether it inserts special tokens automatically.

    ``v2-bos``: the frozen tok32k_ml_v2 style (a processor whose template adds a special token, i.e.
    the automatic ``<bos>`` that ``add_special_tokens=True`` prepends). ``no-auto-bos``: ``null`` or a
    ByteLevel-only processor. Anything else is tagged ``other-post-processor`` so it never silently
    compares with either.
    """
    if post_processor is None:
        return TOKENIZER_TAG_NO_AUTO_BOS
    if not isinstance(post_processor, dict):
        return TOKENIZER_TAG_OTHER
    kind = post_processor.get("type")
    if kind == "ByteLevel":
        return TOKENIZER_TAG_NO_AUTO_BOS
    if kind == "Sequence":
        tags = {_post_processor_tag(p) for p in post_processor.get("processors", [])}
        if TOKENIZER_TAG_AUTO_BOS in tags:
            return TOKENIZER_TAG_AUTO_BOS
        return TOKENIZER_TAG_OTHER if TOKENIZER_TAG_OTHER in tags else TOKENIZER_TAG_NO_AUTO_BOS
    if kind == "TemplateProcessing":
        single = post_processor.get("single") or []
        if any(isinstance(item, dict) and "SpecialToken" in item for item in single):
            return TOKENIZER_TAG_AUTO_BOS
        return TOKENIZER_TAG_NO_AUTO_BOS
    if kind in ("BertProcessing", "RobertaProcessing"):
        return TOKENIZER_TAG_AUTO_BOS
    return TOKENIZER_TAG_OTHER


def tokenizer_provenance(tokenizer: Any, *, tokenizer_dir: Path | None, model_spec: str) -> dict[str, Any]:
    """``{tokenizer_json_sha256, tag, sha_source}`` for an E1 receipt entry.

    The sha is over the on-disk ``tokenizer.json`` (``--tokenizer-dir`` first, then a local
    ``model_spec`` directory) so it equals ``data.tokenizer_json_sha256`` in ladder receipts. When no
    file exists (hub model) the sha is over the loaded tokenizer's serialisation and ``sha_source`` says so.
    """
    import hashlib

    candidates = [Path(tokenizer_dir) / "tokenizer.json"] if tokenizer_dir is not None else []
    spec_path = Path(model_spec)
    if spec_path.is_dir():
        candidates.append(spec_path / "tokenizer.json")
    for cand in candidates:
        if cand.is_file():
            raw = cand.read_bytes()
            try:
                post = json.loads(raw.decode("utf-8")).get("post_processor")
            except (ValueError, UnicodeDecodeError):
                post = {"type": "unparseable"}
            return {
                "tokenizer_json_sha256": hashlib.sha256(raw).hexdigest(),
                "tag": _post_processor_tag(post),
                "sha_source": "file",
            }
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        text = backend.to_str()
        return {
            "tokenizer_json_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "tag": _post_processor_tag(json.loads(text).get("post_processor")),
            "sha_source": "serialized",
        }
    return {"tokenizer_json_sha256": None, "tag": None, "sha_source": None}


def receipt_tokenizer_tag(entry: dict[str, Any]) -> str:
    """Tag of an E1 model entry; a v2-era orrery receipt without the field counts as ``v2-bos``."""
    tok = entry.get("tokenizer")
    if isinstance(tok, dict) and tok.get("tag"):
        return str(tok["tag"])
    meta = entry.get("meta") or {}
    if str(meta.get("source_kind", "")).startswith("orrery"):
        return TOKENIZER_TAG_AUTO_BOS
    return "untagged"


def e1_entries_comparable(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    """False when two E1 entries differ in tokenizer tag (v2-bos scores are never compared with v2r1 ones)."""
    ta, tb = receipt_tokenizer_tag(a), receipt_tokenizer_tag(b)
    if ta != tb:
        return False, f"tokenizer tag differs: {ta!r} vs {tb!r}"
    return True, "ok"


def _extract_e1_metric(entry: dict[str, Any], section: str, field: str) -> float | None:
    sub = entry.get(section)
    if not isinstance(sub, dict):
        return None
    val = sub.get(field)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def build_e1_comparison_summary(
    models: list[dict[str, Any]],
    *,
    baseline_index: int = 0,
) -> dict[str, Any]:
    """Build tokenizer-guarded model-vs-model comparison entries using ``e1_entries_comparable``.

    Withholds cross-tokenizer deltas (``delta=None``) whenever two entries disagree on tokenizer tag,
    while preserving both tokenizer tags, the bounded refusal reason, and each model's individual scores.
    """
    metric_specs = (
        ("heldout_bpb", "bpb"),
        ("humaneval", "pass_at_1"),
        ("mbpp_sanitized", "pass_at_1"),
    )
    if not models:
        return {"baseline_index": baseline_index, "pairs": []}
    if isinstance(baseline_index, bool) or not isinstance(baseline_index, int) or not (0 <= baseline_index < len(models)):
        raise ValueError(f"baseline_index {baseline_index!r} out of range for {len(models)} models")

    base = models[baseline_index]
    pairs: list[dict[str, Any]] = []
    for idx, cand in enumerate(models):
        if idx == baseline_index:
            continue
        comparable, reason = e1_entries_comparable(base, cand)
        tag_a = receipt_tokenizer_tag(base)
        tag_b = receipt_tokenizer_tag(cand)
        metrics: dict[str, dict[str, float | None]] = {}
        for section, field in metric_specs:
            score_a = _extract_e1_metric(base, section, field)
            score_b = _extract_e1_metric(cand, section, field)
            delta: float | None = None
            if comparable and score_a is not None and score_b is not None:
                delta = score_b - score_a
            metrics[f"{section}.{field}"] = {
                "score_a": score_a,
                "score_b": score_b,
                "delta": delta,
            }
        pairs.append(
            {
                "model_a": base.get("model"),
                "model_b": cand.get("model"),
                "index_a": baseline_index,
                "index_b": idx,
                "tokenizer_tag_a": tag_a,
                "tokenizer_tag_b": tag_b,
                "comparable": comparable,
                "reason": reason,
                "metrics": metrics,
            }
        )
    return {"baseline_index": baseline_index, "pairs": pairs}


_RECALL_PROBES_MODULE = "recall_probes"


def score_recall(
    model: Any, tokenizer: Any, *, device: torch.device, doc_start: tuple[int | None, str] | None, window: int, seed: int,
    items_per_cell: int = 4,
) -> dict[str, Any]:
    """Synthetic recall probes (``recall_probes.py``) at ``window`` tokens; fails closed over the model's context."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    # Variable module name: the ladder's code_hashes() follows only constant import names, so recall_probes.py stays
    # out of every probes-off run's code_sha256 (it is hashed as generator_sha256 only when probes are on).
    recall_probes = importlib.import_module(_RECALL_PROBES_MODULE)

    ctx = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if ctx is not None and int(window) > int(ctx):
        raise ValueError(f"--recall-window {window} exceeds the model context {ctx}")
    items = recall_probes.generate_probe_set(
        tokenizer, seed=seed, items_per_cell=items_per_cell, window=int(window),
        doc_start_id=None if doc_start is None else doc_start[0],
    )
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        return recall_probes.score_recall_probes(model, items, device=device, window=int(window), ci_seed=seed)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()


def evaluate_model(
    model_spec: str,
    *,
    tokenizer_dir: Path | None = None,
    wasi_runtime: Path = DEFAULT_WASI_RUNTIME,
    humaneval_path: Path = DEFAULT_HUMANEVAL_PATH,
    mbpp_cache_path: Path = DEFAULT_MBPP_CACHE_PATH,
    heldout_bpb_path: Path | None = DEFAULT_HELDOUT_BPB_PATH,
    device_spec: str = "auto",
    dtype_spec: str = "auto",
    trust_remote_code: bool = False,
    local_files_only: bool = False,
    wasi_workers: int = 8,
    max_new_tokens: int = 256,
    n_samples: int = 20,
    gen_batch_size: int = 20,
    limit_problems: int | None = None,
    max_bpb_docs: int | None = None,
    skip_bpb: bool = False,
    skip_sampling: bool = False,
    seed: int = 1337,
    strip_prompt_tail: bool = False,
    dump_samples_path: Path | None = None,
    bpb_max_seq_len: int | None = None,
    bpb_exact_window: bool = False,
    bpb_subsets: dict[str, Path] | None = None,
    data_manifest: Path | None = None,
    recall_probes: bool = False,
    recall_window: int = 2048,
    recall_seed: int = 1337,
) -> dict[str, Any]:
    from orrery.wasi_factory import WasiJudgePool

    device = resolve_device(device_spec)
    dtype = resolve_dtype(dtype_spec, device)
    model, tok, model_meta = load_eval_model_and_tokenizer(
        model_spec,
        tokenizer_dir=tokenizer_dir,
        device=device,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    is_orrery = model_meta["source_kind"].startswith("orrery")
    tokenizer_info = tokenizer_provenance(tok, tokenizer_dir=tokenizer_dir, model_spec=model_spec)
    manifest = json.loads(Path(data_manifest).read_text(encoding="utf-8")) if data_manifest is not None else None
    doc_start = resolve_checkpoint_doc_start(
        tok, model.config, manifest=manifest, recorded=model_meta.get("document_start"),
    )
    if (doc_start is None and is_orrery and heldout_bpb_path is not None
            and Path(heldout_bpb_path).is_file()):
        inferred_manifest = find_heldout_manifest(Path(heldout_bpb_path))
        if inferred_manifest is not None:
            doc_start = resolve_doc_start(inferred_manifest, tok)
    # Unmarked external controls keep automatic generation tokenization and legacy BPB.
    scoring_manifest = manifest if is_orrery or manifest is not None else {}

    he_tasks = load_humaneval_tasks(humaneval_path)
    mb_tasks = load_mbpp_sanitized_tasks(mbpp_cache_path, allow_download=not local_files_only)
    if limit_problems is not None:
        he_tasks = he_tasks[: int(limit_problems)]
        mb_tasks = mb_tasks[: int(limit_problems)]

    entry: dict[str, Any] = {
        "model": model_spec,
        "status": "MEASURED",
        "meta": model_meta,
        "tokenizer": tokenizer_info,
        "is_subset_smoke": bool(limit_problems is not None or max_bpb_docs is not None),
    }

    if not skip_bpb and heldout_bpb_path is not None and Path(heldout_bpb_path).is_file():
        entry["heldout_bpb"] = score_bpb(
            model,
            tok,
            Path(heldout_bpb_path),
            device=device,
            max_seq_len=bpb_max_seq_len,
            max_docs=max_bpb_docs,
            exact_window=bpb_exact_window,
            manifest=scoring_manifest,
            doc_start=doc_start,
        )
    else:
        entry["heldout_bpb"] = None
    if not skip_bpb and bpb_subsets:
        entry["heldout_bpb_subsets"] = score_bpb_subsets(
            bpb_subsets,
            model,
            tok,
            device=device,
            max_seq_len=bpb_max_seq_len,
            max_docs=max_bpb_docs,
            exact_window=bpb_exact_window,
            manifest=scoring_manifest,
            doc_start=doc_start,
        )
    if recall_probes:
        entry["recall"] = score_recall(model, tok, device=device, doc_start=doc_start, window=recall_window, seed=recall_seed)
    sink: list[dict[str, Any]] | None = [] if dump_samples_path is not None else None

    # WASI bounds host access. Completion integrity retains a shared-interpreter
    # risk: candidates can inspect the guest harness nonce/frames, as recorded
    # in the pool provenance. Adversarial scoring needs a trusted judging boundary.
    pool = WasiJudgePool(wasi_runtime, workers=wasi_workers, fuel=30_000_000_000, seconds=5.0)
    try:
        entry["wasi_provenance"] = pool.provenance()
        entry["humaneval"] = evaluate_code_benchmark(
            model,
            tok,
            he_tasks,
            pool,
            device=device,
            max_new_tokens=max_new_tokens,
            n_samples=n_samples,
            gen_batch_size=gen_batch_size,
            seed=seed,
            skip_sampling=skip_sampling,
            strip_prompt_tail=strip_prompt_tail,
            sample_sink=sink,
            doc_start=doc_start,
        )
        entry["mbpp_sanitized"] = evaluate_code_benchmark(
            model,
            tok,
            mb_tasks,
            pool,
            device=device,
            max_new_tokens=max_new_tokens,
            n_samples=n_samples,
            gen_batch_size=gen_batch_size,
            seed=seed + 1000,
            skip_sampling=skip_sampling,
            strip_prompt_tail=strip_prompt_tail,
            sample_sink=sink,
            doc_start=doc_start,
        )
        if dump_samples_path is not None and sink is not None:
            dump_path = Path(dump_samples_path)
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            with dump_path.open("a", encoding="utf-8", newline="\n") as dump_fh:
                for rec in sink:
                    dump_fh.write(json.dumps({"model": model_spec, **rec}, ensure_ascii=False) + "\n")
    finally:
        pool.close()
        if device.type == "cuda":
            del model
            torch.cuda.empty_cache()

    return entry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_CONTROL_MODELS), help="HF model IDs or local checkpoints")
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--wasi-runtime", type=Path, default=DEFAULT_WASI_RUNTIME)
    parser.add_argument("--humaneval-path", type=Path, default=DEFAULT_HUMANEVAL_PATH)
    parser.add_argument("--mbpp-cache-path", type=Path, default=DEFAULT_MBPP_CACHE_PATH)
    parser.add_argument("--heldout-bpb-path", type=Path, default=DEFAULT_HELDOUT_BPB_PATH)
    parser.add_argument("--data-manifest", type=Path, default=None, help="Training document format for generation and BPB scoring")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--wasi-workers", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--gen-batch-size", type=int, default=20)
    parser.add_argument("--limit-problems", type=int, default=None, help="Smoke-only cap per benchmark (full runs omit this)")
    parser.add_argument("--max-bpb-docs", type=int, default=None)
    parser.add_argument("--skip-bpb", action="store_true")
    parser.add_argument(
        "--recall-probes", action="store_true",
        help="Also score the synthetic recall probes (eval/recall_probes.py): acc, value NLL, no-context NLL, recall gain",
    )
    parser.add_argument("--recall-window", type=int, default=2048, help="Probe window in tokens (the trained window)")
    parser.add_argument("--recall-seed", type=int, default=1337)
    parser.add_argument("--skip-sampling", action="store_true")
    parser.add_argument(
        "--strip-prompt-tail",
        action="store_true",
        help="Feed prompt.rstrip() (no trailing newline) and re-add the newline when assembling candidates",
    )
    parser.add_argument("--dump-samples", type=Path, default=None, help="Append per-sample JSONL (model, task_id, completion, pass)")
    parser.add_argument("--bpb-max-seq-len", type=int, default=None, help="Held-out bpb window (default 2048, clamped to model ctx)")
    parser.add_argument("--bpb-exact-window", action="store_true", help="Feed exactly --bpb-max-seq-len input tokens per forward")
    parser.add_argument(
        "--bpb-subset",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Extra held-out subset scored separately (repeatable), e.g. clean=heldout_clean.jsonl",
    )
    parser.add_argument("--verify-oracles", action="store_true", help="Verify canonical solutions in WASI and print oracle receipt")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.verify_oracles:
        from orrery.wasi_factory import WasiJudgePool

        he = load_humaneval_tasks(args.humaneval_path)
        mb = load_mbpp_sanitized_tasks(args.mbpp_cache_path, allow_download=not args.local_files_only)
        pool = WasiJudgePool(args.wasi_runtime, workers=args.wasi_workers, fuel=30_000_000_000, seconds=5.0)
        try:
            oracle_report = verify_canonical_oracles(pool, he, mb)
        finally:
            pool.close()
        print(json.dumps({"oracle_check": oracle_report}, indent=2))
        return oracle_report

    bpb_subsets: dict[str, Path] = {}
    for spec in args.bpb_subset:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--bpb-subset expects NAME=PATH, got {spec!r}")
        bpb_subsets[name] = Path(path)

    results: list[dict[str, Any]] = []
    for model_spec in args.models:
        entry = evaluate_model(
            model_spec,
            tokenizer_dir=args.tokenizer_dir,
            wasi_runtime=args.wasi_runtime,
            humaneval_path=args.humaneval_path,
            mbpp_cache_path=args.mbpp_cache_path,
            heldout_bpb_path=args.heldout_bpb_path,
            device_spec=args.device,
            dtype_spec=args.dtype,
            trust_remote_code=args.trust_remote_code,
            local_files_only=args.local_files_only,
            wasi_workers=args.wasi_workers,
            max_new_tokens=args.max_new_tokens,
            n_samples=args.n_samples,
            gen_batch_size=args.gen_batch_size,
            limit_problems=args.limit_problems,
            max_bpb_docs=args.max_bpb_docs,
            skip_bpb=args.skip_bpb,
            skip_sampling=args.skip_sampling,
            seed=args.seed,
            strip_prompt_tail=args.strip_prompt_tail,
            dump_samples_path=args.dump_samples,
            bpb_max_seq_len=args.bpb_max_seq_len,
            bpb_exact_window=args.bpb_exact_window,
            bpb_subsets=bpb_subsets or None,
            data_manifest=args.data_manifest,
            recall_probes=args.recall_probes,
            recall_window=args.recall_window,
            recall_seed=args.recall_seed,
        )
        results.append(entry)

    receipt = {
        "schema": "orrery-zero-e1-eval-v1",
        "device_used": str(resolve_device(args.device)),
        "cuda_available": bool(torch.cuda.is_available()),
        "humaneval_total": 164,
        "mbpp_sanitized_total": len(load_mbpp_sanitized_tasks(args.mbpp_cache_path, allow_download=False))
        if Path(args.mbpp_cache_path).is_file()
        else None,
        "prompt_formats": PROMPT_FORMATS,
        "prompt_templates": PROMPT_TEMPLATES,
        "strip_prompt_tail": bool(args.strip_prompt_tail),
        "stop_markers": list(STOP_MARKERS),
        "e2_published_references": E2_PUBLISHED_REFERENCES,
        "models": results,
        "comparisons": build_e1_comparison_summary(results),
    }
    from orrery.artifact_paths import portable_value

    receipt = portable_value(receipt, root=REPO_ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    main()
