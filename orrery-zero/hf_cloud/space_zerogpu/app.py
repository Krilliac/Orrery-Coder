"""Orrery-Zero Studio: Gradio + ZeroGPU showcase for Orrery-v3/Zero `generate_v3`.

Designed to run inside a Hugging Face ZeroGPU Space (`sdk: gradio`,
`suggested_hardware: zero-a10g`), while remaining cleanly importable locally even
when ``spaces`` or ``gradio`` are not installed.

Never downloads any model checkpoint at import time; weights load lazily on
explicit UI invocation or explicit ``run_v3_inference`` / ``load_model_and_tokenizer`` calls.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import wraps
import importlib.util
import json
import math
import os
from pathlib import Path
from threading import Lock
import time
from typing import Any, Callable

from orrery.document_prompts import encode_document_prompt, resolve_checkpoint_doc_start, restore_release_document_start

try:
    import spaces  # type: ignore[import-not-found]

    HAS_SPACES = True
except ImportError:
    spaces = None
    HAS_SPACES = False

try:
    import gradio as gr  # type: ignore[import-not-found]

    HAS_GRADIO = True
except ImportError:
    gr = None
    HAS_GRADIO = False

ZEROGPU_DURATION_SECONDS = 90

# Server-side deadline gate for the batch endpoints (see ``_check_gate``). The caller's billing ledger stores a bound
# that assumes a call is refused here once its ``not_after`` has passed, so these values must match the client's
# (``zerogpu_daily_harvest.GATE_WINDOW_S`` and ``MAX_CLOCK_SKEW_S``).
GATE_VERSION = 1
GATE_WINDOW_S = 600.0
MAX_CLOCK_SKEW_S = 60.0
GATE_SLACK_S = 60.0
BATCH_GPU_DURATION_S = 75
BATCH_GPU_SIZE = "large"

def _split_entry(entry: str) -> tuple[str, str | None]:
    """Split an operator allowlist entry ``owner/name`` or ``owner/name@revision``."""
    repo, sep, rev = entry.strip().partition("@")
    return repo.strip(), (rev.strip() or None) if sep else None


DEFAULT_MODEL_ID = _split_entry(os.environ.get("ORRERY_MODEL_ID", ""))[0]
MODEL_CACHE_SIZE = 2
# Orrery modules the in-package loader needs. They must resolve from this Space's own ``orrery/`` directory.
REQUIRED_PACKAGE_MODULES = ("configuration_orrery", "modeling_orrery", "delta_core", "v3_core")


def allowed_repo_revisions() -> dict[str, str | None]:
    """Hub repos this Space may load, mapped to their pinned revision (or None).

    Sources: ORRERY_MODEL_ID plus ORRERY_ALLOWED_REPO_IDS (comma separated); each entry is ``owner/name``
    or ``owner/name@revision``. Read on every call so the operator's environment, never a request,
    decides the set.
    """
    entries = [os.environ.get("ORRERY_MODEL_ID", "")]
    entries += os.environ.get("ORRERY_ALLOWED_REPO_IDS", "").split(",")
    parsed = (_split_entry(e) for e in entries if e.strip())
    return {repo: rev for repo, rev in parsed if repo}


def allowed_repo_ids() -> frozenset[str]:
    return frozenset(allowed_repo_revisions())


def allowed_local_roots() -> list[Path]:
    """Local directories requests may load from: ORRERY_ALLOWED_LOCAL_PATHS (os.pathsep separated)
    plus an ORRERY_MODEL_ID that names an existing directory. Requests cannot add to this list."""
    raw = [p for p in os.environ.get("ORRERY_ALLOWED_LOCAL_PATHS", "").split(os.pathsep) if p.strip()]
    default = os.environ.get("ORRERY_MODEL_ID", "").strip()
    if default and Path(default).is_dir():
        raw.append(default)
    return [Path(p).resolve() for p in raw]


def _package_module_present(name: str) -> bool:
    """True when ``orrery.<name>`` resolves from the same directory as the package's own modules."""
    try:
        spec = importlib.util.find_spec("orrery." + name)
        package = importlib.util.find_spec("orrery")
    except (ImportError, ValueError):
        return False
    if spec is None or package is None or not spec.origin or not package.submodule_search_locations:
        return False
    origin = Path(spec.origin).resolve()
    return any(origin.parent == Path(loc).resolve() for loc in package.submodule_search_locations)


def check_package_modules() -> None:
    """Fail closed, before any download, if the Space lacks an in-package module the loader needs."""
    missing = [name for name in REQUIRED_PACKAGE_MODULES if not _package_module_present(name)]
    if missing:
        raise RuntimeError(
            "Space is missing in-package modules needed to load the model: "
            + ", ".join(f"orrery/{name}.py" for name in missing)
            + ". Copy them from the repository's orrery/ directory (see README step 2); "
              "remote or checkpoint-supplied code is never loaded."
        )

_MODEL_CACHE: "OrderedDict[tuple[str, bool], tuple[Any, Any]]" = OrderedDict()
_CACHE_LOCK = Lock()
_TOKENIZER_LOCK = Lock()


def gpu_decorator(*, duration: int = ZEROGPU_DURATION_SECONDS) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap inference with ``@spaces.GPU(duration=...)`` when available, else no-op."""
    if HAS_SPACES and hasattr(spaces, "GPU"):
        return spaces.GPU(duration=duration)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        _wrapped._zerogpu_duration = duration  # type: ignore[attr-defined]
        _wrapped._zerogpu_fallback = True  # type: ignore[attr-defined]
        return _wrapped

    return _decorator


def _resolve_allowlisted_local_dir(raw: str) -> str | None:
    """Resolve ``raw`` against operator ``allowed_local_roots()`` by walking ``os.scandir`` from the trusted root.

    Returns a canonical directory path built strictly from operator-configured roots and ``os.scandir``
    entries (never passing untrusted input bytes to filesystem stat or downstream model loaders).
    Returns ``None`` when ``raw`` does not fall under any allowlisted local root.
    """
    roots = allowed_local_roots()
    if not roots:
        return None
    cand = os.path.normpath(os.path.abspath(raw))
    cand_cmp = os.path.normcase(cand)
    for root in roots:
        root_str = os.path.normpath(str(root))
        prefix = root_str if root_str.endswith(os.sep) else (root_str + os.sep)
        root_cmp = os.path.normcase(root_str)
        prefix_cmp = os.path.normcase(prefix)
        if cand_cmp != root_cmp and not cand_cmp.startswith(prefix_cmp):
            continue
        if cand_cmp == root_cmp:
            if not os.path.exists(root_str):
                raise FileNotFoundError(f"Local model directory does not exist: {raw}")
            if not os.path.isdir(root_str):
                raise ValueError(f"Local model path must be a directory: {root_str}")
            return root_str
        rel = os.path.relpath(cand, root_str)
        parts = Path(rel).parts
        if any(p in ("", ".", "..") for p in parts):
            raise PermissionError(
                "Local model paths are not allowlisted; set ORRERY_ALLOWED_LOCAL_PATHS on the Space."
            )
        cur = root_str
        for part in parts:
            part_cmp = os.path.normcase(part)
            try:
                with os.scandir(cur) as it:
                    hit = next((e for e in it if os.path.normcase(e.name) == part_cmp), None)
            except OSError as exc:
                raise FileNotFoundError(f"Local model directory does not exist: {raw}") from exc
            if hit is None:
                raise FileNotFoundError(f"Local model directory does not exist: {raw}")
            if hit.is_symlink():
                target = os.path.normpath(os.path.realpath(hit.path))
                target_cmp = os.path.normcase(target)
                if target_cmp != root_cmp and not target_cmp.startswith(prefix_cmp):
                    raise PermissionError(
                        "Local model paths are not allowlisted; set ORRERY_ALLOWED_LOCAL_PATHS on the Space."
                    )
                if not os.path.isdir(target):
                    raise ValueError(f"Local model path must be a directory: {target}")
                cur = target
                continue
            if not hit.is_dir(follow_symlinks=False):
                raise ValueError(f"Local model path must be a directory: {hit.path}")
            cur = hit.path
        return cur
    return None


def resolve_model_source(model_source: str | Path | None) -> tuple[str, bool]:
    """Validate and classify a Hub repo ID or local release directory path."""
    raw = str(model_source or DEFAULT_MODEL_ID).strip()
    if not raw:
        raise ValueError(
            "Model source is empty. Provide a Hugging Face repo_id (e.g. 'user/orrery-zero-1b') "
            "or a local checkpoint directory path."
        )

    matched_local = _resolve_allowlisted_local_dir(raw)
    if matched_local is not None:
        return matched_local, True

    candidate = Path(raw)
    looks_local = (
        candidate.is_absolute()
        or raw.startswith((".", "~"))
        or "\\" in raw
        or raw.count("/") > 1
    )
    if looks_local:
        raise PermissionError(
            "Local model paths are not allowlisted; set ORRERY_ALLOWED_LOCAL_PATHS on the Space."
        )

    if "/" not in raw or any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid Hugging Face repo_id {raw!r}; expected 'owner/model-name' or local path.")
    matched_repo = next((r for r in allowed_repo_ids() if r == raw), None)
    if matched_repo is None:
        raise PermissionError(
            f"Hub repo {raw!r} is not allowlisted; set ORRERY_MODEL_ID or ORRERY_ALLOWED_REPO_IDS on the Space."
        )
    return matched_repo, False


def load_model_and_tokenizer(
    model_source: str | Path,
    *,
    local_files_only: bool | None = None,
    use_cache: bool = True,
) -> tuple[Any, Any]:
    """Lazily load an Orrery-v3/Zero model + tokenizer with the in-package classes.

    Remote code is never executed (``trust_remote_code=False``), and Hub ids must be allowlisted by
    the operator, so ``HF_TOKEN`` is only ever sent for repos the owner configured. Optional
    ``owner/name@revision`` allowlist entries pin the Hub revision per repo.
    """
    resolved, is_local = resolve_model_source(model_source)
    eff_local_only = is_local if local_files_only is None else bool(local_files_only)
    cache_key = (resolved, eff_local_only)

    if use_cache:
        with _CACHE_LOCK:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None:
                _MODEL_CACHE.move_to_end(cache_key)
                return cached

    check_package_modules()

    import torch
    from transformers import PreTrainedTokenizerFast

    from orrery.modeling_orrery import OrreryForCausalLM

    token = None if eff_local_only else (os.environ.get("HF_TOKEN") or None)
    revision = None if is_local else allowed_repo_revisions().get(resolved)
    hub_kw: dict[str, Any] = {"revision": revision} if revision else {}
    tok = PreTrainedTokenizerFast.from_pretrained(
        resolved,
        trust_remote_code=False,
        local_files_only=eff_local_only,
        token=token,
        **hub_kw,
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = OrreryForCausalLM.from_pretrained(
        resolved,
        trust_remote_code=False,
        local_files_only=eff_local_only,
        dtype=dtype,
        token=token,
        **hub_kw,
    )
    restore_release_document_start(getattr(model, "config", None), resolved, local_files_only=eff_local_only, token=token)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    inner = getattr(model, "model", None)
    for mod_name in ("pkm", "engram"):
        submod = getattr(inner, mod_name, None)
        if submod is not None and hasattr(submod, "place_table_on_cpu"):
            submod.place_table_on_cpu()

    if use_cache:
        with _CACHE_LOCK:
            _MODEL_CACHE[cache_key] = (model, tok)
            _MODEL_CACHE.move_to_end(cache_key)
            while len(_MODEL_CACHE) > MODEL_CACHE_SIZE:
                _MODEL_CACHE.popitem(last=False)
    return model, tok


def clear_model_cache() -> None:
    """Clear the cached model/tokenizer instances."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _encode_model_input(tokenizer: Any, text: str, device: Any,
                        doc_start: tuple[int | None, str] | None, path: str = "") -> tuple[Any, Any]:
    import torch

    if not isinstance(path, str):
        raise ValueError("Document path must be a string.")
    with _TOKENIZER_LOCK:
        if doc_start is not None:
            ids = encode_document_prompt(tokenizer, text, doc_start, path=path)
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            return input_ids, torch.ones_like(input_ids)
        inputs = tokenizer(text, return_tensors="pt")
    mask = inputs.get("attention_mask")
    return inputs["input_ids"].to(device), mask.to(device) if mask is not None else None


def _newline_token_ids(tokenizer: Any) -> list[int]:
    with _TOKENIZER_LOCK:
        return tokenizer.encode("\n", add_special_tokens=False) if hasattr(tokenizer, "encode") else []


@gpu_decorator(duration=ZEROGPU_DURATION_SECONDS)
def run_v3_inference(
    prompt: str,
    model_source: str | Path | None = None,
    *,
    k: int = 4,
    max_new_tokens: int = 256,
    branch_horizon: int = 40,
    min_margin: float = 0.025,
    uncertainty_threshold: float = 0.88,
    fault_ceiling: float = 0.35,
    seed: int = 42,
    local_files_only: bool | None = None,
    path: str = "",
) -> tuple[str, dict[str, Any]]:
    """Run ``BoundaryDeliberationLoop`` + ``LineExecutionCritic`` tree search via ``generate_v3``."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    model, tokenizer = load_model_and_tokenizer(
        model_source if model_source is not None else DEFAULT_MODEL_ID,
        local_files_only=local_files_only,
    )
    import torch

    device = next(model.parameters()).device
    doc_start = resolve_checkpoint_doc_start(tokenizer, getattr(model, "config", None))
    input_ids, attention_mask = _encode_model_input(tokenizer, prompt, device, doc_start, path)
    newline_ids = _newline_token_ids(tokenizer)
    prompt_len = int(input_ids.shape[1])

    with torch.no_grad():
        if hasattr(model, "generate_v3"):
            seq, details = model.generate_v3(
                input_ids,
                attention_mask=attention_mask,
                k=int(k),
                max_new_tokens=int(max_new_tokens),
                branch_horizon=int(branch_horizon),
                newline_token_ids=newline_ids or None,
                min_margin=float(min_margin),
                uncertainty_threshold=float(uncertainty_threshold),
                fault_ceiling=float(fault_ceiling),
                seed=int(seed),
                return_details=True,
            )
        else:
            seq = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
            )
            details = {"k": 1, "branches": 0, "early_exits": 1, "fallback": "generate"}

    completion_ids = seq[0, prompt_len:]
    completion = tokenizer.decode(completion_ids, skip_special_tokens=True)

    cfg = getattr(model, "config", None)
    telemetry = {
        "device": str(device),
        "zerogpu_active": bool(HAS_SPACES),
        "use_boundary_deliberation": bool(getattr(cfg, "use_boundary_deliberation", False)),
        "use_line_critic": bool(getattr(cfg, "use_line_critic", False)),
        "use_span_delta": bool(getattr(cfg, "use_span_delta", False)),
        "use_key_ridge_vault": bool(getattr(cfg, "use_key_ridge_vault", False)),
        "tree_search": details,
    }
    return completion, telemetry


def studio_generate(
    prompt: str,
    model_source: str,
    k: int,
    max_new_tokens: int,
    branch_horizon: int,
    uncertainty_threshold: float,
    fault_ceiling: float,
    seed: int,
) -> tuple[str, str]:
    """Gradio callback returning generated text and JSON tree-search telemetry."""
    text, telemetry = run_v3_inference(
        prompt,
        model_source=model_source,
        k=int(k),
        max_new_tokens=int(max_new_tokens),
        branch_horizon=int(branch_horizon),
        uncertainty_threshold=float(uncertainty_threshold),
        fault_ceiling=float(fault_ceiling),
        seed=int(seed),
    )
    return text, json.dumps(telemetry, indent=2)


def _parse_batch_payload(payload: str | list[Any], *, item_key: str) -> list[dict[str, Any]]:
    raw = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Batch payload must be a non-empty JSON list of items.")
    parsed: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, str):
            text = entry
            item_id = f"item-{idx}"
            meta: dict[str, Any] = {}
        elif isinstance(entry, dict):
            text = str(entry.get(item_key) or entry.get("prompt") or entry.get("text") or entry.get("code") or "")
            item_id = str(entry.get("id") or f"item-{idx}")
            meta = {k: v for k, v in entry.items() if k not in (item_key, "id")}
        else:
            raise ValueError(f"Unsupported batch entry at index {idx}: {type(entry).__name__}")
        if not text.strip():
            raise ValueError(f"Empty text at batch index {idx}")
        parsed.append({"id": item_id, item_key: text, "meta": meta})
    return parsed


@gpu_decorator(duration=BATCH_GPU_DURATION_S)
def run_v3_batch(
    prompts_json: str | list[Any],
    *,
    repo_id: str | Path | None = None,
    k: int = 4,
    max_new_tokens: int = 256,
    branch_horizon: int = 40,
    seed: int = 42,
    local_files_only: bool | None = None,
) -> str:
    """Stateless <=75s ZeroGPU batch rollout generator returning K candidates per prompt as JSON."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}")

    items = _parse_batch_payload(prompts_json, item_key="prompt")
    target_repo = repo_id if repo_id is not None else DEFAULT_MODEL_ID
    model, tokenizer = load_model_and_tokenizer(target_repo, local_files_only=local_files_only)

    import torch

    device = next(model.parameters()).device
    doc_start = resolve_checkpoint_doc_start(tokenizer, getattr(model, "config", None))
    newline_ids = _newline_token_ids(tokenizer)
    temps = (0.25, 0.45, 0.65, 0.85)
    results: list[dict[str, Any]] = []

    with torch.no_grad():
        for idx, item in enumerate(items):
            prompt = item["prompt"]
            input_ids, attention_mask = _encode_model_input(tokenizer, prompt, device, doc_start, item["meta"].get("path", ""))
            prompt_len = int(input_ids.shape[1])

            candidates: list[dict[str, Any]] = []
            tree_details: dict[str, Any] = {}
            for cand_idx in range(k):
                if cand_idx == 0 and hasattr(model, "generate_v3"):
                    seq, tree_details = model.generate_v3(
                        input_ids,
                        attention_mask=attention_mask,
                        k=k,
                        max_new_tokens=max_new_tokens,
                        branch_horizon=branch_horizon,
                        newline_token_ids=newline_ids or None,
                        seed=int(seed) + idx * 101,
                        return_details=True,
                    )
                else:
                    gen_kw: dict[str, Any] = {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "max_new_tokens": max_new_tokens,
                    }
                    if cand_idx == 0:
                        gen_kw["do_sample"] = False
                    else:
                        torch.manual_seed(int(seed) + idx * 101 + cand_idx)
                        gen_kw["do_sample"] = True
                        gen_kw["temperature"] = temps[(cand_idx - 1) % len(temps)]
                        gen_kw["top_p"] = 0.92
                    seq = model.generate(**gen_kw)
                text = tokenizer.decode(seq[0, prompt_len:], skip_special_tokens=True)
                candidates.append({"candidate_index": cand_idx, "text": text})

            results.append(
                {
                    "id": item["id"],
                    "prompt": prompt,
                    "candidates": candidates,
                    "tree_search": tree_details,
                }
            )

    return json.dumps(
        {
            "repo_id": str(target_repo),
            "k": k,
            "max_new_tokens": max_new_tokens,
            "results": results,
        }
    )


@gpu_decorator(duration=BATCH_GPU_DURATION_S)
def score_v3_batch(
    docs_json: str | list[Any],
    *,
    repo_id: str | Path | None = None,
    max_length: int = 2048,
    local_files_only: bool | None = None,
) -> str:
    """Stateless <=75s ZeroGPU document perplexity/quality scorer returning JSON."""
    import math

    items = _parse_batch_payload(docs_json, item_key="text")
    target_repo = repo_id if repo_id is not None else DEFAULT_MODEL_ID
    model, tokenizer = load_model_and_tokenizer(target_repo, local_files_only=local_files_only)

    import torch

    device = next(model.parameters()).device
    doc_start = resolve_checkpoint_doc_start(tokenizer, getattr(model, "config", None))
    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for item in items:
            input_ids, _ = _encode_model_input(tokenizer, item["text"], device, doc_start, item["meta"].get("path", ""))
            input_ids = input_ids[:, : int(max_length)]
            if input_ids.shape[1] < 2:
                loss_val = 0.0
                ppl = 1.0
            else:
                out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
                loss_val = float(out.loss.detach().item())
                ppl = float(math.exp(min(loss_val, 20.0)))
            quality = round(1.0 / (1.0 + max(0.0, loss_val)), 6)
            results.append(
                {
                    "id": item["id"],
                    "tokens": int(input_ids.shape[1]),
                    "loss": round(loss_val, 6),
                    "perplexity": round(ppl, 4),
                    "quality_score": quality,
                }
            )

    return json.dumps({"repo_id": str(target_repo), "results": results})


def _check_gate(not_after: Any) -> float:
    """Refuse (ValueError) unless ``not_after`` is a finite number that has not passed and is not too far ahead.

    Plain CPU code that runs BEFORE any ``@spaces.GPU`` function, so a refused call never asks for a GPU. The upper
    limit is ``GATE_WINDOW_S`` plus the clock-skew allowance and a slack, so a client cannot mint a far-future
    deadline. Returns the deadline."""
    if isinstance(not_after, bool) or not isinstance(not_after, (int, float)) or not math.isfinite(not_after):
        raise ValueError("not_after must be a finite unix time")
    now = time.time()
    if now > not_after:
        raise ValueError("deadline passed: the call is refused before it reaches the GPU")
    if not_after - now > GATE_WINDOW_S + MAX_CLOCK_SKEW_S + GATE_SLACK_S:
        raise ValueError("deadline too far ahead: the call is refused before it reaches the GPU")
    return float(not_after)


def zerogpu_meta() -> dict[str, Any]:
    """No-GPU endpoint (``/zerogpu_meta``): the gate version, this Space's clock and each batch endpoint's declared
    GPU duration and size. The client checks it before it charges anything."""
    entry = {"duration": BATCH_GPU_DURATION_S, "size": BATCH_GPU_SIZE}
    return {
        "gate": GATE_VERSION,
        "server_time_unix": time.time(),
        "endpoints": {"/run_v3_batch": dict(entry), "/score_v3_batch": dict(entry)},
    }


def _gradio_batch_rollouts(prompts_json: str, repo_id: str, k: int, max_new_tokens: int, not_after: float) -> str:
    _check_gate(not_after)
    return run_v3_batch(prompts_json, repo_id=repo_id, k=int(k), max_new_tokens=int(max_new_tokens))


def _gradio_batch_score(docs_json: str, repo_id: str, max_length: int, not_after: float) -> str:
    _check_gate(not_after)
    return score_v3_batch(docs_json, repo_id=repo_id, max_length=int(max_length))


def build_demo() -> Any:
    """Build the Gradio ``Blocks`` UI (requires ``gradio``)."""
    if not HAS_GRADIO or gr is None:
        raise RuntimeError("gradio is required to construct the Orrery-Zero Studio UI.")

    with gr.Blocks(title="Orrery-Zero Studio") as blocks:
        gr.Markdown(
            "# Orrery-Zero Studio\n"
            "Interactive **BoundaryDeliberationLoop** + **LineExecutionCritic** (`generate_v3`) "
            "demo for Hugging Face Pro ZeroGPU (`zero-a10g`). Checkpoints load lazily on submit."
        )
        with gr.Tab("Interactive Studio"):
            with gr.Row():
                model_box = gr.Textbox(
                    label="HF Repo ID or Local Checkpoint Path",
                    value=DEFAULT_MODEL_ID,
                    placeholder="your-user/orrery-zero-1b-v3",
                )
            prompt_box = gr.Textbox(
                label="Prompt",
                lines=8,
                placeholder="Write or paste a Python workspace repair or coding prompt...",
            )
            with gr.Row():
                k_slider = gr.Slider(1, 8, value=4, step=1, label="Tree Search Width (k)")
                max_tok_slider = gr.Slider(16, 1024, value=256, step=16, label="Max New Tokens")
                horizon_slider = gr.Slider(8, 128, value=40, step=4, label="Branch Horizon")
            with gr.Row():
                unc_slider = gr.Slider(0.0, 1.0, value=0.88, step=0.02, label="Critic Uncertainty Threshold")
                fault_slider = gr.Slider(0.0, 1.0, value=0.35, step=0.02, label="Critic Fault Ceiling")
                seed_num = gr.Number(value=42, precision=0, label="Seed")
            run_btn = gr.Button("Run generate_v3", variant="primary")
            out_code = gr.Code(label="Completion", language="python")
            out_telemetry = gr.Code(label="Boundary Deliberation & Line Critic Telemetry", language="json")

            run_btn.click(
                fn=studio_generate,
                inputs=[
                    prompt_box,
                    model_box,
                    k_slider,
                    max_tok_slider,
                    horizon_slider,
                    unc_slider,
                    fault_slider,
                    seed_num,
                ],
                outputs=[out_code, out_telemetry],
                # A GPU endpoint with no deadline gate. api_name=False only hides it from the generated API docs and
                # gradio_client; it is NOT access control (the UI's own HTTP route still reaches the function).
                api_name=False,
            )
        with gr.Tab("Batch Harvest API"):
            batch_prompts = gr.Code(label="Prompts JSON", language="json")
            batch_repo = gr.Textbox(label="Model Repo ID", value=DEFAULT_MODEL_ID)
            batch_k = gr.Slider(1, 8, value=4, step=1, label="K Candidates")
            batch_max_tok = gr.Slider(16, 1024, value=256, step=16, label="Max New Tokens")
            batch_gate = gr.Number(label="not_after (unix time)", value=0, visible=False)
            batch_btn = gr.Button("Run Batch Rollouts")
            batch_out = gr.Code(label="Rollouts JSON", language="json")
            batch_btn.click(
                fn=_gradio_batch_rollouts,
                inputs=[batch_prompts, batch_repo, batch_k, batch_max_tok, batch_gate],
                outputs=[batch_out],
                api_name="run_v3_batch",
            )

            score_docs = gr.Code(label="Docs JSON", language="json")
            score_repo = gr.Textbox(label="Model Repo ID", value=DEFAULT_MODEL_ID)
            score_maxlen = gr.Slider(128, 8192, value=2048, step=128, label="Max Length")
            score_gate = gr.Number(label="not_after (unix time)", value=0, visible=False)
            score_btn = gr.Button("Score Documents")
            score_out = gr.Code(label="Scores JSON", language="json")
            score_btn.click(
                fn=_gradio_batch_score,
                inputs=[score_docs, score_repo, score_maxlen, score_gate],
                outputs=[score_out],
                api_name="score_v3_batch",
            )

            meta_out = gr.JSON(label="Gate meta (no GPU)")
            gr.Button("Gate meta (no GPU)").click(
                fn=zerogpu_meta, inputs=[], outputs=[meta_out], api_name="zerogpu_meta"
            )
    return blocks


demo = build_demo() if HAS_GRADIO else None

if __name__ == "__main__":
    if demo is None:
        raise SystemExit("Install gradio and spaces to run the UI: pip install -r requirements.txt")
    demo.launch()
