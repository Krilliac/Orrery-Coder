"""C13-A1: lossless MTP speculative-decode bench.

Runs plain cached greedy decode and ``orrery.v3_core.speculative_mtp_step`` side by side at batch 1 on held-out
prompts and reports draft acceptance, tokens per trunk forward, decode tok/s (median of 3 warm runs, with min/max)
and speedup. Both modes are greedy, so the token streams must be identical: if any prompt diverges the bench raises
``LosslessnessError`` and reports no timing (a lossy speedup is not a speedup).

Ownership / threading: single thread; the model is borrowed, switched to eval mode and never modified. Hot path:
the decode loops allocate per step (``torch.cat``), as the library step does; timing excludes prompt loading and
stream comparison. CPU runs are for tests only; speed numbers are meaningful on the device the model will serve on.

Prompt sources: ``--prompts-jsonl`` (objects with ``ids`` or ``text``; ``text`` needs ``--tokenizer-dir``) or
``--shard`` (a uint16 token file, e.g. the held-out val shard; the first ``--prompts`` windows of ``--prompt-len``
tokens). No paths are hardcoded.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.v3_core import speculative_mtp_step  # noqa: E402

StepFn = Callable[..., Any]


class LosslessnessError(RuntimeError):
    """Speculative decode produced a different greedy stream than plain decode."""


def _cache_of(out: Any) -> Any:
    cache = getattr(out, "cache", None)
    return cache if cache is not None else out.past_key_values


def _past_len(cache: Any) -> int:
    return int(cache.get_seq_length()) if (cache is not None and hasattr(cache, "get_seq_length")) else 0


@torch.no_grad()
def plain_greedy(model: Any, prompt_ids: torch.Tensor, new_tokens: int) -> torch.Tensor:
    """Cached greedy decode of exactly ``new_tokens`` tokens. ``prompt_ids`` is ``[1, T]``; returns ``[1, T+new]``."""
    ids = prompt_ids
    cache = None
    for _ in range(new_tokens):
        suffix = ids[:, _past_len(cache):]
        out = model(input_ids=suffix, past_key_values=cache, logits_to_keep=1, use_cache=True)
        cache = _cache_of(out)
        ids = torch.cat([ids, out.logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
    return ids


@torch.no_grad()
def speculative_greedy(
    model: Any, prompt_ids: torch.Tensor, new_tokens: int, step_fn: StepFn = speculative_mtp_step
) -> tuple[torch.Tensor, list[int]]:
    """Greedy decode through ``step_fn`` until ``new_tokens`` are produced.

    Returns ``(ids[1, T+new_tokens], accepted_flags)`` with one flag per step. A step that overshoots by one token is
    truncated, so the stream is comparable with ``plain_greedy``.
    """
    target = int(prompt_ids.shape[1]) + int(new_tokens)
    ids = prompt_ids
    cache = None
    flags: list[int] = []
    while ids.shape[1] < target:
        ids, accepted, cache = step_fn(model, ids, cache, return_cache=True)
        flags.append(int(accepted))
    return ids[:, :target], flags


def _count_trunk_calls(model: Any):
    """Forward hook counting calls of the trunk (``model.model``); returns ``(counter_list, handle)``."""
    counter = [0]
    handle = model.model.register_forward_hook(lambda *_: counter.__setitem__(0, counter[0] + 1))
    return counter, handle


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {"median": float(statistics.median(values)), "min": float(min(values)), "max": float(max(values))}


def run_bench(
    model: Any,
    prompts: Sequence[torch.Tensor],
    new_tokens: int,
    *,
    repeats: int = 3,
    step_fn: StepFn = speculative_mtp_step,
) -> dict[str, Any]:
    """Compare plain and speculative greedy decode. Raises ``LosslessnessError`` when the streams differ."""
    if not prompts:
        raise ValueError("no prompts")
    if new_tokens < 1 or repeats < 1:
        raise ValueError("new_tokens and repeats must be >= 1")
    if getattr(model, "mtp_heads", None) is None or len(model.mtp_heads) == 0:
        raise ValueError("model has no MTP head; speculative decode would equal plain decode")
    model.eval()
    device = next(model.parameters()).device
    prompts = [p.to(device).reshape(1, -1) for p in prompts]

    # Pass 1 (untimed): streams, acceptance and the trunk-forward count.
    plain_calls, h1 = _count_trunk_calls(model)
    plain_streams = [plain_greedy(model, p, new_tokens) for p in prompts]
    h1.remove()
    spec_calls, h2 = _count_trunk_calls(model)
    spec_streams: list[torch.Tensor] = []
    flags: list[int] = []
    for p in prompts:
        s, f = speculative_greedy(model, p, new_tokens, step_fn)
        spec_streams.append(s)
        flags.extend(f)
    h2.remove()
    for i, (a, b) in enumerate(zip(plain_streams, spec_streams)):
        if not torch.equal(a, b):
            first = int((a != b).nonzero()[0, 1])
            raise LosslessnessError(
                f"prompt {i}: speculative stream differs from plain greedy at position {first}; refusing to report"
            )
    steps = len(flags)
    produced = len(prompts) * new_tokens

    # Pass 2 (timed, warm): whole-prompt-set throughput, repeated.
    plain_greedy(model, prompts[0], min(new_tokens, 8))
    speculative_greedy(model, prompts[0], min(new_tokens, 8), step_fn)
    plain_rates: list[float] = []
    spec_rates: list[float] = []
    for _ in range(repeats):
        for fn, rates in (
            (lambda p: plain_greedy(model, p, new_tokens), plain_rates),
            (lambda p: speculative_greedy(model, p, new_tokens, step_fn), spec_rates),
        ):
            _sync(device)
            t0 = time.perf_counter()
            for p in prompts:
                fn(p)
            _sync(device)
            rates.append(produced / (time.perf_counter() - t0))
    plain_stats, spec_stats = _stats(plain_rates), _stats(spec_rates)
    return {
        "n_prompts": len(prompts),
        "new_tokens": int(new_tokens),
        "repeats": int(repeats),
        "lossless": True,
        "steps": steps,
        "acceptance_rate": sum(flags) / steps,
        "tokens_per_step": (steps + sum(flags)) / steps,
        "trunk_forwards_per_step": spec_calls[0] / steps,
        "tokens_per_trunk_forward": produced / spec_calls[0],
        "plain_trunk_forwards": plain_calls[0],
        "spec_trunk_forwards": spec_calls[0],
        "plain_tok_s": plain_stats,
        "spec_tok_s": spec_stats,
        "speedup": spec_stats["median"] / plain_stats["median"],
    }


def load_prompts(args: argparse.Namespace) -> list[torch.Tensor]:
    if args.prompts_jsonl:
        tok = None
        out: list[torch.Tensor] = []
        for line in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "ids" in row:
                ids = [int(t) for t in row["ids"]]
            else:
                if tok is None:
                    if not args.tokenizer_dir:
                        raise SystemExit("--tokenizer-dir is required for text prompts")
                    from transformers import PreTrainedTokenizerFast

                    tok = PreTrainedTokenizerFast.from_pretrained(args.tokenizer_dir, local_files_only=True)
                ids = tok.encode(row["text"], add_special_tokens=False)
            if ids:
                out.append(torch.tensor([ids], dtype=torch.long))
            if len(out) >= args.prompts:
                break
        return out
    if args.shard:
        import numpy as np

        data = np.memmap(args.shard, dtype=np.uint16, mode="r")
        need = args.prompts * args.prompt_len
        if data.shape[0] < need:
            raise SystemExit(f"shard has {data.shape[0]} tokens, need {need}")
        return [
            torch.from_numpy(data[i * args.prompt_len : (i + 1) * args.prompt_len].astype(np.int64)).view(1, -1)
            for i in range(args.prompts)
        ]
    raise SystemExit("give --prompts-jsonl or --shard")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True, help="Orrery checkpoint dir that contains an MTP head")
    ap.add_argument("--prompts-jsonl")
    ap.add_argument("--tokenizer-dir")
    ap.add_argument("--shard", help="uint16 token file to cut prompt windows from")
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--out", help="write the report JSON here")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    from orrery.modeling_orrery import OrreryForCausalLM

    prompts = load_prompts(args)
    model = OrreryForCausalLM.from_pretrained(args.checkpoint, dtype=getattr(torch, args.dtype)).to(args.device)
    report = run_bench(model, prompts, args.new_tokens, repeats=args.repeats)
    report["checkpoint"] = Path(args.checkpoint).name  # name only: reports carry no local paths
    report["device"] = str(args.device)
    report["dtype"] = args.dtype
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return report


if __name__ == "__main__":
    main()
