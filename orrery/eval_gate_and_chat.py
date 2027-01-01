"""Post-training chat gate: default ``generate()`` must stop at the first ``<|im_end|>``.

A sample is a clean stop only when generation ends at the first stop token.
Finding ``<|im_end|>`` somewhere in the decoded text is not enough: extra tokens
after that marker mean ``generate()`` ran past the turn end (the failure mode
when ``generation_config.json`` still lists EOS id 2 only).

The gate loads the checkpoint, generates with the saved default
``generation_config`` (no ``eos_token_id`` override), and fails when any prompt
continues past the first ``<|im_end|>`` / ``<eos>``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from orrery import formats

IM_END = formats.IM_END
DEFAULT_STOP_IDS: tuple[int, ...] = (formats.IM_END_ID, formats.EOS_ID)


def extra_tokens_after_first_stop(
    token_ids: Sequence[int],
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
) -> int | None:
    """Tokens after the first stop id, or ``None`` when no stop id appears."""
    stops = {int(x) for x in stop_ids}
    for index, token in enumerate(token_ids):
        if int(token) in stops:
            return len(token_ids) - index - 1
    return None


def extra_tokens_after_first_im_end(text: str, *, stop: str = IM_END) -> int | None:
    """Characters after the first stop marker, or ``None`` when the marker is absent.

    Prefer :func:`extra_tokens_after_first_stop` on token ids. This helper scores
    already-decoded samples that kept special tokens visible.
    """
    index = text.find(stop)
    if index < 0:
        return None
    return len(text) - (index + len(stop))


def score_generated_ids(
    token_ids: Sequence[int],
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
) -> dict[str, Any]:
    """Score one generated continuation (prompt tokens already stripped)."""
    extra = extra_tokens_after_first_stop(token_ids, stop_ids)
    clean = extra == 0
    return {
        "clean_stop": clean,
        "saw_stop": extra is not None,
        "extra_tokens_after_first_stop": extra,
        "n_generated": len(token_ids),
    }


def score_generated_text(text: str, *, stop: str = IM_END) -> dict[str, Any]:
    extra = extra_tokens_after_first_im_end(text, stop=stop)
    return {
        "clean_stop": extra == 0,
        "saw_stop": extra is not None,
        "extra_tokens_after_first_stop": extra,
        "n_generated_chars": len(text),
    }


def summarize_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    n_clean = sum(1 for row in rows if row.get("clean_stop"))
    extra_total = sum(int(row.get("extra_tokens_after_first_stop") or 0) for row in rows)
    continued = [
        index
        for index, row in enumerate(rows)
        if row.get("saw_stop") and int(row.get("extra_tokens_after_first_stop") or 0) > 0
    ]
    missing = [index for index, row in enumerate(rows) if not row.get("saw_stop")]
    passed = n > 0 and n_clean == n and extra_total == 0
    return {
        "n_prompts": n,
        "n_clean": n_clean,
        "n_continued_after_stop": len(continued),
        "n_missing_stop": len(missing),
        "extra_tokens_after_first_stop": extra_total,
        "continued_prompt_indices": continued,
        "missing_stop_indices": missing,
        "passed": passed,
    }


def _prompt_ids(tokenizer: Any, prompt: str | Sequence[Mapping[str, str]]) -> list[int]:
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = [dict(item) for item in prompt]
    if getattr(tokenizer, "chat_template", None):
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False
        )
        return [int(x) for x in ids]
    text = messages[-1]["content"] if messages else ""
    encoded = tokenizer(text, add_special_tokens=True, return_tensors=None)
    return [int(x) for x in encoded["input_ids"]]


def generate_default_ids(
    model: Any,
    tokenizer: Any,
    prompt: str | Sequence[Mapping[str, str]],
    *,
    max_new_tokens: int = 64,
    device: str = "cpu",
) -> list[int]:
    """Generate with the checkpoint's default ``generation_config`` (no EOS override)."""
    import torch

    prompt_ids = _prompt_ids(tokenizer, prompt)
    inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    model.eval()
    with torch.inference_mode():
        generated = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return [int(x) for x in generated[0, len(prompt_ids) :].tolist()]


def run_chat_gate(
    model: Any,
    tokenizer: Any,
    prompts: Iterable[str | Sequence[Mapping[str, str]]],
    *,
    max_new_tokens: int = 64,
    device: str = "cpu",
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for prompt in prompts:
        new_ids = generate_default_ids(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens, device=device
        )
        scored = score_generated_ids(new_ids, stop_ids)
        scored["generated_ids"] = new_ids
        scored["text"] = tokenizer.decode(new_ids, skip_special_tokens=False)
        rows.append(scored)
    summary = summarize_gate(rows)
    summary["samples"] = rows
    return summary


def _load_prompts(path: Path) -> list[Any]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item, str):
            rows.append(item)
        elif isinstance(item, dict) and "messages" in item:
            rows.append(item["messages"])
        elif isinstance(item, dict) and "prompt" in item:
            rows.append(item["prompt"])
        else:
            raise ValueError(f"prompt row must be a string or have prompt/messages: {item!r}")
    if not rows:
        raise ValueError(f"no prompts in {path}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    import torch
    from transformers import PreTrainedTokenizerFast

    from orrery.modeling_orrery import OrreryForCausalLM

    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True)
    model = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True)
    model.to(torch.device(args.device))
    report = run_chat_gate(
        model,
        tokenizer,
        _load_prompts(args.prompts),
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
