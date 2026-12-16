"""Generate coding answers using the same chat template used for Orrery post-training."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery import formats
from orrery.posttrain_code import (configure_chat_tokenizer, conversation_token_ids, is_legacy_tokenizer,
                                   is_tool_tokenizer, validate_messages)


def _special_token_ids(tokenizer) -> set:
    """Every special id: the named specials (``all_special_ids``) plus special *added* tokens such as ``<|im_end|>``."""
    added_special = {i for i, t in tokenizer.added_tokens_decoder.items() if getattr(t, "special", False)}
    return set(tokenizer.all_special_ids) | added_special


def decode_tails(tokenizer, rows: list, tool_mode: bool) -> list:
    """Decode generated ids. Control tokens are dropped, except that v1 tool-dialogue output keeps the
    text-visible markers (``<tool_call>`` etc.), which are special added tokens in the Orrery tokenizer."""
    if not tool_mode or is_legacy_tokenizer(tokenizer):
        return tokenizer.batch_decode(rows, skip_special_tokens=True)
    keep = {tokenizer.convert_tokens_to_ids(m) for m in formats.TEXT_VISIBLE_MARKERS}
    # all_special_ids only covers the named specials (bos/eos/pad/unk/additional); chat markers such as
    # <|im_end|> are special *added* tokens, so take every special entry of added_tokens_decoder too.
    drop = _special_token_ids(tokenizer) - keep
    return tokenizer.batch_decode([[t for t in row if t not in drop] for row in rows], skip_special_tokens=False)


@torch.inference_mode()
def generate_responses(model, tokenizer, prompts: list, device, max_new_tokens=256, temperature=0.0, assistant_prefixes=None, tool_mode=None):
    """Answer strings or message histories, using left padding and greedy decoding by default."""
    device = torch.device(device)
    if not prompts:
        raise ValueError("Provide at least one prompt or conversation")
    if max_new_tokens < 1 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Generation length or temperature is invalid")
    configure_chat_tokenizer(tokenizer, tool_mode)
    tool_mode = is_tool_tokenizer(tokenizer)
    histories = [validate_messages([{"role": "user", "content": p}] if isinstance(p, str) else p, tool_mode, tokenizer) for p in prompts]
    rows = [conversation_token_ids(tokenizer, messages, tool_mode) for messages in histories]
    prefixes = [""] * len(rows) if assistant_prefixes is None else assistant_prefixes
    if len(prefixes) != len(rows) or not all(isinstance(prefix, str) for prefix in prefixes):
        raise ValueError("Provide one assistant prefix per conversation")
    for tokens, prefix in zip(rows, prefixes, strict=True):
        if prefix:
            extra = tokenizer.encode(prefix, add_special_tokens=False)
            if set(extra) & _special_token_ids(tokenizer):
                raise ValueError("Assistant prefix contains reserved control tokens")
            tokens.extend(extra)
    width = max(map(len, rows))
    if width + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError(
            f"Conversation needs {width} prompt tokens plus {max_new_tokens} answer tokens, "
            f"exceeding the model context of {model.config.max_position_embeddings}. "
            "Shorten the history or reset the conversation."
        )
    ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, -len(row):] = torch.tensor(row, dtype=torch.long, device=device)
        mask[i, -len(row):] = 1
    options = dict(
        max_new_tokens=max_new_tokens, do_sample=temperature > 0,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")],
        pad_token_id=tokenizer.pad_token_id, use_cache=True, logits_to_keep=1,
    )
    if temperature > 0:
        options.update(temperature=temperature, top_p=0.95)
    model.eval()
    has_fast = getattr(model, "_fast_inference_engine", None) is not None
    with torch.no_grad():
        if device.type == "cuda" and not has_fast:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(input_ids=ids, attention_mask=mask, **options)
        else:
            generated = model.generate(input_ids=ids, attention_mask=mask, **options)
    tails = decode_tails(tokenizer, generated[:, width:].tolist(), tool_mode)
    return [prefix + tail.rstrip() if prefix else tail.strip()
            for prefix, tail in zip(prefixes, tails, strict=True)]


def generate_response(model, tokenizer, prompt, device, max_new_tokens=256, temperature=0.0, tool_mode=None):
    return generate_responses(model, tokenizer, [prompt], device, max_new_tokens, temperature, tool_mode=tool_mode)[0]


def interactive_chat(model, tokenizer, device, max_new_tokens=256, temperature=0.0, system=None, index=None):
    """Keep successful turns in memory. /reset clears them and /exit ends the session."""
    prefix = [{"role": "system", "content": system}] if system else []
    history = list(prefix)
    print("Orrery coding chat. Enter /reset for a fresh conversation or /exit to finish.")
    while True:
        try:
            prompt = input("You> ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip() in ("/exit", "/quit"):
            break
        if prompt.strip() == "/reset":
            history = list(prefix)
            print("Conversation reset.")
            continue
        if not prompt.strip():
            continue
        proposed = history + [{"role": "user", "content": prompt}]
        try:
            query = (index.messages(proposed,tokenizer,model.config.max_position_embeddings,max_new_tokens)
                     if index is not None else proposed)
            answer = generate_response(model, tokenizer, query, device, max_new_tokens, temperature)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            continue
        if not answer:
            print("The model returned an empty answer. Conversation history was preserved.", file=sys.stderr)
            continue
        history = proposed + [{"role": "assistant", "content": answer}]
        print(f"Orrery> {answer}")
    return history


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompt-file", type=Path)
    group.add_argument("--messages-file", type=Path, help="JSON message list or an object containing messages, ending in user")
    group.add_argument("--interactive", action="store_true", help="Read one user turn per input line")
    p.add_argument("--system", help="Optional initial system instruction for --interactive")
    p.add_argument("--retrieval-index", type=Path, help="Optional local training-example index for few-shot context")
    p.add_argument("--assistant-prefix", help="Start a single answer with this literal code prefix")
    p.add_argument("--tool-mode", action="store_true", default=None,
                   help="Enable native tool observation roles; saved tool templates are detected automatically")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--dtype", choices=("native", "bf16", "fp8", "mxfp8", "int4", "nvfp4"), default="bf16")
    p.add_argument("--quantize-lm-head", action="store_true")
    p.add_argument("--no-fast-inference", action="store_true")
    args = p.parse_args(argv)
    if args.system is not None and (not args.interactive or not args.system.strip()):
        p.error("--system needs nonempty text and --interactive")
    if args.interactive and args.assistant_prefix is not None:
        p.error("--assistant-prefix applies to one answer; use --prompt or --messages-file")
    device = torch.device(args.device)
    if args.dtype in ("fp8", "mxfp8", "int4", "nvfp4") and device.type != "cuda":
        p.error(f"--dtype {args.dtype} requires --device cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    tokenizer = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True), args.tool_mode
    )
    load_kw = {"dtype": torch.bfloat16} if (device.type == "cuda" and args.dtype != "native") else {}
    model = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True, **load_kw)
    from orrery.train_lm import place_model_on_device
    place_model_on_device(model,device,"cpu" if model.config.use_engram else "off")
    model.tie_weights()
    _cuda_attn = "auto" if getattr(torch.version, "hip", None) is not None else "cudnn"
    set_attention_backend(model, _cuda_attn if device.type == "cuda" else "auto")
    if device.type == "cuda":
        from orrery.low_precision import configure_cuda_inference

        configure_cuda_inference(
            model,
            device,
            args.dtype,
            quantize_lm_head=args.quantize_lm_head,
            use_fast_inference=(not args.no_fast_inference),
        )
    if args.interactive:
        if args.retrieval_index:
            from orrery.coder_retrieval import ExampleIndex
            with ExampleIndex(args.retrieval_index) as index:
                return interactive_chat(model,tokenizer,device,args.max_new_tokens,args.temperature,args.system,index)
        return interactive_chat(
            model, tokenizer, device, args.max_new_tokens, args.temperature, args.system
        )
    if args.messages_file:
        prompt = json.loads(args.messages_file.read_text(encoding="utf8"))
        if isinstance(prompt, dict):
            prompt = prompt.get("messages")
        prompt = validate_messages(prompt, is_tool_tokenizer(tokenizer), tokenizer)
    else:
        prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf8")
    if args.retrieval_index:
        from orrery.coder_retrieval import ExampleIndex
        with ExampleIndex(args.retrieval_index) as index:
            prompt = index.messages(prompt,tokenizer,model.config.max_position_embeddings,args.max_new_tokens)
    answer = generate_responses(model, tokenizer, [prompt], device, args.max_new_tokens, args.temperature,
                                [args.assistant_prefix or ""], tool_mode=args.tool_mode)[0]
    print(answer)
    return answer


if __name__ == "__main__":
    main()
