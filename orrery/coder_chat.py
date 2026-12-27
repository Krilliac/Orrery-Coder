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


def _preflight_loop_contrastive(
    model, *, alpha, plausibility_tau, early_recursion, num_recursions,
):
    """Validate the borrowed model and decoding settings without running the model."""
    recursions = model.config.num_recursions if num_recursions is None else num_recursions
    if isinstance(recursions, bool) or not isinstance(recursions, int) or recursions < 2:
        raise ValueError("LoopCD requires num_recursions to be an int >= 2")
    if (
        isinstance(early_recursion, bool) or not isinstance(early_recursion, int)
        or not 1 <= early_recursion < recursions
    ):
        raise ValueError("LoopCD requires 1 <= early_recursion < num_recursions")
    if getattr(model, "delta_head", None) is not None or getattr(model, "cplm_head", None) is not None:
        raise ValueError("LoopCD does not support delta/span or CPLM pointer output heads")
    if (
        isinstance(alpha, bool) or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha) or alpha < 0
    ):
        raise ValueError("LoopCD alpha must be finite and >= 0")
    if (
        isinstance(plausibility_tau, bool) or not isinstance(plausibility_tau, (int, float))
        or not math.isfinite(plausibility_tau) or not 0 < plausibility_tau <= 1
    ):
        raise ValueError("LoopCD plausibility_tau must be finite and in (0, 1]")
    return recursions


@torch.inference_mode()
def generate_loop_contrastive(
    model, input_ids, *, attention_mask=None, max_new_tokens=256,
    eos_token_id=None, pad_token_id=None, alpha=0.5, plausibility_tau=0.1,
    early_recursion=1, num_recursions=None,
):
    """Greedy LoopCD evaluation, recomputing each complete prefix without a KV cache.

    The caller owns the model and input tensors. Inputs are never mutated. Evaluation
    mode is retained, matching ``generate_responses``. Each step allocates the expanded
    prefix and mask, so this opt-in reference route favors conformance over throughput.
    Calls are synchronous. Callers sharing a model must serialize mode changes.
    """
    recursions = _preflight_loop_contrastive(
        model, alpha=alpha, plausibility_tau=plausibility_tau,
        early_recursion=early_recursion, num_recursions=num_recursions,
    )
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be an int >= 1")
    if input_ids.ndim != 2 or input_ids.dtype != torch.long or not all(input_ids.shape):
        raise ValueError("input_ids must be a nonempty rank-2 torch.long tensor")
    if input_ids.shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("LoopCD generation exceeds the model context")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
        raise ValueError("attention_mask must match input_ids shape and device")
    if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
        raise ValueError("attention_mask must contain only zero and one")
    if (
        not bool((attention_mask[:, -1] == 1).all())
        or bool((attention_mask[:, 1:] < attention_mask[:, :-1]).any())
    ):
        raise ValueError("LoopCD requires left-padded inputs with a visible final token")
    stops = []
    if eos_token_id is not None:
        if isinstance(eos_token_id, bool):
            raise ValueError("eos_token_id must not be a bool")
        stops = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
    if stops and pad_token_id is None:
        raise ValueError("pad_token_id is required when eos_token_id is supplied")
    generated = input_ids
    mask = attention_mask
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    model.eval()
    for _ in range(max_new_tokens):
        position_ids = mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(mask == 0, 1)
        logits = model.loop_contrastive_logits(
            generated, attention_mask=mask, position_ids=position_ids, use_cache=False,
            num_recursions=recursions, early_recursion=early_recursion,
            alpha=alpha, plausibility_tau=plausibility_tau, logits_to_keep=1,
        )
        next_ids = logits[:, -1, :].argmax(-1)
        if stops:
            next_ids = next_ids.masked_fill(finished, pad_token_id)
        generated = torch.cat((generated, next_ids[:, None]), dim=1)
        mask = torch.cat((mask, (~finished).to(mask.dtype)[:, None]), dim=1)
        for stop in stops:
            finished |= next_ids == stop
        if bool(finished.all()):
            break
    return generated


@torch.inference_mode()
def generate_responses(
    model, tokenizer, prompts: list, device, max_new_tokens=256, temperature=0.0,
    assistant_prefixes=None, tool_mode=None, *, loop_contrastive=False,
    loop_alpha=0.5, loop_plausibility_tau=0.1, loop_early_recursion=1,
    loop_num_recursions=None, mtp_speculative=False, health_repair=False,
    max_backtracks=3, v3_tree_search=False, v3_k=4,
):
    """Answer strings or message histories, using left padding and greedy decoding by default."""
    device = torch.device(device)
    if not prompts:
        raise ValueError("Provide at least one prompt or conversation")
    if max_new_tokens < 1 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Generation length or temperature is invalid")
    if loop_contrastive and temperature != 0:
        raise ValueError("LoopCD evaluation requires temperature=0")
    if mtp_speculative and temperature != 0:
        raise ValueError("--mtp-speculative requires temperature=0")
    if sum(bool(f) for f in (loop_contrastive, mtp_speculative, health_repair, v3_tree_search)) > 1:
        raise ValueError(
            "Choose at most one of --loop-contrastive, --mtp-speculative, --health-repair, or --v3-tree-search"
        )
    if v3_tree_search and (isinstance(v3_k, bool) or int(v3_k) < 1):
        raise ValueError("--v3-k must be >= 1")
    if (mtp_speculative or health_repair) and len(prompts) != 1:
        raise ValueError("--mtp-speculative and --health-repair require a single prompt (batch size 1)")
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
        if loop_contrastive:
            generated = generate_loop_contrastive(
                model, ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                eos_token_id=options["eos_token_id"], pad_token_id=tokenizer.pad_token_id,
                alpha=loop_alpha, plausibility_tau=loop_plausibility_tau,
                early_recursion=loop_early_recursion, num_recursions=loop_num_recursions,
            )
        elif mtp_speculative:
            if hasattr(model, "generate_mtp"):
                generated = model.generate_mtp(
                    ids, max_new_tokens=max_new_tokens, eos_token_id=options["eos_token_id"],
                )
            else:
                from orrery.v3_core import generate_mtp_speculative

                generated = generate_mtp_speculative(
                    model, ids, max_new_tokens=max_new_tokens, eos_token_id=options["eos_token_id"],
                )
        elif health_repair:
            from orrery.residual_health_gate import generate_with_health_repair

            res = generate_with_health_repair(
                model,
                ids,
                graft=getattr(model, "_residual_health_graft", None),
                max_new_tokens=max_new_tokens,
                eos_token_id=options["eos_token_id"],
                temperature=temperature,
                max_backtracks=max_backtracks,
            )
            generated = res.input_ids
        elif v3_tree_search:
            if hasattr(model, "generate_v3"):
                generated = model.generate_v3(
                    ids,
                    attention_mask=mask,
                    k=int(v3_k),
                    max_new_tokens=max_new_tokens,
                    eos_token_id=options["eos_token_id"],
                    pad_token_id=tokenizer.pad_token_id,
                )
            else:
                from orrery.v3_core import generate_v3_tree_search

                generated = generate_v3_tree_search(
                    model,
                    ids,
                    attention_mask=mask,
                    k=int(v3_k),
                    max_new_tokens=max_new_tokens,
                    eos_token_id=options["eos_token_id"],
                    pad_token_id=tokenizer.pad_token_id,
                )
        elif device.type == "cuda" and not has_fast:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(input_ids=ids, attention_mask=mask, **options)
        else:
            generated = model.generate(input_ids=ids, attention_mask=mask, **options)
    tails = decode_tails(tokenizer, generated[:, width:].tolist(), tool_mode)
    return [prefix + tail.rstrip() if prefix else tail.strip()
            for prefix, tail in zip(prefixes, tails, strict=True)]


def generate_response(
    model, tokenizer, prompt, device, max_new_tokens=256, temperature=0.0,
    tool_mode=None, **generation_options,
):
    return generate_responses(
        model, tokenizer, [prompt], device, max_new_tokens, temperature,
        tool_mode=tool_mode, **generation_options,
    )[0]


def interactive_chat(
    model, tokenizer, device, max_new_tokens=256, temperature=0.0,
    system=None, index=None, **generation_options,
):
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
            answer = generate_response(
                model, tokenizer, query, device, max_new_tokens, temperature,
                **generation_options,
            )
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
    p.add_argument(
        "--loop-contrastive", action="store_true",
        help="Use deterministic greedy recurrent contrastive evaluation",
    )
    p.add_argument("--loop-alpha", type=float, default=0.5)
    p.add_argument("--loop-plausibility-tau", type=float, default=0.1)
    p.add_argument("--loop-early-recursion", type=int, default=1)
    p.add_argument("--loop-num-recursions", type=int, default=None)
    p.add_argument("--mtp-speculative", action="store_true", help="Use lossless greedy MTP speculative decoding")
    p.add_argument("--health-repair", action="store_true", help="Use self-repairing decode with latent backtracking")
    p.add_argument("--max-backtracks", type=int, default=3, help="Max latent backtracks for --health-repair")
    p.add_argument("--v3-tree-search", action="store_true", help="Use V3 statement-level critic tree search")
    p.add_argument("--v3-k", type=int, default=4, help="Branch width for --v3-tree-search")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--dtype", choices=("native", "bf16", "fp8", "mxfp8", "int4", "nvfp4"), default="bf16")
    p.add_argument("--quantize-lm-head", action="store_true")
    p.add_argument("--no-fast-inference", action="store_true")
    args = p.parse_args(argv)
    generation_options = dict(
        loop_contrastive=args.loop_contrastive, loop_alpha=args.loop_alpha,
        loop_plausibility_tau=args.loop_plausibility_tau,
        loop_early_recursion=args.loop_early_recursion, loop_num_recursions=args.loop_num_recursions,
        mtp_speculative=args.mtp_speculative, health_repair=args.health_repair,
        max_backtracks=args.max_backtracks, v3_tree_search=args.v3_tree_search, v3_k=args.v3_k,
    )
    if args.loop_contrastive and args.temperature != 0:
        p.error("--loop-contrastive requires --temperature 0")
    if args.mtp_speculative and args.temperature != 0:
        p.error("--mtp-speculative requires --temperature 0")
    if sum(bool(f) for f in (args.loop_contrastive, args.mtp_speculative, args.health_repair, args.v3_tree_search)) > 1:
        p.error(
            "Choose at most one of --loop-contrastive, --mtp-speculative, --health-repair, or --v3-tree-search"
        )
    if args.v3_tree_search and args.v3_k < 1:
        p.error("--v3-k must be >= 1")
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
    if args.loop_contrastive:
        _preflight_loop_contrastive(
            model, alpha=args.loop_alpha, plausibility_tau=args.loop_plausibility_tau,
            early_recursion=args.loop_early_recursion, num_recursions=args.loop_num_recursions,
        )
    _cuda_attn = "auto" if getattr(torch.version, "hip", None) is not None else "cudnn"
    set_attention_backend(model, _cuda_attn if device.type == "cuda" else "auto")
    if device.type == "cuda":
        from orrery.low_precision import configure_cuda_inference

        configure_cuda_inference(
            model,
            device,
            args.dtype,
            quantize_lm_head=args.quantize_lm_head,
            use_fast_inference=(not args.no_fast_inference and not args.loop_contrastive),
        )
    if args.interactive:
        if args.retrieval_index:
            from orrery.coder_retrieval import ExampleIndex
            with ExampleIndex(args.retrieval_index) as index:
                return interactive_chat(
                    model, tokenizer, device, args.max_new_tokens, args.temperature,
                    args.system, index, **generation_options,
                )
        return interactive_chat(
            model, tokenizer, device, args.max_new_tokens, args.temperature, args.system, **generation_options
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
                                [args.assistant_prefix or ""], tool_mode=args.tool_mode, **generation_options)[0]
    print(answer)
    return answer


if __name__ == "__main__":
    main()
