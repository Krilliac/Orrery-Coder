"""Local chat with a packaged export: python chat.py dense-214m --prompt 'Hello'.

Run without --prompt for interactive chat; /reset clears history and /quit exits.
CPU is the default. --device cuda explicitly opts into GPU inference while the
Engram lookup table remains in CPU memory. No training or network access occurs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


def place_model(model, device):
    """Move compute weights while keeping an existing CPU Engram table on CPU."""
    if device.type == 'cpu':
        return model.to(device)
    inner = getattr(model, 'model', model)
    engram = getattr(inner, 'engram', None)
    table = getattr(engram, 'table', None)
    keep_cpu = table is not None and table.weight.device.type == 'cpu'
    if keep_cpu:
        engram.table = None
    try:
        model.to(device)
    finally:
        if keep_cpu:
            engram.table = table
    return model


def end_token_ids(model, tokenizer):
    """Keep saved EOS IDs and the saved template's native turn-end marker."""
    configured = getattr(model.generation_config, 'eos_token_id', None)
    values = list(configured) if isinstance(configured, (list, tuple)) else [configured]
    values.append(tokenizer.eos_token_id)
    # This exact marker is part of the packaged native chat template, not a new
    # vocabulary entry. An absent marker must never become the unknown-token ID.
    if '<|im_end|>' in tokenizer.get_vocab():
        values.append(tokenizer.convert_tokens_to_ids('<|im_end|>'))
    result = list(dict.fromkeys(v for v in values if isinstance(v, int) and v >= 0))
    if not result:
        raise ValueError('The local export has no saved end-of-sequence token.')
    return result


def respond(model, tokenizer, messages, device, max_new_tokens):
    """Generate greedily from the native saved template without truncation."""
    import torch
    if not tokenizer.chat_template:
        raise ValueError('This local export has no saved chat template.')
    tokens = tokenizer.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, return_tensors='pt', return_dict=True)
    width = tokens['input_ids'].shape[-1]
    limit = getattr(model.config, 'max_position_embeddings', None)
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError('The local export has no valid context limit.')
    if width + max_new_tokens > limit:
        raise ValueError(f'Context limit: {width} prompt tokens + {max_new_tokens} output tokens '
            f'exceeds {limit}. Shorten the prompt, lower --max-new-tokens, or use /reset.')
    inputs = {key: value.to(device) for key, value in tokens.items()}
    # Single unpadded prompt: omit all-ones attention_mask so GQA uses the fast causal SDPA kernel.
    am = inputs.get('attention_mask')
    if am is not None and am.shape[0] == 1 and bool(am.all().item()):
        inputs.pop('attention_mask')
    options = dict(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
        logits_to_keep=1, eos_token_id=end_token_ids(model, tokenizer))
    if tokenizer.pad_token_id is not None:
        options['pad_token_id'] = tokenizer.pad_token_id
    model.eval()
    with torch.inference_mode():
        output = model.generate(**inputs, **options)
    return tokenizer.decode(output[0, width:], skip_special_tokens=True).strip()


def load_checkpoint(local, *, trust_remote_code=False, **model_kwargs):
    """Load a local checkpoint. Remote code (config auto_map .py) runs only on explicit opt-in.

    The default uses the in-package tokenizer/model classes, so no checkpoint-supplied Python executes.
    """
    if trust_remote_code:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(local, local_files_only=True,
                                                     trust_remote_code=True, **model_kwargs)
        return tokenizer, model
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM
    tokenizer = PreTrainedTokenizerFast.from_pretrained(local, local_files_only=True)
    model = OrreryForCausalLM.from_pretrained(local, local_files_only=True, **model_kwargs)
    return tokenizer, model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='Packaged checkpoint name, e.g. dense-214m or moe-1b')
    parser.add_argument('--prompt', help='One prompt; omit for interactive chat')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--dtype', choices=('native', 'bf16', 'fp8', 'mxfp8', 'int4', 'nvfp4'), default='native',
                        help='Inference weight format. Low-precision modes require CUDA.')
    parser.add_argument('--no-fast-inference', action='store_true',
                        help='Disable fused Triton + CUDA-Graph fast decode path on eligible CUDA models.')
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument('--trust-remote-code', action='store_true',
                        help='Run Python files bundled in the checkpoint (auto_map). Off by default; '
                             'only use for a checkpoint you trust.')
    parser.add_argument('--threads', type=int, default=1, help='CPU Torch threads (default: 1)')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', args.checkpoint):
        parser.error('checkpoint must be a local lowercase name containing letters, digits or hyphens')
    if not 1 <= args.max_new_tokens <= 1024 or not 1 <= args.threads <= 32:
        parser.error('--max-new-tokens must be 1..1024 and --threads must be 1..32')
    if args.prompt is not None and not args.prompt.strip():
        parser.error('--prompt must not be empty')
    if args.dtype in ('fp8', 'mxfp8', 'int4', 'nvfp4') and args.device != 'cuda':
        parser.error(f'--dtype {args.dtype} requires --device cuda')
    local = Path(__file__).resolve().parent / 'checkpoints' / args.checkpoint
    if not local.is_dir():
        parser.error('unknown checkpoint: local checkpoint directory is missing')
    try:
        import torch
        torch.set_num_threads(args.threads)
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable; use the default --device cpu.')
        # These calls never resolve a Hub identifier or fetch remote model/code files.
        precision = {'dtype': torch.bfloat16} if args.dtype in ('bf16', 'fp8', 'mxfp8', 'int4', 'nvfp4') else {}
        tokenizer, model = load_checkpoint(local, trust_remote_code=args.trust_remote_code, **precision)
        place_model(model, device)
        model.tie_weights()
        model.eval()
        if device.type == 'cuda':
            from orrery.modeling_orrery import set_attention_backend
            set_attention_backend(model, 'cudnn')
            quant_mode = {'fp8': 'fp8_tw', 'mxfp8': 'mxfp8', 'int4': 'int4', 'nvfp4': 'nvfp4'}.get(args.dtype)
            use_fast = (not args.no_fast_inference) and hasattr(model, 'enable_fast_inference')
            fast_ok = False
            if use_fast:
                try:
                    model.enable_fast_inference(dtype=quant_mode or ('bf16' if args.dtype == 'bf16' else None))
                    fast_ok = True
                except (ValueError, RuntimeError):
                    fast_ok = False
            if not fast_ok and args.dtype == 'int4':
                from low_precision import pack_large_linears
                try:
                    import torchao.quantization  # noqa: F401
                except ImportError as exc:
                    raise ValueError('For INT4, install torchao==0.18.0 in the Torch environment.') from exc
                pack_large_linears(model, device)
            elif not fast_ok and quant_mode is not None:
                from orrery.low_precision import quantize_model_for_inference
                quantize_model_for_inference(model, quant_mode)
    except ImportError:
        print('Install Torch and Transformers in this Python environment first.', file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'Cannot load local checkpoint: {str(exc)[:400]}\n'
            f'If weights are missing, run: python fetch_weights.py {args.checkpoint}', file=sys.stderr)
        return 1
    if args.prompt is not None:
        try:
            print(respond(model, tokenizer, [{'role':'user','content':args.prompt}], device, args.max_new_tokens))
            return 0
        except (ValueError, RuntimeError) as exc:
            print(str(exc)[:500], file=sys.stderr)
            return 1
    history = []
    print('Local chat. /reset clears context; /quit exits.')
    while True:
        try:
            prompt = input('You> ')
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if prompt.strip() in ('/quit', '/exit'):
            return 0
        if prompt.strip() == '/reset':
            history.clear()
            print('Context cleared.')
            continue
        if not prompt.strip():
            continue
        proposed = history + [{'role':'user','content':prompt}]
        try:
            answer = respond(model, tokenizer, proposed, device, args.max_new_tokens)
        except (ValueError, RuntimeError) as exc:
            print(str(exc)[:500], file=sys.stderr)
            continue
        history = proposed + [{'role':'assistant','content':answer}]
        print('Assistant> ' + answer)


if __name__ == '__main__':
    raise SystemExit(main())
