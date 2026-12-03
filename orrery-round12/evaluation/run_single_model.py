"""Evaluate one checkpoint across Round-11/12 suites in an isolated process.

Never imports torch at module top level so spawned WASI workers stay lightweight.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

EVAL_DIR = Path(__file__).resolve().parent
ROUND_ROOT = EVAL_DIR.parent
WORK = ROUND_ROOT.parent
REPO = WORK / 'publish-orrery' / 'repository'
WASM_SITE = Path(r'D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages')

os.environ.setdefault('PROCESSOR_ARCHITECTURE', 'AMD64')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('RAYON_NUM_THREADS', '2')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.dont_write_bytecode = True


def _pin_repo():
    wasm_str = str(WASM_SITE)
    if wasm_str not in sys.path:
        sys.path.append(wasm_str)
    repo_str = str(REPO)
    while repo_str in sys.path:
        sys.path.remove(repo_str)
    sys.path.insert(0, repo_str)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _make_actor(model_path: Path, mode: str, device: str):
    import contextlib
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    _pin_repo()
    import orrery  # noqa: F401
    from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids
    import orrery.eval_coder  # noqa: F401
    import orrery.tool_agent  # noqa: F401
    import orrery.tool_protocol  # noqa: F401
    import orrery.visible_test_feedback  # noqa: F401
    import orrery.wasm_python_eval  # noqa: F401
    import orrery.workspace_tools  # noqa: F401

    if mode == 'dense':
        from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
        model = OrreryForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float32)
        if device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable')
            model = model.to('cuda')
            set_attention_backend(model, 'cudnn')
        else:
            torch.set_num_threads(2)
    elif mode in ('delta_k1', 'delta_k4'):
        model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True, dtype=torch.float32
        )
        if device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable')
            model = model.to('cuda')
            mod_obj = sys.modules[model.__class__.__module__]
            mod_obj.set_attention_backend(model, 'cudnn')
        else:
            torch.set_num_threads(2)
        pkm = getattr(getattr(model, 'model', None), 'pkm', None)
        if pkm is not None and getattr(model.config, 'pkm_device', 'cpu') == 'cpu':
            if pkm.value_embed.weight.device.type != 'cpu':
                raise RuntimeError(f'Expected PKM table on cpu, found {pkm.value_embed.weight.device}')
    else:
        raise ValueError(f'Unknown mode: {mode}')

    model.tie_weights()
    model.eval()
    softcap = float(getattr(model.config, 'logit_softcap', 0.0))
    if abs(softcap - 30.0) > 1e-6:
        raise ValueError(f'Expected logit_softcap=30.0, got {softcap}')

    tokenizer = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(model_path, local_files_only=True),
        True,
    )
    eos = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')]
    dev = torch.device(device)
    k = 4 if mode == 'delta_k4' else 1

    def _generate(messages, limit):
        prefix = conversation_token_ids(tokenizer, messages, True)
        if len(prefix) + limit > 2048:
            raise ValueError('Evaluation prompt exceeds context; no silent truncation')
        inputs = torch.tensor([prefix], device=dev)
        ctx = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else contextlib.nullcontext()
        with ctx:
            if k <= 1:
                generated = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    do_sample=False,
                    max_new_tokens=limit,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=tokenizer.pad_token_id,
                )
            else:
                generated = model.generate_with_mental_compiler(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    k=k,
                    max_new_tokens=limit,
                    temperature=0.65,
                    top_p=0.9,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=tokenizer.pad_token_id,
                    seed=120202,
                )
        return tokenizer.decode(generated[0, len(prefix):].tolist(), skip_special_tokens=True).strip()

    @torch.no_grad()
    def actor(messages):
        return _generate(messages, 240)

    @torch.no_grad()
    def synthesis_actor(messages):
        return _generate(messages, 512)

    eval_r12 = _load_module('r12_identity_helper', EVAL_DIR / 'r12-fresh/evaluate_r12.py')
    digest, files = eval_r12.checkpoint_identity(model_path)
    identity = {
        'model': str(model_path.resolve()),
        'mode': mode,
        'lookahead_k': k,
        'model_sha256': digest,
        'model_files_sha256': files,
        'config_sha256': _sha(model_path / 'config.json'),
        'parameters': sum(p.numel() for p in model.parameters()),
        'device': device,
        'dtype': 'bfloat16-autocast' if device == 'cuda' else 'float32',
        'logit_softcap': softcap,
        'decoding': 'greedy' if k <= 1 else 'mental-compiler-k4-unassisted',
        'max_new_tokens': 240,
        'synthesis_max_new_tokens': 512,
        'native_pytorch_model': True,
        'host_filled_queries': False,
    }

    def cleanup():
        nonlocal model
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    return actor, synthesis_actor, identity, cleanup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--mode', choices=('dense', 'delta_k1', 'delta_k4'), required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--suites', default='r11_hist,r11_fresh,r11_confirm,r12_fresh')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    suites = [s.strip() for s in args.suites.split(',') if s.strip()]

    actor, synthesis_actor, identity, cleanup = _make_actor(args.model.resolve(), args.mode, args.device)
    _pin_repo()
    r12_eval = _load_module('r12_fresh_eval', EVAL_DIR / 'r12-fresh/evaluate_r12.py')
    _pin_repo()
    r11_hist = _load_module('r11_hist_eval', WORK / 'orrery-round11/quality/regression.py')
    _pin_repo()
    r11_fresh = _load_module('r11_fresh_eval', WORK / 'orrery-round11/evaluation/evaluate.py')
    _pin_repo()
    r11_confirm = _load_module('r11_confirm_eval', WORK / 'orrery-round11/evaluation/confirmation/evaluate.py')
    _pin_repo()

    results = {'label': args.label, 'identity': identity}
    try:
        if 'r11_hist' in suites:
            results['r11_historical'] = r11_hist.evaluate(actor, out_dir / 'r11-historical', identity=identity)['summary']
        if 'r11_fresh' in suites:
            results['r11_fresh'] = r11_fresh.evaluate(actor, out_dir / 'r11-fresh', identity=identity)
        if 'r11_confirm' in suites:
            results['r11_confirmation'] = r11_confirm.evaluate(actor, out_dir / 'r11-confirmation', identity=identity)
        if 'r12_fresh' in suites:
            results['r12_fresh'] = r12_eval.evaluate(actor, out_dir / 'r12-fresh', identity=identity, synthesis_actor=synthesis_actor)
    finally:
        cleanup()

    (out_dir / 'MODEL-SUMMARY.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print(json.dumps({'label': args.label, 'complete': True, 'out_dir': str(out_dir)}))


if __name__ == '__main__':
    main()
