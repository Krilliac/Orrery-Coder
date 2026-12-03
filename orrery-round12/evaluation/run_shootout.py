"""Orchestrate isolated GPU evaluations for all 4 shootout models and model-free CPU audits."""
import json
import os
from pathlib import Path
import subprocess
import sys

EVAL_DIR = Path(__file__).resolve().parent
WORK = EVAL_DIR.parents[1]
CUDA_PYTHON = Path(r'C:\Users\Nathan\Desktop\astra_construct0\.venv-cuda\Scripts\python.exe')
WASM_PYTHON = Path(r'D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Scripts\python.exe')
SINGLE_RUNNER = EVAL_DIR / 'run_single_model.py'

MODELS = [
    ('step-1536', 'dense', WORK / 'orrery-round11/full-training/step-1536'),
    ('selected-1b', 'dense', WORK / 'orrery-round12/rtx/selected-1b'),
    ('orrery-delta-1b-k1', 'delta_k1', WORK / 'orrery-round12/delta/orrery-delta-1b'),
    ('orrery-delta-1b-k4', 'delta_k4', WORK / 'orrery-round12/delta/orrery-delta-1b'),
]


def _run_audit(script: Path, target: Path) -> dict:
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = ''
    proc = subprocess.run(
        [str(WASM_PYTHON), '-B', str(script), str(target)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    runs_root = EVAL_DIR / 'runs'
    runs_root.mkdir(parents=True, exist_ok=True)
    summary = {'models': {}, 'audits': {}}

    for label, mode, model_path in MODELS:
        out_dir = runs_root / label
        print(f'=== Evaluating {label} ({mode}) ===', flush=True)
        subprocess.run(
            [
                str(CUDA_PYTHON), '-u', '-B', str(SINGLE_RUNNER),
                '--label', label,
                '--model', str(model_path),
                '--mode', mode,
                '--out-dir', str(out_dir),
                '--suites', 'r11_hist,r11_fresh,r11_confirm,r12_fresh',
                '--device', 'cuda',
            ],
            check=True,
        )
        summary['models'][label] = json.loads((out_dir / 'MODEL-SUMMARY.json').read_text(encoding='utf8'))

    print('=== Running model-free CPU+WASI audits ===', flush=True)
    for label, _mode, _model_path in MODELS:
        out_dir = runs_root / label
        summary['audits'][label] = {
            'r11_fresh': _run_audit(WORK / 'orrery-round11/evaluation/audit.py', out_dir / 'r11-fresh'),
            'r11_confirmation': _run_audit(WORK / 'orrery-round11/evaluation/confirmation/audit.py', out_dir / 'r11-confirmation'),
            'r12_fresh': _run_audit(EVAL_DIR / 'r12-fresh/audit_r12.py', out_dir / 'r12-fresh'),
        }

    (runs_root / 'SHOOTOUT-SUMMARY.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf8',
    )
    print(json.dumps({'shootout_complete': True, 'summary': str(runs_root / 'SHOOTOUT-SUMMARY.json')}), flush=True)


if __name__ == '__main__':
    main()
