"""Run matched, inference-only precision measurements after the training timer."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

D = Path(__file__).resolve().parent
PROBE = D / 'resource-probe'
END = datetime(2026, 12, 2, 2, 4, 25, tzinfo=timezone.utc)

def run(executable, label, extra):
    dest = PROBE / ('cuda-' + label + '.json')
    if dest.exists():
        data = json.loads(dest.read_text(encoding='utf8'))
        if data['status'] == 'complete':
            return dest
        raise RuntimeError('Previous measurement incomplete: ' + str(dest))
    model = D.parents[1] / 'runs/1b-tools/best'
    args = [sys.executable, '-u', PROBE / executable, '--model', model, '--label', label,
            '--device', 'cuda', '--out', dest, '--threads', '2', '--max-seconds', '200', *extra]
    print('START', datetime.now(timezone.utc).isoformat(), executable, flush=True)
    with (PROBE / (label + '-actual.log')).open('x', encoding='utf8') as log:
        subprocess.run(args, cwd=PROBE, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=230)
    data = json.loads(dest.read_text(encoding='utf8'))
    assert data['status'] == 'complete' and len(data['workloads']) == 2
    print('COMPLETE', executable, flush=True)
    return dest

if __name__ == '__main__':
    while not (D / 'deadline-process-audit.json').is_file():
        if datetime.now(timezone.utc) > END + timedelta(minutes=4):
            raise TimeoutError('Training cutoff audit is missing')
        time.sleep(3)
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    bf16 = run('profile_bf16.py', 'released-1b-true-bf16', [])
    int4 = run('profile_int4.py', 'released-1b-packed-int4', ['--reference', str(bf16)])
    (PROBE / 'precision-completed.json').write_text(json.dumps({
        'bf16': bf16.name, 'int4': int4.name,
        'completed_at': datetime.now(timezone.utc).isoformat()}, indent=2), encoding='utf8')
