"""Run prepared pure-GQA delivery tools without unused GPU-only FLA imports."""
from pathlib import Path
import argparse,hashlib,json,os,runpy,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
# All three FLA imports in modeling_orrery are optional guarded imports. This
# selected model contains only GQA; native CPU parity uses no fused loss kernel.
sys.modules['fla']=None
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','check']);a=p.parse_args()
raw=(ROOT/'orrery-round11/FINAL-SELECTION.json').read_bytes()
if raw!=(HERE/'EXPORT-SELECTION.json').read_bytes():raise ValueError('Final selection changed')
selected=json.loads(raw);model=Path(selected['selected']);proof=model/'continued-training.json'
if hashlib.sha256(proof.read_bytes()).hexdigest()!=selected['selected_receipt_sha256']:raise ValueError('Selected checkpoint receipt changed')
if a.mode=='export':
 script=ROOT/'orrery-round11/growth/export_wide.py';sys.argv=[str(script),'--model',str(model),'--out',str(HERE/'orrery-1b-f16.gguf')]
else:
 script=ROOT/'orrery-round11/growth/check_gguf.py';sys.argv=[str(script),'--model',str(model),'--gguf',str(HERE/'orrery-1b-f16.gguf'),'--out',str(HERE/'FIDELITY.json')]
runpy.run_path(str(script),run_name='__main__')
