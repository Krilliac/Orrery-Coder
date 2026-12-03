"""Verify package equivalence and run a released-weight forward through each live source tree."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

P = Path(__file__).resolve().parent
PKG = P/'fresh-private-source'
ROOT = Path('D:/CodexScratch/orrery-coder-20261201')
PY = Path('C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe')

def worker(root,checkpoint):
    sys.path.insert(0,str(root))
    import torch
    from orrery.modeling_orrery import OrreryForCausalLM
    import orrery
    torch.set_num_threads(1)
    module=Path(orrery.__file__).resolve()
    assert module==(root/'orrery/__init__.py').resolve()
    model=OrreryForCausalLM.from_pretrained(checkpoint,local_files_only=True,dtype=torch.float32).eval()
    with torch.inference_mode():
        values=model(input_ids=torch.tensor([[1,146,953,12,325]],dtype=torch.long),use_cache=False).logits.cpu().contiguous()
    print(json.dumps({'package':str(module),'shape':list(values.shape),'parameters':sum(x.numel() for x in model.parameters()),
                      'last_top1':int(values[0,-1].argmax()),'logits_sha256':hashlib.sha256(values.numpy().tobytes()).hexdigest()}))

def main():
    root_folders=[PKG,ROOT/'worktree',Path('C:/Users/Nathan/Desktop/astra_construct0')]
    managed=subprocess.check_output(['git','ls-files','--','orrery'],cwd=PKG,text=True).splitlines()
    canonical={p:(PKG/p).read_bytes().replace(b'\r\n',b'\n') for p in managed}
    res=[]
    checkpoint=Path(json.loads((ROOT/'release/models.json').read_text())['selected_dense'])
    for root in root_folders:
        assert all((root/path).read_bytes().replace(b'\r\n',b'\n')==val for path,val in canonical.items())
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1'}
        cp=subprocess.run([PY,'-B',__file__,'--worker',root,checkpoint],cwd=root,env=env,capture_output=True,text=True,timeout=150)
        if cp.returncode:raise RuntimeError(cp.stderr[-1200:])
        res.append(json.loads(cp.stdout.strip().splitlines()[-1]))
    assert len(set(x['logits_sha256'] for x in res))==1 and all(x['parameters']==213953536 for x in res)
    result={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=PKG,text=True).strip(),
            'managed_paths':len(managed),'matching_source_trees':len(root_folders),'checkpoint':str(checkpoint),
            'actual_forward':res,'passed':True}
    (P/'verified-active-sources.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('PASSED',len(managed),'package files, 3 live imports, shared logits',res[0]['logits_sha256'])

if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:worker(Path(sys.argv[2]),Path(sys.argv[3]))
    else:main()
