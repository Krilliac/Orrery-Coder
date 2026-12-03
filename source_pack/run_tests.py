from pathlib import Path
import argparse
import json
import os
import subprocess
import time

ROOT=Path("D:/CodexScratch/orrery-coder-20261201")
INTEGRATION=Path("D:/CodexScratch/orrery-source-integration-20261201")
INTERPRETER=Path("C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe")
SESS=Path(__file__).resolve().parent

def run(checkout, label):
    vc=Path("C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat")
    env=os.environ.copy()
    lines=subprocess.check_output(f'cmd.exe /d /c call "{vc}" >nul && set',text=True,errors='replace')
    for line in lines.splitlines():
        k,sep,v=line.partition('=')
        if sep and k:env[k]=v
    env.update(CC='cl',CXX='cl',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
        HF_HUB_DISABLE_TELEMETRY='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',
        TORCHINDUCTOR_COMPILE_THREADS='1',ORRERY_WASI_RUNTIME=str(ROOT/'eval/wasm/runtime'),
        ORRERY_WASM_ASSETS=str(ROOT/'eval'),PYTHONPATH=os.pathsep.join(str(p) for p in
          (checkout, ROOT/'eval/wasm/runtime-env/Lib/site-packages',ROOT/'eval/multilang-checks/venv/Lib/site-packages')))
    env.pop('CUDA_VISIBLE_DEVICES',None)
    fixtures=Path('C:/Users/Nathan/Desktop/astra_wt')
    smoke=fixtures/'exp_runs/smoke_supervise/out'
    env.update(ORRERY_SMOKE_RELEASE=str(smoke/'orrery-tiny'),
               ORRERY_SMOKE_TOKENIZER=str(smoke/'orrery-tiny'),
               ORRERY_SMOKE_STATE=str(smoke/'training_state.pt'),
               ORRERY_EVAL_DATA=str(fixtures/'data/evals'))
    print('CHECKOUT', checkout, flush=True)
    start=time.time()
    log=SESS/(label+'.log')
    flags=['-q','-rs','-p','no:cacheprovider','--junitxml',str(SESS/(label+'.xml')),'orrery/tests','tests']
    with log.open('x',encoding='utf8') as output:
        result=subprocess.run([str(INTERPRETER),'-m','pytest',*flags],cwd=checkout,env=env,
                              stdout=output,stderr=subprocess.STDOUT,timeout=1800)
    record={'checkout':str(checkout),'returncode':result.returncode,'seconds':round(time.time()-start,1),
            'log':str(log),'junit':str(SESS/(label+'.xml'))}
    (SESS/(label+'.json')).write_text(json.dumps(record,indent=2),encoding='utf8')
    print(json.dumps(record))
    raise SystemExit(result.returncode)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkout',type=Path,default=INTEGRATION)
    parser.add_argument('--label',required=True)
    args=parser.parse_args();run(args.checkout,args.label)
