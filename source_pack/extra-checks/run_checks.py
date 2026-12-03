"""Additional real-asset software checks; isolated child processes, no source writes."""
from __future__ import annotations
import datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
INTEGRATION=Path('D:/CodexScratch/orrery-source-integration-20261201')
DESKTOP=Path('C:/Users/Nathan/Desktop/astra_construct0')
ASSETS=Path('C:/Users/Nathan/Desktop/astra_wt')
PYTHON=DESKTOP/'.venv-cuda/Scripts/python.exe'
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):value.update(block)
    return value.hexdigest()
def save(path,value):
    with path.open('x',encoding='utf-8') as f:f.write(json.dumps(value,indent=2)+'\n')

class Reports:
    def __init__(self,phase):self.phase=phase;self.tests={}
    def pytest_collection_modifyitems(self,items):
        if self.phase=='fineweb':
            for item in items:
                item.module.DATA_CACHE_DIR=DESKTOP/'orrery/data_cache'
                item.module.REAL_TOK_DIR=DESKTOP/'orrery/hf_release/_tokenizer_cache'
    def pytest_runtest_logreport(self,report):
        if report.when=='call' or report.failed or report.skipped:
            row={'nodeid':report.nodeid,'when':report.when,'status':report.outcome,'seconds':report.duration}
            if report.failed or report.skipped:row['detail']=str(report.longrepr)[-1800:]
            self.tests[report.nodeid]=row

def child(phase):
    sys.path.insert(0,str(INTEGRATION))
    import importlib.metadata as metadata
    if phase=='enumerate':
        import torch,torch_directml
        torch.set_num_threads(1)
        adapters=[torch_directml.device_name(i).rstrip('\0') for i in range(torch_directml.device_count())]
        selected=next((i for i,n in enumerate(adapters) if 'radeon' in n.lower()),None)
        save(HERE/'adapters.json',{'adapters':adapters,'selected_radeon_index':selected,
            'selection':'first locally enumerated Radeon; no other hardware used','torch':torch.__version__,
            'transformers':metadata.version('transformers'),'numpy':metadata.version('numpy'),
            'torch_directml':metadata.version('torch-directml'),'host':'main workstation','network':False})
        return 0 if selected is not None else 2
    import torch,pytest
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plugin=Reports(phase)
    if phase=='smoke':
        from orrery.checkpointing import load_state_file
        out=ASSETS/'exp_runs/smoke_supervise/out'
        release=out/'orrery-tiny';state=out/'training_state.pt'
        payload=load_state_file(state,mmap=True)
        expected=payload.get('tokenizer_sha256');del payload
        candidates=[release,ASSETS/'data/tok32k_v1']
        matches=[p for p in candidates if (p/'tokenizer.json').is_file() and sha(p/'tokenizer.json')==expected]
        if not matches:raise RuntimeError('No candidate tokenizer matches the saved training-state SHA')
        tok=matches[0]
        data=ASSETS/'data/evals';manifest=json.loads((data/'MANIFEST.json').read_text())
        checks=[]
        for task,record in manifest.items():
            for entry in record['files']:
                f=data/task/entry['file'];actual=sha(f)
                if actual!=entry['sha256'] or f.stat().st_size!=entry['size']:raise RuntimeError('Eval dataset manifest mismatch')
                checks.append({'task':task,'revision':record['revision'],'bytes':f.stat().st_size,'sha256':actual})
        os.environ.update(ORRERY_SMOKE_RELEASE=str(release),ORRERY_SMOKE_STATE=str(state),
            ORRERY_SMOKE_TOKENIZER=str(tok),ORRERY_EVAL_DATA=str(data))
        save(HERE/'smoke-inputs.json',{'release':str(release),'state':str(state),'tokenizer':str(tok),
            'state_tokenizer_sha256':expected,'matching_tokenizer_sha256':sha(tok/'tokenizer.json'),
            'release_config_sha256':sha(release/'config.json'),'release_weights_sha256':sha(release/'model.safetensors'),
            'state_sha256':sha(state),'dataset_manifest_sha256':sha(data/'MANIFEST.json'),'dataset_files_verified':checks})
        targets=['orrery/tests/test_eval_downstream.py::test_smoke_release_cpu_limit_20',
            'orrery/tests/test_eval_downstream.py::test_smoke_state_matches_release_loader_shape']
    elif phase=='fineweb':
        targets=['orrery/tests/test_data_resume.py::test_populated_fineweb_edu_data_cache_integrity']
    elif phase=='dml':
        targets=['orrery/tests/test_directml_training.py::test_radeon_adamw_matches_cpu_gradients_and_parameter_update[False]',
                 'orrery/tests/test_directml_training.py::test_radeon_adamw_matches_cpu_gradients_and_parameter_update[True]']
        adapters=json.loads((HERE/'adapters.json').read_text());assert adapters['selected_radeon_index'] is not None
        os.environ['ORRERY_TEST_DIRECTML']='1'
        os.environ['ORRERY_TEST_DIRECTML_ADAPTER']=str(adapters['selected_radeon_index'])
    else:raise ValueError('unknown phase')
    started=time.monotonic()
    code=pytest.main(['-q','-r','s','-p','no:cacheprovider',*targets],plugins=[plugin])
    save(HERE/(phase+'-results.json'),{'phase':phase,'pytest_returncode':int(code),'tests':list(plugin.tests.values()),
        'seconds':time.monotonic()-started,'torch':torch.__version__,'cpu_threads':torch.get_num_threads(),
        'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],
        'configuration_injection':{'DATA_CACHE_DIR':str(DESKTOP/'orrery/data_cache'),
            'REAL_TOK_DIR':str(DESKTOP/'orrery/hf_release/_tokenizer_cache')} if phase=='fineweb' else None})
    return int(code)

def parent():
    started=time.monotonic();receipts=[]
    paths=['orrery/eval_downstream.py','orrery/tests/test_eval_downstream.py','orrery/tests/test_data_resume.py',
        'orrery/tests/test_directml_training.py','orrery/tests/test_directml_checkpoint.py','orrery/modeling_orrery.py',
        'orrery/configuration_orrery.py','orrery/checkpointing.py','orrery/data_pipeline.py','orrery/train_lm.py']
    before={p:sha(INTEGRATION/p) for p in paths}
    env=dict(os.environ)
    uv=['uv','run','--offline','--no-project','--isolated','--python','3.12',
        '--with','torch-directml==0.2.5.dev240914','--with','transformers==4.49.0','--with','numpy<2','--with','pytest']
    for phase in ('smoke','fineweb','enumerate','dml'):
        if phase=='dml' and not (HERE/'adapters.json').is_file():
            receipts.append({'phase':phase,'status':'not_run','reason':'offline DirectML enumeration failed'});continue
        command=([str(PYTHON)] if phase in ('smoke','fineweb') else uv+['python'])+['-B',str(Path(__file__).resolve()),'--child',phase]
        t=time.monotonic()
        try:
            proc=subprocess.run(command,cwd=INTEGRATION,env=env,capture_output=True,shell=False,timeout=360)
            result={'phase':phase,'command':command,'returncode':proc.returncode,'seconds':time.monotonic()-t}
            output=(proc.stdout+proc.stderr).decode('utf-8',errors='replace')
            if proc.returncode:result['failure_excerpt']=output[-2200:]
            else:result['output_summary']=output[-450:]
            receipts.append(result)
        except subprocess.TimeoutExpired:
            receipts.append({'phase':phase,'command':command,'status':'timeout','seconds':360})
        print(json.dumps({'phase':phase,'finished':True,'result':receipts[-1].get('returncode',receipts[-1].get('status'))}),flush=True)
    after={p:sha(INTEGRATION/p) for p in paths}
    report={'utc':utc(),'source_tree':str(INTEGRATION),'source_files_unchanged':before==after,
        'source_sha256':before,'phases':receipts,'wall_seconds':time.monotonic()-started,
        'no_source_checkout_changes':True,'no_network_downloads':True,'model_training':'only tiny existing DirectML parity tests',
        'main_hardware_tests_serial':True,'node1_used':False,'cuda_hardware_used':False}
    for phase in ('smoke','fineweb','dml'):
        p=HERE/(phase+'-results.json')
        if p.is_file():report[phase]=json.loads(p.read_text())
    for name in ('smoke-inputs','adapters'):
        p=HERE/(name+'.json')
        if p.is_file():report[name]=json.loads(p.read_text())
    save(HERE/'receipt.json',report)
    print(json.dumps({'receipt':str(HERE/'receipt.json'),'source_unchanged':before==after,
        'phases':{r['phase']:r.get('returncode',r.get('status')) for r in receipts}}),flush=True)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--child':raise SystemExit(child(sys.argv[2]))
    parent()
