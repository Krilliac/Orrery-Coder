"""Portable per-run supervision; explicit local state/alias/runtime configuration."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

HERE=Path(__file__).resolve().parent
def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    deadline = time.monotonic() + 2
    try:
        while True:
            try:
                pending.replace(path)
                return
            except PermissionError as error:
                # Windows readers can hold the previous state without delete sharing.
                if getattr(error, 'winerror', None) not in (5, 32, 33) or time.monotonic() >= deadline:
                    raise
                time.sleep(.025)
    finally:
        pending.unlink(missing_ok=True)
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def free(port):
    with socket.socket() as sock:sock.bind(('127.0.0.1',port))
def get(url,timeout=2):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url,timeout=timeout) as response:return response.status,json.loads(response.read(1048576))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    for mode in ('run','stop','status'):
        p=sub.add_parser(mode);p.add_argument('--state-dir',type=Path,default=Path(os.environ.get('ORRERY_SONDER_STATE',str(HERE/'service-state'))));p.add_argument('--alias')
        if mode=='run':
            p.add_argument('--gguf',type=Path,required=True);p.add_argument('--gguf-sha256',required=True);p.add_argument('--minutes',type=int,default=25)
            p.add_argument('--si-binary',type=Path,default=Path(os.environ.get('SONDER_INFER_BINARY','D:/Sonder-Inference/build/ci-windows/sonder-infer.exe')))
            p.add_argument('--loader',type=Path,default=Path(os.environ.get('ORRERY_LLAMA_CPU_LOADER',str(HERE.parent/'export/llama_cpu.py'))))
            p.add_argument('--runtime-dir',type=Path);p.add_argument('--si-port',type=int,default=18447);p.add_argument('--upstream-port',type=int,default=18448)
            p.add_argument('--capture-receipts',action='store_true')
    args=parser.parse_args();base=args.state_dir.resolve();base.mkdir(parents=True,exist_ok=True);pointer=base/'current.json'
    if args.mode in ('stop','status'):
        current=read(pointer);run_dir=Path(current['run_dir']);state=read(run_dir/'state.json')
        if args.alias and args.alias!=state['alias']:raise ValueError('Alias differs from active owner instance')
        if args.mode=='stop':(run_dir/'stop.request').write_text(now(),encoding='utf-8');print(json.dumps({'stop_requested':True,'run_dir':str(run_dir),'alias':state['alias']}))
        else:print(json.dumps(state))
        return
    alias=args.alias or 'orrery-cpu-r08-softcap'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}',alias):raise ValueError('Bounded alias required')
    if pointer.exists():
        prior=read(Path(read(pointer)['run_dir'])/'state.json')
        if prior['status']!='stopped':raise ValueError('State directory has an active run;stop it first or choose another state directory')
    if not 1<=args.minutes<=30 or sha(args.gguf)!=args.gguf_sha256:raise ValueError('Runtime ceiling or GGUF identity invalid')
    if not args.si_binary.is_file() or not args.loader.is_file():raise ValueError('Explicit existing SI binary/loader required')
    free(args.si_port);free(args.upstream_port)
    if args.si_port==args.upstream_port:raise ValueError('Ports must differ')
    run_dir=base/('run-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]);run_dir.mkdir()
    urls={'si_url':'http://127.0.0.1:'+str(args.si_port),'upstream_url':'http://127.0.0.1:'+str(args.upstream_port)}
    write(run_dir/'attach.json',{'mode':'attach','base_url':urls['upstream_url'],'native_completion':True})
    upstream=[sys.executable,'-B',str(HERE/'softcap_server.py'),'--gguf',str(args.gguf.resolve()),'--gguf-sha256',args.gguf_sha256,
        '--state-dir',str(run_dir),'--port',str(args.upstream_port),'--alias',alias,'--loader',str(args.loader.resolve())]
    if args.capture_receipts:upstream.append('--capture-receipts')
    commands=[('upstream',upstream),('si',[str(args.si_binary.resolve()),'serve','--backend','llamaserver','--model',alias,'--llamaserver-config',str(run_dir/'attach.json'),
        '--host','127.0.0.1','--port',str(args.si_port),'--ready-file',str(run_dir/'si-ready.json'),'--no-default-cors','--disable-response-store',
        '--backend-capacity','1','--priority-admission','on','--max-connections','2','--log-format','json'])]
    env=dict(os.environ);env.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',HTTP_PROXY='',HTTPS_PROXY='',ALL_PROXY='',NO_PROXY='127.0.0.1,localhost',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    if args.runtime_dir:env['ORRERY_LLAMA_RUNTIME']=str(args.runtime_dir.resolve())
    state={'status':'starting','started_utc':now(),'alias':alias,'run_dir':str(run_dir),'gguf':str(args.gguf.resolve()),'gguf_sha256':args.gguf_sha256,
        'cpu_only':True,'threads':2,'context':2048,'softcap_restored':30,'remaining_fidelity':'F16 numeric approximation',
        'capture_chat_receipts':args.capture_receipts,'max_minutes':args.minutes,'si_binary_sha256':sha(args.si_binary),'loader_sha256':sha(args.loader),
        'processes':[],**urls}
    write(run_dir/'state.json',state);write(pointer,{'run_dir':str(run_dir),'alias':alias})
    logs=[];processes=[];started=time.monotonic();reason='runtime_ceiling'
    flags=(getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)) if os.name=='nt' else 0
    try:
        for name,command in commands:
            stdout=(run_dir/(name+'.stdout.log')).open('ab');stderr=(run_dir/(name+'.stderr.log')).open('ab');logs.extend([stdout,stderr])
            p=subprocess.Popen(command,cwd=HERE,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=flags);processes.append((name,p))
            state['processes'].append({'name':name,'pid':p.pid,'command':command});write(run_dir/'state.json',state)
            deadline=time.monotonic()+90;url=urls['upstream_url']+'/health' if name=='upstream' else urls['si_url']+'/v1/sonder/health'
            while time.monotonic()<deadline:
                if p.poll() is not None:raise RuntimeError(name+' exited:'+str(p.returncode))
                if (run_dir/'stop.request').exists():raise InterruptedError('Owner stopped during startup')
                try:
                    status,body=get(url)
                    if status==200:state[name+'_health']=body;break
                except (OSError,ValueError):pass
                time.sleep(.5)
            else:raise TimeoutError('Bounded startup deadline:'+name)
        state.update(status='ready',ready_utc=now());write(run_dir/'state.json',state)
        print(json.dumps({'ready':True,'url':urls['si_url'],'model':alias,'run_dir':str(run_dir),'capture_receipts':args.capture_receipts}),flush=True)
        while time.monotonic()-started<args.minutes*60:
            if (run_dir/'stop.request').exists():reason='owner_stop';break
            if any(p.poll() is not None for _,p in processes):reason='owned_process_exited';break
            time.sleep(.5)
    except KeyboardInterrupt:reason='owner_interrupt'
    except Exception as error:reason=type(error).__name__+':'+str(error);print(json.dumps({'ready':False,'error':reason}),flush=True)
    finally:
        for name,p in reversed(processes):
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=3)
            state.setdefault('exits',[]).append({'name':name,'pid':p.pid,'returncode':p.returncode})
        for log in logs:log.close()
        state.update(status='stopped',stopped_utc=now(),stop_reason=reason,elapsed_seconds=time.monotonic()-started);write(run_dir/'state.json',state)
        checks={}
        for key,url in (('si',urls['si_url']+'/v1/sonder/health'),('upstream',urls['upstream_url']+'/health')):
            try:get(url,1);checks[key]='still_responding_unexpected'
            except (OSError,ValueError):checks[key]='not_responding'
        write(run_dir/'cleanup.json',{'reason':reason,'exits':state.get('exits',[]),'health_checks':checks})
        print(json.dumps({'stopped':True,'run_dir':str(run_dir),'checks':checks}),flush=True)
    normal_stop = reason in {"owner_stop", "owner_interrupt", "runtime_ceiling"}
    endpoints_closed = all(value == "not_responding" for value in checks.values())
    return 0 if normal_stop and endpoints_closed else 1
