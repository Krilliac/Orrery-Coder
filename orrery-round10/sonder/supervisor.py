"""Bounded isolated CPU llama-server + SI pair; no production configuration edits."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE=Path(__file__).resolve().parent
LLAMA=Path('D:/ollama/runtimes/PrismML-Eng/releases/prism-b12128-d7b2896/win-cuda-12.4-x64/llama-server.exe')
SI=Path('D:/Sonder-Inference/build/ci-windows/sonder-infer.exe')
def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    temporary=Path(str(path)+'.pending')
    temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');temporary.replace(path)
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def get(url,timeout=2):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url,timeout=timeout) as response:return response.status,json.loads(response.read(1024*1024))
def free(port):
    with socket.socket() as sock:sock.bind(('127.0.0.1',port))

def run(args):
    if not 1<=args.minutes<=50:raise ValueError('Runtime ceiling1..50minutes')
    if sha(args.gguf)!=args.gguf_sha256:raise ValueError('GGUF not complete or checksum differs')
    if args.gguf.resolve().is_relative_to(HERE):raise ValueError('Use the export lane artifact;do not create model copies here')
    free(args.si_port);free(args.upstream_port)
    if args.si_port==args.upstream_port:raise ValueError('Ports must differ')
    stop=HERE/'stop.request'
    if stop.exists():raise ValueError('Previous stop marker exists;archive it before new run')
    env=dict(os.environ)
    for key in list(env):
        if key.startswith('LLAMA_ARG_'):env.pop(key)
    env.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',GGML_VK_VISIBLE_DEVICES='',HTTP_PROXY='',HTTPS_PROXY='',ALL_PROXY='',NO_PROXY='127.0.0.1,localhost')
    alias='orrery-cpu-r08'
    llama_args=[str(LLAMA),'--model',str(args.gguf.resolve()),'--alias',alias,'--device','none','--gpu-layers','0','--threads','2','--threads-batch','2',
        '--ctx-size','2048','--batch-size','128','--ubatch-size','64','--parallel','1','--threads-http','2','--host','127.0.0.1','--port',str(args.upstream_port),'--no-webui','--jinja']
    attach={'mode':'attach','base_url':'http://127.0.0.1:'+str(args.upstream_port),'native_completion':True}
    write(HERE/'attach.json',attach)
    si_args=[str(SI),'serve','--backend','llamaserver','--model',alias,'--llamaserver-config',str(HERE/'attach.json'),
        '--host','127.0.0.1','--port',str(args.si_port),'--ready-file',str(HERE/'si-ready.json'),'--no-default-cors','--disable-response-store',
        '--max-connections','2','--backend-capacity','1','--priority-admission','on','--shutdown-grace-ms','2000','--log-format','json']
    state={'started_utc':now(),'model_alias':alias,'gguf':str(args.gguf.resolve()),'gguf_sha256':args.gguf_sha256,'fidelity':args.fidelity,
        'cpu_only':True,'gpu_layers':0,'threads':2,'context':2048,'si_url':'http://127.0.0.1:'+str(args.si_port),
        'upstream_url':'http://127.0.0.1:'+str(args.upstream_port),'llama_sha256':sha(LLAMA),'si_sha256':sha(SI),
        'llama_args':llama_args,'si_args':si_args,'max_minutes':args.minutes,'processes':[],'status':'starting'}
    handles=[];logs=[];started=time.monotonic();reason='runtime_ceiling'
    flags=(getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)) if os.name=='nt' else 0
    def launch(name,command):
        stdout=(HERE/(name+'.stdout.log')).open('ab');stderr=(HERE/(name+'.stderr.log')).open('ab');logs.extend([stdout,stderr])
        process=subprocess.Popen(command,cwd=HERE,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=flags)
        handles.append((name,process));state['processes'].append({'name':name,'pid':process.pid});write(HERE/'state.json',state)
        return process
    def wait_health(url,process,seconds):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            if process.poll() is not None:raise RuntimeError('Owned process exited:'+str(process.returncode))
            if stop.exists():raise InterruptedError('Owner stop requested')
            try:
                status,body=get(url)
                if status==200:return body
            except (OSError,ValueError):pass
            time.sleep(.5)
        raise TimeoutError('Bounded startup health deadline exceeded:'+url)
    try:
        upstream=launch('llama',llama_args)
        state['upstream_health']=wait_health(state['upstream_url']+'/health',upstream,90)
        server=launch('si',si_args)
        state['si_health']=wait_health(state['si_url']+'/v1/sonder/health',server,60)
        state['status']='ready';state['ready_utc']=now();write(HERE/'state.json',state)
        print(json.dumps({'ready':True,'url':state['si_url'],'model':alias,'fidelity':args.fidelity,'gguf_sha256':args.gguf_sha256}),flush=True)
        while time.monotonic()-started<args.minutes*60:
            if stop.exists():reason='owner_stop';break
            if any(process.poll() is not None for _,process in handles):reason='owned_process_exited';break
            time.sleep(.5)
    except KeyboardInterrupt:reason='owner_interrupt'
    except Exception as error:
        reason=type(error).__name__+':'+str(error);state['error']=reason
        print(json.dumps({'ready':False,'error':reason}),flush=True)
    finally:
        for name,process in reversed(handles):
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3)
            state.setdefault('process_exit',[]).append({'name':name,'pid':process.pid,'returncode':process.returncode})
        for log in logs:log.close()
        state.update(status='stopped',stopped_utc=now(),stop_reason=reason,elapsed_seconds=time.monotonic()-started)
        write(HERE/'state.json',state)
        checks={}
        for name,url in (('si',state['si_url']+'/v1/sonder/health'),('upstream',state['upstream_url']+'/health')):
            try:get(url,1);checks[name]='still_responding_unexpected'
            except (OSError,ValueError):checks[name]='not_responding'
        write(HERE/'cleanup.json',{'stopped_utc':now(),'owned_processes':state.get('process_exit',[]),'health_checks':checks,'reason':reason})
        print(json.dumps({'stopped':True,'reason':reason,'checks':checks}),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('run');p.add_argument('--gguf',type=Path,required=True);p.add_argument('--gguf-sha256',required=True);p.add_argument('--fidelity',required=True)
    p.add_argument('--si-port',type=int,default=18437);p.add_argument('--upstream-port',type=int,default=18438);p.add_argument('--minutes',type=int,default=40)
    sub.add_parser('stop');sub.add_parser('status')
    args=parser.parse_args()
    if args.mode=='run':run(args)
    elif args.mode=='stop':(HERE/'stop.request').write_text(now(),encoding='utf-8');print('Stop requested for this supervisor only.')
    else:print(json.dumps(read(HERE/'state.json')))

if __name__=='__main__':main()
