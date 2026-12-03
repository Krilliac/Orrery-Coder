"""Separate supervised exact-softcap CPU prototype and actual SI attach instance.

The portable per-run implementation is service_control.main;legacy source below
is retained for reproducibility of the initial health-only corrected instance.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from supervisor import get,free,sha,write

HERE=Path(__file__).resolve().parent
STATE=HERE/'corrected'
SI=Path('D:/Sonder-Inference/build/ci-windows/sonder-infer.exe')

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('run');p.add_argument('--gguf',type=Path,required=True);p.add_argument('--gguf-sha256',required=True);p.add_argument('--minutes',type=int,default=25)
    sub.add_parser('stop');sub.add_parser('status');args=parser.parse_args()
    STATE.mkdir(exist_ok=True)
    if args.mode=='stop':(STATE/'stop.request').write_text(datetime.now(timezone.utc).isoformat(),encoding='utf-8');print('Corrected instance stop requested.');return
    if args.mode=='status':print((STATE/'state.json').read_text());return
    if not 1<=args.minutes<=30 or sha(args.gguf)!=args.gguf_sha256:raise ValueError('Bounded runtime/complete model identity required')
    if (STATE/'stop.request').exists():raise ValueError('Previous corrected stop marker exists')
    free(18447);free(18448)
    write(STATE/'attach.json',{'mode':'attach','base_url':'http://127.0.0.1:18448','native_completion':True})
    commands=[('upstream',[sys.executable,'-B',str(HERE/'softcap_server.py'),'--gguf',str(args.gguf.resolve()),'--gguf-sha256',args.gguf_sha256,'--state-dir',str(STATE),'--port','18448']),
        ('si',[str(SI),'serve','--backend','llamaserver','--model','orrery-cpu-r08-softcap','--llamaserver-config',str(STATE/'attach.json'),'--host','127.0.0.1','--port','18447',
            '--ready-file',str(STATE/'si-ready.json'),'--no-default-cors','--disable-response-store','--backend-capacity','1','--priority-admission','on','--max-connections','2','--log-format','json'])]
    env=dict(os.environ);env.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',HTTP_PROXY='',HTTPS_PROXY='',ALL_PROXY='',NO_PROXY='127.0.0.1,localhost',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    processes=[];logs=[];started=time.monotonic();reason='runtime_ceiling'
    state={'status':'starting','started_utc':datetime.now(timezone.utc).isoformat(),'si_url':'http://127.0.0.1:18447','upstream_url':'http://127.0.0.1:18448',
        'alias':'orrery-cpu-r08-softcap','gguf_sha256':args.gguf_sha256,'cpu_only':True,'softcap_restored':30,'remaining_fidelity':'F16 numerical approximation',
        'max_minutes':args.minutes,'processes':[]}
    flags=(getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)) if os.name=='nt' else 0
    try:
        for name,command in commands:
            stdout=(STATE/(name+'.stdout.log')).open('ab');stderr=(STATE/(name+'.stderr.log')).open('ab');logs.extend([stdout,stderr])
            process=subprocess.Popen(command,cwd=HERE,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=flags);processes.append((name,process))
            state['processes'].append({'name':name,'pid':process.pid,'command':command});write(STATE/'state.json',state)
            url=state['upstream_url']+'/health' if name=='upstream' else state['si_url']+'/v1/sonder/health';deadline=time.monotonic()+90
            while time.monotonic()<deadline:
                if process.poll() is not None:raise RuntimeError(name+' exited:'+str(process.returncode))
                try:
                    status,body=get(url)
                    if status==200:state[name+'_health']=body;break
                except (OSError,ValueError):pass
                time.sleep(.5)
            else:raise TimeoutError('Startup deadline:'+name)
        state['status']='ready';write(STATE/'state.json',state)
        print(json.dumps({'ready':True,'url':state['si_url'],'model':state['alias'],'softcap':30,'fidelity':state['remaining_fidelity']}),flush=True)
        while time.monotonic()-started<args.minutes*60:
            if (STATE/'stop.request').exists():reason='owner_stop';break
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
        state.update(status='stopped',reason=reason,elapsed_seconds=time.monotonic()-started);write(STATE/'state.json',state)
        checks={}
        for key,url in (('si',state['si_url']+'/v1/sonder/health'),('upstream',state['upstream_url']+'/health')):
            try:get(url,1);checks[key]='still_responding_unexpected'
            except (OSError,ValueError):checks[key]='not_responding'
        write(STATE/'cleanup.json',{'reason':reason,'exits':state.get('exits',[]),'health_checks':checks})
        print(json.dumps({'stopped':True,'reason':reason,'checks':checks}),flush=True)

if __name__=='__main__':
    from service_control import main as portable_main
    portable_main()
