"""Read-only final state and fetched proposal/timing verification."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import subprocess,base64,json,hashlib,time,statistics
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OPTIONS=['-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10']
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dt(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 public=read(ROOT/'eval/prepared-public.json');manifest=read(HERE/'model-transfer.json')
 probes=[]
 code="""$ProgressPreference='SilentlyContinue';$ErrorActionPreference='Stop';[pscustomobject]@{utc=[DateTime]::UtcNow.ToString('o');gpu=@(Get-CimInstance Win32_PnPEntity -Filter \"PNPClass='Display'\"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode);workers=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\"|Where-Object {$_.CommandLine -match 'generate_node.py|head_only.py|depth_job.py|fair_timing.py'}|Select-Object Name,ProcessId)}|ConvertTo-Json -Depth 4 -Compress"""
 for _ in range(3):
  start=datetime.now(timezone.utc);mono=time.monotonic();e=base64.b64encode(code.encode('utf-16le')).decode()
  p=subprocess.run(['ssh','-T',*OPTIONS,'node1','powershell -NoProfile -NonInteractive -EncodedCommand '+e],capture_output=True,text=True,timeout=30)
  end=datetime.now(timezone.utc);elapsed=time.monotonic()-mono
  if p.returncode:raise RuntimeError(p.stderr[-800:])
  state=json.loads(p.stdout);remote=dt(state['utc']);probes.append({'controller_before':start.isoformat(),'controller_after':end.isoformat(),'rtt_seconds':elapsed,'node_utc':state['utc'],
     'node_clock_ahead_lower':(remote-end).total_seconds(),'node_clock_ahead_upper':(remote-start).total_seconds(),'state':state})
 assert all(g['ConfigManagerErrorCode']==0 for g in probes[-1]['state']['gpu']) and not probes[-1]['state']['workers']
 reports={}
 for tag,n,k in [('eval',30,4),('latency',6,2)]:
  d=HERE/tag;g=read(d/'generation.json');controller=read(HERE/(tag+'-controller.json'))
  data=d/'candidates.jsonl';rows=[json.loads(l)for l in data.read_text(encoding='utf8').splitlines()if l]
  assert g['complete']and g['tasks']==n and len(rows)==n and g['candidates_sha256']==sha(data)
  assert g['prepared_public_sha256']==sha(ROOT/'eval/prepared-public.json')
  assert g['weights_sha256']==manifest['files']['model.safetensors']['sha256']=='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84'
  assert g['parameters']==537997312 and g['model_master_dtype']=='torch.float32'and g['autocast_dtype']=='bfloat16'
  assert [r['id']for r in rows]==[r['id']for r in public[:n]]
  assert len({r['id']for r in rows})==n and all(len(r['candidates'])==k and all(c['text'].strip()and c['tokens']==len(c['token_ids'])for c in r['candidates'])for r in rows)
  main=read(ROOT/('paired-'+tag)/'main/generation.json')
  mainrows=[json.loads(l)for l in(ROOT/('paired-'+tag)/'main/candidates.jsonl').read_text().splitlines()if l]
  assert len(mainrows)==n and [r['id']for r in mainrows]==[r['id']for r in rows]
  assert [r['prompt_token_sha256']for r in mainrows]==[r['prompt_token_sha256']for r in rows]
  actual=read(ROOT/('paired-'+tag)/'controller.json')
  start=dt(rows[0]['task_start_utc']);end=dt(rows[-1]['task_end_utc']);ms=dt(main['start_utc']);me=dt(main['end_utc'])
  raw_overlap=max(0.,(min(end,me)-max(start,ms)).total_seconds())
  # Endpoint bounds show whether clocks could be synchronized; no exact offset
  # correction is asserted for the earlier job interval.
  impossible_clock_order=(dt(g['end_utc'])-dt(controller['end_utc'])).total_seconds()
  reports[tag]={'tasks':n,'proposals_per_task':k,'all_candidate_and_model_hashes_verified':True,'prompt_tokens_match_main':True,
    'generation_seconds':g['generation_seconds'],'cold_load_verify_seconds':g['load_verify_seconds'],'node_process_seconds':g['process_seconds'],
    'controller_launch_to_exit_seconds':controller['launch_through_remote_exit_seconds'],'controller_fetch_seconds':controller['fetch_seconds'],
    'both_workers_controller_elapsed_seconds':actual['elapsed_seconds'],'workers_controller_overlap_seconds':actual['controller_overlap_seconds'],
    'raw_cross_host_generation_timestamp_overlap_seconds':raw_overlap,'node_end_minus_controller_exit_seconds':impossible_clock_order,
    'clock_caveat':'Node UTC end is later than the controller observed remote exit; absolute clocks differ. Controller monotonic timing is authoritative. Raw cross-host generation overlap is descriptive only.'}
 result={'complete':True,'final_readonly_probes':probes,'runs':reports,'model_transfer_seconds_one_time':manifest['transport_seconds'],
     'final_gpu_healthy':True,'research_workers_remaining':0,'no_gpu_work_started_by_verification':True}
 (HERE/'FINAL-VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(reports))
if __name__=='__main__':main()
