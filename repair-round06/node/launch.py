"""Record wall latency for a root-authorized Node1 proposal pool."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,subprocess,time,json,base64,hashlib
HERE=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',choices=['eval','concurrent','latency'],default='eval');a=p.parse_args()
 dest=HERE/(a.tag+'-controller.json')
 if dest.exists():raise FileExistsError(dest)
 begin=datetime.now(timezone.utc).isoformat();start=time.monotonic()
 cp=subprocess.run(['pwsh','-NoProfile','-File',HERE/'admin.ps1','run-'+a.tag],capture_output=True,text=True,encoding='utf8',errors='replace',timeout=1200)
 (HERE/(a.tag+'-launcher.stdout')).write_text(cp.stdout,encoding='utf8');(HERE/(a.tag+'-launcher.stderr')).write_text(cp.stderr,encoding='utf8')
 ended=datetime.now(timezone.utc).isoformat();elapsed=time.monotonic()-start
 fetchstart=time.monotonic();fetch=subprocess.run(['pwsh','-NoProfile','-File',HERE/'admin.ps1','fetch'],capture_output=True,text=True,encoding='utf8',errors='replace',timeout=90)
 if fetch.returncode:raise RuntimeError(fetch.stderr[-800:])
 for line in fetch.stdout.splitlines():
  if not line.startswith('{'):continue
  row=json.loads(line)
  if row['run']not in ['dryrun','eval','concurrent','latency']or Path(row['name']).name!=row['name']:raise ValueError('Unexpectedremoteartifact')
  folder=HERE/row['run'];folder.mkdir(exist_ok=True);(folder/row['name']).write_bytes(base64.b64decode(row['data'],validate=True))
 result={'start_utc':begin,'end_utc':ended,'launch_through_remote_exit_seconds':elapsed,'fetch_seconds':time.monotonic()-fetchstart,'returncode':cp.returncode,'tag':a.tag}
 g=HERE/a.tag/'generation.json'
 if g.exists():
  j=json.loads(g.read_text());assert j['complete']and j['candidates_sha256']==hashlib.sha256((HERE/a.tag/'candidates.jsonl').read_bytes()).hexdigest()
  result.update(generation=j['generation_seconds'],load_verify=j['load_verify_seconds'],remote_process=j['process_seconds'],tasks=j['tasks'],candidate_bytes=(HERE/a.tag/'candidates.jsonl').stat().st_size)
 dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))
 if cp.returncode:raise SystemExit(cp.returncode)
if __name__=='__main__':main()
