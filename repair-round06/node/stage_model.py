from pathlib import Path
import base64,hashlib,json,subprocess,time
HERE=Path(__file__).resolve().parent
SOURCE=Path('D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best')
REMOTE='C:/NewBuild/workspaces/orrery-ensemble-r06'
OPTIONS=['-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10']
def ps(code,timeout=60):
 b=base64.b64encode(code.encode('utf-16le')).decode();p=subprocess.run(['ssh','-T',*OPTIONS,'node1','powershell -NoProfile -NonInteractive -EncodedCommand '+b],capture_output=True,text=True,timeout=timeout)
 if p.returncode:raise RuntimeError(p.stderr[-1000:])
 return p.stdout.strip()
def main():
 started=time.monotonic();manifest=json.loads((SOURCE/'export_integrity.json').read_text())['files']
 names=['config.json','generation_config.json','configuration_orrery.py','modeling_orrery.py','tokenizer.json','tokenizer_config.json','chat_template.jinja','model.safetensors']
 report={'source_export_integrity_sha256':hashlib.sha256((SOURCE/'export_integrity.json').read_bytes()).hexdigest(),'files':{},'target':REMOTE+'/model'}
 for n in names:
  f=SOURCE/n
  with f.open('rb')as s:digest=hashlib.file_digest(s,'sha256').hexdigest()
  assert digest==manifest[n];report['files'][n]={'bytes':f.stat().st_size,'sha256':digest}
 ps("$ErrorActionPreference='Stop';$p='"+REMOTE+"/model';if(Test-Path $p){throw 'Prior model folder exists'};[IO.Directory]::CreateDirectory($p)|Out-Null;'CREATED'")
 for n in names:
  print('TRANSFER',n,flush=True);subprocess.run(['scp','-q',*OPTIONS,str(SOURCE/n),'node1:'+REMOTE+'/model/'+n],check=True,timeout=400)
 remote=ps("$p='"+REMOTE+"/model';@(Get-ChildItem -LiteralPath $p -File|ForEach-Object {@{name=$_.Name;bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}})|ConvertTo-Json -Compress",100)
 actual={r['name']:{'bytes':r['bytes'],'sha256':r['sha256']}for r in json.loads(remote)}
 assert actual==report['files'];report.update(verified=True,transport_seconds=time.monotonic()-started)
 (HERE/'model-transfer.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8');print('VERIFIED_TRANSFER',report['transport_seconds'],flush=True)
if __name__=='__main__':main()
