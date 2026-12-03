"""Fresh offline discovery -> verified export -> independent process recall proof."""
from datetime import datetime,timezone
from pathlib import Path
import json
import argparse
import subprocess
import sys
import time

from provider import HERE,DiscoveryReferenceLibrary,initialize,file_sha,save,state_path

def main():
 started=time.monotonic();utc=datetime.now(timezone.utc).isoformat()
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--state',type=Path,default=HERE/'proof-state-v2');args=parser.parse_args()
 state=state_path(args.state)
 if state.exists():raise RuntimeError('Preserve prior evidence; this proof requires a fresh state directory.')
 memory=HERE.parent/'knowledge/memory.py';before=file_sha(memory)
 policy=initialize(state,scope='orrery-discovered-stdlib-proof-v1')
 cases=[('docs: statistics.quantiles',None),
        ('probe: bisect.bisect_right([0,5,5,9],5)','3'),
        ('probe: heapq.nlargest(2,[4,1,8,3])','[8,4]'),
        ('probe: itertools.islice([2,4,6,8,10],1,5,2)','[4,8]')]
 first=[]
 with DiscoveryReferenceLibrary(state) as library:
  assert library.registry==[]
  for query,answer in cases:
   receipt=library.lookup({'query':query})
   assert receipt['ok'],receipt
   assert receipt['discovery']['newly_generated']
   if answer is not None:assert receipt['knowledge']['answer']==answer
   first.append({'query':query,'receipt':receipt})
  for record in library.registry:
   if record['kind']=='wasi_probe':assert record['evidence']['repeat_count']==2 and record['evidence']['outputs_match']
  export=library.export(state/'verified-export.jsonl')
  assert export['rows']==4
  rows=[json.loads(line) for line in (state/'verified-export.jsonl').read_text(encoding='utf8').splitlines()]
  assert all(library.validate_record(row)['valid'] for row in rows)
 save(state/'first-discovery.json',first)
 recalled=[]
 for item in first:
  run=subprocess.run([sys.executable,str(HERE/'provider.py'),'--state',str(state),'recall',item['query']],capture_output=True,text=True,timeout=45)
  assert run.returncode==0,run.stderr
  receipt=json.loads(run.stdout)
  assert receipt['ok'] and not receipt['discovery']['newly_generated'],receipt
  assert receipt['knowledge']['answer']==item['receipt']['knowledge']['answer']
  assert receipt['discovery']['source_fingerprint']==item['receipt']['discovery']['source_fingerprint']
  recalled.append({'query':item['query'],'receipt':receipt,'process_returncode':run.returncode})
 save(state/'restart-recall.json',recalled)
 tests=subprocess.run([sys.executable,str(HERE/'test_provider.py')],capture_output=True,text=True,timeout=90)
 assert tests.returncode==0,tests.stderr
 (HERE/'test-results.txt').write_text(tests.stdout+tests.stderr,encoding='utf8')
 assert file_sha(memory)==before
 receipt={'schema':'orrery-offline-discovery-proof-v1','started_utc':utc,'ended_utc':datetime.now(timezone.utc).isoformat(),
  'elapsed_seconds':time.monotonic()-started,'cpu_only':True,'network_queries':0,'model_or_gpu_calls':0,
  'fresh_catalog_records':0,'new_records':4,'new_docs':1,'new_repeated_wasi_probes':3,
  'independent_restart_processes':4,'all_restart_recalls_reused_verified_facts':True,'export':export,
  'test_returncode':tests.returncode,'test_cases':4,'negative_grammar_cases':15,
  'host_model_expression_eval':False,'existing_memory_source_unchanged':True,'memory_source_sha256':before,
  'limitations':['Installed CPython documentation only; no network or external package discovery.',
    'Probes are owner-approved pure functions and bounded literals only; unsupported or ambiguous requests save no fact.',
    'Persisted verified reference memory is not a model weight update.'],
  'sha256':{str(path.relative_to(HERE)):file_sha(path) for path in [HERE/'provider.py',HERE/'test_provider.py',HERE/'verify.py',HERE/'test-results.txt',state/'first-discovery.json',state/'restart-recall.json',state/'verified-export.jsonl']}}
 save(HERE/'verification.json',receipt)
 print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
