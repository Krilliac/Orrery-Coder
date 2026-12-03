"""Confirm the frozen neural-first/public-test hybrid on twelve new families."""
from pathlib import Path
import hashlib,importlib.util,json,sys,time
from types import SimpleNamespace
H=Path(__file__).resolve().parent
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=module('hybrid_neural_search',H.parent/'search/run.py');base.HERE=H
prior=module('hybrid_discrete',H.parent/'repair-prior/run.py')
def read(p):return json.loads(p.read_text())
def put(p,j):p.write_text(json.dumps(j,indent=2)+'\n')
def main():
 mode=sys.argv[1]
 if mode=='prepare':return base.prepare()
 if mode=='generate':
  return base.generate(SimpleNamespace(out=H/'neural',model=Path(r'D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best'),device='cuda'))
 if mode!='score':raise ValueError(mode)
 start=time.perf_counter();cases=read(H/'prepared-public.json')
 generated={r['id']:r for r in [json.loads(l)for l in(H/'neural/candidates.jsonl').read_text().splitlines()]}
 judge=base.judge_open();rows=[]
 try:
  import tempfile
  with tempfile.TemporaryDirectory(dir=H)as scratch:
   for case in cases:
    neural=generated[case['id']]
    ns=[base.apply(case,c['text'],judge,Path(scratch)/(case['id']+'-'+str(i)))for i,c in enumerate(neural['candidates'])]
    ds=prior.generate(case['source']);ps=[judge.check(code,case['tests'])['passed']for code in ds]
    npass=next((i for i,c in enumerate(ns)if c['public_passed']),None)
    dpass=next((i for i,p in enumerate(ps)if p),None)
    rank=max(range(6),key=lambda i:neural['candidates'][i]['mean_log_likelihood'])
    selected=('neural',npass)if npass is not None else('discrete',dpass)if dpass is not None else('neural',rank)
    rows.append({'id':case['id'],'family':case['family'],'grammar_scope':case['grammar_scope'],'neural':ns,'discrete':ds,'discrete_public':ps,
     'neural_selected':npass if npass is not None else rank,'discrete_selected':dpass if dpass is not None else 0,'hybrid':selected,
     'neural_distinct':len({c['text']for c in neural['candidates']}),'neural_unchanged':sum(not x['changed']for x in ns)})
  receipt={'complete':True,'hidden_used':False,'protocol_sha256':base.sha(H/'protocol.json'),'rows':rows,'selection_seconds':time.perf_counter()-start}
  put(H/'selection.json',receipt)
  # The scorer first reads the private assertion file only after selection is durable.
  private={r['id']:r for r in read(H/'private.json')}
  assert base.sha(H/'private.json')==read(H/'protocol.json')['private_sha256']
  for row in rows:
   secrets=private[row['id']]['hidden'];case=next(c for c in cases if c['id']==row['id'])
   nh=[c['public_passed']and judge.check(c['source'],secrets)['passed']for c in row['neural']]
   dh=[ok and judge.check(code,secrets)['passed']for code,ok in zip(row['discrete'],row['discrete_public'])]
   unchanged=judge.check(case['source'],case['tests']+secrets)['passed']
   methods={'unchanged':unchanged,'greedy':nh[0],'neural_execution':nh[row['neural_selected']],
      'discrete_execution':dh[row['discrete_selected']]if dh else False,
      'hybrid':(nh if row['hybrid'][0]=='neural'else dh)[row['hybrid'][1]]}
   row.update(neural_all_pass=nh,discrete_all_pass=dh,passes=methods,union_oracle=any(nh+dh))
 finally:judge.close()
 totals={k:sum(r['passes'][k]for r in rows)for k in rows[0]['passes']}
 summary={'complete':True,'tasks':12,'families':12,'methods':totals,'union_oracle':sum(r['union_oracle']for r in rows),
  'neural_candidates':72,'discrete_candidates':sum(len(r['discrete'])for r in rows),'neural_distinct':sum(r['neural_distinct']for r in rows),
  'neural_unchanged':sum(r['neural_unchanged']for r in rows),'discrete_empty_tasks':sum(not r['discrete']for r in rows),
  'public_false_accept_neural':sum(c['public_passed']and not h for r in rows for c,h in zip(r['neural'],r['neural_all_pass'])),
  'public_false_accept_discrete':sum(p and not h for r in rows for p,h in zip(r['discrete_public'],r['discrete_all_pass'])),
  'public_selection_seconds':receipt['selection_seconds'],'all_scoring_seconds':time.perf_counter()-start,
  'generation':read(H/'neural/generation.json'),'selection_sha256':base.sha(H/'selection.json'),'results':rows,
  'scope':'Twelve new authored algorithm families; eight defects outside generic operator grammar. Conditional teacher inspection and failed-test history. Frozen hybrid rule after exploratory reused-set outcome, before this run.'}
 put(H/'scored-candidates.json',summary);print(json.dumps({k:v for k,v in summary.items()if k not in('results','generation')}))
if __name__=='__main__':main()
