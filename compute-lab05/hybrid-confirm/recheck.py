"""Restore detailed scores from the immutable selection after a Windows case-insensitive report-name collision."""
import json,time
from run import H,base,read,put
def main():
 aggregate=read(H/'RESULTS.json')
 frozen=read(H/'selection.json');assert base.sha(H/'selection.json')==aggregate['selection_sha256']
 private={r['id']:r for r in read(H/'private.json')};public={c['id']:c for c in read(H/'prepared-public.json')}
 rows=frozen['rows'];judge=base.judge_open();start=time.perf_counter()
 try:
  for row in rows:
   secrets=private[row['id']]['hidden'];case=public[row['id']]
   nh=[c['public_passed']and judge.check(c['source'],secrets)['passed']for c in row['neural']]
   dh=[ok and judge.check(code,secrets)['passed']for code,ok in zip(row['discrete'],row['discrete_public'])]
   methods={'unchanged':judge.check(case['source'],case['tests']+secrets)['passed'],'greedy':nh[0],
      'neural_execution':nh[row['neural_selected']],'discrete_execution':dh[row['discrete_selected']]if dh else False,
      'hybrid':(nh if row['hybrid'][0]=='neural'else dh)[row['hybrid'][1]]}
   row.update(neural_all_pass=nh,discrete_all_pass=dh,passes=methods,union_oracle=any(nh+dh))
 finally:judge.close()
 totals={k:sum(r['passes'][k]for r in rows)for k in rows[0]['passes']}
 assert totals==aggregate['methods'] and sum(r['union_oracle']for r in rows)==aggregate['union_oracle']
 result={k:v for k,v in aggregate.items()if k!='costs'}
 result.update(generation=read(H/'neural/generation.json'),results=rows,
      independent_repeat_scoring_seconds=time.perf_counter()-start,
      receipt_recovery='The first report used RESULTS.json on Windows and overwrote results.json case-insensitively. Detailed scores were independently recomputed from the unchanged public-only selection. All original totals matched.')
 put(H/'scored-candidates.json',result)
 print('RECHECK_MATCH',totals)
if __name__=='__main__':main()
