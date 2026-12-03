"""Exploratory cached public-test selection over the union of existing candidate pools."""
from pathlib import Path
import hashlib,json
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
 neural=read(H.parent/'search/run/selection.json')
 prior=read(H/'strict-run-r2/reused-selection.json')
 p={r['id']:r for r in prior['results']};choices=[]
 for row in neural['results']:
  ordered=[('neural',i,c['public_passed'])for i,c in enumerate(row['candidates'])]+[('discrete',i,v)for i,v in enumerate(p[row['id']]['public'])]
  selected=next(((kind,i)for kind,i,ok in ordered if ok),('neural',row['selected']['likelihood_best_of_six']))
  choices.append({'id':row['id'],'kind':selected[0],'index':selected[1]})
 output={'scope':'Exploratory reuse after both individual experiments; neural-first pool order fixed without reading hidden outcomes in this script.',
         'hidden_outcomes_read_during_selection':False,'choices':choices}
 (H/'combined-public-choices.json').write_text(json.dumps(output,indent=2)+'\n')
 # Only after the public-based choice receipt exists are saved hidden grades read.
 n={r['id']:r for r in read(H.parent/'search/run/summary.json')['results']}
 d={r['id']:r for r in read(H/'strict-run-r2/results.json')['groups']['reused']['results']}
 results=[{**c,'passed':bool((n[c['id']]['candidates'][c['index']]['public_passed']and n[c['id']]['hidden'][c['index']])if c['kind']=='neural'else d[c['id']]['all_tests'][c['index']])}for c in choices]
 summary={'tasks':24,'passed':sum(c['passed']for c in results),'neural_only':2,'discrete_only':3,
          'fixed_neural_candidates':144,'additional_discrete_candidates_including_unchanged_fallback':126,
          'new_model_calls':0,'additional_generation_tokens':0,'historical_discrete_public_phase_seconds':read(H/'strict-run-r2/results.json')['groups']['reused']['public_seconds'],
          'selection_receipt_sha256':hashlib.sha256((H/'combined-public-choices.json').read_bytes()).hexdigest(),
          'scope':output['scope'],'results':results}
 (H/'combined-results.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps({k:v for k,v in summary.items()if k!='results'}))
if __name__=='__main__':main()
