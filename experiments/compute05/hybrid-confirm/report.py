import os
from pathlib import Path
from collections import Counter
import json
H=Path(__file__).resolve().parent
def main():
 s=json.loads((H/'scored-candidates.json').read_text());g=s['generation']
 candidate=[json.loads(l)for l in(H/'neural/candidates.jsonl').read_text().splitlines()]
 costs={'greedy_seconds':sum(r['greedy_seconds']for r in candidate),'sample_batch_seconds':sum(r['samples_batch_seconds']for r in candidate),
       'likelihood_seconds':sum(r['likelihood_seconds']for r in candidate),'generated_tokens':sum(c['tokens']for r in candidate for c in r['candidates']),
       'generation_seconds':g['seconds'],'peak_allocated_gib':g['peak_allocated_bytes']/2**30,'selection_seconds':s['public_selection_seconds'],
       'all_scoring_seconds':s['all_scoring_seconds']}
 allresult={k:v for k,v in s.items()if k not in('generation','results')};allresult['costs']=costs
 (H/'RESULTS.json').write_text(json.dumps(allresult,indent=2)+'\n')
 rows=['# Independent hybrid confirmation','',
  'This follow-up froze the earlier neural-first/public-test rule before generating outcomes on twelve newly authored algorithm families. Each case supplied the task, real file-read receipt and failing public assertion. Eight repairs require a change outside the discrete operator grammar.',
  '', '| Method | Pass all public and hidden checks /12 |','|---|---:|']
 titles={'unchanged':'Unchanged source','greedy':'One greedy model edit','neural_execution':'Public-selected six neural candidates','discrete_execution':'Public-selected up to six discrete edits','hybrid':'Frozen neural-first hybrid'}
 for k,title in titles.items():rows.append(f"| {title} | {s['methods'][k]} |")
 rows+= [f"| Oracle over the union of candidates | {s['union_oracle']} |",'',
  f"The model produced {s['neural_distinct']} distinct texts across {s['neural_candidates']} candidate responses. {s['neural_unchanged']} responses left source unchanged or could not alter it. The discrete generator produced {s['discrete_candidates']} candidates, with an empty search space for {s['discrete_empty_tasks']} cases.",
  '', f"Public-passing candidates that failed hidden assertions numbered {s['public_false_accept_neural']} in the neural pool and {s['public_false_accept_discrete']} in the discrete pool.",
  '', '| Cost | Measured value |','|---|---:|',
  f"| Neural generated tokens | {costs['generated_tokens']} |",f"| Neural generation plus likelihood seconds | {costs['generation_seconds']:.2f} |",
  f"| Public selection CPU seconds | {costs['selection_seconds']:.2f} |",f"| All selection and hidden scoring seconds | {costs['all_scoring_seconds']:.2f} |",
  f"| Peak Torch allocated GiB | {costs['peak_allocated_gib']:.2f} |",
  '', '| Family | Grammar | Greedy | Neural search | Discrete | Hybrid |','|---|---|---:|---:|---:|---:|']
 for r in s['results']:
  p=r['passes'];rows.append(f"| {r['family']} | {r['grammar_scope']} | {int(p['greedy'])} | {int(p['neural_execution'])} | {int(p['discrete_execution'])} | {int(p['hybrid'])} |")
 rows+=['',
  'The full12 denominator and outcomes are retained. This study uses one small synthetic case per algorithm and supplied debugging history, so broad autonomous-coding claims would need a larger independent benchmark. The checkpoint may have encountered related motifs during training. Discrete edits are host computations; any hybrid gain belongs to the model-plus-harness system.',
  '', 'The original exploratory reused-set union scored4/24 after inspecting that data. This separate suite was authored and sealed afterward, with a mixed repair grammar and no parameter tuning after outcomes. The exact hybrid selects the first public-passing neural edit, otherwise the first public-passing discrete edit, otherwise the highest mean-likelihood neural response. No hidden assertions enter selection.',
  '', 'Sampling and execution filtering follow established work. [AlphaCode](https://arxiv.org/abs/2203.07814) · [CodeT](https://arxiv.org/abs/2207.10397) · [GenProg](https://ieeexplore.ieee.org/document/6035728/)',
  '', '[Frozen protocol](protocol.json) · [QA receipts](verification.json) · [Machine-readable scores](RESULTS.json) · [Detailed scored candidates](scored-candidates.json) · [Public-only selections](selection.json) · [Runner](run.py)']
 (H/'RESULTS.md').write_text('\n'.join(rows)+'\n')
 print(json.dumps(allresult))
if __name__=='__main__':main()
