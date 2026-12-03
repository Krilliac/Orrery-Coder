import os
"""Aggregate fixed search results and resource use without changing selections."""
from pathlib import Path
from collections import defaultdict
import hashlib,json

H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def main():
 s=read(H/'run/summary.json');g=s['generation'];rows=s['results']
 candidates=[json.loads(l)for l in(H/'run/candidates.jsonl').read_text(encoding='utf8').splitlines()]
 family=defaultdict(lambda:defaultdict(int))
 for row in rows:
  for method,passed in row['method_passes'].items():family[row['family']][method]+=int(passed)
  family[row['family']]['oracle_any_hidden_pass']+=row['oracle_any_hidden_pass']
 greedy_tokens=sum(r['candidates'][0]['tokens']for r in candidates)
 greedy_s=sum(r['greedy_seconds']for r in candidates)
 sample_s=sum(r['samples_batch_seconds']for r in candidates)
 likelihood_s=sum(r['likelihood_seconds']for r in candidates)
 modified=sum(r['candidates'][r['selected']['execution_first_public_pass']]['changed']for r in rows)
 unique=sum(len({c['text']for c in r['candidates']})for r in candidates)
 selected_changed={k:sum(r['candidates'][r['selected'][k]]['changed']for r in rows)for k in s['methods']}
 no_change=sum(not c['changed']for r in rows for c in r['candidates'])
 data={'tasks':s['tasks'],'families':s['families'],'method_hidden_passes':s['methods'],
       'family_passes':dict(family),'oracle_hidden_passes':s['oracle_any_hidden_pass'],
       'sample_pool_distinct_texts':unique,'selected_actual_changes':selected_changed,'unchanged_candidates':no_change,'fixed_candidates':s['fixed_candidates'],'adaptive_candidates':s['adaptive_candidates'],
       'greedy_generated_tokens':greedy_tokens,'fixed_generated_tokens':s['fixed_tokens'],'adaptive_generated_tokens':s['adaptive_tokens'],
       'generation_seconds':g['seconds'],'greedy_seconds':greedy_s,'sample_batch_seconds':sample_s,'likelihood_rescoring_seconds':likelihood_s,
       'peak_gpu_allocated_gib':g['peak_allocated_bytes']/2**30,'public_false_accept_candidates':s['public_false_accept_candidates'],
       'selection_sha256':s['selection_sha256'],'protocol_sha256':s['protocol_sha256'],
       'adaptive_cost_measured_as':'counterfactual serial decoded-token work; no measured adaptive wall-time claim',
       'scope':'Conditional patch tasks with teacher-provided read/failing-test history. Eight authored algorithms with three naming variants each; variants are correlated. No claim of broad unseen-coding generalization.'}
 (H/'RESULTS.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
 text=['# Frozen Orrery repair-search experiment','',
   'The experiment held weights fixed and sampled one greedy plus five stochastic edit actions for each of24 newly authored conditional repair prompts. Each prompt contained the task, actual file read and actual failing public-test receipt. Hidden tests were read by the scorer after candidate selections were frozen.',
   '', '| Selection | Hidden-test passes /24 |','|---|---:|']
 titles={'greedy':'One greedy edit','sample_first':'First stochastic sample','likelihood_best_of_six':'Highest original-model mean log likelihood','execution_first_public_pass':'First public-passing edit, likelihood fallback'}
 for k,t in titles.items():text.append(f"| {t} | {s['methods'][k]} |")
 text+= [f"| Oracle any hidden-passing edit in the six-candidate pool | {s['oracle_any_hidden_pass']} |",'',
  f"The six-candidate pools contained {unique} distinct text responses in total. Public passing candidates that failed the hidden checks occurred {s['public_false_accept_candidates']} times. The oracle is an upper bound that uses hidden outcomes and was never a selector.",
  '', f"{no_change}/144 candidates did not alter the file. Greedy and mean-likelihood ranking each selected a source-changing response on only {selected_changed['greedy']}/24 tasks. Public execution selected source changes on {selected_changed['execution_first_public_pass']}/24. This measured repetition and unchanged-file rate limits the benefit obtainable from this candidate pool.",
  '', '| Compute counter | Value |','|---|---:|',
  f"| Greedy generated tokens | {greedy_tokens} |",f"| Full-pool generated tokens | {s['fixed_tokens']} |",
  f"| First-public-pass adaptive generated tokens | {s['adaptive_tokens']} |",f"| Adaptive candidates / fixed candidates | {s['adaptive_candidates']} / {s['fixed_candidates']} |",
  f"| Actual total generation and rescoring seconds | {g['seconds']:.2f} |",
  f"| Measured greedy generation seconds | {greedy_s:.2f} |",
  f"| Measured five-sample batched generation seconds | {sample_s:.2f} |",
  f"| Raw-likelihood rescoring seconds | {likelihood_s:.2f} |",
  f"| Peak Torch allocated GiB | {data['peak_gpu_allocated_gib']:.2f} |",'',
  'Adaptive token cost is calculated by replaying the fixed candidate order and stopping after its first public pass. All candidates were actually generated in batches for this experiment. Token savings are a counterfactual serial-work measure; adaptive latency was not measured.',
  '', '| Family (3 cases each) | Greedy | Likelihood | Execution | Oracle |','|---|---:|---:|---:|---:|']
 for k,v in family.items():text.append(f"| {k} | {v['greedy']} | {v['likelihood_best_of_six']} | {v['execution_first_public_pass']} | {v['oracle_any_hidden_pass']} |")
 text+=['','## Prior work and what this measures','',
   'Sampling and executing code candidates is established. AlphaCode used extensive sampling, filtering and clustering for programming competitions. CodeT generated tests and selected code through execution agreement. This study uses a fixed small model, literal edit actions and one supplied public assertion per task, measuring whether a six-candidate budget and first-pass stopping are useful for this checkpoint. It is a model-specific experiment, not an assertion of a new general method. [AlphaCode](https://arxiv.org/abs/2203.07814) · [CodeT](https://arxiv.org/abs/2207.10397)',
   '', 'The24 cases comprise eight algorithms with three naming variants each. They were freshly authored and verified before generation, but semantic motifs may occur in predecessor training. Names are held fixed during the experiment, all public/reference/brittle checks passed, and no hidden tests entered generation or selection. Counts across naming variants are correlated. The prompts supply a debugging history, so these results do not establish autonomous workspace discovery.',
   '', '[Frozen protocol](protocol.json) · [Task verification](verification.json) · [Machine-readable aggregates](RESULTS.json) · [Source runner](run.py)']
 (H/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
 print(json.dumps(data))
if __name__=='__main__':main()
