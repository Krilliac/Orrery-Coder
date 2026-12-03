"""Compare only matching teacher-history development probes."""
import argparse,json
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return {j['id']:j for line in p.read_text(encoding='utf8').splitlines() if line.strip() and (j:=json.loads(line))}
def compare(parent,candidate):
    a,b=read(parent/'summary.json'),read(candidate/'summary.json')
    assert a['complete']and b['complete']and a['tasks']==b['tasks']==37
    for key in ('freeze_sha256','validation_sha256'):assert a[key]==b[key],key
    ga,gb=read(parent/'generation.json'),read(candidate/'generation.json')
    for key in ('max_new_tokens','batch_size','greedy','native_tool_template','teacher_observation_history','no_context_truncation','device'):
        assert ga[key]==gb[key],key
    x,y=rows(parent/'results.jsonl'),rows(candidate/'results.jsonl');assert x.keys()==y.keys()and len(x)==37
    for key in x:assert x[key]['prompt_token_sha256']==y[key]['prompt_token_sha256'],key
    fields=('valid_json','edit_proposed','source_changed','exact_reference_source','visible_passed','all_provider_passed')
    result={'scope':'37 conditional DEVELOPMENT repair probes with teacher-provided history; original functions appeared in earlier training',
            'tasks':37,'parent':a['label'],'candidate':b['label'],'matched_prompt_tokens_and_generation_conditions':True,
            'totals':{key:{'parent':a[key],'candidate':b[key]}for key in fields},
            'candidate_only_provider_passes':sum(y[k]['all_provider_passed']and not x[k]['all_provider_passed']for k in x),
            'parent_only_provider_passes':sum(x[k]['all_provider_passed']and not y[k]['all_provider_passed']for k in x)}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError('Use a fresh comparison receipt')
    value=compare(a.parent,a.candidate);a.out.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8');print(json.dumps(value))
