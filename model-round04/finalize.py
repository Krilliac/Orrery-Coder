"""Record a decision using only frozen confirmation scores and the declared regression check."""
from pathlib import Path
import json
from round import BASE,HERE,OLD,OUT,PY,launch,read,sha,store,epoch

def metrics(run):
    records=[json.loads(line) for line in (run/'metrics.jsonl').read_text(encoding='utf8').splitlines() if line]
    sample=next(i for i in reversed(records) if i['event']=='train')
    return {'steps':sample['step'],'input_tokens':sample['segment_input_tokens'],'assistant_tokens':sample['segment_supervised_tokens'],
            'peak_vram_gib':round(sample['peak_device_allocated_bytes']/2**30,2),'training_seconds':sample['seconds'],
            'initial_validation_ce':records[0]['initial_validation_loss'],'final_validation_ce':sample['validation_loss']}

def locked_checks():
    if (OUT/'freeze.json').exists():raise RuntimeError('Expected a pre-selection lock')
    mask=HERE/'eval/overlap-mask.json'
    assert sha(mask)=='4e8ce7c0821d0cdcbf9702b2bf6b32c916494d5293685c528f8f8f97b239b51b'
    assert not any(read(HERE/'mix-new-clean/cross-split-check.json').values())
    store(OUT/'overlap-lock.json',{'utc':epoch(),'mask':sha(mask),'audit':sha(HERE/'eval/overlap-audit.json'),
          'new_train':sha(HERE/'mix-new-clean/train.jsonl'),'new_dev':sha(HERE/'mix-new-clean/dev.jsonl'),
          'addendum':sha(HERE/'AUDIT-ADDENDUM.md'),'excluded_attempt':'sft-new','excluded_last_logged_step':220})

def finalize():
    freeze=read(OUT/'freeze.json');lock=read(OUT/'overlap-lock.json')
    assert sha(HERE/'eval/overlap-mask.json')==lock['mask'] and sha(HERE/'AUDIT-ADDENDUM.md')==lock['addendum']
    results={}
    for label in ('parent','candidate'):
        folder=OUT/('confirmation-'+label)
        identity=read(folder/'confirmation-identity.json')
        assert identity['selection_sha256']==sha(OUT/'freeze.json') and identity['summary_sha256']==sha(folder/'summary.json')
        assert identity['harness_mode']=='unassisted'
        output=OUT/('strict-'+label+'.json')
        if not output.exists():
            launch('strict-'+label,[PY,HERE/'eval/score_strict.py','--summary',folder/'summary.json','--out',output],50)
        strict=read(output);assert strict['mask_sha256']==lock['mask']
        results[label]={k:strict[k] for k in ('all_ten','exclude_any_full_function_match','exclude_substantive_full_function_matches')}
        results[label]['summary_sha256']=identity['summary_sha256']
    prev=OLD/'eval-wide-best-mbpp-development';curr=OUT/'function-guard'
    a,b=read(prev/'generation.json'),read(curr/'generation.json')
    assert all(a[k]==b[k] for k in ('prompts_sha256','tasks','max_new_tokens','batch_size','decode'))
    assert a['tasks']==24 and Path(a['model']).resolve()==BASE.resolve()
    guards={'parent':read(prev/'score/summary.json')['passed'],'candidate':read(curr/'score/summary.json')['passed'],'tasks':24}
    delta=results['candidate']['all_ten']['passed']-results['parent']['all_ten']['passed']
    strict_delta=results['candidate']['exclude_any_full_function_match']['passed']-results['parent']['exclude_any_full_function_match']['passed']
    eligible=delta>=2 and strict_delta>=1 and guards['candidate']>=guards['parent']
    condition=read(OUT/'conditional-comparison.json')
    assert condition['matched_prompt_tokens_and_generation_conditions'] and condition['tasks']==37
    record={'complete':True,'time':epoch(),'parent':str(BASE),'selected':freeze['models']['candidate'],'chosen_stage':freeze['chosen'],
            'development':freeze['development'],'parent_development':freeze['parent_development'],
            'training':{k:metrics(OUT/('sft-'+k)) for k in ('repair','new-clean')},
            'workspace':results,'change_all':delta,'change_strict':strict_delta,'function_guard':guards,
            'conditional_teacher_history':condition,'qualifies_for_tool_release':eligible,'default_changed':False,
            'selection_sha256':sha(OUT/'freeze.json'),'clean_train_sha256':lock['new_train'],'clean_dev_sha256':lock['new_dev']}
    store(OUT/'decision.json',record)
    print(json.dumps({'chosen':freeze['chosen'],'ws':results,'guard':guards,'conditional':condition['totals'],'qualifies':eligible}))

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['lock']:locked_checks()
    else:finalize()
