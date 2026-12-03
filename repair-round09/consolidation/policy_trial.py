"""One inference-only capability-matched trial, separately gated by controller."""
import argparse
import time
from pathlib import Path
from common import H,W,sha,read,write,library,validate_bundle,canonical_answer
from query import make_actor,capability_episode,CAPABILITY_SYSTEM
from registry import BASE,PARENT
from cycle import wait_for_slot


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait-for',type=Path,required=True);p.add_argument('--gpu-slot-approved',action='store_true');p.add_argument('--seconds',type=int,default=240);p.add_argument('--out',type=Path,default=H/'policy-v2/model-trial');a=p.parse_args()
    if not a.gpu_slot_approved or not 30<=a.seconds<=280:raise PermissionError('A separate bounded exclusive slot is required')
    out=a.out;out.mkdir(exist_ok=False)
    fresh=validate_bundle(H/'prepared-v2');assert fresh['valid']
    cases_path=H/'policy-v2/cases.json';preflight=read(H/'policy-v2/CPU-PREFLIGHT.json')
    assert sha(cases_path)==preflight['cases_sha256']and sha(CAPABILITY_SYSTEM)==preflight['policy_sha256']
    cases=read(cases_path);expected={r['id']:r['actual_receipt']for r in preflight['receipts']}
    slot=wait_for_slot(a.wait_for);began=time.monotonic();actor=make_actor(BASE.parent,PARENT,'cuda',128)
    details=[]
    for case in cases:
        if time.monotonic()-began>a.seconds-20:raise RuntimeError('Inference-only slot deadline; no partial aggregate accepted')
        with library(case['scope'],H/'policy-model-memory')as lib:
            episode=capability_episode(actor,case['question'],case['scope'],lib,False)
        receipt=expected[case['id']];answer=episode['model_answer'];known=receipt.get('ok',False)
        correct=bool(known and answer is not None and canonical_answer(answer)==canonical_answer(receipt['knowledge']['answer']))
        details.append({'id':case['id'],'scope':case['scope'],'question':case['question'],'episode':episode,
                        'preflight_expected_receipt':receipt,'known_source_answer':known,'model_answer_correct_when_known':correct})
        write(out/(case['id'].replace('/','-')+'.json'),details[-1]);print({'id':case['id'],'selected':episode['tool_choice']['tool'],'answer':answer,'known_answer_correct':correct},flush=True)
    report={'complete':True,'weights':'original538M+round06; no training or activation','parent_sha256':sha(BASE),'adapter_sha256':sha(PARENT),
            'cases_sha256':sha(cases_path),'query_code_sha256':sha(H/'query.py'),'policy_sha256':sha(CAPABILITY_SYSTEM),
            'cases':len(details),'constrained_model_selected_docs_calls':sum(r['episode']['model_chosen_docs_calls']for r in details),
            'known_source_cases':sum(r['known_source_answer']for r in details),'known_source_answers_correct':sum(r['model_answer_correct_when_known']for r in details),
            'free_generated_queries':0,'host_filled_queries':sum(r['episode']['model_chosen_docs_calls']for r in details),'source_grounded_fallbacks':0,
            'elapsed_gpu_slot_seconds':time.monotonic()-began,'slot':slot,'freshness_before':fresh,'freshness_after':validate_bundle(H/'prepared-v2'),'results':details,
            'claims':'Constrained model tool-name selection from actual logits with capability-matched system. Host fills docs query with user question. Final answers model-generated. Separate from failed unconstrained consolidation and any broader free tool-use claim.'}
    write(out/'RESULT.json',report);print({k:v for k,v in report.items()if k not in('results','slot')},flush=True)


if __name__=='__main__':main()
