import os
from pathlib import Path
import ast,json,hashlib,random,time,sys,os,math

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['ORRERY_RUN_DIR'])
MODEL=Path(os.environ['ORRERY_MODEL'])
sys.path.insert(0,os.environ.get('ORRERY_SOURCE_ROOT',str(Path(__file__).resolve().parents[3])))

def make(family,names,variant):
    a,b=names
    recipes={
      'add':(f'def calculate({a}, {b}):\n    return {a} +',b,lambda x,y:x+y),
      'subtract':(f'def calculate({a}, {b}):\n    return {b} -',a,lambda x,y:y-x),
      'multiply':(f'def calculate({a}, {b}):\n    return {a} *',b,lambda x,y:x*y),
      'divide':(f'def calculate({a}, {b}):\n    return {b} /',a,lambda x,y:y/x),
      'larger':(f'def calculate({a}, {b}):\n    if {a} > {b}:\n        return',a,lambda x,y:x if x>y else y),
      'smaller':(f'def calculate({a}, {b}):\n    if {a} < {b}:\n        return',a,lambda x,y:x if x<y else y),
      'fallback':(f'def calculate({a}, {b}):\n    if {b} is None:\n        return',a,lambda x,y:x if y is None else y),
      'first_truthy':(f'def calculate({a}, {b}):\n    if {a}:\n        return',a,lambda x,y:x if x else y),
    }
    prefix,target,fn=recipes[family]
    if variant:
        prefix=prefix.replace('calculate','resolve').replace('    ','  ')
    suffix=''
    if family in ['larger','smaller','fallback','first_truthy']:suffix=f'\n'+('  ' if variant else '    ')+f'return {b}'
    def code(candidate):return prefix+' '+candidate+suffix+'\n'
    values=[(2,5),(7,3),(-4,2),(5,None)] if family=='fallback' else [(2,5),(7,3),(-4,2),(0,5)] if family=='first_truthy' else [(2,5),(7,3),(-4,2)]
    correct=[]
    for candidate in names:
        scope={};exec(compile(ast.parse(code(candidate)),'<generated-safe-arithmetic>','exec'),{'__builtins__':{}},scope)
        passed=all(scope['resolve' if variant else 'calculate'](x,y)==fn(x,y) for x,y in values)
        if passed:correct.append(candidate)
    assert correct==[target],(family,names,correct)
    return prefix,target

def main():
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    torch.set_num_threads(1)
    token=PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True)
    pool=['a','b','x','y','left','right','first','second','value','other','start','end','low','high','data','result','key','item','input','output','count','size','total','number','source','target','alpha','beta','width','height','row','column']
    names=[n for n in pool if len(token.encode(' '+n,add_special_tokens=False))==1]
    assert len(names)>=16,names
    names=sorted(names)
    devnames=names[:len(names)//2];testnames=names[len(names)//2:]
    families=['add','subtract','multiply','divide','larger','smaller','fallback','first_truthy']
    rng=random.Random(51391);cases=[]
    for split,candidates in [('development',devnames),('confirmation',testnames)]:
      for family in families:
       for i in range(10):
        pair=rng.sample(candidates,2);prefix,target=make(family,pair,int(split=='confirmation'))
        alternatives=[]
        for k in range(4):
          rest=[n for n in names if n not in pair]
          alternatives.append(rng.sample(rest,2))
        cases.append(dict(id=f'{split}-{family}-{i}',split=split,family=family,names=pair,target_role=pair.index(target),views=[pair,*alternatives],variant=int(split=='confirmation')))
    protocol={'methods':['plain full vocabulary top1','plain same-scope candidate ranking','five-view mapped probability mean','five-view mapped logprob mean','one-view canonical names'],
        'seed':51391,'cases':len(cases),'families':families,'development_names':devnames,'confirmation_names':testnames,
        'view_count':5,'temperature':1,'model':str(MODEL),'equivariance':'Each candidate-role score maps alpha-renamed variables to original parameter roles. Full-vocabulary mapping swaps original/view token IDs as a permutation.',
        'selection':'No tuned parameters. Arithmetic probability mean is primary, log-mean diagnostic. Confirmation uses held-out names and formatting/function name, but same eight semantic recipes.'}
    HERE.mkdir(parents=True,exist_ok=True)
    (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    (HERE/'cases.json').write_text(json.dumps(cases,indent=2),encoding='utf8')
    model=OrreryForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16).cuda().eval();set_attention_backend(model,'cudnn')
    results=[];input_tokens=0;started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for ix,c in enumerate(cases):
      preds=[];scope=[];probs=[];raw=[];logscore=[];lat=[]
      originals=[token.encode(' '+n,add_special_tokens=False)[0] for n in c['names']]
      for vi,pair in enumerate(c['views']):
        text,target=make(c['family'],pair,c['variant']);ids=[token.bos_token_id]+token.encode(text,add_special_tokens=False);input_tokens+=len(ids)
        inp=torch.tensor([ids],device='cuda');t0=time.perf_counter()
        with torch.inference_mode():z=model(inp,use_cache=False).logits[0,-1].float();p=z.softmax(-1)
        torch.cuda.synchronize();lat.append(time.perf_counter()-t0)
        tids=[token.encode(' '+n,add_special_tokens=False)[0] for n in pair]
        raw.append(token.decode([int(z.argmax())]));scope.append(int(z[tids].argmax()));preds.append(int(z.argmax())==tids[c['target_role']])
        # Rename is a vocabulary permutation. Disjoint view/original names make pairwise swaps unambiguous.
        mapped=p.clone()
        if vi:
          assert not set(tids)&set(originals)
          for old,new in zip(originals,tids):mapped[old]=p[new];mapped[new]=p[old]
        probs.append(mapped);logscore.append(mapped.clamp_min(1e-30).log())
      avg=torch.stack(probs).mean(0);geo=torch.stack(logscore).mean(0)
      canonical_view=1
      record={k:c[k] for k in ['id','split','family','target_role','names']}
      record.update(plain=preds[0],scope_plain=scope[0]==c['target_role'],ensemble_full=int(avg.argmax())==originals[c['target_role']],ensemble_scope=int(avg[originals].argmax())==c['target_role'],
          geometric_full=int(geo.argmax())==originals[c['target_role']],geometric_scope=int(geo[originals].argmax())==c['target_role'],one_renamed_full=preds[canonical_view],one_renamed_scope=scope[canonical_view]==c['target_role'],raw_top_tokens=raw,
          original_target_probability=float(probs[0][originals[c['target_role']]]),ensemble_target_probability=float(avg[originals[c['target_role']]]),view_seconds=lat)
      results.append(record)
      if (ix+1)%20==0:print('CASES',ix+1,'elapsed',round(time.perf_counter()-started,1),flush=True)
    elapsed=time.perf_counter()-started
    fields=['plain','scope_plain','ensemble_full','ensemble_scope','geometric_full','geometric_scope','one_renamed_full','one_renamed_scope']
    summary={'cases':len(cases),'model':str(MODEL),'dtype':'bfloat16','seconds':elapsed,'input_tokens':input_tokens,'views':5,'torch_peak_allocated':torch.cuda.max_memory_allocated(),'split':{s:{'n':sum(r['split']==s for r in results),**{f:sum(r[f] for r in results if r['split']==s) for f in fields}} for s in ['development','confirmation']},'timing':{'plain_seconds':sum(r['view_seconds'][0] for r in results),'five_view_seconds':sum(sum(r['view_seconds']) for r in results)},'per_family':{fam:{'n':sum(r['family']==fam and r['split']=='confirmation' for r in results),**{f:sum(r[f] for r in results if r['family']==fam and r['split']=='confirmation') for f in fields}} for fam in families}}
    (HERE/'results.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in results),encoding='utf8');(HERE/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
