import os
"""Measured dense Orrery depth, residual extrapolation and conditional early exit."""
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'depth-data'
ROOT=Path(os.environ['ORRERY_RUN_DIR'])
CK=Path(os.environ['ORRERY_MODEL'])
sys.path.insert(0,os.environ.get('ORRERY_SOURCE_ROOT',str(Path(__file__).resolve().parents[3])))
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
import torch
from transformers import PreTrainedTokenizerFast
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import conversation_token_ids

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(name,value):
    with (HERE/name).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')
def rows(path):
    with path.open(encoding='utf8') as f:return [json.loads(l) for l in f if l.strip()]
def softcap(z):
    return 30*torch.tanh(z/30)

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    start=time.perf_counter()
    token=PreTrainedTokenizerFast.from_pretrained(CK,local_files_only=True)
    model=OrreryForCausalLM.from_pretrained(CK,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    core=model.model;blocks=core.trunk;n=len(blocks)
    assert n==20 and len(core.prelude)==len(core.coda)==0 and model.config.num_recursions==1
    assert all(getattr(core,k,None) is None for k in ('embed_norm','engram','mor_router','value_res_gate'))
    assert model.config.logit_softcap==30 and sum(p.numel() for p in model.parameters())==537997312
    depths=(12,15,18,20);alphas=(0,.5,1,2);thresholds=(1,2,4,8)
    dev=rows(DATA/'dev.jsonl')
    def project(h):return softcap(model.lm_head(core.norm(h))).float()
    def components(ids):
        x=core.embed_tokens(ids)
        cos,sin=core.rotary_emb(position_ids=None,dtype=x.dtype,past_len=0,seq_len=ids.shape[1],device=x.device)
        if core.loop_cond is not None:
            x=core.loop_cond(x,0)
        return x,cos,sin
    def plain_block(i,x,cos,sin):
        return blocks[i-1](x,cos=cos,sin=sin,slot_idx=i-1,use_cache=False,force_recurrent=False)[0]
    def trace(row):
        ids=torch.tensor([row['input_ids']],device='cuda');x,cos,sin=components(ids)
        leads={};margins={};hist={}
        for i in range(1,n+1):
            x=plain_block(i,x,cos,sin);h=x[:,-1]
            if i+2 in depths:hist[i]=h
            if i not in depths:continue
            for a in alphas:
                estimate=h if a==0 else h+a*(h-hist[i-2])
                z=project(estimate);v,idx=z.topk(2,dim=-1)
                leads[f'{i}/{a}']=int(idx[0,0])
                if a==0:margins[str(i)]=float(v[0,0]-v[0,1])
        return {'id':row['id'],'template':row.get('template','real'),'category':row.get('category','real'),'targets':row['target_token_ids'],'lead':leads,'margin':margins,'length':ids.shape[1]}
    base={'type':'fixed','depth':20,'alpha':0}
    grid=[{'type':'fixed','depth':k,'alpha':a} for k in depths for a in alphas]
    gated=[{'type':'gate','depth':k,'threshold':t} for k in depths if k<n for t in thresholds]
    def choice(r,p):
        k=p['depth']
        if p['type']=='gate':
            d=k if r['margin'][str(k)]>=p['threshold'] else n
            return r['lead'][f'{d}/0'],d
        return r['lead'][f"{k}/{p['alpha']}"],k
    def scores(data,p):
        y=[choice(r,p) for r in data];ids=[a for a,_ in y]
        hits=[i in r['targets'] for r,i in zip(data,ids)];native=[r['lead']['20/0'] for r in data]
        groups=sorted(set(r['template'] for r in data))
        return {'correct':sum(hits),'cases':len(data),'agreement':sum(i==j for i,j in zip(ids,native)),
            'gain':sum(hit and b not in r['targets'] for hit,b,r in zip(hits,native,data)),
            'loss':sum(not hit and b in r['targets'] for hit,b,r in zip(hits,native,data)),
            'mean_blocks':sum(b for _,b in y)/len(y),'early_count':sum(b<n for _,b in y),
            'groups':{g:sum(ok for r,ok in zip(data,hits) if r['template']==g) for g in groups}}
    # Equal math and exact full-depth predictions through the ordinary model API.
    parity=[]
    for row in dev[:6]:
        ids=torch.tensor([row['input_ids']],device='cuda')
        h,cos,sin=components(ids)
        for i in range(1,n+1):h=plain_block(i,h,cos,sin)
        z=project(h[:,-1]);native=model(ids,use_cache=False).logits[:,-1].float()
        parity.append({'top1_equal':bool(z.argmax()==native.argmax()),'max_abs_delta':float((z-native).abs().max())})
    assert all(v['top1_equal'] and v['max_abs_delta']<=.125 for v in parity),parity
    d=[trace(r) for r in dev]
    baseline=scores(d,base)
    fixed=max(grid,key=lambda p:(scores(d,p)['correct'],-p['depth'],-p['alpha']))
    eligible=[]
    for p in gated:
        s=scores(d,p)
        if s['correct']>=baseline['correct'] and s['agreement']>=.95*len(d) and all(s['groups'][g]>=v-1 for g,v in baseline['groups'].items()):
            eligible.append(p)
    adaptive=min(eligible or [base],key=lambda p:(scores(d,p)['mean_blocks'],-scores(d,p)['correct']))
    policies={'native':base,'fixed':fixed,'adaptive':adaptive}
    put('freeze.json',{'start_utc':time.strftime('%FT%TZ',time.gmtime()),'checkpoint':sha(CK/'model.safetensors'),
        'dev_sha256':sha(DATA/'dev.jsonl'),'confirmation_sha256':sha(DATA/'confirmation.jsonl'),'code':sha(Path(__file__)),
        'parity':parity,'policies':policies,'dev_grid':[{'policy':p,'metrics':scores(d,p)} for p in grid+gated],
        'criterion':'fixed: maximize dev top1, then shallower and smaller alpha; adaptive: no overall dev loss, at least 95% baseline prediction agreement, at most one correct loss per family; minimize mean blocks.'})
    print('FROZEN',policies,flush=True)
    confirm=rows(DATA/'confirmation.jsonl');c=[trace(r) for r in confirm]
    # Separate natural edit-token teacher-forced diagnostic, not used for policy selection.
    editfile=HERE.parent.parent/'model-round04/mutations/validation.jsonl'
    real=[]
    for row in rows(editfile):
        src=row['source']
        if src.get('action')!='edit':continue
        prompt=conversation_token_ids(token,row['messages'],True);ans=token.encode(row['response'],add_special_tokens=False)
        for frac in (0,.33,.66,.9):
            i=int(frac*len(ans))
            real.append({'id':str(src['episode_id'])+'/'+str(i),'input_ids':prompt+ans[:i],'target_token_ids':[ans[i]],'category':'edit token','template':'known family'})
    assert len(real)==148
    def actual(ids,p):
        x,cos,sin=components(ids);k=p['depth'];ref=None
        for i in range(1,n+1):
            x=plain_block(i,x,cos,sin)
            if p.get('alpha',0) and i==k-2:ref=x[:,-1]
            if i==k:
                h=x[:,-1];log=project(h+(p['alpha']*(h-ref) if p.get('alpha',0) else 0))
                if p['type']=='fixed':return log,i
                v=log.topk(2,dim=-1).values
                if float(v[0,0]-v[0,1])>=p['threshold']:return log,i
            if i==n:return project(x[:,-1]),n
    def realmeasure():
        # Avoid evaluating the exploratory grid for long, natural prompts.
        mat={label:[] for label in policies}
        for r in real:
            ids=torch.tensor([r['input_ids']],device='cuda')
            for label,p in policies.items():
                z,k=actual(ids,p);mat[label].append((int(z.argmax()),k))
        result={}
        for label,series in mat.items():
            native=mat['native'];result[label]={'cases':len(real),'correct':sum(a in r['target_token_ids'] for (a,_),r in zip(series,real)),
              'agreement':sum(a==b for (a,_),(b,_) in zip(series,native)),'mean_blocks':sum(b for _,b in series)/len(real)}
        return result
    def benchmark():
        take=list(range(len(confirm)));random.Random(7133).shuffle(take);take=take[:40]
        data=[torch.tensor([confirm[i]['input_ids']],device='cuda') for i in take]
        for p in policies.values():
            for i in range(3):actual(data[i],p)
        times={label:[] for label in policies}
        for repeat in range(6):
            labels=list(policies);random.Random(91072+repeat).shuffle(labels)
            for label in labels:
                policy=policies[label];torch.cuda.synchronize();tic=time.perf_counter()
                results=[actual(ids,policy) for ids in data]
                torch.cuda.synchronize();elapsed=time.perf_counter()-tic
                times[label].append(1000*elapsed/len(data))
                for (z,k),idx in zip(results,take):
                    assert (int(z.argmax()),k)==choice(c[idx],policy)
        return {label:{'median_ms_per_prefix':statistics.median(v),'runs_ms':v,'batch':1,'prefixes_per_trial':len(data)} for label,v in times.items()}
    put('results.json',{'parameters':537997312,'hardware':torch.cuda.get_device_name(0),'dtype':'bfloat16','policies':policies,
        'dev':{label:scores(d,p) for label,p in policies.items()},'confirm':{label:scores(c,p) for label,p in policies.items()},
        'fair_timing':benchmark(),'natural_edit_tokens':realmeasure(),'synthetic_dev_rows':d,'synthetic_confirmation_rows':c,
        'total_seconds':time.perf_counter()-start,'peak_allocated':torch.cuda.max_memory_allocated(),
        'scope':'Batch-one next token from a supplied prefix, equivalent last-token projection work. No KV-cache generation or end-to-end repair claim.'})
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
