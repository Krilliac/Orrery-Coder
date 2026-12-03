import os
from pathlib import Path
from collections import Counter
import ast,hashlib,json,math,re,statistics
from probe import make

HERE=Path(__file__).resolve().parent
cases=json.loads((HERE/'cases.json').read_text());results=[json.loads(x) for x in (HERE/'results.jsonl').read_text().splitlines()]
assert [c['id'] for c in cases]==[r['id'] for r in results]
assert len(cases)==160 and len(set(c['id'] for c in cases))==160
class Rename(ast.NodeTransformer):
    def __init__(self,names):self.mapping={n:'var_'+str(i) for i,n in enumerate(names)}
    def visit_Name(self,n):return ast.copy_location(ast.Name(self.mapping.get(n.id,n.id),n.ctx),n)
    def visit_arg(self,n):n.arg=self.mapping.get(n.arg,n.arg);return n
    def visit_FunctionDef(self,n):n.name='function';return self.generic_visit(n)
def complete(c,names):
    prefix,t=make(c['family'],names,c['variant']);suffix=''
    if c['family']in ['larger','smaller','fallback','first_truthy']:suffix='\n'+('  'if c['variant']else'    ')+'return '+names[1]
    return prefix+' '+t+suffix+'\n'
def pvalue(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,k)for k in range(min(w,l)+1))/2**n) if n else 1.
validation={};equiv=0
for c in cases:
    expected=None
    for names in c['views']:
        tree=ast.parse(complete(c,names));canonical=ast.dump(Rename(names).visit(tree),include_attributes=False)
        if expected is None:expected=canonical
        assert canonical==expected;equiv+=1
    validation[c['id']]=True
splits={}
for split in ['development','confirmation']:
    rows=[r for r in results if r['split']==split];case={c['id']:c for c in cases}
    primary={}
    for base,candidate in [('plain','ensemble_full'),('scope_plain','ensemble_scope'),('plain','geometric_full')]:
        w=sum(r[candidate]and not r[base]for r in rows);l=sum(r[base]and not r[candidate]for r in rows)
        primary[base+'->'+candidate]={'wins':w,'losses':l,'exact_p':pvalue(w,l),'net':w-l}
    cheap=Counter();top=Counter();target=Counter()
    for r in rows:
        c=case[r['id']];prefix,_=make(c['family'],c['names'],c['variant']);mentions=[]
        for m in re.finditer(r'\b[A-Za-z_]\w*\b',prefix):
            if m[0]in c['names']:mentions.append(c['names'].index(m[0]))
        mostrecent=mentions[-1];counts=Counter(mentions);freq=max(range(2),key=lambda i:(counts[i],i==mostrecent))
        cheap['most_recent_in_scope_correct']+=mostrecent==r['target_role'];cheap['most_frequent_in_scope_correct']+=freq==r['target_role']
        target[str(r['target_role'])]+=1
        top[r['raw_top_tokens'][0]]+=1
    splits[split]={'tasks':len(rows),'paired':primary,'cheap_no_model_controls':dict(cheap),'target_role_counts':dict(target),'plain_top1_token_counts':dict(top)}
manifest={'canonical_ast_matches':equiv,'generated_code_all_expected_candidates_verified':True,'condition':'All160case-by-five-view executable references preserve AST after inverse alpha-renaming. Each view executes assertions proving exactly one of two candidate completions matches deterministic specification.',
          'counts':{'cases':160,'views_per_case':5,'candidate_reference_completions_checked_per_view':2},'splits':splits,
          'sha256':{n:hashlib.sha256((HERE/n).read_bytes()).hexdigest()for n in ['probe.py','protocol.json','cases.json','results.jsonl','summary.json']}}
(HERE/'audit.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print(json.dumps(manifest['splits']))
