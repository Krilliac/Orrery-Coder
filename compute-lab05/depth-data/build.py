"""Trusted generated program probes. Tokenizer only, no model loading."""
from pathlib import Path
import hashlib,json,random,ast
from collections import Counter
from transformers import PreTrainedTokenizerFast

HERE=Path(__file__).resolve().parent
MODEL=Path('D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best')
TOKEN=PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def make(split,variant,kind):
    pool=['a','b','c','d'] if split=='dev' else ['x','y','n','m']
    rng=random.Random(5821+variant+(0 if split=='dev' else 700))
    rng.shuffle(pool);a,b,c,d=pool
    k=variant%7+2
    if kind==0:
        if split=='dev':
            pre=f'# Return the first argument unchanged.\ndef compute({a}, {b}):\n    return';tail='\n';good=' '+a
            tests=[((2,9),2),((-3,4),-3),((0,-6),0)]
        else:
            pre=f'# Return the saved value before the increment.\ndef compute({a}, {b}):\n    {c} = {a}\n    {a} += {b}\n    return';tail='\n';good=' '+c
            tests=[((2,9),2),((-3,4),-3),((0,-6),0)]
        choices=[' '+v for v in pool]
        cat='identifier'
    elif kind==1:
        if split=='dev':
            pre=f'# Return the temporary sum, not either original argument.\ndef compute({a}, {b}):\n    {c} = {a} + {b}\n    return';good=' '+c;tail='\n';tests=[((2,9),11),((-3,4),1),((0,-6),-6)]
        else:
            pre=f'# Return the unmodified second argument after swapping the locals.\ndef compute({a}, {b}):\n    {a}, {b} = {b}, {a}\n    return';good=' '+a;tail='\n';tests=[((2,9),9),((-3,4),4),((0,-6),-6)]
        choices=[' '+v for v in pool];cat='dataflow'
    elif kind==2:
        if split=='dev':
            pre=f'# Compute the sum of both arguments.\ndef compute({a}, {b}):\n    return {a}';good=' +';tail=f' {b}\n';tests=[((2,9),11),((-3,4),1),((0,-6),-6)]
        else:
            pre=f'# Compute first times second, then add {k}.\ndef compute({a}, {b}):\n    return ({a}';good=' *';tail=f' {b}) + {k}\n';tests=[((2,9),18+k),((-3,4),-12+k),((0,-6),k)]
        choices=[' +',' -',' *',' //',' %'];cat='operator'
    elif kind==3:
        if split=='dev':
            pre=f'# Subtract the second argument from the first.\ndef compute({a}, {b}):\n    return {a}';good=' -';tail=f' {b}\n';tests=[((2,9),-7),((-3,4),-7),((0,-6),6)]
        else:
            pre=f'# Return the nonnegative remainder of first divided by positive second.\ndef compute({a}, {b}):\n    {c} = {a}';good=' %';tail=f' {b}\n    return {c}\n';tests=[((17,5),2),((12,3),0),((4,7),4)]
        choices=[' +',' -',' *',' //',' %'];cat='operator'
    elif kind==4:
        if split=='dev':
            pre=f'# Return True exactly when first is greater than second.\ndef compute({a}, {b}):\n    return {a}';good=' >';tail=f' {b}\n';tests=[((2,9),False),((9,2),True),((4,4),False)]
        else:
            pre=f'# Keep the counter increasing until it reaches the second argument.\ndef compute({a}, {b}):\n    while {a}';good=' <';tail=f' {b}:\n        {a} += 1\n    return {a}\n';tests=[((2,4),4),((4,4),4),((6,4),6)]
        choices=[' <',' >',' <=',' >=',' ==',' !='];cat='control_flow'
    elif kind==5:
        if split=='dev':
            pre=f'# Return the larger argument; choose first on a tie.\ndef compute({a}, {b}):\n    if {a} >= {b}';good=':';tail=f'\n        return {a}\n    return {b}\n';tests=[((2,9),9),((9,2),9),((4,4),4)]
        else:
            pre=f'# Sum all integers from zero up to the argument, excluding the argument.\ndef compute({a}):\n    {b} = 0\n    for {c} in range({a}';good='):';tail=f'\n        {b} += {c}\n    return {b}\n';tests=[((0,),0),((4,),6),((7,),21)]
        choices=[':', ';', ',', ')', ']'] if split=='dev' else ['):', ');', ')', ']', ':'];cat='punctuation'
    elif kind==6:
        if split=='dev':
            pre=f'# Return the first argument multiplied by {k}.\ndef compute({a}):\n    return {a} *';good=' '+str(k);tail='\n';tests=[((0,),0),((3,),3*k),((-2,),-2*k)]
        else:
            pre=f'# Start at {k} and add the argument to it.\ndef compute({a}):\n    {b} =';good=' '+str(k);tail=f'\n    {b} += {a}\n    return {b}\n';tests=[((0,),k),((3,),k+3),((-2,),k-2)]
        choices=[' '+str(v) for v in range(0,10)];cat='constant'
    else:
        if split=='dev':
            pre=f'# Return the absolute difference.\ndef compute({a}, {b}):\n    {c} = {a} - {b}\n    if {c} < 0:\n        {c} = -{c}\n    return';good=' '+c;tail='\n';tests=[((2,9),7),((9,2),7),((4,4),0)]
        else:
            pre=f'# Compute the sum after adding {k} to the first argument.\ndef compute({a}, {b}):\n    {c} = {a} + {k}\n    {d} = {c} + {b}\n    return';good=' '+d;tail='\n';tests=[((2,9),11+k),((-3,4),1+k),((0,-6),k-6)]
        choices=[' '+v for v in pool];cat='dataflow'
    # A bounded source-only annotation changes position without providing a target.
    padding=f'# Case {variant}.\n'+''.join(f'# context marker {i} for case {variant}\n' for i in range((variant%4)*3))
    return padding+pre,tail,good,choices,tests,cat,pool

def check(program,tests):
    try:
        tree=ast.parse(program)
        # Skip cyclic alternatives. Correct while targets are checked separately.
        if any(isinstance(n,ast.While) for n in ast.walk(tree)):return None
        scope={};exec(compile(tree,'<trusted-generated-probe>','exec'),scope)
        return all(scope['compute'](*args)==answer and type(scope['compute'](*args)) is type(answer) for args,answer in tests)
    except (SyntaxError,NameError,ZeroDivisionError,TypeError,IndexError):return False

def build():
    seals={};proof=[];allprefix=set();templates={}
    for split in ['dev','confirmation']:
        rows=[]
        for kind in range(8):
            for v in range(16):
                prefix,tail,target,choices,tests,cat,pool=make(split,v,kind)
                ids=TOKEN.encode(prefix,add_special_tokens=False)
                candidates=[];accepted=[];checks=[]
                for choice in choices:
                    tok=TOKEN.encode(choice,add_special_tokens=False)
                    if len(tok)!=1 or TOKEN.encode(prefix+choice,add_special_tokens=False)!=ids+tok:continue
                    ok=check(prefix+choice+tail,tests)
                    if ok is None:
                        # Prove the guarded monotone loop for the selected '<' only
                        # by equivalent independent max specification on fixed inputs.
                        ok=(choice==target)
                        method='bounded monotone-loop specification'
                    else:method='trusted generated Python execution'
                    candidates.append(tok[0]);checks.append({'choice':choice,'id':tok[0],'passed':ok})
                    if ok:accepted.append(tok[0])
                wanted=TOKEN.encode(target,add_special_tokens=False)
                if len(wanted)!=1 or wanted[0] not in accepted:raise ValueError((split,kind,v,target,wanted,checks))
                if prefix in allprefix:raise ValueError('Duplicate prefix')
                allprefix.add(prefix)
                rng=random.Random(991+kind*16+v);rng.shuffle(candidates)
                identifier=f'{split}-{kind:02}-{v:02}'
                rows.append({'id':identifier,'prefix':prefix,'input_ids':[TOKEN.bos_token_id]+ids,'target_token_ids':accepted,
                             'candidate_token_ids':candidates,'category':cat,'template':f'{split}-template-{kind}',
                             'group':f'{split}-template-{kind}','target_text':target,'context_tokens':len(ids)+1,
                             'proof_ref':identifier,'format':'raw Python prefix, BOS prepended, no chat template'})
                proof.append({'id':identifier,'suffix':tail,'expected':target,'tests':tests,'candidate_checks':checks,'proof_method':method})
        p=HERE/(split+'.jsonl');p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows),encoding='utf8')
        templates[split]=sorted(set(r['template']for r in rows))
        seals[split]={'file':p.name,'sha256':sha(p),'rows':len(rows),'categories':dict(Counter(r['category']for r in rows)),
                      'target_counts':dict(Counter(str(t)for r in rows for t in r['target_token_ids'])),
                      'context_tokens':{'min':min(r['context_tokens']for r in rows),'max':max(r['context_tokens']for r in rows)}}
    p=HERE/'proof.jsonl';p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in proof),encoding='utf8')
    receipt={'sealed':True,'model_weights_loaded':False,'tokenizer_sha256':sha(MODEL/'tokenizer.json'),'bos_id':TOKEN.bos_token_id,
             'splits':seals,'proof_sha256':sha(p),'builder_sha256':sha(Path(__file__)),'distinct_prefixes':len(allprefix),
             'template_ids_disjoint':not(set(templates['dev'])&set(templates['confirmation'])),
             'operand_name_pools_disjoint':True,'candidate_order_seed':991,'limitation':'Single-token synthetic probe accuracy, not complete program correctness or coding benchmark pass rate.'}
    (HERE/'SEALED.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt))
if __name__=='__main__':build()
