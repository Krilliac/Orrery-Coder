"""Independent bounded execution check of every trusted synthetic continuation."""
from pathlib import Path
import ast,collections,hashlib,json,sys
from transformers import PreTrainedTokenizerFast
HERE=Path(__file__).resolve().parent
MODEL=Path('D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best')
def read(p):return [json.loads(x)for x in p.read_text(encoding='utf8').splitlines()if x]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def execute(code,tests):
    count=0
    def trace(frame,event,arg):
        nonlocal count
        if event=='line':
            count+=1
            if count>2000:raise TimeoutError('bounded trusted generated loop')
        return trace
    previous=sys.gettrace();sys.settrace(trace)
    try:
        ast.parse(code)
        namespace={};exec(compile(code,'<generated-verification>','exec'),namespace)
        return all(type((actual:=namespace['compute'](*args)))is type(want)and actual==want for args,want in tests)
    except (SyntaxError,NameError,ZeroDivisionError,TypeError,IndexError,TimeoutError):return False
    finally:sys.settrace(previous)
def main():
    tok=PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True)
    seal=json.loads((HERE/'SEALED.json').read_text());proof={r['id']:r for r in read(HERE/'proof.jsonl')}
    sets={};rows={};checks=0;good=0
    for split in ['dev','confirmation']:
        f=HERE/(split+'.jsonl');assert sha(f)==seal['splits'][split]['sha256']
        rows[split]=read(f);sets[split]={r['prefix']for r in rows[split]};assert len(sets[split])==128
        for r in rows[split]:
            p=proof[r['id']];assert r['input_ids']==[tok.bos_token_id]+tok.encode(r['prefix'],add_special_tokens=False)
            accepted=[]
            for c in p['candidate_checks']:
                actual=execute(r['prefix']+c['choice']+p['suffix'],p['tests']);checks+=1
                assert actual==c['passed'],(r['id'],c)
                if actual:accepted.append(c['id']);good+=1
            assert sorted(accepted)==sorted(r['target_token_ids'])
            assert len(set(r['candidate_token_ids']))==len(r['candidate_token_ids'])
            assert not(set(r['target_token_ids'])-set(r['candidate_token_ids']))
        targets=collections.Counter(t for r in rows[split]for t in r['target_token_ids'])
        baseline=max(targets.values())/128
        # Rotate label sets independently of input to reveal floor effects.
        shifted=sum(bool(set(r['target_token_ids'])&set(rows[split][(i+17)%128]['target_token_ids']))for i,r in enumerate(rows[split]))
        sets[split]={'prefixes':sets[split],'global_majority_accuracy':baseline,'shifted_target_agreement':shifted/128,
                     'uniform_candidate_chance':sum(len(r['target_token_ids'])/len(r['candidate_token_ids'])for r in rows[split])/128}
    assert not sets['dev']['prefixes']&sets['confirmation']['prefixes']
    receipt={'passed':True,'rows':256,'trusted_candidate_executions':checks,'correct_continuations_verified':good,
             'no_model_loaded':True,'splits':{s:{k:v for k,v in d.items()if k!='prefixes'}for s,d in sets.items()},
             'all_targets_complete_single_tokens':True,'proof_sha256':sha(HERE/'proof.jsonl'),'verifier_sha256':sha(Path(__file__))}
    (HERE/'VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');print(json.dumps(receipt))
if __name__=='__main__':main()
