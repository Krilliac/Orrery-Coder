"""Original, family-disjoint tool trajectories with real native WASI observations."""
from pathlib import Path
from collections import Counter
import hashlib,json,os,random,sys,tempfile,time

import argparse
_args = argparse.ArgumentParser(description=__doc__)
_args.add_argument('--repo',type=Path,default=Path.cwd(),help='Checkout containing orrery/')
_args.add_argument('--assets',type=Path,required=True,help='Local eval assets containing wasm/runtime')
_args.add_argument('--tokenizer',type=Path,required=True,help='Original native 32768-token tokenizer directory')
_args.add_argument('--out',type=Path,required=True,help='Fresh working output directory')
_cfg = _args.parse_args()
ROOT=_cfg.out.resolve()
ROOT.mkdir(parents=True,exist_ok=True)
REPO=_cfg.repo.resolve()
ASSETS=_cfg.assets.resolve()
TOKENIZER=_cfg.tokenizer.resolve()
sys.path.insert(0,str(REPO))
sys.path.append(str(ASSETS/'wasm/runtime-env/Lib/site-packages'))
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')

def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(x):return sha(canonical(x).encode())
def write(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def fixture(family,n):
    """Each branch specifies a small original API, defect and independent expected examples."""
    k=2+n%5; f=f'calculate_{n+11}'; r=random.Random(4000+n)
    if family=='positive_total':
        args='items'; good='sum(x for x in items if x > 0)'; bad='sum(items)'
        requirement='Return the sum of positive numbers, excluding zero and negative values.'
        cases=[([[-k,0,k,k+1]],2*k+1),([[-2,-1]],0),([[]],0),([[k]],k)]
    elif family=='batch_count':
        args='count, capacity'; good='(count + capacity - 1) // capacity'; bad='count // capacity'
        requirement='Return how many batches hold count items; capacity is a positive integer. Count zero needs zero batches.'
        cases=[([k+1,k],2),([0,k],0),([k,k],1),([2*k+1,k],3)]
    elif family=='fallback_value':
        args='record, key, fallback'; good='record.get(key, fallback)'; bad='record.get(key) or fallback'
        requirement='Use fallback only for a missing key. Preserve present zero, false and empty-string values.'
        cases=[([{'n':0},'n',k],0),([{},'n',k],k),([{'n':False},'n',True],False),([{'n':''},'n','x'],'')]
    elif family=='stable_unique':
        args='items'; good='list(dict.fromkeys(items))'; bad='sorted(set(items))'
        requirement='Remove repeated values while preserving the order of their first appearance.'
        cases=[([[k+1,k,k+1,0,k]],[k+1,k,0]),([[]],[]),([[3,3,2,3]],[3,2])]
    elif family=='rotate_right':
        args='items, distance'; good='items[-(distance % len(items)):] + items[:-(distance % len(items))] if items and distance % len(items) else list(items)'; bad='items[distance:] + items[:distance]'
        requirement='Rotate right by distance positions, wrapping at the list length. Negative distances rotate left; empty input stays empty.'
        cases=[([[1,2,3,4],1],[4,1,2,3]),([[1,2,3],-1],[2,3,1]),([[],k],[]),([[1,2,3],3],[1,2,3])]
    elif family=='pairwise_sum':
        args='items'; good='[items[i] + items[i+1] for i in range(len(items)-1)]'; bad='[items[i] + items[i+1] for i in range(len(items)-2)]'
        requirement='Return sums of every adjacent pair, including the last pair. Lengths below two yield an empty list.'
        cases=[([[k,2,4]],[k+2,6]),([[k,1]],[k+1]),([[k]],[]),([[]],[])]
    elif family=='word_frequencies':
        args='text'; good="{word: text.lower().split().count(word) for word in text.lower().split()}"; bad="{word: text.split().count(word) for word in text.split()}"
        requirement='Count whitespace-separated words case-insensitively. Return lowercase dictionary keys.'
        cases=[(['Oak oak OAK pine'],{'oak':3,'pine':1}),([''],{}),([' A   a b '],{'a':2,'b':1})]
    elif family=='keep_suffix':
        args='text, width'; good="text[-width:] if width > 0 else ''"; bad='text[-width:]'
        requirement='Return the final width characters. Nonpositive width returns an empty string.'
        cases=[(['abcdef',2],'ef'),(['abc',0],''),(['abc',-1],''),(['ab',k+3],'ab')]
    elif family=='digit_sum':
        args='number'; good='sum(int(c) for c in str(abs(number)))'; bad='sum(int(c) for c in str(number))'
        requirement='Return the sum of decimal digits of an integer, ignoring its sign.'
        cases=[([-121-k],sum(map(int,str(121+k)))),([0],0),([k*101],2*k)]
    elif family=='overlap_interval':
        args='left_start, left_end, right_start, right_end'; good='max(0, min(left_end, right_end) - max(left_start, right_start))'; bad='min(left_end, right_end) - max(left_start, right_start)'
        requirement='Return the nonnegative length of overlap between two ordered numeric intervals. Touching and disjoint intervals have length zero.'
        cases=[([0,k,k+2,k+5],0),([0,5,2,8],3),([1,2,2,4],0),([-5,-1,-3,0],2)]
    elif family=='interleave':
        args='left, right'; good='[x for pair in zip(left, right) for x in pair] + left[min(len(left), len(right)):] + right[min(len(left), len(right)):]'; bad='[x for pair in zip(left, right) for x in pair]'
        requirement='Alternate values from left and right, starting with left. Append any remaining values after one list ends.'
        cases=[([[1,2,3],[4]],[1,4,2,3]),([[],[k,k+1]],[k,k+1]),([[1],[2,3,4]],[1,2,3,4])]
    elif family=='running_sum':
        args='items'; good='[sum(items[:i+1]) for i in range(len(items))]'; bad='[sum(items[:i]) for i in range(len(items))]'
        requirement='Return inclusive running totals, so each output includes the current input.'
        cases=[([[k,2,-1]],[k,k+2,k+1]),([[]],[]),([[-2,5]],[-2,3])]
    elif family=='weighted_checksum':
        args='items'; good='sum((i + 1) * value for i, value in enumerate(items))'; bad='sum(i * value for i, value in enumerate(items))'
        requirement='Return a weighted checksum with one-based position weights: first value times one, second times two, and so on.'
        cases=[([[k,2,3]],k+13),([[]],0),([[-2,5]],8)]
    elif family=='run_lengths':
        args='groups'; good="''.join(str(value) * count for value, count in groups)"; bad="''.join(str(value) for value, count in groups)"
        requirement='Expand (value, count) pairs in order by repeating each value count times. Count zero contributes no characters.'
        cases=[([[['a',k],['b',0],['c',2]]],'a'*k+'cc'),([[]],''),([[['x',0]]],'')]
    elif family=='transpose':
        args='rows'; good='[list(col) for col in zip(*rows)]'; bad='[list(row) for row in rows]'
        requirement='Transpose a rectangular matrix into lists of columns. Empty input returns an empty list.'
        cases=[([[[k,2],[3,4],[5,6]]],[[k,3,5],[2,4,6]]),([[]],[]),([[[1,2,3]]],[[1],[2],[3]])]
    else:raise ValueError(family)
    package=f'pkg_{n%7}'; target=f'{package}/logic_{n%5}.py' if n%2 else f'src_{n%4}/service_{n%3}.py'
    entry=target; reference=f'def {f}({args}):\n    return {good}\n'; mutant=f'def {f}({args}):\n    return {bad}\n'
    files={target:mutant}
    if n%2:
        entry=f'{package}/api.py';files[entry]=f'from .logic_{n%5} import {f}\n'
    tests=[f'assert {f}('+', '.join(repr(x) for x in vals)+') == '+repr(expected) for vals,expected in cases]
    files['tests/cases.json']=json.dumps(tests,ensure_ascii=False)+'\n'
    return dict(family=family,n=n,entry=entry,target=target,files=files,tests=tests,reference=reference,old=f'    return {bad}\n',new=f'    return {good}\n',
                request=f'{requirement}\nRepair {f} in {target}. Entry module: {entry}. Use the checks in tests/cases.json, inspect the source, and verify the correction.')

def build():
    from orrery.workspace_tools import WorkspaceTools
    from orrery.coder_workspace_session import workspace_test_runner
    from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content,parse_action
    from orrery.tool_agent import open_judge
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation
    from transformers import PreTrainedTokenizerFast
    families=['positive_total','batch_count','fallback_value','stable_unique','rotate_right','pairwise_sum','word_frequencies','keep_suffix','digit_sum','overlap_interval','interleave','running_sum','weighted_checksum','run_lengths','transpose']
    dev=set(families[-3:]); started=time.monotonic();outcomes=[];counts=Counter();rows={'train':[],'dev':[]};file_path=ROOT/'outcomes.jsonl'
    if file_path.exists():raise FileExistsError('Use a fresh output directory')
    tokenizer=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True),tool_mode=True)
    judge=open_judge(ASSETS)
    try:
      for family in families:
       for n in range(10):
        if time.monotonic()-started>660:raise TimeoutError('Twelve-minute curriculum ceiling')
        item=fixture(family,n);group=digest({'family':family,'generator':'round04-original-v1'});identifier=f'{family}-{n:02d}';split='dev' if family in dev else 'train'
        with tempfile.TemporaryDirectory(prefix='workspace-',dir=ROOT) as td:
          root=Path(td)
          for name,txt in item['files'].items():
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(txt,encoding='utf8',newline='\n')
          actual_checks=[]; native=workspace_test_runner(item['entry'],item['tests'],list(item['files']),judge)
          def runner(where):
            result=native(where);actual_checks.append({'sources_sha256':digest({p:(where/p).read_text(encoding='utf8') for p in item['files']}),'result':result});return result
          tools=WorkspaceTools(root,allowed_files=item['files'],test_runner=runner)
          messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':item['request']}]
          actions=[]
          if n%3==0:actions.append({'tool':'shell','args':{'dialect':'powershell','argv':['Get-ChildItem',str(Path(item['target']).parent).replace('\\','/')]}})
          actions += [{'tool':'read','args':{'path':item['target']}},{'tool':'read','args':{'path':'tests/cases.json'}},{'tool':'tests','args':{}}]
          if n%5==0:
            actions.extend([{'tool':'edit','args':{'path':item['target'],'old':item['old'].rstrip()+' # stale\n','new':item['new']}},{'tool':'read','args':{'path':item['target']}}])
          actions += [{'tool':'edit','args':{'path':item['target'],'old':item['old'],'new':item['new']}},{'tool':'tests','args':{}},{'tool':'final','args':{'answer':'Corrected the implementation and the supplied CPython WASI checks pass.','confidence':'high','status':'complete'}}]
          events=[];samples=[]
          for step,action in enumerate(actions):
            answer=wire(action);parse_action(answer)
            # Preserve actual complete action/observation pairs, trim only oldest inspection pairs when needed.
            context=list(messages);dropped=0
            while True:
              encoded=encode_conversation(tokenizer,context,answer,2048,tool_mode=True)
              if encoded is not None:break
              if len(context)<6:raise ValueError('A target cannot fit with its task')
              context=context[:2]+context[4:];dropped+=1
            sample={'messages':context,'response':answer,'source':{'kind':'original-executed-workspace-round04','scenario':identifier,'family':family,'group_id':group,'split':split,'step':step,'fixture_sha256':digest(item['files']),'validator':'native-workspace-tools-cpython-wasi','teacher':'mechanistic reference generator','license':'original generator output','not_model_performance':True},'context_tokens_with_target':len(encoded['input_ids']),'dropped_complete_pairs':dropped}
            samples.append(sample);messages.append({'role':'assistant','content':answer})
            event={'step':step,'action':action}
            if action['tool']!='final':
              result=tools.run(action);event['observation']=result;messages.append({'role':'tool','content':observation_content(result)})
              if action['tool']=='edit':
                expect=not action['args']['old'].endswith('# stale\n')
                assert bool(result['ok'])==expect,(identifier,action,repr((root/item['target']).read_text(encoding='utf8')),result)
              elif action['tool']!='tests':assert result['ok'],(identifier,result)
            events.append(event)
          codes=[c['result']['returncode'] for c in actual_checks]
          assert codes==[1,0],(identifier,codes,actual_checks)
          assert (root/item['target']).read_text(encoding='utf8')==item['reference']
          receipt={'scenario':identifier,'family':family,'split':split,'group_id':group,'fixture_files':item['files'],'reference':item['reference'],'entry':item['entry'],'tests':item['tests'],'events':events,'actual_wasi_checks':actual_checks,'test_returncodes':codes,'samples':len(samples),'multi_file':n%2==1,'literal_edit_recovery':n%5==0}
          receipt['outcome_sha256']=digest(receipt)
          for sample in samples:sample['source']['outcome_sha256']=receipt['outcome_sha256']
          rows[split].extend(samples);outcomes.append(receipt);counts.update(actions=len(actions),workspaces=1,wasi_checks=len(actual_checks),multi_file=int(n%2==1),literal_edit_recoveries=int(n%5==0))
          with file_path.open('a',encoding='utf8') as f:f.write(canonical(receipt)+'\n')
        if len(outcomes)%20==0:print('VERIFIED',len(outcomes),'workspaces',int(time.monotonic()-started),'seconds',flush=True)
      for split,records in rows.items():
        with(ROOT/(split+'.jsonl')).open('x',encoding='utf8')as f:
          for row in records:f.write(canonical(row)+'\n')
      groups={key:sorted({r['source']['group_id'] for r in val}) for key,val in rows.items()}
      assert set(groups['train']).isdisjoint(groups['dev'])
      manifest={'complete':True,'seed':'round04-original-v1','generator_sha256':sha(Path(__file__).read_bytes()),'native_system_sha256':sha(TOOL_SYSTEM.encode()),'counts':dict(counts),'splits':{k:{'records':len(v),'workspaces':sum(x['split']==k for x in outcomes),'families':sorted({x['source']['family'] for x in v}),'groups':groups[k],'sha256':sha((ROOT/(k+'.jsonl')).read_bytes())} for k,v in rows.items()},'outcomes_sha256':sha(file_path.read_bytes()),'family_disjoint':True,'all_bugs_failed_before_and_passed_after':True,'max_context_tokens':max(r['context_tokens_with_target'] for v in rows.values() for r in v),'max_context':2048,'judgement':judge.provenance(),'seconds':round(time.monotonic()-started,3),'data_origins':'Original mechanistic fixtures, no external source, no evaluation fixture access','model_quality_claim':False}
      write(ROOT/'manifest.json',manifest);print(json.dumps(manifest['counts']),flush=True)
    finally:judge.close()

if __name__=='__main__':build()
