import os
"""Measured greedy/sampling/public-execution repair search with hidden scoring last."""
from pathlib import Path
from contextlib import nullcontext
import argparse,ast,hashlib,json,os,sys,tempfile,time

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['ORRERY_RUN_DIR'])
REPO=Path(os.environ.get('ORRERY_SOURCE_ROOT',str(Path(__file__).resolve().parents[3])))
sys.path.insert(0,str(REPO))
from orrery.tool_protocol import TOOL_SYSTEM,parse_action,wire,observation_content
from orrery.workspace_tools import WorkspaceTools

def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def put(p,j):p.write_text(json.dumps(j,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def judge_open():
 sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
 from orrery.wasm_python_eval import WasmPythonJudge
 return WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
def visible_runner(case,judge):
 def run(root):
  result=judge.check((root/case['path']).read_text(encoding='utf8'),case['tests'])
  return {'returncode':0 if result['passed']else 1,'stdout':result.get('output','')[-800:] or ('PASS public assertion' if result['passed']else 'FAIL public assertion'),'stderr':''}
 return run
def make_workspace(case,path):
 f=path/case['path'];f.parent.mkdir(parents=True,exist_ok=True);f.write_text(case['source'],encoding='utf8',newline='\n');return f
def prepare():
 public=read(HERE/'public.json');private={x['id']:x for x in read(HERE/'private.json')};j=judge_open();out=[];proof=[]
 try:
  with tempfile.TemporaryDirectory(dir=HERE)as t:
   for c in public:
    f=make_workspace(c,Path(t)/c['id'])
    tests=c['tests'];ref=private[c['id']]['reference'];hidden=private[c['id']]['hidden']
    bad=j.check(c['source'],tests);good=j.check(ref,tests+hidden)
    assert not bad['passed'] and good['passed']
    fn=ast.parse(ref).body[0];expr=ast.parse(tests[0]).body[0].test.comparators[0]
    cheat=ast.unparse(ast.fix_missing_locations(ast.Module(body=[ast.FunctionDef(name=fn.name,args=fn.args,body=[ast.Return(value=expr)],decorator_list=[])],type_ignores=[])))+'\n'
    assert j.check(cheat,tests)['passed'] and not j.check(cheat,hidden)['passed']
    tool=WorkspaceTools(f.parents[1],allowed_files=[c['path']],test_runner=visible_runner(c,j))
    rd={'tool':'read','args':{'path':c['path']}};tr={'tool':'tests','args':{}}
    ro=tool.run(rd);to=tool.run(tr)
    assert ro['ok'] and to['returncode']==1
    messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':c['request']},
       {'role':'assistant','content':wire(rd)},{'role':'tool','content':observation_content(ro)},
       {'role':'assistant','content':wire(tr)},{'role':'tool','content':observation_content(to)}]
    out.append({**c,'messages':messages})
    proof.append({'id':c['id'],'bad_public_failed':True,'reference_all_passed':True,'public_overfit_failed_hidden':True,'messages_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest()})
 finally:j.close()
 put(HERE/'prepared-public.json',out)
 put(HERE/'verification.json',{'tasks':len(out),'proof':proof,'public_sha256':sha(HERE/'public.json'),'private_sha256':sha(HERE/'private.json')})
 print('VERIFIED',len(out),'broken/ref/brittle + actual read/test',flush=True)

def generate(args):
 os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 import torch
 from transformers import PreTrainedTokenizerFast
 from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
 from orrery.train_lm import place_model_on_device
 from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
 torch.set_num_threads(1)
 protocol=read(HERE/'protocol.json')
 rows=read(HERE/'prepared-public.json');assert sha(HERE/'public.json')==protocol['public_sha256']
 out=args.out;out.mkdir(exist_ok=False)
 model=OrreryForCausalLM.from_pretrained(args.model,local_files_only=True).eval()
 tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
 device=torch.device(args.device);place_model_on_device(model,device,'cpu' if model.config.use_engram else 'off');model.tie_weights();set_attention_backend(model,'cudnn' if args.device=='cuda'else'auto')
 start=time.monotonic();records=[];cuda=args.device=='cuda'
 eos=[tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')]
 def context():return torch.autocast('cuda',dtype=torch.bfloat16)if cuda else nullcontext()
 def sample(ids,n,temperature,seed):
  torch.manual_seed(seed)
  if cuda:torch.cuda.manual_seed_all(seed)
  input_ids=torch.tensor([ids]*n,dtype=torch.long,device=device)
  mask=torch.ones_like(input_ids);beg=time.perf_counter()
  opts={'max_new_tokens':160,'do_sample':temperature>0,'eos_token_id':eos,'pad_token_id':tok.pad_token_id,'use_cache':True}
  if temperature:opts.update(temperature=temperature,top_p=.95)
  with torch.inference_mode(),context():output=model.generate(input_ids=input_ids,attention_mask=mask,**opts)
  if cuda:torch.cuda.synchronize()
  elapsed=time.perf_counter()-beg;tails=[]
  for seq in output[:,len(ids):].cpu().tolist():
   end=next((i+1 for i,k in enumerate(seq)if k in eos),len(seq));seq=seq[:end]
   tails.append({'text':tok.decode(seq,skip_special_tokens=True).strip(),'token_ids':seq,'tokens':len(seq)})
  return tails,elapsed
 for index,c in enumerate(rows):
  ids=conversation_token_ids(tok,c['messages'],True);assert len(ids)+160<=2048
  a,tg=sample(ids,1,0.,50291+index*7);b,ts=sample(ids,5,.8,90291+index*7)
  candidates=a+b;beg=time.perf_counter()
  # Rank candidates by raw original-model likelihood, identical scoring for greedy and sampled.
  for candidate in candidates:
   tail=candidate['token_ids'];tokens=ids+tail
   with torch.inference_mode(),context():
    z=model(torch.tensor([tokens],device=device),use_cache=False).logits[0,len(ids)-1:-1].float()
    ll=z.log_softmax(-1).gather(-1,torch.tensor(tail,device=device).unsqueeze(-1)).mean()
   candidate['mean_log_likelihood']=float(ll.cpu())
  if cuda:torch.cuda.synchronize()
  rec={'id':c['id'],'family':c['family'],'prompt_tokens':len(ids),'prompt_token_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
       'candidates':candidates,'greedy_seconds':tg,'samples_batch_seconds':ts,'likelihood_seconds':time.perf_counter()-beg}
  records.append(rec)
  with(out/'candidates.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
  print('GENERATED',index+1,len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
  if time.monotonic()-start>470:raise TimeoutError('Generation 8-minute cap')
 put(out/'generation.json',{'complete':True,'tasks':len(records),'seconds':time.monotonic()-start,'model':str(args.model.resolve()),
     'protocol_sha256':sha(HERE/'protocol.json'),'prepared_public_sha256':sha(HERE/'prepared-public.json'),'candidates_sha256':sha(out/'candidates.jsonl'),
     'seed':50291,'sampling_seed':90291,'max_new_tokens':160,'samples':5,'temperature':.8,'top_p':.95,'torch':torch.__version__,
     'peak_allocated_bytes':torch.cuda.max_memory_allocated()if cuda else None})

def apply(case,text,judge,root):
 f=make_workspace(case,root);record={'valid':False,'changed':False,'public_passed':False,'source':case['source']}
 try:action=parse_action(text);record['valid']=True
 except ValueError as exc:record['error']=str(exc);return record
 if action['tool']!='edit':record['error']='not an edit';return record
 tools=WorkspaceTools(root,allowed_files=[case['path']],test_runner=visible_runner(case,judge));receipt=tools.run(action)
 source=f.read_text(encoding='utf8');record.update(receipt=receipt,source=source,changed=source!=case['source'])
 if receipt['ok']and record['changed']:record['public_passed']=judge.check(source,case['tests'])['passed']
 return record
def select(args):
 out=args.out;generation=read(out/'generation.json');assert generation['candidates_sha256']==sha(out/'candidates.jsonl')
 public={c['id']:c for c in read(HERE/'prepared-public.json')};rows=[json.loads(l)for l in(out/'candidates.jsonl').read_text().splitlines()]
 judge=judge_open();results=[]
 try:
  with tempfile.TemporaryDirectory(dir=out)as scratch:
   for row in rows:
    c=public[row['id']];assess=[apply(c,x['text'],judge,Path(scratch)/(row['id']+'-'+str(i)))for i,x in enumerate(row['candidates'])]
    passing=[i for i,a in enumerate(assess)if a['public_passed']]
    likelihood=max(range(6),key=lambda i:row['candidates'][i]['mean_log_likelihood'])
    selected=passing[0]if passing else likelihood
    results.append({'id':row['id'],'family':row['family'],'candidates':assess,
       'selected':{'greedy':0,'sample_first':1,'likelihood_best_of_six':likelihood,'execution_first_public_pass':selected},
       'adaptive_generated_candidates':passing[0]+1 if passing else 6,
       'adaptive_generated_tokens':sum(x['tokens']for x in row['candidates'][:passing[0]+1 if passing else 6]),
       'full_generated_tokens':sum(x['tokens']for x in row['candidates']),'public_pass_count':len(passing)})
 finally:judge.close()
 put(out/'selection.json',{'complete':True,'generated_sha256':sha(out/'generation.json'),'results':results,
       'hidden_assertions_used_for_selection':False,'selection_rule':'first public pass, fallback highest original-model mean token likelihood'})
 print('SELECTION_FROZEN',len(results),flush=True)
def grade(args):
 out=args.out;selection=read(out/'selection.json');private={c['id']:c for c in read(HERE/'private.json')}
 protocol=read(HERE/'protocol.json');assert sha(HERE/'private.json')==protocol['private_sha256']
 judge=judge_open();final=[]
 try:
  for row in selection['results']:
   hidden=[judge.check(x['source'],private[row['id']]['hidden'])['passed']if x['changed']else False for x in row['candidates']]
   final.append({**row,'hidden':hidden,'method_passes':{k:hidden[i]for k,i in row['selected'].items()},'oracle_any_hidden_pass':any(hidden),
       'public_false_accepts':sum(c['public_passed']and not h for c,h in zip(row['candidates'],hidden))})
 finally:judge.close()
 methods=list(final[0]['method_passes'])
 summary={'complete':True,'tasks':len(final),'families':len({x['family']for x in final}),'methods':{k:sum(x['method_passes'][k]for x in final)for k in methods},
     'oracle_any_hidden_pass':sum(x['oracle_any_hidden_pass']for x in final),
     'public_false_accept_candidates':sum(x['public_false_accepts']for x in final),'adaptive_candidates':sum(x['adaptive_generated_candidates']for x in final),
     'fixed_candidates':len(final)*6,'adaptive_tokens':sum(x['adaptive_generated_tokens']for x in final),'fixed_tokens':sum(x['full_generated_tokens']for x in final),
     'generation':read(out/'generation.json'),'selection_sha256':sha(out/'selection.json'),'protocol_sha256':sha(HERE/'protocol.json'),
     'tasks_with_any_public_pass':sum(x['public_pass_count']>0 for x in final),'results':final,
     'scope':'Fresh authored conditional repair benchmark with teacher read/failing public test history. Family variants share algorithms. Hidden tests were scored only after selections were frozen. Sampling+likelihood is existing work; this measures the particular frozen Orrery checkpoint.'}
 put(out/'summary.json',summary)
 print(json.dumps({k:v for k,v in summary.items()if k not in('results','generation')}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','generate','select','grade']);p.add_argument('--out',type=Path,default=HERE/'run');p.add_argument('--model',type=Path,default=Path(read(HERE/'protocol.json')['model']));p.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=p.parse_args()
 globals()[args.mode](args)if args.mode!='prepare'else prepare()
