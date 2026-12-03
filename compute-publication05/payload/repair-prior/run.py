import os
"""Zero-model, public-test-guided discrete edit control."""
import ast,copy,hashlib,json,random,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
OUT=H/'strict-run-r2'
ROOT=Path(os.environ['ORRERY_RUN_DIR'])
sys.path.insert(0,os.environ.get('ORRERY_SOURCE_ROOT',str(Path(__file__).resolve().parents[3])));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge
OPS={ast.Compare:[ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE],
     ast.BinOp:[ast.Add,ast.Sub,ast.Mult,ast.FloorDiv,ast.Mod,ast.Div],
     ast.AugAssign:[ast.Add,ast.Sub,ast.Mult,ast.FloorDiv,ast.Mod],
     ast.BoolOp:[ast.And,ast.Or]}
def read(p):return json.loads(p.read_text(encoding='utf8'))
def put(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate(source):
 tree=ast.parse(source);sites=[]
 # Breadth-first AST order and fixed alternatives; round robin distributes the six slots.
 for i,node in enumerate(ast.walk(tree)):
  kind=type(node)
  if kind not in OPS:continue
  fields=list(enumerate(node.ops))if kind is ast.Compare else[(None,node.op)]
  for slot,op in fields:
   alternatives=[]
   for cls in OPS[kind]:
    if type(op)is cls:continue
    target=copy.deepcopy(tree);n=list(ast.walk(target))[i]
    if slot is None:n.op=cls()
    else:n.ops[slot]=cls()
    code=ast.unparse(ast.fix_missing_locations(target))+'\n'
    if ast.dump(ast.parse(code),include_attributes=False)!=ast.dump(tree,include_attributes=False):alternatives.append(code)
   sites.append(alternatives)
 result=[]
 for depth in range(max(map(len,sites),default=0)):
  for alt in sites:
   if depth<len(alt)and alt[depth]not in result:result.append(alt[depth])
 return result[:6]
def suites():
 pub=read(H/'fresh-public.json')
 prior=[{'id':x['id'],'family':x['family'],'source':x['source'],'request':x['request'],'public':x['tests']}for x in read(H.parent/'search/public.json')]
 return {'fresh':pub,'reused':prior}
def secret(name):
 file=H/'fresh-private.json'if name=='fresh'else H.parent/'search/private.json'
 return {x['id']:x for x in read(file)}
def main():
 OUT.mkdir(exist_ok=False)
 protocol=read(H/'protocol.json')
 for name,d in protocol['hashes'].items():assert sha(H/name)==d
 judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
 start=time.perf_counter();groups={};public_calls=hidden_calls=0;qa=[]
 try:
  for group,cases in suites().items():
   rows=[];begin=time.perf_counter()
   # Before selection, the program reads and runs public assertions only.
   for case in cases:
    assert not judge.check(case['source'],case['public'])['passed']
   for case in cases:
    edits=generate(case['source'])
    assert len(edits)==len(set(edits))and all(ast.dump(ast.parse(c))!=ast.dump(ast.parse(case['source']))for c in edits)
    codes=edits or[case['source']]
    pub=[]
    for code in codes:pub.append(judge.check(code,case['public'])['passed']);public_calls+=1
    first=next((i for i,x in enumerate(pub)if x),0)
    key=50711+int(hashlib.sha256(case['id'].encode()).hexdigest()[:8],16)
    rnd=random.Random(key).randrange(len(codes))
    rows.append({'id':case['id'],'family':case['family'],'candidates':codes,'mutation_candidates':len(edits),'public':pub,
      'selected':{'fixed_first':0,'random_one':rnd,'execution_first_public_pass':first},
      'adaptive_public_calls':next((i+1 for i,x in enumerate(pub)if x),len(pub))})
   # Freeze selections before this phase reads hidden assertions for scoring.
   selected={'group':group,'results':rows,'public_seconds':time.perf_counter()-begin,'model_calls':0,'hidden_used_for_selection':False}
   put(OUT/(group+'-selection.json'),selected)
   check=read(OUT/(group+'-selection.json'));assert check['results']==rows
   begin_hidden=time.perf_counter();private=secret(group)
   for case in cases:
    ref=private[case['id']]['reference'];hidden=private[case['id']]['hidden']
    assert judge.check(ref,case['public']+hidden)['passed']
    qa.append({'group':group,'id':case['id'],'bad_failed_public':True,'reference_passed_all':True})
   for row in rows:
    row['hidden']=[judge.check(code,private[row['id']]['hidden'])['passed']for code in row['candidates']];hidden_calls+=len(row['candidates'])
    row['all_tests']=[a and b for a,b in zip(row['public'],row['hidden'])]
    row['method_passes']={k:row['all_tests'][i]for k,i in row['selected'].items()}
    row['oracle']=any(row['all_tests'])
   groups[group]={'tasks':len(cases),'families':len({c['family']for c in cases}),'methods':{m:sum(r['method_passes'][m]for r in rows)for m in rows[0]['method_passes']},
       'oracle':sum(r['oracle']for r in rows),'candidates':sum(len(r['candidates'])for r in rows),'adaptive_public_calls':sum(r['adaptive_public_calls']for r in rows),
       'public_seconds':selected['public_seconds'],'hidden_seconds':time.perf_counter()-begin_hidden,
       'public_false_accept_candidates':sum(a and not b for r in rows for a,b in zip(r['public'],r['hidden'])),'results':rows,
       'selection_sha256':sha(OUT/(group+'-selection.json'))}
 finally:judge.close()
 summary={'complete':True,'model_calls':0,'seconds':time.perf_counter()-start,'groups':groups,'public_calls':public_calls,'hidden_calls':hidden_calls,
          'protocol_sha256':sha(H/'protocol.json'),'source_sha256':sha(Path(__file__)),'QA':qa}
 put(OUT/'results.json',summary)
 print(json.dumps({k:{m:v for m,v in g.items()if m!='results'}for k,g in groups.items()}))
if __name__=='__main__':main()
