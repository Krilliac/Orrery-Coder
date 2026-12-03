"""Fresh supervised, executable mutation repairs from approved local source TRAIN/DEV splits."""
from pathlib import Path
import argparse
import ast
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import sysconfig
import tempfile
import time

H=Path(__file__).resolve().parent
W=H.parents[1]
ROOT=Path(r'D:/CodexScratch/orrery-coder-20261201')
SOURCE=ROOT/'data/instruct-03'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
if not os.environ.get('PROCESSOR_ARCHITECTURE') and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools
from orrery.tool_protocol import TOOL_SYSTEM,parse_action,wire,observation_content

# The executed round04 recipe is reused as code, not as an executable data oracle.
RECIPE=W/'model-round04/mutations/build.py'
spec=importlib.util.spec_from_file_location('round04_mutation_recipe',RECIPE)
recipe=importlib.util.module_from_spec(spec);spec.loader.exec_module(recipe)

EXCLUSIONS=[
 'ceil_integer_division','fahrenheit_to_celsius','unsigned_popcount','ascii_caesar_shift','decode_rle_pairs',
 'transpose_rectangular','balanced_round_brackets','lower_bound_index','subtract_multiset','round_robin_deal',
 'fixed_width_binary','right_pad_text','percent_decode_ascii','roman_numeral_parse','cartesian_product_pairs',
 'chunks_with_tail','ascii_identifier_check','reverse_word_order','triangle_validity','rectangle_overlap_area',
 'sieve_primes','format_hms_duration','invert_injective_mapping','integer_square_root','middle_character',
 'scalar_absolute_value','reverse_tuple','concatenate_with_separator','strip_ascii_spaces','rectangle_perimeter',
 'list_prepend_copy','boolean_implication','decimal_add_digit_lists','remove_at_position','arithmetic_progression_sum',
 'postfix_integer_eval','flood_fill_size','determinant_2x2','utf8_byte_count','nested_list_depth',
 'gregorian_leap','overlap_occurrences','weighted_average','root_mean_square','horner_polynomial','sparse_dot_product',
 'row_major_index','graph_indegrees','final_extension','exact_suffix_removal','exponential_smoothing','full_sliding_windows',
 'independent_any_probability','rectangular_trace','squared_point_distance','odd_boolean_parity','set_jaccard',
 'interleave_remainders','numeric_record_order','many_integer_gcd','levenshtein_distance','inclusive_linear_samples',
 'binomial_choose','html_text_escaping','manhattan_distance','hex_encoding',
]
# Positive source/domain selection is inherited from the audited parent. These
# conservative public metadata screens reserve semantically close current holdouts.
DOMAIN_BLOCK=re.compile(
 r'ceil|fahrenheit|celsius|kelvin|temperature|popcount|hamming.?weight|count.{0,15}(?:bits|ones)|'
 r'caesar|cipher|run.?length|\brle\b|transpose|transposition|balanced|bracket|parenthes|lower.?bound|binary.?search|bisect|'
 r'multiset|round.?robin|binary.{0,15}(?:represent|convert|format)|(?:represent|convert|format).{0,15}binary|'
 r'\bljust\b|pad.{0,20}(?:right|text|string)|percent.?decod|url.?decod|unquote|roman|cartesian|chunk|'
 r'identifier|variable.?name|revers.{0,12}words?|words?.{0,12}revers|triangle|rectang|prime|sieve|'
 r'duration|hours?.{0,15}minutes?|injectiv|invert.{0,15}(?:dict|map)|inverse.{0,15}(?:dict|map)|\bsqrt\b|isqrt|square.?root|'
 r'middle.{0,15}char|absolute|\babs\s*\(|revers.{0,15}tuple|concatenat|separator|\bjoin\b|'
 r'strip|trim|prepend|implication|implies|leap|gregorian|overlap.{0,15}(?:substr|occurr)|'
 r'weighted.{0,15}(?:mean|averag)|root.?mean|\brms\b|polynomial|horner|sparse|dot.?product|row.?major|'
 r'in.?degrees?|file.?extension|suffix.{0,15}(?:remov|strip)|(?:remov|strip).{0,15}suffix|exponential.{0,15}(?:smooth|averag)|'
 r'sliding|probabilit|matrix.?trace|diagonal.?sum|euclidean|distance|boolean.?parity|jaccard|interleav|'
 r'\bgcd\b|greatest.?common.?divisor|levenshtein|edit.?distance|linspace|linear.?sampl|binomial|choose.{0,5}\bk\b|'
 r'html|hexadec|manhattan|add.{0,15}digit.{0,15}lists?|remove.{0,15}(?:index|position)|arithmetic.?progress|'
 r'postfix|reverse.?polish|flood.?fill|determinant|utf.?8|\bdepth\b|_depth|nest.{0,15}(?:depth|level)|fixed.?width|\bzfill\b|\bbin\s*\(|'
 r'exploit|vulnerab|malware|hack|weapon|credential|password|encrypt|decrypt|socket|subprocess|command.?exec',re.I)


def sha(value):
    if isinstance(value,Path):
        with value.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
    return hashlib.sha256(value.encode('utf8')if isinstance(value,str)else value).hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')


def records(path):
    with path.open(encoding='utf8')as source:
        for line in source:
            if line.strip():yield json.loads(line),sha(line)


def source_identity(source):
    if isinstance(source,dict):
        for key in ('row_id','scenario','episode_id','fixture_sha256','group_id'):
            if source.get(key):return str(source[key])
        if isinstance(source.get('upstream'),dict):return source_identity(source['upstream'])
    return sha(json.dumps(source,sort_keys=True))


def compact(code, max_chars, safe_imports=False):
    tree=ast.parse(code)
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef)]
    if len(functions)!=1:return None
    if any(not isinstance(node,(ast.FunctionDef,ast.Import,ast.ImportFrom))for node in tree.body):return None
    imports={'math','collections','itertools','functools','heapq','statistics','string','decimal','fractions'}
    for node in tree.body:
        if isinstance(node,ast.Import)and (not safe_imports or any(name.name not in imports for name in node.names)):return None
        if isinstance(node,ast.ImportFrom)and (not safe_imports or node.module not in imports or node.level or any(name.name=='*'or name.name.startswith('_')for name in node.names)):return None
    fn=functions[0]
    if fn.decorator_list or fn.args.defaults or fn.args.kw_defaults:return None
    if fn.body and isinstance(fn.body[0],ast.Expr)and isinstance(fn.body[0].value,ast.Constant)and isinstance(fn.body[0].value.value,str):fn.body.pop(0)
    for node in ast.walk(tree):
        if isinstance(node,(ast.ClassDef,ast.AsyncFunctionDef,ast.Global,ast.Nonlocal,ast.With,ast.Try,ast.Raise,ast.Lambda)):return None
        if isinstance(node,ast.Name)and (node.id.startswith('__')or node.id in {'exec','eval','open','compile','globals','locals','input','getattr','setattr','__import__'}):return None
        if isinstance(node,ast.Attribute)and (node.attr.startswith('__')or node.attr in {'read','write','unlink','system','popen','spawn','remove','mkdir','rmdir','connect','send','recv'}):return None
        if isinstance(node,ast.FunctionDef):node.returns=None
        if isinstance(node,ast.arg):node.annotation=None
    result=ast.unparse(tree)+'\n'
    return result if len(result)<=max_chars and len(list(ast.walk(tree)))<=300 else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='v1');p.add_argument('--train-functions',type=int,default=1200)
    p.add_argument('--dev-functions',type=int,default=100);p.add_argument('--minutes',type=int,default=18)
    p.add_argument('--code-chars',type=int,default=760)
    p.add_argument('--safe-imports',action='store_true')
    p.add_argument('--prior',type=Path,help='Optional previous immutable slice; exclude every admitted function/episode')
    args=p.parse_args();out=H/args.tag;out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+args.minutes*60
    stats=Counter();rows={'train':[],'dev':[]};families={};proof=[];used_ids=set();seen_groups=set();identities=set()
    if args.prior:
        for name in ('train.jsonl','dev.jsonl'):
            for row,_ in records(args.prior/name):
                seen_groups.add(row['family']);used_ids.add(row['source_identity'])
    receipt_file=SOURCE/'receipts.jsonl'
    receipts={}
    for row,_ in records(receipt_file):
        r=row['receipt'];receipts[r['id']]=(row['sha256'],r)
    # No train-only example can enter DEV: each split derives only from its
    # matching pre-existing upstream split, and normalized AST families are disjoint.
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.5,fuel=3_000_000_000,memory_mib=192,output_bytes=1800)
    counts=Counter()
    def admit(row,split):
        identity=sha(json.dumps([row['messages'],row['response']],sort_keys=True))
        if identity in identities:return
        identities.add(identity);row['identity_sha256']=identity;rows[split].append(row)
    try:
        with tempfile.TemporaryDirectory(dir=out,prefix='work-')as temp:
            for split,target in (('dev',args.dev_functions),('train',args.train_functions)):
                for source_row,line_sha in records(SOURCE/(split+'.jsonl')):
                    if counts[split]>=target or time.monotonic()>=deadline:break
                    source=source_row['source'];stats[split+'/scanned']+=1
                    assert source['split']==split and source['repo']=='nvidia/OpenCodeInstruct' and source['host_verified']
                    if source['row_id'] in used_ids:stats['prior_source_identity']+=1;continue
                    if DOMAIN_BLOCK.search(source_row['prompt']+'\n'+source_row['response']):stats['reserved_domain']+=1;continue
                    teacher=compact(source_row['response'],args.code_chars,args.safe_imports)
                    if teacher is None:stats['not_compact_standalone']+=1;continue
                    family=recipe.group(teacher)
                    if family in seen_groups:stats['duplicate_ast_family']+=1;continue
                    receipt_sha,receipt=receipts[source['row_id']]
                    assert receipt_sha==source['receipt_sha256'] and receipt['split']==split
                    tests=list(dict.fromkeys(t.strip()for t in receipt['tests']))
                    short=[t for t in tests if t.startswith('assert ')and '\n'not in t and len(t)<=180]
                    if len(short)<2:stats['tests_not_compact']+=1;continue
                    original=judge.check(teacher,tests)
                    if original['status']!='passed':stats['teacher_recheck_failed']+=1;continue
                    selected=None
                    for mutant,old,fix,kind in recipe.variants(teacher):
                        # Public selection is a short genuine regression assertion.
                        for test in sorted(short,key=len)[:4]:
                            killed=judge.check(mutant,[test])
                            if killed['status']=='failed' and 'Traceback'in killed['output']:
                                selected=(mutant,old,fix,kind,test,killed);break
                        if selected:break
                    if selected is None:stats['no_killed_mutation']+=1;continue
                    mutant,old,fix,kind,failtest,killed=selected
                    if mutant.count(old)!=1 or mutant.replace(old,fix)!=teacher or old==fix:raise ValueError('Invalid literal repair')
                    visible=[failtest,next(t for t in short if t!=failtest)]
                    if len('\n'.join(visible))>320:stats['visible_too_long']+=1;continue
                    function=next(node.name for node in ast.parse(teacher).body if isinstance(node,ast.FunctionDef))
                    episode='repair07-'+sha(source['row_id']+family+kind)[:20]
                    location=Path(temp)/episode;location.mkdir();file=location/'solution.py';file.write_text(mutant,encoding='utf8',newline='\n')
                    calls=[]
                    def runner(root):
                        result=judge.check((root/'solution.py').read_text(encoding='utf8'),visible);calls.append(result)
                        return {'returncode':0 if result['passed']else 1,'stdout':('PASS visible assertions in CPython WASI.'if result['passed']else 'FAIL visible assertion: '+failtest+'\n'+result.get('output','')[-650:]),'stderr':''}
                    tools=WorkspaceTools(location,allowed_files=['solution.py'],test_runner=runner,max_output_bytes=1800)
                    prompt='Inspect and repair solution.py, using the complete function contract and visible regression checks. '+re.sub(r'\s+',' ',source_row['prompt'].split('Expected interface:')[0]).strip()[:500]+'\nVisible checks:\n'+'\n'.join(visible)
                    meta={'family':family,'semantic_name':function,'source_identity':source['row_id'],'origin':'fresh_verified_instruct03_mutation','source':source,'input_line_sha256':line_sha,'group_id':family,'variant':kind,'prior_round_source':False}
                    actions=[{'tool':'read','args':{'path':'solution.py'}},{'tool':'tests','args':{}},
                        {'tool':'edit','args':{'path':'solution.py','old':old,'new':fix}},{'tool':'tests','args':{}},
                        {'tool':'final','args':{'answer':'Corrected the faulty expression and verified the visible regression checks.','confidence':'high','status':'complete'}}]
                    messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':prompt}];episode_rows=[];events=[]
                    for stage,action in enumerate(actions):
                        answer=wire(action);assert parse_action(answer)==action
                        episode_rows.append({**meta,'id':episode+'/'+str(stage),'episode_id':episode,'stage':stage,'messages':copy.deepcopy(messages),'response':answer,'target_format':'tool','action':action['tool']})
                        messages.append({'role':'assistant','content':answer})
                        if action['tool']!='final':
                            observed=tools.run(action);events.append({'action':action,'observation':observed});messages.append({'role':'tool','content':observation_content(observed)})
                    assert file.read_text(encoding='utf8')==teacher and events[2]['observation']['ok']
                    assert len(calls)==2 and calls[0]['status']=='failed'and calls[1]['status']=='passed'
                    after=judge.check(file.read_text(encoding='utf8'),tests)
                    assert after['status']=='passed'
                    # Already-correct counterexample: same full function, passing real
                    # read/test receipts, and a FINAL response rather than another edit.
                    control='correct07-'+sha(source['row_id']+family)[:20]
                    control_messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':'Inspect solution.py against its contract. If it already passes the supplied checks, leave the file unchanged and report completion. '+re.sub(r'\s+',' ',source_row['prompt'].split('Expected interface:')[0]).strip()[:500]+'\nVisible checks:\n'+'\n'.join(visible)}]
                    for action in actions[:2]:
                        observation=tools.run(action);assert observation['ok']
                        control_messages.extend([{'role':'assistant','content':wire(action)},{'role':'tool','content':observation_content(observation)}])
                    final=wire({'tool':'final','args':{'answer':'The existing implementation passes the supplied checks; no source change is needed.','confidence':'high','status':'complete'}})
                    assert file.read_text(encoding='utf8')==teacher and calls[-1]['status']=='passed'
                    episode_rows.append({**meta,'origin':'fresh_verified_correct_final','variant':'already_correct','id':control+'/final','episode_id':control,'stage':2,'messages':control_messages,'response':final,'target_format':'tool','action':'final'})
                    for row in episode_rows:admit(row,split)
                    seen_groups.add(family);used_ids.add(source['row_id']);families[family]={'semantic_name':function,'split':split,'source_identity':source['row_id'],'kind':kind}
                    proof.append({'episode_id':episode,'family':family,'source_identity':source['row_id'],'source_split':split,'reference':teacher,'mutant':mutant,'tests':tests,'visible_tests':visible,'source':source,'source_line_sha256':line_sha,'teacher_result':original,'mutation_result':killed,'corrected_all_tests':after,'workspace_events':events,'control_no_change':True})
                    counts[split]+=1;stats['mutation/'+kind]+=1
                    if sum(counts.values())%50==0:print('VERIFIED_FUNCTIONS',dict(counts),'rows',sum(map(len,rows.values())),'seconds',round(time.monotonic()-start,1),flush=True)
            provenance=judge.provenance()
    finally:judge.close()
    train_families={r['family']for r in rows['train']};dev_families={r['family']for r in rows['dev']}
    assert rows['train']and rows['dev']and train_families.isdisjoint(dev_families)
    assert {r['source_identity']for r in rows['train']}.isdisjoint(r['source_identity']for r in rows['dev'])
    for split,samples in rows.items():
        samples.sort(key=lambda r:sha(r['id']))
        with (out/(split+'.jsonl')).open('x',encoding='utf8',newline='\n')as sink:
            for row in samples:sink.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (out/'proof.jsonl').open('x',encoding='utf8',newline='\n')as sink:
        for row in proof:sink.write(json.dumps(row,ensure_ascii=False)+'\n')
    write(out/'families.json',families);write(out/'exclusions.json',{'families':EXCLUSIONS,'metadata_pattern':DOMAIN_BLOCK.pattern,'policy':'Public exclusion names only; no evaluation prompts or fixture reads. Conservative metadata/domain matches excluded.'})
    manifest={'sealed':True,'tag':args.tag,'format':'supervised JSONL {id,family,messages,response}; response is one raw tool JSON action, never DPO','functions':dict(counts),'episodes':{s:2*n for s,n in counts.items()},'rows':{s:len(v)for s,v in rows.items()},'counts_by_origin':{s:dict(Counter(r['origin']for r in v))for s,v in rows.items()},'counts_by_action':{s:dict(Counter(r['action']for r in v))for s,v in rows.items()},'split_policy':'Original instruct03 train->train and dev->dev only; normalized AST and source identities disjoint across splits. No newly generated train-only examples in dev. Dev was historically used by prior training and is not blind evaluation.','variants':'One killed semantic AST mutation and one already-correct final episode per distinct normalized function family; no renamed copies.','source_files':{str(path):sha(path)for path in (SOURCE/'train.jsonl',SOURCE/'dev.jsonl',receipt_file,SOURCE/'manifest.json',RECIPE)},'files':{name:sha(out/name)for name in ('train.jsonl','dev.jsonl','proof.jsonl','families.json','exclusions.json')},'builder_sha256':sha(Path(__file__)),'judge':provenance,'statistics':dict(stats),'seconds':round(time.monotonic()-start,3),'limits':'Provider tests share their generating model with solutions. Fresh host WASI execution verifies agreement, not independent mathematical correctness. No benchmark or private evaluation fixtures read; conservative semantic screening cannot prove zero conceptual overlap.','prior_slice':str(args.prior)if args.prior else None}
    write(out/'manifest.json',manifest);print('SEALED',json.dumps(manifest),flush=True)


if __name__=='__main__':main()
