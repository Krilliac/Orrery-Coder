"""Read-only source and function overlap audit. No fixture content leaves this directory."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import ast
import functools
import hashlib
import json
import re
import textwrap
import unicodedata
import warnings

warnings.filterwarnings('ignore',category=SyntaxWarning)

HERE=Path(__file__).resolve().parent
PRIOR=Path('D:/CodexScratch/orrery-coder-20261201/runs/foundation-03/sft-data/train.jsonl')


def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def hashtext(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC',text).split())


def metadata_ids(meta):
    out=set()
    if not isinstance(meta,dict):return out
    for source in (meta,meta.get('upstream')or{}):
        if not isinstance(source,dict):continue
        for key in ('group_id','fixture_sha256','problem_sha256','code_sha256','source_code_sha256','source_row_sha256','episode_id'):
            if source.get(key):out.add((key,str(source[key])))
        if source.get('repo')and source.get('row_id')is not None:
            out.add(('upstream',str(source['repo'])+'/'+str(source['row_id'])))
        if source.get('kind')=='original-executed-workspace-round04'and source.get('family'):
            out.add(('round04_family',source['family']))
    return out


def kind(row):
    source=row.get('source')
    return source.get('kind','other_metadata')if isinstance(source,dict)else str(source)


def messages(row):
    return row.get('messages')or[{'role':'user','content':row.get('prompt','')}]


def prefix(row):
    return hashtext(json.dumps(messages(row),sort_keys=True,ensure_ascii=False))


def users(row):
    return {hashtext(norm(m['content']))for m in messages(row)if m.get('role')=='user'and isinstance(m.get('content'),str)}


def strings(value,depth=0):
    if depth>5:return
    if isinstance(value,str):
        yield value
        if value[:1]in'{[':
            try:parsed=json.loads(value)
            except ValueError:return
            yield from strings(parsed,depth+1)
    elif isinstance(value,list):
        for item in value:yield from strings(item,depth+1)
    elif isinstance(value,dict):
        # Input/response strings only. Provenance IDs and external corpus metadata
        # do not count as actual text exposed to the model.
        for key,item in value.items():
            if key not in ('source','metadata'):
                yield from strings(item,depth+1)


class Rename(ast.NodeTransformer):
    """Erase identifier spelling and docstrings while keeping constants/operators."""
    def visit_Name(self,node):
        node.id='_name';return self.generic_visit(node)
    def visit_arg(self,node):
        node.arg='_arg';return self.generic_visit(node)
    def visit_Attribute(self,node):
        # Attribute names and import modules are part of the behavior fingerprint.
        return self.generic_visit(node)
    def visit_FunctionDef(self,node):
        node.name='_function'
        if node.body and isinstance(node.body[0],ast.Expr)and isinstance(node.body[0].value,ast.Constant)and isinstance(node.body[0].value.value,str):node.body=node.body[1:]
        return self.generic_visit(node)
    visit_AsyncFunctionDef=visit_FunctionDef


def function_fingerprints(text):
    try:tree=ast.parse(text)
    except (SyntaxError,ValueError,RecursionError):return []
    result=[]
    for node in ast.walk(tree):
        if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
        # Exact AST includes names, constants and full nested function bodies.
        literal=hashtext(ast.dump(node,include_attributes=False))
        count=sum(1 for _ in ast.walk(node));statements=len(node.body)
        altered=Rename().visit(ast.fix_missing_locations(ast.parse(ast.unparse(node)))).body[0]
        renamed=hashtext(ast.dump(altered,include_attributes=False))
        result.append({'literal':literal,'renamed':renamed,'ast_nodes':count,'statements':statements,
                       'substantive':statements>=2 or count>=40})
    return result


@functools.lru_cache(maxsize=18000)
def parse_functions(text):
    if 'def 'not in text or len(text)>100000:return ()
    found={}
    candidates=[text,textwrap.dedent(text)]
    candidates += [m.group(1)for m in re.finditer(r'```(?:python|py)?\s*\n([\s\S]*?)```',text)]
    lines=text.splitlines()
    for start,line in enumerate(lines):
        if re.match(r'^(?:async )?def\s+\w+\(',line):
            code='\n'.join(lines[start:])
            for _ in range(5):
                try:ast.parse(code);candidates.append(code);break
                except SyntaxError as exc:
                    if not exc.lineno or exc.lineno<=1:break
                    code='\n'.join(code.splitlines()[:exc.lineno-1])
                except (ValueError,RecursionError):break
    for candidate in candidates:
        for fp in function_fingerprints(candidate):found[fp['literal']]=fp
    return tuple(found.values())


def scan(path,targets=None,source_targets=None):
    result={'path':str(path),'sha256':sha(path),'rows':0,'users':set(),'prefixes':set(),'ids':set(),
            'row_metadata':[],'literal':set(),'renamed':set(),'function_fingerprints':0,'kinds':Counter(),
            'substantive_literal':set(),'substantive_renamed':set(),
            'matching_eval':defaultdict(lambda:defaultdict(set)),
            'matching_source_text':defaultdict(set),'matching_edit_text':defaultdict(set)}
    with path.open(encoding='utf8')as f:
        for index,line in enumerate(f,1):
            if not line.strip():continue
            row=json.loads(line);result['rows']+=1;result['users'].update(users(row));result['prefixes'].add(prefix(row))
            ids=metadata_ids(row.get('source'));result['ids'].update(ids)
            result['row_metadata'].append({'kind':kind(row),'ids':ids,'user':users(row),'prefix':prefix(row)})
            result['kinds'][kind(row)]+=1
            for text in set(strings(row)):
                if source_targets:
                    normalized=norm(text)
                    for group,target,task_id in source_targets:
                        if target and target in normalized:
                            if group.startswith('source/'):
                                result['matching_source_text'][group].add(task_id)
                            else:result['matching_edit_text'][group].add(task_id)
                for fp in parse_functions(text):
                    result['literal'].add(fp['literal']);result['renamed'].add(fp['renamed']);result['function_fingerprints']+=1
                    if fp['substantive']:
                        result['substantive_literal'].add(fp['literal']);result['substantive_renamed'].add(fp['renamed'])
                    if targets:
                        for field in ('literal','renamed'):
                            for role,task in targets[field].get(fp[field],()):
                                result['matching_eval'][role][field].add(task)
    if sha(path)!=result['sha256']:raise ValueError('Input changed during audit')
    return result


def overlap(a,b):
    rows=[r for r in b['row_metadata']if r['ids']&a['ids']]
    identities=a['ids']&b['ids']
    return {'normalized_user_requests':len(a['users']&b['users']),'canonical_prefixes':len(a['prefixes']&b['prefixes']),
            'source_identity_keys':dict(Counter(k for k,v in identities)),
            'rows_in_second_with_shared_source_identity':len(rows),
            'shared_source_rows_by_kind':dict(Counter(r['kind']for r in rows)),
            'literal_full_function_fingerprints':len(a['literal']&b['literal']),
            'identifier_erased_full_function_fingerprints':len(a['renamed']&b['renamed']),
            'literal_substantive_full_functions':len(a['substantive_literal']&b['substantive_literal']),
            'literal_trivial_full_functions':len((a['literal']&b['literal'])-(a['substantive_literal']|b['substantive_literal'])),
            'identifier_erased_substantive_full_functions':len(a['substantive_renamed']&b['substantive_renamed']),
            'identifier_erased_trivial_full_functions':len((a['renamed']&b['renamed'])-(a['substantive_renamed']|b['substantive_renamed']))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,default=HERE.parent/'mix-new/train.jsonl');p.add_argument('--dev',type=Path,default=HERE.parent/'mix-new/dev.jsonl');p.add_argument('--out',type=Path,default=HERE/'overlap-audit.json');p.add_argument('--mask-out',type=Path,default=HERE/'overlap-mask.json');args=p.parse_args()
    suite=json.loads((HERE/'suite.json').read_text(encoding='utf8'))
    targets={key:defaultdict(list)for key in ('literal','renamed')};eval_users=set();stats=Counter();target_details={};source_targets=[]
    for task in suite['tasks']:
        eval_users.add(hashtext(norm(task['prompt'])))
        for role in ('broken','reference'):
            code=task['sandbox_files'][task['candidate_path']]
            if role=='reference':
                for path,old,new in task['reference_edits']:
                    if path==task['candidate_path']:code=code.replace(old,new,1)
            source_targets.append(('source/'+role,norm(code),task['id']))
            for fp in function_fingerprints(code):
                label=role+('/substantive'if fp['substantive']else'/trivial')
                target_details[task['id']+' '+role]=fp
                stats[label]+=1
                for key in targets:targets[key][fp[key]].append((label,task['id']))
        for path,old,new in task['reference_edits']:
            for role,value in [('old',old),('new',new)]:
                label='edit/'+role+('/substantial'if len(norm(value))>=80 else'/short')
                source_targets.append((label,norm(value),task['id']))
    train,dev,prior=[scan(path,targets,source_targets)for path in (args.train,args.dev,PRIOR)]
    extra={}
    for name,group in [('curriculum',HERE.parent/'curriculum'),('mutations',HERE.parent/'mutations')]:
        a=group/('sft-train.jsonl'if name=='curriculum'else'train.jsonl');b=group/('sft-dev.jsonl'if name=='curriculum'else'validation.jsonl')
        one,two=scan(a),scan(b);extra[name]=overlap(one,two)|{'train_rows':one['rows'],'dev_rows':two['rows'],'train_sha256':one['sha256'],'dev_sha256':two['sha256']}
    reports={}
    for label,result in [('new_training',train),('new_development',dev),('foundation03_training',prior)]:
        reports[label]={'rows':result['rows'],'sha256':result['sha256'],'parsed_unique_literal_full_functions':len(result['literal']),
                        'normalized_confirmation_request_matches':len(eval_users&result['users']),
                        'confirmation_function_matches':{role:{key:len(v)for key,v in fields.items()}for role,fields in result['matching_eval'].items()},
                        'confirmation_complete_source_text_matches':{role:len(v)for role,v in result['matching_source_text'].items()},
                        'confirmation_edit_fragment_matches':{role:len(v)for role,v in result['matching_edit_text'].items()},
                        'source_kinds':dict(result['kinds'])}
    output={'complete':True,'scope':'actual sealed confirmation suite compared to exposed model input and response text; source identities checked separately',
            'fixture_sha256':sha(HERE/'suite.json'),'audit_script_sha256':sha(Path(__file__)),
            'confirmation_tasks':10,'confirmation_full_function_counts':dict(stats),'corpora':reports,
            'new_train_vs_dev':overlap(train,dev),'predecessor_training_vs_new_dev':overlap(prior,dev),'extra_source_train_vs_dev':extra,
            'limitations':['Exact AST comparisons erase source location and formatting. The second view additionally erases function/argument/local identifier names but retains literals, operators and attribute names.',
                'Trivial means a one-statement function with fewer than forty AST nodes. Whole-function equality can still reflect a common standard algorithm.',
                'The audit parses complete Python code, fenced snippets and recoverable top-level function sections exposed in conversations/actions; partial edit fragments and unparseable or truncated snippets may evade extraction.',
                'No semantic, translation, paraphrase or transitive contamination proof is established. Foundation pretraining corpora and all prior training before foundation03 are outside this audit.',
                'Shared source identities with predecessor training qualify development novelty even if the latest train/dev split separates mutation trajectories.'],
            'private_task_match_details':{label:{role:{key:sorted(v)for key,v in fields.items()}for role,fields in r['matching_eval'].items()}for label,r in [('new_training',train),('foundation03_training',prior)]}}
    if sha(args.train)!=train['sha256']or sha(args.dev)!=dev['sha256']or sha(PRIOR)!=prior['sha256']:
        raise ValueError('Input changed after scan; rerun on sealed inputs')
    exclude=set();substantive=set()
    for result in (train,prior):
        for role,fields in result['matching_eval'].items():
            for hits in fields.values():
                exclude.update(hits)
                if role.endswith('/substantive'):substantive.update(hits)
    all_ids={row['id']for row in suite['tasks']}
    mask={'fixture_sha256':sha(HERE/'suite.json'),'training_sha256':[train['sha256'],prior['sha256']],
          'rule':'Exclude any task whose complete broken or reference function matches literal or identifier-erased AST in current or predecessor training',
          'all_tasks':10,'excluded_tasks':sorted(exclude),'strict_tasks':sorted(all_ids-exclude),
          'strict_count':len(all_ids-exclude),'substantive_only_excluded':sorted(substantive),'substantive_only_count':len(all_ids-substantive),
          'frozen_before_confirmation_scoring':True,'eligible_for_training':False}
    args.mask_out.write_text(json.dumps(mask,indent=2)+'\n',encoding='utf8')
    output['strict_mask_sha256']=sha(args.mask_out)
    args.out.write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'complete':True,'train_rows':train['rows'],'dev_rows':dev['rows'],'new_train_vs_dev':output['new_train_vs_dev'],'predecessor_training_vs_new_dev':output['predecessor_training_vs_new_dev'],
                      'confirmation_matches':{k:{'requests':v['normalized_confirmation_request_matches'],'functions':v['confirmation_function_matches']}for k,v in reports.items()}},indent=2))


if __name__=='__main__':main()
