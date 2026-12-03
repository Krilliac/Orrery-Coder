"""Derive teacher-localized replacement-code targets from frozen verified SFT only."""
from pathlib import Path
import ast
from collections import Counter
import hashlib
import json
import textwrap
from tokenizers import Tokenizer

H=Path(__file__).resolve().parent
DATA=H.parent
W=DATA.parents[1]
TAGS=('v1-safe','v2')


def sha(value):
    if isinstance(value,Path):return hashlib.sha256(value.read_bytes()).hexdigest()
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def rows(p):
    with p.open(encoding='utf8')as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def observation(row,tool):
    found=[json.loads(m['content'])for m in row['messages']if m['role']=='tool'and json.loads(m['content']).get('tool')==tool]
    if len(found)!=1:raise ValueError('Ambiguous original '+tool+' evidence')
    return found[0]


def localized(source,old,new,reference):
    if not old or source.count(old)!=1 or source.replace(old,new,1)!=reference or source==reference:
        raise ValueError('Ambiguous or unchanged literal edit')
    begin=source.index(old);end=begin+len(old)
    first=source.count('\n',0,begin)+1;last=source.count('\n',0,end-1)+1
    lines=source.splitlines(keepends=True);offsets=[0]
    for line in lines:offsets.append(offsets[-1]+len(line))
    candidates={(first,last)}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.stmt)and node.lineno<=first and node.end_lineno>=last:
            candidates.add((node.lineno,node.end_lineno))
    # A pure deletion gets the nearest sufficient surviving neighboring line;
    # complete AST statement windows provide a fallback for compound headers.
    if first>1:candidates.add((first-1,last))
    if last<len(lines):candidates.add((first,last+1))
    candidates=sorted(candidates,key=lambda item:(item[1]-item[0]+1,offsets[item[1]]-offsets[item[0]-1],item[0]))
    for left,right in candidates:
        start,stop=offsets[left-1],offsets[right]
        original=source[start:stop]
        if original.count(old)!=1:continue
        replacement=original.replace(old,new,1)
        if not replacement.strip():continue
        try:
            before_tree=ast.parse(textwrap.dedent(original))
            after_tree=ast.parse(textwrap.dedent(replacement))
        except SyntaxError:continue
        if not after_tree.body:continue
        reconstructed=source[:start]+replacement+source[stop:]
        if reconstructed!=reference:continue
        if reconstructed.encode('utf8')!=reference.encode('utf8'):raise AssertionError('UTF8 mismatch')
        if ast.dump(ast.parse(reconstructed),include_attributes=False)!=ast.dump(ast.parse(reference),include_attributes=False):raise AssertionError('Semantic AST mismatch')
        return {'first_line':left,'last_line':right,'start_offset':start,'end_offset':stop,'original':original,'replacement':replacement,'expanded':(left,right)!=(first,last),'reconstructed_sha256':sha(reconstructed)}
    raise ValueError('No nonempty unambiguous code window')


def main():
    for name in ('train.jsonl','dev.jsonl','manifest.json'):
        if (H/name).exists():raise FileExistsError('Preserve sealed derived view')
    # Structural assignment-only checks; example programs are never executed.
    unit_cases=[('def f(x):\n    return x\n','    return x\n','    y = x + 1\n    return y\n'),
                ('def f(x):\n    unused = 1\n    return x\n','    unused = 1\n',''),
                ('def f(xs):\n    for x in xs:\n        return x + 0\n','    for x in xs:\n','    for x in reversed(xs):\n')]
    for source,old,new in unit_cases:
        result=localized(source,old,new,source.replace(old,new,1));assert result['replacement'].strip()
    tokenizer_path=W/'repair-round06/base-release/tokenizer.json'
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    output={'train':[],'dev':[]};coverage=Counter();proof=[];source_hashes={};seen=set();family_splits={};lengths=[]
    for tag in TAGS:
        for split in ('train','dev'):
            path=DATA/tag/(split+'.jsonl');source_hashes[str(path)]=sha(path)
            examples=list(rows(path));teachers={}
            for row in examples:
                if row.get('origin')=='fresh_verified_correct_final':
                    read=observation(row,'read');passed=observation(row,'tests')
                    assert read['ok']and passed['returncode']==0
                    key=(row['family'],row['source_identity'])
                    assert key not in teachers
                    teachers[key]=read['stdout']
            for row in examples:
                try:action=json.loads(row['response'])
                except (ValueError,TypeError):continue
                if action.get('tool')!='edit':continue
                coverage[tag+'/'+split+'/candidate_edits']+=1
                key=(row['family'],row['source_identity'])
                try:
                    read=observation(row,'read');failed=observation(row,'tests')
                    assert read['ok']and failed['returncode']!=0 and not failed.get('truncated')
                    reference=teachers[key]
                    source=read['stdout'];args=action['args']
                    window=localized(source,args['old'],args['new'],reference)
                except (ValueError,KeyError,AssertionError):
                    coverage['skipped/ambiguous_evidence_or_window']+=1;continue
                task=row['messages'][1]['content']
                prefix='Inspect and repair solution.py, using the complete function contract and visible regression checks. '
                if task.startswith(prefix):task=task[len(prefix):]
                evidence=failed.get('stdout','')+failed.get('stderr','')
                location=f"lines {window['first_line']} through {window['last_line']} inclusive"
                prompt=('A trusted teacher has localized a defect. Supply the corrected replacement code for that location.\n\n'
                    +'Task and visible specification:\n'+task+'\n\n'
                    +'Broken file '+args['path']+' (line numbers start at 1):\n```python\n'+source+'```\n\n'
                    +'Actual failing public test output, before repair:\n```text\n'+evidence+'```\n\n'
                    +'Teacher-supplied location: replace exactly '+location+' in the original file. Preserve every other line.\n'
                    +'Return only the corrected replacement code for this range, preserving leading indentation and required newlines. No fences, explanation, tool JSON, or whole-file rewrite.')
                answer=window['replacement']
                if answer in prompt or textwrap.dedent(answer).strip()in prompt:
                    coverage['skipped/replacement_already_visible']+=1;continue
                messages=[{'role':'user','content':prompt}]
                identity=sha(json.dumps([messages,answer],sort_keys=True,ensure_ascii=False))
                if identity in seen:coverage['skipped/duplicate']+=1;continue
                serialized='<bos><|im_start|><|user|>\n'+prompt+'<|im_end|>\n<|im_start|><|assistant|>\n'
                count=len(tokenizer.encode(serialized,add_special_tokens=False).ids)+len(tokenizer.encode(answer,add_special_tokens=False).ids)+2
                if count>2048:coverage['skipped/over_2048']+=1;continue
                family=row['family']
                assert family not in family_splits or family_splits[family]==split
                family_splits[family]=split;seen.add(identity);lengths.append(count)
                derived={'id':'localized-code/'+tag+'/'+row['id'],'family':family,'group_id':family,'source_identity':row['source_identity'],
                    'messages':messages,'response':answer,'target_format':'code','origin':'derived_teacher_localized_replacement_code',
                    'source':row['source'],'parent_sft_tag':tag,'parent_sft_id':row['id'],'parent_sft_sha256':source_hashes[str(path)],
                    'parent_native_identity_sha256':sha(json.dumps([row['messages'],row['response']],sort_keys=True,ensure_ascii=False)),
                    'identity_sha256':identity,'context_tokens_with_target':count,'privileged_localization':True,
                    'location':{'path':args['path'],'first_line':window['first_line'],'last_line':window['last_line'],'original_sha256':sha(window['original'])},
                    'verification':{'literal_replay_byte_equal':True,'full_source_ast_equal':True,'final_source_sha256':sha(reference),'broken_source_sha256':sha(source),'public_failure_from_original_receipt':True,'teacher_from_already_correct_frozen_sft_read':True}}
                output[split].append(derived)
                coverage[tag+'/'+split+'/retained']+=1;coverage['variant/'+row['variant']]+=1;coverage['expanded_statement_windows']+=int(window['expanded'])
                proof.append({'id':derived['id'],'family':family,'source_identity':row['source_identity'],'source_split':split,
                    'parent_sft_tag':tag,'parent_sft_id':row['id'],'location':derived['location'],'replacement_sha256':sha(answer),
                    'verification':derived['verification'],'expanded_statement_window':window['expanded']})
    assert output['train']and output['dev']
    for split,examples in output.items():
        examples.sort(key=lambda r:sha(r['id']))
        with (H/(split+'.jsonl')).open('x',encoding='utf8',newline='\n')as stream:
            for row in examples:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (H/'proof.jsonl').open('x',encoding='utf8',newline='\n')as stream:
        for row in proof:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={'sealed':True,'rows':{s:len(v)for s,v in output.items()},'families':{s:len({r['family']for r in v})for s,v in output.items()},
        'format':"Trainer format='verified'; target_format='code'; exactly one user message and raw corrected replacement code response.",
        'source_files':source_hashes,'coverage':dict(coverage),'tokenizer_sha256':sha(tokenizer_path),'max_context_tokens_with_target':max(lengths),
        'localization':'Privileged trusted-teacher location. This auxiliary view teaches replacement code conditional on a supplied fault location; it is not autonomous bug localization evidence.',
        'label_scope':'No new teacher solutions, source corpus or tests. Original frozen control reads supply the already-verified final source. Replaying the response at the given original line interval exactly reproduces its UTF8 bytes and AST. Source references are not independently re-executed.',
        'visibility':'Prompt contains original task/spec, broken source and actual failing public receipt only. Correct final source and replacement are not supplied in prompt; hidden assertions and eval fixtures are not opened.',
        'insert_delete_policy':'Smallest syntactically sufficient original line/statement window with nonempty corrected code. Expand to an adjacent line or containing AST statement when required; skip empty/ambiguous targets. Existing admitted mutation labels are operator/constant changes; structural insertion/deletion assignment cases are checked by nonexecuting unit examples.',
        'files':{name:sha(H/name)for name in ('train.jsonl','dev.jsonl','proof.jsonl','derive.py')}}
    (H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':main()
