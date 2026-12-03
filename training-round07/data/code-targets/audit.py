"""Independent all-row assignment and native chat-template audit; no source execution."""
from pathlib import Path
import ast
import hashlib
import json
import textwrap
from jinja2 import Environment
from tokenizers import Tokenizer

H=Path(__file__).resolve().parent;DATA=H.parent;W=DATA.parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open(encoding='utf8')as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def obs(row,name):return next(json.loads(m['content'])for m in row['messages']if m['role']=='tool'and json.loads(m['content']).get('tool')==name)


def main():
    manifest=json.loads((H/'manifest.json').read_text())
    for name,value in manifest['files'].items():assert sha(H/name)==value
    for name,value in manifest['source_files'].items():assert sha(Path(name))==value
    parents={};teachers={}
    for tag in ('v1-safe','v2'):
        for split in ('train','dev'):
            for row in rows(DATA/tag/(split+'.jsonl')):
                parents[(tag,split,row['id'])]=row
                if row.get('origin')=='fresh_verified_correct_final':teachers[(tag,split,row['family'])]=obs(row,'read')['stdout']
    tokenizer_dir=W/'repair-round06/base-release'
    tok=Tokenizer.from_file(str(tokenizer_dir/'tokenizer.json'))
    template_path=tokenizer_dir/'chat_template.jinja'
    template=Environment().from_string(template_path.read_text())
    def encode(messages,generation):
        value=template.render(messages=messages,add_generation_prompt=generation,bos_token='<bos>',eos_token='<eos>',raise_exception=lambda message:(_ for _ in ()).throw(ValueError(message)))
        return tok.encode(value,add_special_tokens=False).ids
    identities=set();sources={};families={};lengths=[];targets=[];count=0
    for split in ('train','dev'):
        sources[split]=set();families[split]=set()
        for row in rows(H/(split+'.jsonl')):
            parent=parents[(row['parent_sft_tag'],split,row['parent_sft_id'])]
            source=obs(parent,'read')['stdout'];failure=obs(parent,'tests')
            reference=teachers[(row['parent_sft_tag'],split,row['family'])]
            assert len(row['messages'])==1 and row['messages'][0]['role']=='user'and row['target_format']=='code'
            prompt=row['messages'][0]['content'];answer=row['response']
            assert answer.strip()and source in prompt and failure['returncode']!=0
            assert failure['stdout']in prompt and failure.get('stderr','')in prompt
            assert answer not in prompt and textwrap.dedent(answer).strip()not in prompt and reference not in prompt
            lines=source.splitlines(keepends=True);location=row['location'];a=location['first_line']-1;b=location['last_line']
            before=''.join(lines[a:b]);assert hashlib.sha256(before.encode()).hexdigest()==location['original_sha256']
            reconstructed=''.join(lines[:a])+answer+''.join(lines[b:])
            assert reconstructed.encode()==reference.encode()
            assert ast.dump(ast.parse(reconstructed),include_attributes=False)==ast.dump(ast.parse(reference),include_attributes=False)
            assert hashlib.sha256(reference.encode()).hexdigest()==row['verification']['final_source_sha256']
            prefix=encode(row['messages'],True);tail=tok.encode(answer,add_special_tokens=False).ids+[tok.token_to_id('<|im_end|>'),tok.token_to_id('<eos>')]
            full=encode(row['messages']+[{'role':'assistant','content':answer}],False)
            assert full[:len(prefix+tail)]==prefix+tail
            assert len(prefix+tail)==row['context_tokens_with_target']<=2048
            identity=hashlib.sha256(json.dumps([row['messages'],answer],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            assert identity==row['identity_sha256']and identity not in identities
            identities.add(identity);sources[split].add(row['source_identity']);families[split].add(row['family'])
            assert row['source_identity']==parent['source_identity']and row['family']==parent['family']and row['source']['split']==split
            lengths.append(len(prefix+tail));targets.append(len(tail));count+=1
    assert sources['train'].isdisjoint(sources['dev'])and families['train'].isdisjoint(families['dev'])
    result={'passed':True,'rows_verified':count,'all_replacements_utf8_byte_equal_to_frozen_final_source':True,'all_full_sources_ast_equal':True,'native_encode_conversation_template_boundary_contract':True,'single_user_turns':True,'nonempty_code_targets':True,'target_not_present_in_prompt':True,'source_family_and_identity_split_preserved':True,'privileged_teacher_localization':True,'max_context_tokens':max(lengths),'mean_context_tokens':sum(lengths)/len(lengths),'mean_target_tokens':sum(targets)/len(targets),'tokenizer_sha256':sha(tokenizer_dir/'tokenizer.json'),'chat_template_sha256':sha(template_path),'new_source_execution':False,'gpu_used':False,'files':{name:sha(H/name)for name in ('train.jsonl','dev.jsonl','proof.jsonl','manifest.json','derive.py','audit.py')}}
    (H/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
