"""Read-only reconstruction of retired sampler exposure; never load a model or GPU."""
from pathlib import Path
from array import array
import ast
from collections import Counter
import copy
from datetime import datetime,timezone
import hashlib
import io
import json
import os
import random
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
import torch
from transformers import PreTrainedTokenizerFast

H=Path(__file__).resolve().parent;ROUND=H.parent
ROOT=Path(r'D:/CodexScratch/orrery-coder-20261201')
sys.path.insert(0,str(ROOT/'worktree'))
from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation

TAGS=('function-synthesis','v1-edits','v1-trajectory','v1-filtered-edits','v1-filtered-trajectory','node-recovery-02')


def sha(p):
    with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(p):return json.loads(p.read_text(encoding='utf8'))


def rows(p):
    with p.open(encoding='utf8')as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def identity(row,form):
    messages=[{'role':'user','content':row['prompt']}]if form=='synthesis'else row.get('messages')
    response=row.get('response',row.get('chosen'))
    return hashlib.sha256(json.dumps([messages,response],sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def loader(tokenizer,instrumented):
    tree=ast.parse((ROUND/'train.py').read_text(encoding='utf8'))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main')
    node=copy.deepcopy(next(n for n in main.body if isinstance(n,ast.FunctionDef)and n.name=='load_rows'))
    if instrumented:
        altered=0
        for call in ast.walk(node):
            if isinstance(call,ast.Call)and isinstance(call.func,ast.Attribute)and isinstance(call.func.value,ast.Name)and call.func.value.id=='rows'and call.func.attr=='append':
                if call.args and isinstance(call.args[0],ast.Dict):
                    call.args[0].keys.append(ast.Constant('_audit_row'));call.args[0].values.append(ast.Name(id='r',ctx=ast.Load()));altered+=1
        assert altered==1
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    namespace={'array':array,'json':json,'hashlib':hashlib,'random':random,'tok':tokenizer,'encode_conversation':encode_conversation}
    exec(compile(module,'<actual trainer load_rows CPU audit>','exec'),namespace)
    return namespace['load_rows']


def main():
    start=time.monotonic();torch.set_num_threads(1)
    statepath=ROUND/'run/resume.pt';stat=statepath.stat();blob=statepath.read_bytes()
    snapshot_sha=hashlib.sha256(blob).hexdigest()
    state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
    assert all(t.device.type=='cpu'for t in state['params'].values())
    registry=read(ROUND/'registry.json');specs={s['tag']:s for s in registry['pools']}
    logs={r['tag']:r for r in rows(ROUND/'run/data-log.jsonl')}
    progress=list(rows(ROUND/'run/progress.jsonl'))
    screen=read(H/'SOURCE_SCREEN.json');blocked={r['source_identity']:r for r in screen['removed']}
    upstream={}
    for row in rows(ROOT/'data/instruct-03/train.jsonl'):
        sid=row['source']['row_id']
        functions=[n.name for n in ast.parse(row['response']).body if isinstance(n,ast.FunctionDef)]
        upstream[sid]={'group':row['source']['group_id'],'functions':functions}
    episodes={r['episode_id']:{'source_identity':r['source_identity'],'family':r['family']}for r in rows(H/'v1/proof.jsonl')}
    tokenpath=ROUND.parent/'repair-round06/base-release'
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tokenpath,local_files_only=True),True)
    instrument=loader(tok,True);native=loader(tok,False)
    safe_mine_path=ROUND/'mixtures/mine02-safe.jsonl'
    assert sha(safe_mine_path)==specs['node-recovery-02-safe']['train_sha']
    safe_mine={identity(r,'verified')for r in rows(safe_mine_path)}
    original_mine={identity(r,'verified')for r in rows(Path(specs['node-recovery-02']['train']))}
    assert safe_mine.issubset(original_mine)and len(original_mine-safe_mine)==2
    reports={};global_rows={};all_flagged_sources=set();all_flagged_groups=set();focused=Counter()
    for tag in TAGS:
        spec=specs[tag];path=Path(spec['train'])
        assert spec['weight']==0 and sha(path)==spec['train_sha']==logs[tag]['source_sha']
        encoded,stats=instrument(path,tag,spec['format']);n=len(encoded)
        # Unmodified native loader validates exact order, deduplication, filtering,
        # target lengths and token content against the metadata-only instrumentation.
        plain,plain_stats=native(path,tag,spec['format'])
        assert stats==plain_stats==logs[tag]['train']
        assert len(plain)==n and all(a['input_ids']==b['input_ids']and a['target_tokens']==b['target_tokens']and a['answer_start']==b['answer_start']for a,b in zip(encoded,plain))
        usage=state['usage'][tag];remaining=state['orders'][tag]
        assert len(set(remaining))==len(remaining)and all(0<=i<n for i in remaining)
        full,partial=divmod(usage,n)
        assert len(remaining)==(n-partial if partial else 0),(tag,n,usage,len(remaining))
        partial_indices=set(range(n))-set(remaining)if partial else set()
        frequency=[full+int(i in partial_indices)for i in range(n)]
        assert sum(frequency)==usage
        assert all(p['examples_by_pool'].get(tag)==usage for p in progress[-2:]),tag
        flagged=[];focus_rows=[];flags_available=0;identity_order=[]
        for i,record in enumerate(encoded):
            row=record['_audit_row'];rid=identity(row,spec['format']);identity_order.append(rid)
            sid=row.get('source_identity')or row.get('source',{}).get('row_id')
            if not sid and row.get('parent_train_provenance'):
                fixture=row['parent_train_provenance']['fixture_id'];sid=episodes.get(fixture,{}).get('source_identity')
            if tag=='node-recovery-02':is_flagged=rid not in safe_mine
            else:is_flagged=sid in blocked
            if not is_flagged:continue
            flags_available+=1
            if not frequency[i]:continue
            domain=blocked.get(sid,{}).get('domain','retired mine02 row absent from approved safe successor')
            info=upstream.get(sid,{})
            detail={'encoded_index':i,'id':row.get('id',sid),'source_identity':sid,'native_identity_sha256':rid,'draws':frequency[i],'original_upstream_ast_group':info.get('group'),'repair_ast_family':row.get('family'),'function_names':info.get('functions',[]),'coarse_exclusion_domain':domain}
            flagged.append(detail);global_rows[rid]=global_rows.get(rid,0)+frequency[i]
            if sid:all_flagged_sources.add(sid)
            if info.get('group'):all_flagged_groups.add(info['group'])
            if any(name in {'get_tree_depth','tree_height'}for name in info.get('functions',[])):
                focus_rows.append(detail)
                for name in info.get('functions',[]):
                    if name in {'get_tree_depth','tree_height'}:focused[name]+=frequency[i]
        excluded_native=set(identity_order)
        raw=list(rows(path));raw_unique={identity(r,spec['format'])for r in raw}
        dropped=[{'id':r.get('id',r.get('source',{}).get('row_id')),'source_identity':r.get('source_identity')or r.get('source',{}).get('row_id'),'native_identity_sha256':identity(r,spec['format'])}for r in raw if identity(r,spec['format'])not in excluded_native]
        reports[tag]={'source_file':str(path),'source_sha256':spec['train_sha'],'raw_rows':len(raw),'raw_unique_native_identities':len(raw_unique),'encoded_rows':n,'loader_stats':stats,'native_loader_order_and_token_parity':True,'encoded_order_identity_sha256':hashlib.sha256(json.dumps(identity_order).encode()).hexdigest(),'total_draws':usage,'complete_sampler_cycles':full,'partial_cycle_draws':partial,'remaining_order_entries':len(remaining),'all_sampled_unique_encoded_rows':sum(v>0 for v in frequency),'excluded_flagged_rows_available':flags_available,'flagged_draws':sum(r['draws']for r in flagged),'flagged_unique_encoded_rows_drawn':len(flagged),'flagged_unique_source_ids':len({r['source_identity']for r in flagged if r['source_identity']}),'flagged_unique_original_ast_groups':len({r['original_upstream_ast_group']for r in flagged if r['original_upstream_ast_group']}),'nonencoded_rows':dropped,'flagged_rows_drawn':flagged,'known_depth_height_rows':focus_rows}
        print('RECONSTRUCTED',tag,'draws',usage,'flagged',reports[tag]['flagged_draws'],'unique',len(flagged),'stats',stats,flush=True)
        del plain,encoded,raw
    report={'complete':True,'precision':'Exact draw multiplicities and unique-row sets reconstructed from validated encoded pool order, cumulative usage and remaining sampler orders. Chronological per-draw order is not reconstructed.','state':{'path':str(statepath),'sha256':snapshot_sha,'bytes':len(blob),'file_mtime_utc':datetime.fromtimestamp(stat.st_mtime,timezone.utc).isoformat(),'step':state['step'],'total_draws_all_pools':sum(state['usage'].values()),'six_draws_per_completed_step':sum(state['usage'].values())==6*state['step'],'cpu_map_location':True},'trainer_sha256':sha(ROUND/'train.py'),'registry_sha256':sha(ROUND/'registry.json'),'tokenizer_sha256':sha(tokenpath/'tokenizer.json'),'source_screen_sha256':sha(H/'SOURCE_SCREEN.json'),'pools':reports,'totals':{'flagged_draws_across_retired_pools':sum(r['flagged_draws']for r in reports.values()),'unique_flagged_native_rows_across_pools':len(global_rows),'unique_flagged_upstream_source_ids':len(all_flagged_sources),'unique_flagged_original_upstream_ast_groups':len(all_flagged_groups),'known_depth_height_draws':dict(focused)},'interpretation':{'coarse_flags':'Membership in the already-frozen conservative removed-ID/source-group lists, not evidence of exact hidden-task leakage. Some flags are broad neighboring domains.','proven_overlap':'Exact exposure to the listed retired training rows is established; exact overlap with held-out fixture prompts/assertions is not assessed.','known_reported_event':'Parent earlier observed one active get_tree_depth v1-edit sample; pool-specific reconstructed counts are reported without using evaluator fixture contents.','mine02':'Flagged rows are native identities removed by the approved 65-row successor; source identity/group is joined through original v1 training-only episode provenance.','historical_scope':'Counts concern this round07 trainer before pool retirement, not prior base-model corpus exposure or validation forward passes.','model_updates':'Draws are training examples counted by the sampler and saved after completed steps; no model/GPU inference was performed for this audit.'},'seconds':round(time.monotonic()-start,3)}
    report['mine02_successor_validation']={'safe_source_sha256':sha(safe_mine_path),'matches_registry_seal':True,'original_unique_native_rows':len(original_mine),'safe_unique_native_rows':len(safe_mine),'strict_subset':True,'removed_unique_native_rows':len(original_mine-safe_mine)}
    (H/'EXPOSURE.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps({'complete':True,'totals':report['totals'],'seconds':report['seconds']}),flush=True)


if __name__=='__main__':main()
