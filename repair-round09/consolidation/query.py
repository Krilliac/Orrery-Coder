"""Actual Orrery docs episode; optional labeled source fallback, no training or host commands."""
import argparse
from pathlib import Path
import sys
from common import H,W,ROOT,sha,read,load_module,memory_module,write
from registry import resolve,PARENT,BASE
from cycle import DocsOnlyTools

CAPABILITY_SYSTEM='''You answer questions using the current approved project documentation. The only available tools are docs and final. Return one JSON object per action.
docs schema: {"tool":"docs","args":{"query":"short search query"}}. This reads registered source-backed evidence. Use docs for unfamiliar or uncertain project facts.
final schema: {"tool":"final","args":{"answer":"short answer","confidence":"low|medium|high","status":"complete|blocked"}}. Answer from the current observation when provided. If documentation is absent, ambiguous or conflicting, say that the answer is unknown; do not invent a value. No shell, read, edit or test tools are available.'''


def capability_episode(actor,question,scope,lib,source_fallback=False):
    from orrery.tool_protocol import wire,observation_content,parse_action
    if not 1<=len(question)<=300:raise ValueError('Docs query must be1..300characters')
    messages=[{'role':'system','content':CAPABILITY_SYSTEM},{'role':'user','content':'Project scope: '+scope+'. '+question}]
    selected=actor.choose_tool(messages);events=[];receipt=None
    if selected['tool']=='docs':
        action={'tool':'docs','args':{'query':question}};receipt=lib.lookup(action['args'])
        events.append({'action':action,'action_origin':'constrained_model_selected_tool_name','query_origin':'host_supplied_user_question','observation':receipt})
        messages.extend([{'role':'assistant','content':wire(action)},{'role':'tool','content':observation_content(receipt)}])
    raw=actor(messages);answer=None;final=None
    try:
        parsed=parse_action(raw)
        if parsed['tool']=='final':final=parsed;answer=parsed['args']['answer']
    except ValueError:pass
    events.append({'raw':raw,'action':final,'action_origin':'unconstrained_model_final_generation'})
    fallback_answer=receipt.get('knowledge',{}).get('answer')if source_fallback and receipt and receipt.get('ok')and answer is None else None
    return {'policy':'capability-matched-v1','tool_choice':selected,'events':events,'model_chosen_docs_calls':int(selected['tool']=='docs'),
            'docs_query_origin':'host_supplied_user_question'if selected['tool']=='docs'else None,'free_query_generation':False,
            'model_answer':answer,'answer':answer if answer is not None else fallback_answer,'source_grounded_fallback_used':fallback_answer is not None,
            'source_grounded_fallback_answer':fallback_answer,'unconstrained_model_discovery':False,'system_message':CAPABILITY_SYSTEM}


def make_actor(model_path,adapter_path,device='cuda',max_tokens=128):
    sys.path.insert(0,str(ROOT/'worktree'))
    import torch
    from transformers import PreTrainedTokenizerFast
    from safetensors.torch import load_file
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
    torch.set_num_threads(2)
    if sha(Path(model_path)/'model.safetensors')!='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84':raise ValueError('Base identity mismatch')
    helper=load_module('approved_original_adapter',W/'repair-round06/experiment.py')
    model=OrreryForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.float32).to(device);model.tie_weights()
    if device=='cuda':set_attention_backend(model,'cudnn')
    helper.apply_adapter(model,PARENT)
    if Path(adapter_path).resolve()!=PARENT.resolve():
        params={n:p for n,p in model.named_parameters()if p.requires_grad};weights=load_file(str(adapter_path))
        if params.keys()!=weights.keys():raise ValueError('Candidate parameter keys differ')
        with torch.no_grad():
            for name,p in params.items():
                if weights[name].shape!=p.shape:raise ValueError('Candidate parameter shape differs')
                p.copy_(weights[name])
    model.eval();token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_path,local_files_only=True),True)
    @torch.inference_mode()
    def actor(messages):
        prefix=conversation_token_ids(token,messages,True)
        if len(prefix)+max_tokens>2048:raise ValueError('Context exceeds2048; no silent truncation')
        ids=torch.tensor([prefix],device=device);kwargs={}
        if device=='cuda':
            with torch.autocast('cuda',dtype=torch.bfloat16):result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=max_tokens,eos_token_id=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')],pad_token_id=token.pad_token_id)
        else:result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=max_tokens,eos_token_id=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')],pad_token_id=token.pad_token_id)
        return token.decode(result[0,len(prefix):].cpu().tolist(),skip_special_tokens=True).strip()
    @torch.inference_mode()
    def choose_tool(messages):
        lead='{"tool":"';prefix=conversation_token_ids(token,messages,True)+token.encode(lead,add_special_tokens=False)
        names={name:token.encode(name+'"',add_special_tokens=False)for name in('docs','final')}
        if len(prefix)+max(map(len,names.values()))+1>2048:raise ValueError('Tool-choice context bound')
        eos=token.convert_tokens_to_ids('<|im_end|>')
        def allowed(_batch,ids):
            suffix=ids[len(prefix):].tolist();next_ids=[]
            for sequence in names.values():
                if sequence[:len(suffix)]==suffix:next_ids.append(sequence[len(suffix)]if len(suffix)<len(sequence)else eos)
            if not next_ids:raise ValueError('Invalid constrained name prefix')
            return sorted(set(next_ids))
        ids=torch.tensor([prefix],device=device)
        kwargs=dict(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=max(map(len,names.values()))+1,
                    eos_token_id=eos,pad_token_id=token.pad_token_id,prefix_allowed_tokens_fn=allowed,return_dict_in_generate=True,output_scores=True)
        if device=='cuda':
            with torch.autocast('cuda',dtype=torch.bfloat16):output=model.generate(**kwargs)
        else:output=model.generate(**kwargs)
        suffix=output.sequences[0,len(prefix):].cpu().tolist()
        if suffix and suffix[-1]==eos:suffix=suffix[:-1]
        selected=next((name for name,sequence in names.items()if sequence==suffix),None)
        if selected is None:raise ValueError('Constrained name incomplete')
        scores=[]
        for step,distribution in enumerate(output.scores):
            finite=torch.isfinite(distribution[0]);indices=finite.nonzero().flatten()
            scores.append({str(int(index)):float(distribution[0,index].cpu())for index in indices})
        return {'tool':selected,'method':'greedy model logits constrained to docs or final tool-name token sequences',
                'forced_prefix':lead,'allowed_name_token_ids':names,'generated_name_token_ids':suffix,'allowed_token_logits':scores,
                'unconstrained':False,'query_generated_by_model':False}
    actor.choose_tool=choose_tool
    return actor


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',type=Path,required=True);p.add_argument('--scope',required=True);p.add_argument('--question',required=True)
    p.add_argument('--adapter',choices=['auto','original'],default='auto');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',type=Path)
    p.add_argument('--policy',choices=['unconstrained','capability-matched'],default='unconstrained');p.add_argument('--source-fallback',action='store_true');a=p.parse_args()
    if a.source_fallback and a.policy!='capability-matched':raise ValueError('Fallback is only available in explicitly capability-matched mode')
    if not 1<=len(a.question)<=1000:raise ValueError('Question must be1..1000chars')
    memory=memory_module();selection=resolve()if a.adapter=='auto'else{'adapter':str(PARENT),'reason':'explicit original'}
    if Path(selection['adapter']).resolve()!=PARENT.resolve():
        registry=read(H/'registry.json');manifest=read(Path(registry['bundle'])/'manifest.json')
        if manifest['bindings'].get(str(a.catalog.resolve()))!=sha(a.catalog):selection={'adapter':str(PARENT),'reason':'candidate is scoped to a different registered catalog'}
    from orrery.tool_agent import run_episode
    actor=make_actor(BASE.parent,Path(selection['adapter']),a.device)
    request='Project scope: '+a.scope+'. '+a.question+' Use docs before answering an unfamiliar project fact. After evidence, return final with only the short value.'
    with memory.PersistentReferenceLibrary(H/'query-memory'/(sha(a.scope)+'.sqlite'),a.catalog,a.scope)as lib:
        if a.policy=='capability-matched':episode=capability_episode(actor,a.question,a.scope,lib,a.source_fallback)
        else:episode=run_episode(actor,request,DocsOnlyTools(),lib,max_actions=4)
    report={'adapter_selection':selection,'model_chosen_docs_calls':episode.get('model_chosen_docs_calls',sum((e.get('action')or{}).get('tool')=='docs'for e in episode['events'])),
            'answer':episode.get('answer',(episode.get('completion')or{}).get('message')),'harness_fallback':episode.get('source_grounded_fallback_used',False),'episode':episode,'catalog_sha256':sha(a.catalog)}
    if a.out:write(a.out,report)
    import json;print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
