"""Controlled native-tool repair tuning with an optional loss on the semantic edit."""
import argparse
from array import array
import difflib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "repair-round06"
SEED = 808103


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def canonical_action(text, wire):
    """Return the exact native response and character spans within its replacement."""
    action = json.loads(text)
    if action["tool"] != "edit":
        if action["tool"] != "final":
            raise ValueError("Expected an edit or working-file final response")
        return wire(action), []
    old, new = (action["args"][k] for k in ("old", "new"))
    if old == new or not old:
        raise ValueError("Expected a source-changing edit with a nonempty anchor")
    def render(value):
        return wire({"tool":"edit", "args":{"path":action["args"]["path"], "old":old, "new":value}})
    answer = render(new)
    prefix = render("")[:-3]
    encoded = [wire(ch)[1:-1] for ch in new]
    assert answer == prefix + "".join(encoded) + '"}}'
    offsets = [len(prefix)]
    for ch in encoded:
        offsets.append(offsets[-1] + len(ch))
    spans = []
    for op, _, _, left, right in difflib.SequenceMatcher(None,old,new,autojunk=False).get_opcodes():
        if op != "equal":
            # A pure deletion teaches the character that follows the deletion, or the closing quote.
            spans.append((offsets[left], offsets[right] if right > left else offsets[min(len(new),left+1)] if left < len(new) else offsets[left]+1))
    assert spans and all(0 <= left < right <= len(answer) for left,right in spans)
    return answer, spans


def main():
    p = argparse.ArgumentParser()
    for key in ("source","model","initial","train","dev","replay","controls","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--early", type=int, default=256)
    p.add_argument("--arms", choices=["both","weighted","ordinary"], default="both")
    args = p.parse_args()
    if not 0 < args.early <= args.steps <= 1024:raise ValueError("Invalid step schedule")
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0,str(args.source.resolve()))
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer, encode_conversation, collate_examples
    from orrery.tool_protocol import wire
    spec=importlib.util.spec_from_file_location("round06_adapter",OLD/"experiment.py")
    prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
    assert sha(args.model/"model.safetensors")==prev.EXPECTED
    torch.set_num_threads(2);torch.manual_seed(SEED)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    def load(path, pool):
        rows=[];seen=set();counts={"skipped_long":0,"duplicate":0}
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():continue
                record=json.loads(line)
                answer,spans=canonical_action(record["response"], wire)
                fingerprint=hashlib.sha256(json.dumps([record["messages"],answer],sort_keys=True).encode()).hexdigest()
                if fingerprint in seen:counts["duplicate"]+=1;continue
                seen.add(fingerprint)
                encoded=encode_conversation(tok,record["messages"],answer,2048,tool_mode=True)
                mapped=tok(answer, add_special_tokens=False,return_offsets_mapping=True)
                if encoded is None or len(mapped.input_ids)>158:
                    counts["skipped_long"]+=1;continue
                nt=encoded["target_tokens"];ids=encoded["input_ids"];offset=len(ids)-nt
                assert ids[offset:-2]==mapped.input_ids
                focus=[i for i,(a,b) in enumerate(mapped.offset_mapping) if any(b>left and a<right for left,right in spans)]
                if spans and not focus:raise ValueError("An edit has no supervised changed token")
                rows.append({"id":record["id"],"input_ids":array("I",ids),"answer_start":offset,
                             "target_tokens":nt,"focus":focus,"fingerprint":fingerprint})
        if not rows:raise ValueError("Empty "+pool)
        counts.update(rows=len(rows),response_tokens=sum(r["target_tokens"] for r in rows),
                      focus_tokens=sum(len(r["focus"]) for r in rows),sha256=sha(path))
        return rows,counts
    pools={};inventory={}
    for label,path in (("new",args.train),("replay",args.replay),("controls",args.controls),("dev",args.dev)):
        pools[label],inventory[label]=load(path,label)
    dev_ids={r["fingerprint"] for r in pools["dev"]}
    assert not any(r["fingerprint"] in dev_ids for k in ("new","replay","controls") for r in pools[k])
    val=random.Random(SEED+1).sample(pools["dev"],min(48,len(pools["dev"])))
    write(args.out/"data.json",inventory)
    rng=random.Random(SEED);queues={}
    def draw(pool):
        if not queues.get(pool):
            queues[pool]=list(range(len(pools[pool])));rng.shuffle(queues[pool])
        return pools[pool][queues[pool].pop()]
    schedule=[]
    for _ in range(args.steps):
        names=rng.choices(["new","replay","controls"],weights=[75,15,10],k=6)
        schedule.append([draw(k) for k in names])
    schedule_hash=hashlib.sha256(json.dumps([[r["fingerprint"] for r in g] for g in schedule]).encode()).hexdigest()
    id_hash=hashlib.sha256(json.dumps([[r["id"] for r in g] for g in schedule]).encode()).hexdigest()
    model=OrreryForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32).to("cuda")
    model.tie_weights();set_attention_backend(model,"cudnn");prev.apply_adapter(model,args.initial)
    params={n:x for n,x in model.named_parameters() if x.requires_grad}
    initial=load_file(str(args.initial))
    assert len(params)==len(initial) and sum(p.numel() for p in params.values())==2170880
    def losses(rows):
        batch=collate_examples(rows,tok.pad_token_id,torch.device("cuda"),causal_right_padding=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            h=model.model(input_ids=batch["input_ids"],use_cache=False).last_hidden_state
            selected=[];targets=[]
            for i,r in enumerate(rows):
                n=r["target_tokens"];a=r["answer_start"]
                selected.append(h[i,a-1:a+n-1]);targets.append(batch["input_ids"][i,a:a+n])
            z=model.lm_head(torch.cat(selected))
            z=model.config.logit_softcap*torch.tanh(z/model.config.logit_softcap)
            per_token=F.cross_entropy(z.float(),torch.cat(targets),reduction="none")
            parts=per_token.split([r["target_tokens"] for r in rows])
            full=torch.stack([x.mean() for x in parts])
            focus=torch.stack([x[r["focus"]].mean() if r["focus"] else x.mean() for r,x in zip(rows,parts)])
        return full,focus
    @torch.no_grad()
    def evaluate():
        model.eval();all_loss=[];edit_loss=[]
        for i in range(0,len(val),2):
            a,b=losses(val[i:i+2]);all_loss.extend(a.cpu().tolist());edit_loss.extend(b.cpu().tolist())
        model.train()
        return {"cases":len(val),"response_loss":sum(all_loss)/len(val),"changed_token_loss":sum(edit_loss)/len(val)}
    base_metrics=evaluate()
    print("LOADED",inventory,"starting validation",base_metrics,flush=True)
    arms=["ordinary","weighted"] if args.arms=="both" else [args.arms]
    for arm in arms:
        torch.manual_seed(SEED)
        with torch.no_grad():
            for name,x in params.items():x.copy_(initial[name])
        opt=torch.optim.AdamW(params.values(),lr=2e-5,weight_decay=.01,fused=True)
        tic=time.perf_counter();steps=0;inputs=0;targets=0
        for step,rows in enumerate(schedule,1):
            opt.param_groups[0]["lr"]=2e-5*min(step/32,1.)*(.25+.75*(1+math.cos(math.pi*(step-1)/args.steps))/2)
            opt.zero_grad(set_to_none=True)
            batch=[];groups=[]
            for r in sorted(rows,key=lambda x:len(x["input_ids"])):
                if batch and ((len(batch)+1)*len(r["input_ids"])>2100 or len(batch)>=4):
                    groups.append(batch);batch=[]
                batch.append(r)
            groups.append(batch)
            for group in groups:
                full,focus=losses(group)
                loss=(full if arm=="ordinary" else .5*full+.5*focus).sum()/len(rows)
                if not torch.isfinite(loss).item():raise ValueError("Nonfinite loss")
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.0,error_if_nonfinite=True);opt.step()
            inputs+=sum(len(r["input_ids"]) for r in rows);targets+=sum(r["target_tokens"] for r in rows);steps=step
            if step%128==0:print(arm,step,round(time.perf_counter()-tic,1),flush=True)
            if step in {args.early,args.steps}:
                dest=args.out/(arm+"-"+str(step));dest.mkdir()
                path=dest/"repair-adapter.safetensors"
                weights={k:x.detach().cpu().contiguous() for k,x in params.items()}
                assert all(x.isfinite().all() for x in weights.values()) and any(not torch.equal(x,initial[k]) for k,x in weights.items())
                save_file(weights,str(path))
                metrics=evaluate()
                write(dest/"training.json",{"completed":True,"arm":arm,"step":step,"parent_sha256":prev.EXPECTED,
                      "adapter_sha256":sha(path),"initial_sha256":sha(args.initial),"validation":metrics,
                      "initial_dev":base_metrics,"schedule_sha256":schedule_hash,"id_schedule_sha256":id_hash,"inputs":inputs,"targets":targets,
                      "seconds":time.perf_counter()-tic,"peak_allocated_bytes":torch.cuda.max_memory_allocated()})
                print("SAVED",dest.name,metrics,flush=True)
        assert steps==args.steps
        del opt
    write(args.out/"complete.json",{"complete":True,"arms":arms,"steps_per_arm":args.steps,"schedule_sha256":schedule_hash})


if __name__=="__main__":
    main()
