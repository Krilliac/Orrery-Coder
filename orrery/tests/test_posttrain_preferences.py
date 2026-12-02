"""DPO objective, response-token scoring and complete local resume tests."""
from __future__ import annotations
import copy
import json

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from orrery import OrreryForCausalLM
from orrery.posttrain_code import CHAT_TEMPLATE, configure_chat_tokenizer, collate_examples, encode_pair
from orrery.posttrain_preferences import main, preference_loss, read_preferences, sequence_logprobs
from orrery.tests.test_posttrain_code import fixture_model


def test_preference_objective_direction_and_initial_reference_tie():
    chosen=torch.tensor([-5.0,-4.0],requires_grad=True)
    rejected=torch.tensor([-8.0,-6.0],requires_grad=True)
    loss,margin=preference_loss(chosen,rejected,chosen.detach(),rejected.detach(),0.1)
    torch.testing.assert_close(loss,torch.full((2,),torch.log(torch.tensor(2.0))))
    assert torch.equal(margin,torch.zeros(2))
    loss.mean().backward()
    assert (chosen.grad<0).all() and (rejected.grad>0).all()
    improved,_=preference_loss(chosen.detach()+1,rejected.detach(),chosen.detach(),rejected.detach(),0.1)
    assert (improved<loss.detach()).all()


def test_chunked_sequence_scores_match_full_logits_and_gradients(tmp_path):
    source,tok=fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    a=OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    b=copy.deepcopy(a)
    rows=[encode_pair(tok,"Add numbers","def add(a,b):\n    return a+b",128),
          encode_pair(tok,"Return zero","return 0",128)]
    batch=collate_examples(rows,tok.pad_token_id,torch.device("cpu"))
    scores=sequence_logprobs(a,batch,chunk_size=3)
    out=b(input_ids=batch["input_ids"],attention_mask=batch["attention_mask"],return_logits=True,use_cache=False).logits
    target=batch["labels"][:,1:]
    token_loss=F.cross_entropy(out[:,:-1].float().transpose(1,2),target,ignore_index=-100,reduction="none")
    expected=-token_loss.sum(1)
    torch.testing.assert_close(scores,expected,atol=2e-5,rtol=1e-6)
    scores.sum().backward()
    expected.sum().backward()
    for p,q in zip(a.parameters(),b.parameters(),strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=1e-5,rtol=1e-5)


def test_preference_filters_and_full_split_keys(tmp_path):
    _,tok=fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    file=tmp_path/"pairs.jsonl"
    file.write_text("\n".join(json.dumps({"prompt":f"Task {i}","chosen":"return 1","rejected":"return 0"}) for i in range(3)),encoding="utf8")
    rows,keys,digest,counts=read_preferences(file,tok,128,1)
    assert len(rows)==1 and len(keys)==3 and counts["beyond_limit"]==2
    file.write_text(json.dumps({"prompt":"Task","chosen":"return 0","rejected":"return 0"}),encoding="utf8")
    with pytest.raises(ValueError,match="identical"):
        read_preferences(file,tok,128,1)


def test_preference_update_resume_frozen_reference_and_export(tmp_path):
    torch.set_num_threads(1)
    source,tok=fixture_model(tmp_path)
    original=OrreryForCausalLM.from_pretrained(source,local_files_only=True).state_dict()
    train,val=tmp_path/"train.jsonl",tmp_path/"val.jsonl"
    train.write_text("\n".join(json.dumps({"prompt":f"Add {i} values","chosen":"def add(a,b):\n    return a+b","rejected":"return 0"}) for i in range(5)),encoding="utf8")
    val.write_text(json.dumps({"prompt":"Combine inputs","chosen":"def add(a,b):\n    return a+b","rejected":"return 0"})+"\n",encoding="utf8")
    common=["--model",str(source),"--train",str(train),"--validation",str(val),"--steps","4","--device","cpu",
            "--attn-backend","auto","--batch-size","2","--grad-accum","2","--max-length","128","--head-chunk-size","16",
            "--warmup","0","--eval-every","2","--save-every","2","--log-every","2","--lr","0.0003"]
    full,resumed=tmp_path/"full",tmp_path/"resumed"
    result=main(common+["--out",str(full)])
    assert result["best_preference_loss"]<0.6931472
    stopped=main(common+["--out",str(resumed),"--stop-after-step","2"])
    assert stopped["step"]==2 and stopped["stopped"]
    main(common+["--out",str(resumed),"--resume",str(resumed/"state.pt")])
    a=OrreryForCausalLM.from_pretrained(full/"last",local_files_only=True)
    b=OrreryForCausalLM.from_pretrained(resumed/"last",local_files_only=True)
    for name,w in a.state_dict().items():
        torch.testing.assert_close(w,b.state_dict()[name],atol=0,rtol=0)
    untouched=OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    for name,w in untouched.state_dict().items():
        torch.testing.assert_close(w,original[name],atol=0,rtol=0)
    assert not torch.equal(a.model.embed_tokens.weight,original["model.embed_tokens.weight"])
    exported=AutoModelForCausalLM.from_pretrained(full/"best",trust_remote_code=True,local_files_only=True)
    exported_tok=AutoTokenizer.from_pretrained(full/"best",local_files_only=True)
    assert exported_tok.chat_template==CHAT_TEMPLATE
    assert exported.get_input_embeddings().weight is exported.get_output_embeddings().weight
