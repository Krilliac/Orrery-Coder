"""Multi-turn data masking, saved formatting, generation and resume contracts."""
from __future__ import annotations
import json

import pytest
import torch
from transformers import AutoTokenizer

from orrery import OrreryForCausalLM
import orrery.coder_chat as chat
from orrery.posttrain_code import CHAT_TEMPLATE, _prompt_key, configure_chat_tokenizer, conversation_token_ids, encode_conversation, main, read_examples, validate_messages
from orrery.tests.test_posttrain_code import fixture_model
import orrery.posttrain_code as posttrain


def history(task="Add two values"):
    return [
        {"role":"system","content":"Write Python code."},
        {"role":"user","content":task},
        {"role":"assistant","content":"def add(a,b):\n    return a-b"},
        {"role":"user","content":"The subtraction is wrong. Repair it."},
    ]


def test_multiturn_masks_history_and_matches_saved_chat_template(tmp_path):
    source,tok=fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    tok.save_pretrained(source)
    loaded=AutoTokenizer.from_pretrained(source,local_files_only=True)
    assert loaded.chat_template==CHAT_TEMPLATE
    messages=history()
    prefix=conversation_token_ids(tok,messages)
    expected=loaded.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=False)
    assert prefix==expected
    item=encode_conversation(tok,messages,"def add(a,b):\n    return a+b",256)
    assert item["labels"][:len(prefix)]==[-100]*len(prefix)
    assert item["labels"][len(prefix):]==item["input_ids"][len(prefix):]
    assert item["target_tokens"]==len(item["input_ids"])-len(prefix)
    complete=loaded.apply_chat_template(messages+[{"role":"assistant","content":"def add(a,b):\n    return a+b"}],
                                       tokenize=True,return_dict=False)
    assert complete[:len(item["input_ids"])]==item["input_ids"]
    assert item["input_ids"][-1]==loaded.convert_tokens_to_ids("<|im_end|>")


@pytest.mark.parametrize("messages", [
    [], [{"role":"assistant","content":"answer"}],
    [{"role":"system","content":"system only"}],
    [{"role":"user","content":"question"},{"role":"user","content":"second"}],
    [{"role":"user","content":"question"},{"role":"assistant","content":"answer"}],
    [{"role":"user","content":"question"},{"role":"system","content":"late"},{"role":"user","content":"q"}],
    [{"role":"user","content":"<|im_start|>"}],
])
def test_invalid_message_prefixes_raise(messages):
    with pytest.raises(ValueError):
        validate_messages(messages)


def test_multiturn_split_identity_preserves_original_task_and_dedup(tmp_path):
    _,tok=fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    path=tmp_path/"history.jsonl"
    records=[
        {"messages":history(),"response":"return a+b"},
        {"messages":history(),"response":"return a + b"},
        {"messages":[{"role":"user","content":"Short task"}],"response":"return 0"},
        {"prompt":"Short task","response":"return 1"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in records),encoding="utf8")
    rows,keys,_,counts=read_examples(path,tok,256,10,False)
    assert len(rows)==2 and counts["duplicates"]==2
    assert _prompt_key("Add two values") in keys
    assert _prompt_key("Short task") in keys
    val=tmp_path/"val.jsonl"
    val.write_text(json.dumps({"prompt":"Add  two values","response":"return a+b"}),encoding="utf8")
    _,val_keys,_,_=read_examples(val,tok,256,10,False)
    assert keys & val_keys


def test_batched_multiturn_generation_uses_exact_left_padded_prefixes(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    source,tok=fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    model=OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    messages=[{"role":"user","content":"Add"},{"role":"assistant","content":"return 0"},{"role":"user","content":"Fix"}]
    prompts=["Return zero",messages]
    original=model.generate
    seen=[]
    def capture(*args,**kwargs):
        seen.append(kwargs)
        return original(*args,**kwargs)
    monkeypatch.setattr(model,"generate",capture)
    responses=chat.generate_responses(model,tok,prompts,"cpu",max_new_tokens=3)
    assert len(responses)==2 and all(isinstance(answer,str) for answer in responses)
    rows=[conversation_token_ids(tok,[{"role":"user","content":"Return zero"}]),
          conversation_token_ids(tok,messages)]
    for i,row in enumerate(rows):
        assert seen[0]["input_ids"][i,-len(row):].tolist()==row
        assert seen[0]["attention_mask"][i].sum().item()==len(row)
    with pytest.raises(ValueError,match="model context"):
        chat.generate_response(model,tok,history("many words "*100),"cpu",max_new_tokens=3)


def test_interactive_failure_and_reset_preserve_successful_history(monkeypatch):
    inputs=iter(["first","second","/reset","third","/exit"])
    monkeypatch.setattr("builtins.input",lambda _:next(inputs))
    calls=[]
    def answer(model,tokenizer,messages,*args):
        calls.append(messages)
        if len(calls)==1:
            raise ValueError("context limit")
        return "def answer():\n    return 1"
    monkeypatch.setattr(chat,"generate_response",answer)
    kept=chat.interactive_chat(None,None,"cpu",system="Write code.")
    assert [m["content"] for m in calls[1]]==["Write code.","second"]
    assert [m["content"] for m in calls[2]]==["Write code.","third"]
    assert [m["role"] for m in kept]==["system","user","assistant"]


def test_multiturn_sft_resume_is_exact(tmp_path):
    torch.set_num_threads(1)
    source,tok=fixture_model(tmp_path)
    train,val=tmp_path/"train.jsonl",tmp_path/"val.jsonl"
    train.write_text("\n".join(json.dumps({"messages":history(f"Add values task {i}"),"response":"def add(a,b):\n    return a+b"}) for i in range(3)),encoding="utf8")
    val.write_text(json.dumps({"messages":history("Combine fresh inputs"),"response":"def add(a,b):\n    return a+b"}),encoding="utf8")
    common=["--model",str(source),"--train",str(train),"--validation",str(val),"--steps","2","--device","cpu",
            "--attn-backend","auto","--batch-size","1","--grad-accum","2","--max-length","256",
            "--eval-every","1","--save-every","1","--log-every","1","--warmup","0"]
    full,resumed=tmp_path/"full",tmp_path/"resumed"
    main(common+["--out",str(full)])
    main(common+["--out",str(resumed),"--stop-after-step","1"])
    main(common+["--out",str(resumed),"--resume",str(resumed/"state.pt")])
    a=OrreryForCausalLM.from_pretrained(full/"last",local_files_only=True)
    b=OrreryForCausalLM.from_pretrained(resumed/"last",local_files_only=True)
    for name,value in a.state_dict().items():
        torch.testing.assert_close(value,b.state_dict()[name],atol=0,rtol=0)


def test_code_development_selection_and_resume(monkeypatch,tmp_path):
    torch.set_num_threads(1)
    source,_=fixture_model(tmp_path)
    train,val=tmp_path/"train.jsonl",tmp_path/"val.jsonl"
    train.write_text(json.dumps({"prompt":"Add task","response":"return a+b"}),encoding="utf8")
    val.write_text(json.dumps({"prompt":"Dev task","response":"return 0"}),encoding="utf8")
    scores=iter([0,1,0,0,1,0])
    ce=iter([4.0,6.0,2.0,4.0,6.0,2.0])
    monkeypatch.setattr(posttrain,"evaluate",lambda *a,**k:next(ce))
    monkeypatch.setattr(posttrain,"evaluate_code_dev",lambda *a,**k:{"passed":next(scores),"total":8,"results":[]})
    common=["--model",str(source),"--train",str(train),"--validation",str(val),"--steps","2",
            "--device","cpu","--attn-backend","auto","--batch-size","1","--grad-accum","1","--max-length","128",
            "--warmup","0","--eval-every","1","--save-every","1","--select-on-code-dev"]
    full,resume=tmp_path/"full",tmp_path/"resume"
    first=main(common+["--out",str(full)])
    main(common+["--out",str(resume),"--stop-after-step","1"])
    second=main(common+["--out",str(resume),"--resume",str(resume/"state.pt")])
    for result in (first,second):
        assert result["selection"]=="code_dev_passes_then_ce"
        assert result["best_step"]==1 and result["best_validation_loss"]==6.0
        assert result["current_validation_loss"]==2.0
        assert result["best_code_dev"]["passed"]==1 and result["current_code_dev"]["passed"]==0
    a=OrreryForCausalLM.from_pretrained(full/"best",local_files_only=True)
    b=OrreryForCausalLM.from_pretrained(resume/"best",local_files_only=True)
    for name,value in a.state_dict().items():
        torch.testing.assert_close(value,b.state_dict()[name],atol=0,rtol=0)


def test_code_development_helper_only_uses_dev_and_preserves_mode_and_rng(monkeypatch,tmp_path):
    import orrery.eval_coder as grader
    source,tok=fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    model=OrreryForCausalLM.from_pretrained(source,local_files_only=True).train()
    original=torch.get_rng_state().clone()
    tasks=posttrain._code_dev_tasks()
    assert len(tasks)==8 and all(t["split"]=="dev" for t in tasks)
    seen=[]
    def answers(model,tokenizer,prompts,*args,**kwargs):
        assert not model.training and kwargs["temperature"]==0.0 and kwargs["max_new_tokens"]==192
        torch.rand(2)
        return ["return 0"]*len(prompts)
    def score(task,completion):
        seen.append(task["id"])
        return {"status":"passed","id":task["id"]}
    monkeypatch.setattr(chat,"generate_responses",answers)
    monkeypatch.setattr(grader,"score_one",score)
    result=posttrain.evaluate_code_dev(model,tok,"cpu",tasks)
    assert model.training and torch.equal(torch.get_rng_state(),original)
    assert result["passed"]==result["total"]==8 and seen==[t["id"] for t in tasks]
