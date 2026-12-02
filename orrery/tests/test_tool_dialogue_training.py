"""Native tool-role formatting and answer-only tuning preserve the text training contract."""
import json

import pytest
import torch
from transformers import AutoTokenizer

from orrery import OrreryForCausalLM
import orrery.coder_chat as chat
from orrery.posttrain_code import CHAT_TEMPLATE, TOOL_CHAT_TEMPLATE, configure_chat_tokenizer, conversation_token_ids, encode_conversation, main, validate_messages
from orrery.tests.test_posttrain_code import fixture_model
from orrery.tool_protocol import TOOL_SYSTEM, observation_content, wire


def tool_fixture(tmp_path):
    source,tok=fixture_model(tmp_path)
    tok.add_special_tokens({"additional_special_tokens":["<|tool|>"]})
    model=OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    model.resize_token_embeddings(len(tok),mean_resizing=False)
    model.config.max_position_embeddings=1024
    model.save_pretrained(source)
    tok.save_pretrained(source)
    return source,tok


def dialogue(prompt="Fix addition"):
    return [
        {"role":"system","content":TOOL_SYSTEM},
        {"role":"user","content":prompt},
        {"role":"assistant","content":wire({"tool":"read","args":{"path":"main.py"}})},
        {"role":"tool","content":observation_content({"tool":"read","ok":True,"stdout":"def add(a,b): return a-b\n# literal <|user|>"})},
    ]


def test_tool_observation_is_native_visible_and_only_next_action_is_supervised(tmp_path):
    source,tok=tool_fixture(tmp_path)
    original_size=len(tok)
    configure_chat_tokenizer(tok,True)
    assert len(tok)==original_size
    messages=dialogue()
    target=wire({"tool":"edit","args":{"path":"main.py","old":"return a-b","new":"return a+b"}})
    row=encode_conversation(tok,messages,target,1024,tool_mode=True)
    prefix=conversation_token_ids(tok,messages,True)
    assert tok.convert_tokens_to_ids("<|tool|>") in prefix
    assert row["labels"][:len(prefix)]==[-100]*len(prefix)
    assert row["labels"][len(prefix):]==row["input_ids"][len(prefix):]
    assert "def add" in tok.decode(prefix)
    assert "u003c" in messages[-1]["content"]
    tok.save_pretrained(source)
    restored=AutoTokenizer.from_pretrained(source,local_files_only=True)
    configure_chat_tokenizer(restored)
    assert restored.chat_template==TOOL_CHAT_TEMPLATE
    expected=restored.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=False)
    assert expected==prefix
    ordinary=[{"role":"user","content":"Write addition"},{"role":"assistant","content":"return a+b"},{"role":"user","content":"Improve it"}]
    rendered=restored.apply_chat_template(ordinary,tokenize=False,add_generation_prompt=True)
    restored.chat_template=CHAT_TEMPLATE
    assert rendered==restored.apply_chat_template(ordinary,tokenize=False,add_generation_prompt=True)
    configure_chat_tokenizer(restored,False)
    assert restored.chat_template==CHAT_TEMPLATE


@pytest.mark.parametrize("messages",[
    [{"role":"user","content":"q"},{"role":"tool","content":'{"tool":"read"}'}],
    [{"role":"user","content":"q"},{"role":"assistant","content":"I read a file"},{"role":"tool","content":'{"tool":"read"}'}],
    [{"role":"user","content":"q"},{"role":"assistant","content":'{"tool":"tests","args":{}}'},{"role":"tool","content":'{"tool":"read"}'}],
    [{"role":"user","content":"q"},{"role":"assistant","content":'{"tool":"final","args":{"answer":"done","confidence":"low"}}'},{"role":"tool","content":'{"tool":"final"}'}],
])
def test_invalid_tool_observation_sequences_fail(messages):
    with pytest.raises(ValueError):
        validate_messages(messages,True)


def test_default_rejects_tool_role_and_saved_tool_generation_preserves_it(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    source,tok=tool_fixture(tmp_path)
    with pytest.raises(ValueError):
        validate_messages(dialogue())
    model=OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    configure_chat_tokenizer(tok,True)
    tok.save_pretrained(source)
    loaded=AutoTokenizer.from_pretrained(source,local_files_only=True)
    seen=[]
    original=model.generate
    def capture(*args,**kwargs):
        seen.append(kwargs["input_ids"])
        return original(*args,**kwargs)
    monkeypatch.setattr(model,"generate",capture)
    answers=chat.generate_responses(model,loaded,[dialogue(),"Write code"],"cpu",max_new_tokens=3)
    assert loaded.chat_template==TOOL_CHAT_TEMPLATE and len(answers)==2
    expected=conversation_token_ids(loaded,dialogue(),True)
    assert seen[0][0,-len(expected):].tolist()==expected


def test_tool_sft_resume_uses_same_native_template(tmp_path):
    torch.set_num_threads(1)
    source,tok=tool_fixture(tmp_path)
    train,val=tmp_path/"train.jsonl",tmp_path/"val.jsonl"
    response=wire({"tool":"tests","args":{}})
    train.write_text("\n".join(json.dumps({"messages":dialogue(f"Repair task {i}"),"response":response}) for i in range(2)),encoding="utf8")
    val.write_text(json.dumps({"messages":dialogue("Independent repair task"),"response":response}),encoding="utf8")
    common=["--model",str(source),"--train",str(train),"--validation",str(val),"--steps","2","--device","cpu","--attn-backend","auto",
            "--batch-size","1","--grad-accum","1","--max-length","1024","--warmup","0","--eval-every","1","--save-every","1",
            "--tool-dialogues","--causal-right-padding","--compute-microbatch","1","--padding-multiple","8"]
    full,resume=tmp_path/"full",tmp_path/"resume"
    main(common+["--out",str(full)])
    main(common+["--out",str(resume),"--stop-after-step","1"])
    main(common+["--out",str(resume),"--resume",str(resume/"state.pt")])
    a=OrreryForCausalLM.from_pretrained(full/"last",local_files_only=True)
    b=OrreryForCausalLM.from_pretrained(resume/"last",local_files_only=True)
    for name,tensor in a.state_dict().items():
        torch.testing.assert_close(tensor,b.state_dict()[name],atol=0,rtol=0)
    cfg=json.loads((full/"best"/"posttraining.json").read_text(encoding="utf8"))["run_config"]
    assert cfg["tool_dialogues"] and cfg["chat_template"]==TOOL_CHAT_TEMPLATE
    loaded=AutoTokenizer.from_pretrained(full/"best",local_files_only=True)
    assert loaded.chat_template==TOOL_CHAT_TEMPLATE
