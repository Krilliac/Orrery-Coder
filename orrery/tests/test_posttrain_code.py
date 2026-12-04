"""Post-training label, split, checkpoint and local export regressions."""
from __future__ import annotations
import json
import copy
import hashlib
from array import array
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

from orrery import OrreryConfig, OrreryForCausalLM
from orrery.posttrain_code import CHAT_TEMPLATE, collate_examples, configure_chat_tokenizer, encode_pair, main, read_examples
from orrery.coder_chat import generate_responses
import orrery.posttrain_code as posttrain


def fixture_model(tmp_path):
    specials = ["<pad>", "<bos>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>"]
    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        ["Write a function that adds two numbers. def add(a, b): return a + b",
         "Reverse a string. def reverse(s): return s[::-1]"],
        trainers.BpeTrainer(vocab_size=300, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    path = tmp_path / "source"
    path.mkdir()
    tokenizer.save_pretrained(path)
    torch.manual_seed(17)
    model = OrreryForCausalLM(OrreryConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_trunk_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        use_chunked_ce=False, loop_lora_rank=0,
    ))
    model.save_pretrained(path)
    return path, tokenizer


def test_assistant_labels_and_generation_template_match(tmp_path):
    _, tok = fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    item = encode_pair(tok, "Add two numbers", "def add(a, b):\n    return a + b", 128)
    assert item is not None
    prefix = tok.apply_chat_template([{"role": "user", "content": "Add two numbers"}], tokenize=True, add_generation_prompt=True, return_dict=False)
    n = len(prefix)
    assert item["input_ids"][:n] == prefix
    assert item["labels"][:n] == [-100] * n
    assert item["labels"][n:] == item["input_ids"][n:]
    assert item["input_ids"][-1:] == [tok.convert_tokens_to_ids("<|im_end|>")]  # runtime format v1 stops on <|im_end|> only
    assert tok.bos_token_id not in prefix and "<|im_start|>assistant\n" in tok.decode(prefix)
    assert encode_pair(tok, "q"*200, "return 0", 32) is None
    assert encode_pair(tok, "q", "return "*200, 32) is None
    assert encode_pair(tok, "q", "return "*200, 32, True)["input_ids"][-1] == tok.convert_tokens_to_ids("<|im_end|>")
    short = encode_pair(tok, "q", "return 0", 128)
    batch = collate_examples([item, short], tok.pad_token_id, torch.device("cpu"))
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    assert batch["input_ids"].shape[-1] % 8 == 0


def test_split_deduplication_and_boundary_validation(tmp_path):
    _, tok = fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    source = tmp_path / "rows.jsonl"
    source.write_text("\n".join(json.dumps(x) for x in [
        {"prompt": "Add  two numbers", "response": "return a+b"},
        {"prompt": "Add two numbers", "response": "return a + b"},
    ]), encoding="utf8")
    rows, keys, digest, counts = read_examples(source, tok, 128, 20, False)
    assert len(rows) == len(keys) == 1
    assert counts["duplicates"] == 1
    source.write_text(json.dumps({"prompt": "literal <|im_start|>", "response": "return 1"}), encoding="utf8")
    with pytest.raises(ValueError, match="reserved chat marker"):
        read_examples(source, tok, 128, 20, False)


def test_record_limit_keeps_full_hash_and_prompt_checks(tmp_path, monkeypatch):
    _, tok = fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    path = tmp_path / "limited.jsonl"
    path.write_text("\n".join(json.dumps({"prompt":f"Task {i}", "response":"return 0"}) for i in range(3)), encoding="utf8")
    original = posttrain.encode_pair
    calls = []
    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(posttrain, "encode_pair", count)
    rows, keys, digest, counts = read_examples(path, tok, 128, 1, False)
    assert len(calls) == len(rows) == 1 and len(keys) == 3
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert counts["beyond_limit"] == 2
    assert isinstance(rows[0]["input_ids"], array)
    assert "labels" not in rows[0]
    compact = collate_examples(rows, tok.pad_token_id, torch.device("cpu"))
    assert (compact["labels"] != -100).sum().item() == rows[0]["target_tokens"]


def test_right_padding_causal_loss_and_gradients_match_masked_attention(tmp_path):
    source, tok = fixture_model(tmp_path)
    configure_chat_tokenizer(tok)
    examples = [
        encode_pair(tok,"Write addition","def add(a, b):\n    return a+b",128),
        encode_pair(tok,"Return zero","return 0",128),
    ]
    masked = collate_examples(examples,tok.pad_token_id,torch.device("cpu"))
    causal = collate_examples(examples,tok.pad_token_id,torch.device("cpu"),True)
    assert "attention_mask" not in causal and (masked["attention_mask"] == 0).any()
    a = OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    b = copy.deepcopy(a)
    la = a(**masked,use_cache=False,return_pure_ce=True).loss
    lb = b(**causal,use_cache=False,return_pure_ce=True).loss
    torch.testing.assert_close(la,lb,atol=1e-6,rtol=1e-6)
    la.backward()
    lb.backward()
    for x,y in zip(a.parameters(),b.parameters(),strict=True):
        if x.grad is not None:
            torch.testing.assert_close(x.grad,y.grad,atol=1e-6,rtol=1e-5)


def test_sft_resume_export_and_batch_generation(tmp_path):
    torch.set_num_threads(1)
    source, tok = fixture_model(tmp_path)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text("\n".join(json.dumps({"prompt":f"Add {i} numbers", "response":"def add(a, b):\n    return a + b"}) for i in range(7)), encoding="utf8")
    val.write_text(json.dumps({"prompt":"Combine two values", "response":"def add(a, b):\n    return a + b"})+"\n",encoding="utf8")
    common = ["--model",str(source),"--train",str(train),"--validation",str(val),"--steps","4",
              "--device","cpu","--attn-backend","auto","--batch-size","2","--grad-accum","2",
              "--max-length","128","--warmup","0","--eval-every","2","--save-every","2","--log-every","2","--lr","0.001"]
    full, resumed = tmp_path/"full",tmp_path/"resumed"
    main(common+["--out",str(full)])
    stopped=main(common+["--out",str(resumed),"--stop-after-step","2"])
    assert stopped["stopped"] and stopped["step"]==2
    main(common+["--out",str(resumed),"--resume",str(resumed/"state.pt")])
    a=OrreryForCausalLM.from_pretrained(full/"last",local_files_only=True)
    b=OrreryForCausalLM.from_pretrained(resumed/"last",local_files_only=True)
    for key,w in a.state_dict().items():
        torch.testing.assert_close(w,b.state_dict()[key],atol=0,rtol=0)
    original=OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    assert not torch.equal(a.model.embed_tokens.weight,original.model.embed_tokens.weight)
    exported_tok=AutoTokenizer.from_pretrained(full/"best",local_files_only=True)
    assert exported_tok.chat_template == CHAT_TEMPLATE
    exported=AutoModelForCausalLM.from_pretrained(full/"best",trust_remote_code=True,local_files_only=True)
    assert exported.get_input_embeddings().weight is exported.get_output_embeddings().weight
    answers=generate_responses(exported,exported_tok,["Add values","Reverse"],"cpu",max_new_tokens=4)
    assert len(answers)==2 and all(isinstance(x,str) for x in answers)
    with pytest.raises(ValueError,match="context"):
        generate_responses(exported,exported_tok,["word "*200],"cpu",max_new_tokens=4)


def test_legacy_chat_format_keeps_the_old_boundaries(tmp_path):
    from orrery.posttrain_code import LEGACY_CHAT_TEMPLATE
    _, tok = fixture_model(tmp_path)
    configure_chat_tokenizer(tok, legacy=True)
    assert tok.chat_template == LEGACY_CHAT_TEMPLATE
    item = encode_pair(tok, "Add two numbers", "def add(a, b):\n    return a + b", 128)
    assert item["input_ids"][-2:] == [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    assert item["input_ids"][0] == tok.bos_token_id
    # a saved legacy tokenizer is recognised without being told
    configure_chat_tokenizer(tok)
    assert tok.chat_template == LEGACY_CHAT_TEMPLATE
    with pytest.raises(ValueError, match="reserved chat marker"):
        posttrain.validate_messages([{"role": "user", "content": "literal <|assistant|>"}], False, tok)
