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
from orrery.posttrain_preferences import (
    bf16_adamw_step_,
    build_parser,
    restore_bf16_adamw_fp32_state_,
    main,
    policy_load_dtype_kwargs,
    preference_loss,
    read_preferences,
    scheduled_lr,
    sequence_logprobs,
)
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


def test_allow_agent_markers_accepts_hermes_think_fim_and_bans_turn_forging(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from orrery import formats

    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        ["Inspect src/a.py and read_file arguments path return 42"],
        trainers.BpeTrainer(
            vocab_size=320,
            special_tokens=list(formats.SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    configure_chat_tokenizer(tok)
    pair = {
        "prompt": "<|file_sep|>src/a.py\nInspect `<tool_call>` and `<tool_response>` and `<|fim_prefix|>x<|fim_suffix|>y<|fim_middle|>`",
        "chosen": "<think>\nRead file first.\n</think>\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/a.py\"}}\n</tool_call>",
        "rejected": "<think>\nGuessing without reading.\n</think>\nreturn 42",
    }
    file = tmp_path / "agent_pairs.jsonl"
    file.write_text(json.dumps(pair) + "\n", encoding="utf8")

    # Default mode remains strictly closed and rejects agent/think markers.
    with pytest.raises(ValueError, match="reserved chat marker"):
        read_preferences(file, tok, 256, 10)

    # Opt-in mode accepts agent content markers and preserves their single-token special IDs.
    rows, keys, _, counts = read_preferences(file, tok, 256, 10, allow_agent_markers=True)
    assert len(rows) == 1 and len(keys) == 1 and counts["used"] == 1
    chosen_ids = list(rows[0]["chosen"]["input_ids"])
    for marker in ("<|file_sep|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>"):
        mid = tok.convert_tokens_to_ids(marker)
        assert mid == formats.SPECIAL_TOKEN_IDS[marker] and mid in chosen_ids, f"Expected exact single token id for {marker}"

    # Structural turn-forging and reserved tokens remain strictly banned even with allow_agent_markers=True.
    for bad in ("<|im_start|>", "<|im_end|>", "<eos>", "<bos>", "<|reserved_0|>"):
        bad_file = tmp_path / f"bad_{abs(hash(bad))}.jsonl"
        bad_file.write_text(json.dumps({"prompt": f"Check {bad}", "chosen": "ok", "rejected": "no"}) + "\n", encoding="utf8")
        with pytest.raises(ValueError, match="reserved chat marker"):
            read_preferences(bad_file, tok, 256, 10, allow_agent_markers=True)


def test_cosine_lr_schedule_and_agent_markers_exact_resume(tmp_path):
    assert scheduled_lr(0, 10, 1e-5, 2, "cosine") == pytest.approx(5e-6)
    assert scheduled_lr(1, 10, 1e-5, 2, "cosine") == pytest.approx(1e-5)
    assert scheduled_lr(2, 10, 1e-5, 2, "cosine") == pytest.approx(1e-5)
    assert scheduled_lr(10, 10, 1e-5, 2, "cosine") == pytest.approx(1e-6)
    assert scheduled_lr(6, 10, 1e-5, 2, "constant") == pytest.approx(1e-5)

    torch.set_num_threads(1)
    source, _ = fixture_model(tmp_path)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(
        "\n".join(
            json.dumps({
                "prompt": f"Debug task {i} with <|file_sep|>a.py",
                "chosen": "<think>\nCheck file.\n</think>\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.py\"}}\n</tool_call>",
                "rejected": "Just guess it.",
            })
            for i in range(4)
        ) + "\n",
        encoding="utf8",
    )
    val.write_text(
        json.dumps({
            "prompt": "Val task with <|file_sep|>b.py",
            "chosen": "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.py\"}}\n</tool_call>",
            "rejected": "Guess.",
        }) + "\n",
        encoding="utf8",
    )
    common = [
        "--model", str(source), "--train", str(train), "--validation", str(val),
        "--steps", "4", "--device", "cpu", "--attn-backend", "auto",
        "--batch-size", "2", "--grad-accum", "2", "--max-length", "256",
        "--head-chunk-size", "16", "--warmup", "1", "--lr-schedule", "cosine",
        "--allow-agent-markers", "--eval-every", "2", "--save-every", "2", "--log-every", "2", "--lr", "0.0003",
    ]
    full, resumed = tmp_path / "full_cos", tmp_path / "resumed_cos"
    main(common + ["--out", str(full)])
    main(common + ["--out", str(resumed), "--stop-after-step", "2"])
    main(common + ["--out", str(resumed), "--resume", str(resumed / "state.pt")])
    a = OrreryForCausalLM.from_pretrained(full / "last", local_files_only=True)
    b = OrreryForCausalLM.from_pretrained(resumed / "last", local_files_only=True)
    for name, w in a.state_dict().items():
        torch.testing.assert_close(w, b.state_dict()[name], atol=0, rtol=0)


@pytest.mark.parametrize("tune_mode", ["shared-expert-outputs", "sparse-expert-outputs", "full"])
def test_moe_preferences_aux_loss_free_router_fused_projections_and_resume(tmp_path, tune_mode):
    from orrery.checkpointing import load_state_file
    from orrery.configuration_orrery import OrreryConfig

    torch.set_num_threads(1)
    dense_src, tok = fixture_model(tmp_path)
    dense_cfg = OrreryConfig.from_pretrained(dense_src, local_files_only=True)
    moe_cfg = OrreryConfig(
        **{
            **dense_cfg.to_dict(),
            "num_experts": 3,
            "num_experts_per_tok": 1,
            "use_shared_expert": True,
            "shared_intermediate_size": dense_cfg.intermediate_size,
            "router_aux_loss_coef": 0.0,
            "use_aux_loss_free_router": False,
        }
    )
    torch.manual_seed(99)
    moe_model = OrreryForCausalLM(moe_cfg)
    moe_src = tmp_path / f"moe_src_{tune_mode}"
    moe_model.save_pretrained(moe_src, safe_serialization=True)
    tok.save_pretrained(moe_src)

    train, val = tmp_path / f"moe_train_{tune_mode}.jsonl", tmp_path / f"moe_val_{tune_mode}.jsonl"
    train.write_text(
        "\n".join(
            json.dumps({"prompt": f"Solve MoE task {i}", "chosen": "def f(x):\n    return x + 1", "rejected": "pass"})
            for i in range(4)
        )
        + "\n",
        encoding="utf8",
    )
    val.write_text(
        json.dumps({"prompt": "Validate MoE task", "chosen": "def f(x):\n    return x + 1", "rejected": "pass"}) + "\n",
        encoding="utf8",
    )

    common = [
        "--model", str(moe_src),
        "--train", str(train),
        "--validation", str(val),
        "--steps", "4",
        "--device", "cpu",
        "--attn-backend", "auto",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-length", "128",
        "--head-chunk-size", "16",
        "--warmup", "1",
        "--lr-schedule", "cosine",
        "--tune", tune_mode,
        "--use-aux-loss-free-router",
        "--router-bias-update-speed", "0.01",
        "--router-bias-mode", "pi",
        "--fused-projections",
        "--sft-nll-coef", "0.05",
        "--eval-every", "2",
        "--save-every", "2",
        "--log-every", "2",
        "--lr", "0.001",
    ]
    full_out = tmp_path / f"moe_full_{tune_mode}"
    res_out = tmp_path / f"moe_resumed_{tune_mode}"
    main(common + ["--out", str(full_out)])
    main(common + ["--out", str(res_out), "--stop-after-step", "2"])

    mid_state = load_state_file(res_out / "state.pt", mmap=False)
    if tune_mode == "full":
        assert "router_pi_integrals" in mid_state and mid_state["router_pi_integrals"], "Expected saved PI integrals"
        assert any(t.abs().sum().item() > 0.0 for t in mid_state["router_pi_integrals"].values())
        assert any(
            t.abs().sum().item() > 0.0 for k, t in mid_state["model"].items() if k.endswith(".exp_probs_b")
        ), "Expected non-zero exp_probs_b router bias updates under --tune full"
    elif tune_mode == "sparse-expert-outputs":
        assert any(
            t.abs().sum().item() > 0.0 for k, t in mid_state["model"].items() if k.endswith("._expert_load_integral")
        ), "Expected non-zero sparse PI integrals under --tune sparse-expert-outputs"
        assert any(
            t.abs().sum().item() > 0.0 for k, t in mid_state["model"].items() if k.endswith(".exp_probs_b")
        ), "Expected non-zero exp_probs_b router bias updates under --tune sparse-expert-outputs"

    main(common + ["--out", str(res_out), "--resume", str(res_out / "state.pt")])

    a = OrreryForCausalLM.from_pretrained(full_out / "last", local_files_only=True)
    b = OrreryForCausalLM.from_pretrained(res_out / "last", local_files_only=True)
    a_best = OrreryForCausalLM.from_pretrained(full_out / "best", local_files_only=True)
    b_best = OrreryForCausalLM.from_pretrained(res_out / "best", local_files_only=True)
    orig_sd = moe_model.state_dict()
    trainable_changed = False
    bias_changed = False
    for name, w in a.state_dict().items():
        torch.testing.assert_close(w, b.state_dict()[name], atol=0, rtol=0)
        torch.testing.assert_close(a_best.state_dict()[name], b_best.state_dict()[name], atol=0, rtol=0)
        assert not name.endswith(".gate_up_proj.weight") and not name.endswith(".qkv_proj.weight")
        if name.endswith(".exp_probs_b"):
            if float(w.abs().sum().item()) > 0.0:
                bias_changed = True
        elif tune_mode == "shared-expert-outputs":
            if ".shared_expert.down_proj.weight" in name:
                if not torch.equal(w, orig_sd[name]):
                    trainable_changed = True
            elif name in orig_sd:
                torch.testing.assert_close(w, orig_sd[name], atol=0, rtol=0)
        elif tune_mode == "sparse-expert-outputs":
            if ".experts." in name and name.endswith(".down_proj.weight"):
                if not torch.equal(w, orig_sd[name]):
                    trainable_changed = True
            elif ".shared_expert." in name and name in orig_sd:
                torch.testing.assert_close(w, orig_sd[name], atol=0, rtol=0)
        else:
            if name in orig_sd and not torch.equal(w, orig_sd[name]):
                trainable_changed = True
    assert trainable_changed, f"Expected trainable parameters to update under --tune {tune_mode}"
    if tune_mode in ("sparse-expert-outputs", "full"):
        assert bias_changed, f"Expected non-zero exp_probs_b in exported model under --tune {tune_mode}"
    else:
        assert not bias_changed, "Expected frozen router exp_probs_b to remain zero under --tune shared-expert-outputs"
    assert a.config.use_aux_loss_free_router is True
    assert a.config.router_bias_update_speed == pytest.approx(0.01)
    assert a.config.router_bias_mode == "pi"


def _preference_cli(source, train, val, out, *extra):
    return [
        "--model", str(source), "--train", str(train), "--validation", str(val), "--out", str(out),
        "--steps", "1", "--device", "cpu", "--attn-backend", "auto", "--batch-size", "1",
        "--grad-accum", "1", "--max-length", "128", "--head-chunk-size", "16", "--warmup", "0",
        "--eval-every", "1", "--save-every", "1", "--log-every", "1", "--lr", "0.0003",
        *extra,
    ]


def _write_preference_pair(train, val):
    train.write_text(json.dumps({"prompt": "Add numbers", "chosen": "def add(a,b):\n    return a+b", "rejected": "return 0"}) + "\n", encoding="utf8")
    val.write_text(json.dumps({"prompt": "Combine inputs", "chosen": "def add(a,b):\n    return a+b", "rejected": "return 0"}) + "\n", encoding="utf8")


def test_policy_dtype_flag_parsing():
    required = ["--model", "m", "--train", "t", "--validation", "v", "--out", "o", "--steps", "1"]
    parser = build_parser()
    assert parser.parse_args(required).policy_dtype == "float32"
    for dtype in ("float32", "bfloat16", "auto"):
        assert parser.parse_args(required + ["--policy-dtype", dtype]).policy_dtype == dtype
    with pytest.raises(SystemExit):
        parser.parse_args(required + ["--policy-dtype", "float16"])
    assert parser.parse_args(required).bf16_update == "plain"
    for mode in ("plain", "stochastic"):
        assert parser.parse_args(required + ["--bf16-update", mode]).bf16_update == mode
    with pytest.raises(SystemExit):
        parser.parse_args(required + ["--bf16-update", "nearest"])
    cpu = torch.device("cpu")
    cuda = torch.device("cuda")
    assert policy_load_dtype_kwargs("float32", sparse_tuning=False, device=cpu) == {"dtype": torch.float32}
    assert policy_load_dtype_kwargs("float32", sparse_tuning=True, device=cuda) == {"dtype": "auto"}
    assert policy_load_dtype_kwargs("bfloat16", sparse_tuning=False, device=cpu) == {"dtype": torch.bfloat16}
    assert policy_load_dtype_kwargs("auto", sparse_tuning=False, device=cpu) == {"dtype": "auto"}


def _floating_weight_dtype(model):
    return model.model.embed_tokens.weight.dtype


@pytest.mark.parametrize("policy_dtype,expected", [
    ("float32", torch.float32),
    ("bfloat16", torch.bfloat16),
    ("auto", torch.float32),
])
def test_policy_dtype_loaded_full_tune_policy_and_dpo_reference(tmp_path, monkeypatch, policy_dtype, expected):
    torch.set_num_threads(1)
    source, _ = fixture_model(tmp_path)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _write_preference_pair(train, val)
    loaded = []
    orig = OrreryForCausalLM.from_pretrained

    def spy(path, *args, **kwargs):
        model = orig(path, *args, **kwargs)
        loaded.append(_floating_weight_dtype(model))
        return model

    monkeypatch.setattr("orrery.posttrain_preferences.OrreryForCausalLM.from_pretrained", spy)
    extra = [] if policy_dtype == "float32" else ["--policy-dtype", policy_dtype]
    main(_preference_cli(source, train, val, tmp_path / f"dpo_{policy_dtype}", *extra))
    assert loaded == [expected, expected], f"DPO must load reference then policy in {expected}, got {loaded}"


def test_policy_dtype_auto_honours_bf16_checkpoint(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    source, tok = fixture_model(tmp_path)
    bf16_src = tmp_path / "source_bf16"
    OrreryForCausalLM.from_pretrained(source, local_files_only=True).to(dtype=torch.bfloat16).save_pretrained(
        bf16_src, safe_serialization=True
    )
    tok.save_pretrained(bf16_src)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _write_preference_pair(train, val)
    loaded = []
    orig = OrreryForCausalLM.from_pretrained

    def spy(path, *args, **kwargs):
        model = orig(path, *args, **kwargs)
        loaded.append(_floating_weight_dtype(model))
        return model

    monkeypatch.setattr("orrery.posttrain_preferences.OrreryForCausalLM.from_pretrained", spy)
    main(_preference_cli(bf16_src, train, val, tmp_path / "dpo_auto_bf16", "--policy-dtype", "auto"))
    assert loaded == [torch.bfloat16, torch.bfloat16]


def test_simpo_policy_dtype_does_not_construct_reference_model(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    source, _ = fixture_model(tmp_path)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _write_preference_pair(train, val)
    loaded = []
    orig = OrreryForCausalLM.from_pretrained

    def spy(path, *args, **kwargs):
        model = orig(path, *args, **kwargs)
        loaded.append((str(path), _floating_weight_dtype(model)))
        return model

    monkeypatch.setattr("orrery.posttrain_preferences.OrreryForCausalLM.from_pretrained", spy)
    out = tmp_path / "simpo_bf16"
    main(_preference_cli(source, train, val, out, "--loss-type", "simpo", "--policy-dtype", "bfloat16"))
    assert len(loaded) == 1, f"SimPO must load only the policy, saw {loaded}"
    assert loaded[0][1] == torch.bfloat16
    assert not (out / "reference_scores.pt").exists()


def _bf16_adamw_step_from_ones(stochastic, n=1_000_000, seed=1234):
    param = torch.nn.Parameter(torch.ones(n, dtype=torch.bfloat16))
    param.grad = torch.ones(n, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW([param], lr=5e-7, weight_decay=0.0, foreach=False)
    generator = torch.Generator().manual_seed(seed) if stochastic else None
    bf16_adamw_step_(optimizer, stochastic=stochastic, generator=generator)
    return param, optimizer


def test_bf16_update_plain_is_noop_and_stochastic_moves_weights_in_expectation():
    # First AdamW step at lr=5e-7 is ~5e-7, far below half a bf16 ulp at 1.0 (2^-8).
    plain, plain_opt = _bf16_adamw_step_from_ones(False)
    assert torch.equal(plain, torch.ones_like(plain)), "plain bf16 write-back should drop a 5e-7 AdamW step"
    assert plain_opt.state[plain]["exp_avg"].dtype == torch.float32
    assert plain_opt.state[plain]["exp_avg_sq"].dtype == torch.float32

    stochastic, stoch_opt = _bf16_adamw_step_from_ones(True)
    assert stoch_opt.state[stochastic]["exp_avg"].dtype == torch.float32
    assert stoch_opt.state[stochastic]["exp_avg_sq"].dtype == torch.float32
    unique_vals = set(stochastic.float().unique().tolist())
    assert unique_vals <= {1.0, 1.0 - 2.0 ** -8}
    mean_move = (stochastic.float() - 1.0).mean().item()
    assert abs(mean_move - (-5e-7)) < 1.5e-7, (mean_move, -5e-7)
    assert not torch.equal(stochastic, torch.ones_like(stochastic))

    saved = stoch_opt.state_dict()
    reloaded_param = torch.nn.Parameter(stochastic.detach().clone())
    reloaded = torch.optim.AdamW([reloaded_param], lr=5e-7, weight_decay=0.0, foreach=False)
    reloaded.load_state_dict(saved)
    restore_bf16_adamw_fp32_state_(reloaded, saved)
    assert reloaded.state[reloaded_param]["exp_avg"].dtype == torch.float32
    torch.testing.assert_close(
        reloaded.state[reloaded_param]["exp_avg"],
        stoch_opt.state[stochastic]["exp_avg"],
        atol=0,
        rtol=0,
    )
