"""Sparse output tuning preserves the dense core and checkpoints only updated weights."""
from __future__ import annotations

import json

import pytest
import torch

from orrery import OrreryForCausalLM
from orrery.checkpointing import load_state_file
from orrery.grow_model import grow_orrery
from orrery.posttrain_code import main
from orrery.sparse_adapters import (configure_sparse_expert_outputs, load_sparse_parameter_state,
                                   sparse_parameter_state)
from orrery.tests.test_posttrain_code import fixture_model


def grown_fixture(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source, tokenizer = fixture_model(tmp_path)
    grown = tmp_path / "grown"
    grow_orrery(source, grown, num_experts=3, num_experts_per_tok=2,
                enable_engram=True, engram_num_buckets=64, engram_dim=16,
                engram_num_heads=4, engram_device="cpu")
    return source, grown, tokenizer


def test_sparse_output_updates_routers_and_every_expert_without_changing_base(tmp_path):
    torch.set_num_threads(1)
    source, path, _ = grown_fixture(tmp_path)
    base = OrreryForCausalLM.from_pretrained(source).eval()
    grown = OrreryForCausalLM.from_pretrained(path).eval()
    torch.manual_seed(734)
    tokens = torch.randint(10, base.config.vocab_size, (2, 24))
    with torch.no_grad():
        torch.testing.assert_close(base(tokens).logits, grown(tokens).logits, atol=0, rtol=0)
    counts = configure_sparse_expert_outputs(grown)
    assert counts["routed_blocks"] == 1 and counts["routers"] == 96
    assert counts["trainable"] < counts["total"]
    frozen = {name: p.detach().clone() for name, p in grown.named_parameters() if not p.requires_grad}
    selected = {name: p.detach().clone() for name, p in grown.named_parameters() if p.requires_grad}
    assert all(".experts." in name and ".down_proj." in name or ".router." in name for name in selected)
    assert grown.model.engram.table.weight.device.type == "cpu"
    assert grown.get_input_embeddings().weight is grown.get_output_embeddings().weight
    opt = torch.optim.AdamW([p for p in grown.parameters() if p.requires_grad], lr=0.01)
    mask = torch.ones_like(tokens)
    mask[1, -7:] = 0
    tokens[1, -7:] = grown.config.pad_token_id
    labels = tokens.clone()
    labels[1, -7:] = -100
    grown.train()
    for _ in range(4):
        opt.zero_grad()
        out = grown(input_ids=tokens, labels=labels, attention_mask=mask, use_cache=False)
        torch.testing.assert_close(out.loss, out.ce_loss + out.aux_loss)
        out.loss.backward()
        assert all(p.grad is None for p in grown.parameters() if not p.requires_grad)
        opt.step()
    params = dict(grown.named_parameters())
    assert all(torch.equal(params[name], value) for name, value in frozen.items())
    assert all(not torch.equal(params[name], value) for name, value in selected.items())
    state = sparse_parameter_state(grown)
    assert state.keys() == selected.keys()
    load_sparse_parameter_state(grown, state)
    invalid = dict(state, **{"lm_head.weight": grown.lm_head.weight.detach()})
    with pytest.raises(ValueError, match="parameter names"):
        load_sparse_parameter_state(grown, invalid)


def test_sparse_cli_resume_is_exact_and_exports_complete_model(tmp_path):
    torch.set_num_threads(1)
    _, source, _ = grown_fixture(tmp_path)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text("\n".join(json.dumps({"prompt": f"Add {i} numbers", "response": "def add(a, b):\n    return a + b"})
                               for i in range(5)), encoding="utf8")
    val.write_text(json.dumps({"prompt": "Combine values", "response": "def add(a, b):\n    return a+b"}), encoding="utf8")
    common = ["--model", str(source), "--train", str(train), "--validation", str(val),
              "--tune", "sparse-expert-outputs", "--steps", "4", "--device", "cpu", "--attn-backend", "auto",
              "--batch-size", "2", "--grad-accum", "1", "--max-length", "128", "--lr", "0.01",
              "--warmup", "0", "--eval-every", "2", "--save-every", "2"]
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    main(common + ["--out", str(full)])
    main(common + ["--out", str(resumed), "--stop-after-step", "2"])
    state = load_state_file(resumed / "state.pt", mmap=True)
    assert state["model_state_kind"] == "sparse-expert-outputs"
    assert all(".down_proj." in key or ".router." in key for key in state["model"])
    assert state["sparse_gradient_steps"] and set(state["sparse_gradient_steps"]) <= set(state["model"])
    assert state["run_config"]["base_model"]["path"] == str(source.resolve())
    main(common + ["--out", str(resumed), "--resume", str(resumed / "state.pt")])
    left = OrreryForCausalLM.from_pretrained(full / "last", local_files_only=True)
    right = OrreryForCausalLM.from_pretrained(resumed / "last", local_files_only=True)
    initial = OrreryForCausalLM.from_pretrained(source, local_files_only=True)
    for key, value in left.state_dict().items():
        torch.testing.assert_close(value, right.state_dict()[key], atol=0, rtol=0)
        if ".experts." not in key and ".router." not in key:
            torch.testing.assert_close(value, initial.state_dict()[key], atol=0, rtol=0)
    assert left.get_input_embeddings().weight is left.get_output_embeddings().weight
    assert (full / "best" / "tokenizer_config.json").is_file()
    with pytest.raises(ValueError, match="dense GQA"):
        main(common + ["--out", str(tmp_path / "bad"), "--causal-right-padding"])


def test_sparse_mode_rejects_dense_or_zero_router_objective(tmp_path):
    source, _ = fixture_model(tmp_path)
    with pytest.raises(ValueError, match="routed experts"):
        configure_sparse_expert_outputs(OrreryForCausalLM.from_pretrained(source))
    _, grown, _ = grown_fixture(tmp_path / "other")
    model = OrreryForCausalLM.from_pretrained(grown)
    model.model.trunk[0].ffn.router_aux_loss_coef = 0
    with pytest.raises(ValueError, match="auxiliary"):
        configure_sparse_expert_outputs(model)
