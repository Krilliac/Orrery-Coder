"""Tiny real CPU optimizer/resume/native-export checks; no operational weights."""

import json
import struct

import pytest
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from orrery import OrreryConfig, OrreryForCausalLM
from orrery.checkpointing import load_state_file
from orrery.grow_model import grow_orrery
from orrery.posttrain_code import main
from orrery.sparse_adapters import load_sparse_parameter_state, sparse_parameter_state
from orrery.sparse_lowrank import (
    LowRankDownProjection,
    configure_sparse_lowrank,
    export_sparse_lowrank,
    lowrank_base_identity,
    main as verify_main,
    verify_lowrank_updates,
)
from orrery.tests.test_posttrain_code import fixture_model


def source_fixture(root, *, bf16=False, top_k=2):
    root.mkdir(parents=True, exist_ok=True)
    dense, tokenizer = fixture_model(root)
    path = root / "grown"
    grow_orrery(
        dense,
        path,
        num_experts=5,
        num_experts_per_tok=top_k,
        enable_engram=True,
        engram_num_buckets=64,
        engram_dim=16,
        engram_num_heads=4,
        engram_device="cpu",
    )
    model = OrreryForCausalLM.from_pretrained(path, local_files_only=True)
    if bf16:
        model.to(torch.bfloat16)
        model.save_pretrained(path)
    return path, tokenizer, model


@pytest.mark.parametrize("rank", [8, 16])
def test_all_five_experts_fp32_masters_frozen_core_and_cpu_lookup(tmp_path, rank):
    torch.set_num_threads(1)
    _, _, model = source_fixture(tmp_path, bf16=True)
    model.eval()
    tokens = torch.tensor([[11, 14, 22, 29, 31, 18]])
    with torch.no_grad():
        before = model(tokens, use_cache=False, return_logits=True).logits.clone()
    native = {name: param.detach().clone() for name, param in model.named_parameters()}
    counts = configure_sparse_lowrank(model, rank, True)
    assert counts["routed_experts"] == 5 and counts["adapter_matrices"] == 10
    assert counts["low_rank_factors"] == 5 * rank * (32 + 64)
    assert counts["routers"] == 5 * 32 and counts["engram_val_proj"] == 32 * 16
    assert all(param.dtype == torch.float32 for param in model.parameters() if param.requires_grad)
    assert model.model.engram.table.weight.device.type == "cpu"
    assert not model.model.engram.table.weight.requires_grad
    with torch.no_grad():
        torch.testing.assert_close(
            before, model(tokens, use_cache=False, return_logits=True).logits, atol=0, rtol=0
        )
    ffn = model.model.trunk[0].ffn
    with torch.no_grad():
        ffn.router.weight.zero_()
        for index in range(5):
            ffn.router.weight[index, index] = 10
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0)
    # Five distinct routing winners exercise every configured expert under top2.
    inputs = torch.eye(32, dtype=torch.bfloat16)[:5].reshape(1, 5, 32)
    for _ in range(3):
        optimizer.zero_grad()
        output, aux = ffn(inputs)
        loss = (output.float() - 1).square().mean() + aux
        loss.backward()
        for expert in ffn.experts:
            assert isinstance(expert.down_proj, LowRankDownProjection)
            assert expert.down_proj.lora_A.grad is not None
            assert expert.down_proj.lora_B.grad is not None
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        optimizer.step()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert torch.equal(param, native[name])
    assert all(torch.count_nonzero(expert.down_proj.lora_B).item() > 0 for expert in ffn.experts)


@pytest.mark.parametrize("bf16", [False, True])
def test_streamed_native_merge_reload_cache_and_small_slab_contract(tmp_path, bf16):
    torch.set_num_threads(1)
    _, tokenizer, model = source_fixture(tmp_path / "source", bf16=bf16)
    configure_sparse_lowrank(model, 8, True)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(0.002)
    tokens = torch.tensor([[11, 14, 22, 29, 31, 18]])
    model.eval()
    with torch.no_grad():
        expected = model(tokens, use_cache=False, return_logits=True).logits.float()
    snapshot = {name: param.detach().clone() for name, param in model.named_parameters()}
    export = tmp_path / "native"
    stats = export_sparse_lowrank(
        model, tokenizer, export, {"method": "tiny-test"}, role="last", chunk_bytes=256, shard_bytes=2048
    )
    assert stats["max_native_chunk_bytes"] <= 256
    assert stats["max_merge_slab_elements"] * 16 <= 256
    assert stats["cpu_merge"] and not stats["full_model_copy"] and not stats["gpu_delta_matrix"]
    for name, param in model.named_parameters():
        assert torch.equal(param, snapshot[name])
    index = json.loads((export / "model.safetensors.index.json").read_text())
    assert not any(".lora_" in name for name in index["weight_map"])
    for filename in set(index["weight_map"].values()):
        with safe_open(export / filename, framework="pt") as reader:
            if bf16:
                assert all(reader.get_slice(name).get_dtype() == "BF16" for name in reader.keys())
    loaded = OrreryForCausalLM.from_pretrained(export, local_files_only=True, torch_dtype="auto").eval()
    assert not any(isinstance(module, LowRankDownProjection) for module in loaded.modules())
    assert loaded.get_input_embeddings().weight is loaded.get_output_embeddings().weight
    assert loaded.model.engram.table.weight.device.type == "cpu"
    for original, merged in zip(
        model.model.trunk[0].ffn.experts, loaded.model.trunk[0].ffn.experts, strict=True
    ):
        projection = original.down_proj
        mathematical_weight = (projection.weight.float() + projection.lora_B @ projection.lora_A).to(
            projection.weight.dtype
        )
        torch.testing.assert_close(
            merged.down_proj.weight,
            mathematical_weight,
            atol=3e-5 if bf16 else 1e-7,
            rtol=1e-3 if bf16 else 1e-5,
        )
    with torch.no_grad():
        actual = loaded(tokens, use_cache=False, return_logits=True).logits.float()
        torch.testing.assert_close(expected, actual, atol=0.03 if bf16 else 2e-5, rtol=0.03 if bf16 else 1e-5)
        assert torch.equal(expected.argmax(-1), actual.argmax(-1))
        prefix = loaded(tokens[:, :-1], use_cache=True, return_logits=True)
        cache = getattr(prefix, "cache", None)
        if cache is None:
            cache = getattr(prefix, "past_key_values", None)
        cached = (
            loaded(
                tokens[:, -1:],
                past_key_values=cache,
                attention_mask=torch.ones_like(tokens),
                use_cache=True,
                return_logits=True,
            )
            .logits[:, -1]
            .float()
        )
        torch.testing.assert_close(
            cached, actual[:, -1], atol=0.03 if bf16 else 2e-5, rtol=0.03 if bf16 else 1e-5
        )
        assert torch.equal(cached.argmax(-1), actual[:, -1].argmax(-1))
    if not bf16:
        native = AutoModelForCausalLM.from_pretrained(
            export, trust_remote_code=True, local_files_only=True
        ).eval()
        assert not any("lora_" in name for name in native.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(
                native(tokens, use_cache=False, return_logits=True).logits.float(), actual, atol=0, rtol=0
            )
    export_sparse_lowrank(
        model, tokenizer, export, {"method": "tiny-test"}, role="last", chunk_bytes=256, shard_bytes=2048
    )
    state = {name: value.clone() for name, value in sparse_parameter_state(model).items()}
    bad = dict(state)
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError, match="parameter names"):
        load_sparse_parameter_state(model, bad)


@pytest.mark.parametrize("bf16", [False, True])
def test_cli_adapter_only_resume_exact_best_last_and_update_verification(tmp_path, bf16):
    torch.set_num_threads(1)
    source, _, _ = source_fixture(tmp_path / "source", bf16=bf16, top_k=5)
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(
        "\n".join(
            json.dumps({"prompt": f"Add {index} numbers", "response": "def add(a,b):\n    return a+b"})
            for index in range(5)
        )
    )
    validation.write_text(
        json.dumps({"prompt": "Combine values", "response": "def add(a,b):\n    return a+b"})
    )
    common = [
        "--model",
        str(source),
        "--train",
        str(train),
        "--validation",
        str(validation),
        "--tune",
        "sparse-low-rank",
        "--low-rank-rank",
        "8",
        "--low-rank-engram-val-proj",
        "--steps",
        "4",
        "--device",
        "cpu",
        "--attn-backend",
        "auto",
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--max-length",
        "128",
        "--lr",
        ".01",
        "--warmup",
        "0",
        "--eval-every",
        "2",
        "--save-every",
        "2",
        "--log-every",
        "2",
        "--grad-checkpoint",
    ]
    full = tmp_path / "full"
    resumed = tmp_path / "resumed"
    main(common + ["--out", str(full)])
    main(common + ["--out", str(resumed), "--stop-after-step", "2"])
    state = load_state_file(resumed / "state.pt", mmap=True)
    assert state["model_state_kind"] == "sparse-low-rank"
    assert len(state["model"]) == 12  # Two factors per expert, router, value projection.
    assert all(value.dtype == torch.float32 for value in state["model"].values())
    assert not any(".table." in name or name.endswith(".down_proj.weight") for name in state["model"])
    main(common + ["--out", str(resumed), "--resume", str(resumed / "state.pt")])
    for role in ("last", "best"):
        left = OrreryForCausalLM.from_pretrained(full / role, local_files_only=True)
        right = OrreryForCausalLM.from_pretrained(resumed / role, local_files_only=True)
        for name, value in left.state_dict().items():
            torch.testing.assert_close(value, right.state_dict()[name], atol=0, rtol=0)
        verification = verify_lowrank_updates(
            source, full / role, adapter_state=full / "state.pt", chunk_bytes=256
        )
        assert verification["passed"], verification
        assert verification["trainable_changed"] == 7
        assert verification["adapter_checkpoint"]["expected_tensors"] == 12
        assert verification["adapter_merge_comparison"]["checked"] == 7
        assert verification["adapter_merge_comparison"]["passed"]
        assert verification["changed_roles"]["expert_down"]["verified"] == 5
        assert verification["changed_roles"]["router"]["verified"] == 1
        assert verification["changed_roles"]["engram_val_proj"]["verified"] == 1
        if role == "best":
            receipt = tmp_path / "best-verification.json"
            assert (
                verify_main(
                    [
                        "verify",
                        "--base",
                        str(source),
                        "--trained",
                        str(full / role),
                        "--adapter-state",
                        str(full / "state.pt"),
                        "--out",
                        str(receipt),
                        "--chunk-mib",
                        "1",
                    ]
                )
                == 0
            )
            assert json.loads(receipt.read_text())["frozen_equal"] > 0
    state["run_config"]["low_rank_rank"] = 16
    torch.save(state, resumed / "wrong-mode.pt")
    with pytest.raises(ValueError, match="configuration"):
        main(common + ["--out", str(resumed), "--resume", str(resumed / "wrong-mode.pt")])
    state["run_config"]["low_rank_rank"] = 8
    state["run_config"]["base_model"]["sha256"]["config.json"] = "0" * 64
    torch.save(state, resumed / "wrong-base.pt")
    with pytest.raises(ValueError, match="configuration"):
        main(common + ["--out", str(resumed), "--resume", str(resumed / "wrong-base.pt")])


def test_operational_3b_architecture_counts_on_meta_only():
    # No actual checkpoint, table storage or GPU allocation is created.
    with torch.device("meta"):
        model = OrreryForCausalLM(
            OrreryConfig(
                vocab_size=32768,
                hidden_size=1536,
                intermediate_size=4096,
                num_trunk_layers=20,
                num_attention_heads=24,
                num_key_value_heads=4,
                num_experts=5,
                num_experts_per_tok=2,
                use_engram=True,
                engram_num_buckets=4915200,
                engram_dim=512,
                engram_num_heads=4,
                engram_device="cpu",
                loop_lora_rank=0,
            )
        )
        model.to(torch.bfloat16)
        counts = configure_sparse_lowrank(model, 8, True)
    assert (
        counts["routed_blocks"] == 20
        and counts["routed_experts"] == 100
        and counts["adapter_matrices"] == 200
    )
    assert counts["low_rank_factors"] == 4_505_600 and counts["routers"] == 153_600
    assert counts["engram_val_proj"] == 786_432 and counts["trainable"] == 5_445_632
    assert model.model.engram.table.weight.numel() == 629_145_600
    assert all(param.is_meta for param in model.parameters())


def test_export_adoption_checks_frozen_values_not_just_adapter_identity(tmp_path):
    _, tokenizer, model = source_fixture(tmp_path / "source")
    configure_sparse_lowrank(model, 8, False)
    export = tmp_path / "native"
    export_sparse_lowrank(model, tokenizer, export, {}, role="last", chunk_bytes=256)
    with torch.no_grad():
        model.model.embed_tokens.weight.add_(0.01)
    with pytest.raises(ValueError, match="different weights"):
        export_sparse_lowrank(model, tokenizer, export, {}, role="last", chunk_bytes=256)


def test_native_integrity_rejects_one_ulp_even_when_merge_tolerance_accepts_it(tmp_path):
    torch.set_num_threads(1)
    source, tokenizer, model = source_fixture(tmp_path / "source", bf16=True, top_k=5)
    configure_sparse_lowrank(model, 8, True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0)
    tokens = torch.randint(10, model.config.vocab_size, (2, 24))
    coverage = {}
    model.train()
    for _ in range(4):
        optimizer.zero_grad()
        model(input_ids=tokens, labels=tokens, use_cache=False).loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                coverage[name] = coverage.get(name, 0) + 1
        optimizer.step()
    config = {
        "base_model": lowrank_base_identity(source),
        "low_rank_rank": 8,
        "low_rank_engram_val_proj": True,
    }
    state = tmp_path / "state.pt"
    torch.save(
        {
            "model_state_kind": "sparse-low-rank",
            "run_config": config,
            "model": sparse_parameter_state(model),
            "sparse_gradient_steps": coverage,
        },
        state,
    )
    export = tmp_path / "native"
    export_sparse_lowrank(
        model,
        tokenizer,
        export,
        {"run_config": config, "sparse_gradient_steps": coverage},
        role="last",
        chunk_bytes=256,
    )
    pristine = verify_lowrank_updates(source, export, adapter_state=state, chunk_bytes=256)
    assert pristine["passed"], pristine
    assert pristine["export_integrity"]["passed"]
    assert pristine["export_integrity"]["verified_files"] > 7
    mapping = json.loads((export / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(name for name in mapping if ".experts." in name and name.endswith(".down_proj.weight"))
    shard = export / mapping[name]
    with safe_open(shard, framework="pt") as reader:
        original = reader.get_tensor(name)
    location = int(original.abs().reshape(-1).argmax())
    value = original.reshape(-1)[location]
    changed = torch.nextafter(value, torch.full_like(value, float("inf")))
    assert changed != value and torch.isfinite(changed)
    assert torch.allclose(value, changed, atol=1e-7, rtol=float(torch.finfo(torch.bfloat16).eps))
    # Change only this BF16 payload element, leaving the receipt and all file
    # headers/other values untouched. Candidate code is never executed here.
    with shard.open("r+b") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        offset = 8 + header_size + header[name]["data_offsets"][0] + location * 2
        stream.seek(offset)
        stream.write(struct.pack("<H", int(changed.view(torch.int16).item()) & 0xFFFF))
    with pytest.raises(ValueError, match="integrity"):
        verify_lowrank_updates(source, export, adapter_state=state, chunk_bytes=256)


@pytest.mark.parametrize("mutation", ["index", "config", "sidecar", "extra", "missing"])
def test_native_verifier_checks_exact_file_set_and_non_weight_asset_hashes(tmp_path, mutation):
    source, tokenizer, model = source_fixture(tmp_path / "source", bf16=True)
    configure_sparse_lowrank(model, 8, True)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(0.002)
    export = tmp_path / "native"
    export_sparse_lowrank(model, tokenizer, export, {}, role="last", chunk_bytes=256)
    if mutation == "extra":
        (export / "unexpected.json").write_text("{}")
    elif mutation == "missing":
        (export / "README.md").unlink()
    else:
        name = {
            "index": "model.safetensors.index.json",
            "config": "config.json",
            "sidecar": "tokenizer_config.json",
        }[mutation]
        with (export / name).open("ab") as stream:
            stream.write(b" ")
    with pytest.raises(ValueError, match="integrity"):
        verify_lowrank_updates(source, export, chunk_bytes=256)


def test_invalid_dense_rank_and_router_objective_are_rejected(tmp_path):
    dense, _ = fixture_model(tmp_path)
    with pytest.raises(ValueError, match="routed experts"):
        configure_sparse_lowrank(OrreryForCausalLM.from_pretrained(dense), 8)
    _, _, model = source_fixture(tmp_path / "other")
    with pytest.raises(ValueError, match="8 or 16"):
        configure_sparse_lowrank(model, 3)
    model.model.trunk[0].ffn.router_aux_loss_coef = 0
    with pytest.raises(ValueError, match="auxiliary"):
        configure_sparse_lowrank(model, 8)
