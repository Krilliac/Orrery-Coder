"""Tiny CPU exports exercise parity, bounded tensor reads and failure receipts."""
import json

import torch
from safetensors.torch import save_file

from orrery.configuration_orrery import OrreryConfig
from orrery.grow_model import grow_orrery
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.sparse_adapters import configure_sparse_expert_outputs
from orrery.verify_coder_growth import main, verify_parity, verify_updates


def test_real_reload_parity_and_all_sparse_update_invariants(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(101)
    dense, grown, trained = (tmp_path / name for name in ("dense", "grown", "trained"))
    config = OrreryConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_trunk_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                          use_chunked_ce=False)
    OrreryForCausalLM(config).save_pretrained(dense)
    grow_orrery(dense, grown, num_experts=3, num_experts_per_tok=2, enable_engram=True,
                engram_num_buckets=32, engram_dim=8, engram_num_heads=2, engram_device="cpu")
    parity = verify_parity(dense, grown, device="cpu")
    assert parity["passed"] and parity["sequential_model_loads"]
    assert all(row["max_abs_diff"] == 0 for row in parity["sequences"])
    initial = verify_updates(grown, grown, chunk_bytes=32)
    assert not initial["passed"] and initial["trainable_changed"] == 0
    model = OrreryForCausalLM.from_pretrained(grown, local_files_only=True)
    configure_sparse_expert_outputs(model)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(0.01)
    model.save_pretrained(trained)
    updates = verify_updates(grown, trained, chunk_bytes=32)
    assert updates["passed"]
    assert updates["trainable_changed"] == 4
    assert len(updates["layers"]["model.trunk.0.ffn"]["experts"]) == 3
    assert updates["frozen_equal"] > 0
    # Coverage requires every expert, rather than any changed expert in a block.
    down = model.model.trunk[0].ffn.experts[1].down_proj.weight
    with torch.no_grad():
        down.zero_()  # Function-preserving growth initialized this tensor to zero.
    model.save_pretrained(trained)
    incomplete = verify_updates(grown, trained, chunk_bytes=32)
    assert not incomplete["passed"] and not incomplete["coverage_passed"]
    assert incomplete["trainable_changed"] == 3
    with torch.no_grad():
        down.add_(0.01)
    model.save_pretrained(trained)
    report = tmp_path / "updates.json"
    assert main(["updates", "--grown", str(grown), "--trained", str(trained), "--out", str(report)]) == 0
    assert json.loads(report.read_text())["passed"]
    # A frozen corruption must fail despite full trainable coverage.
    with torch.no_grad():
        model.model.embed_tokens.weight[0, 0].add_(1)
    model.save_pretrained(trained)
    broken = verify_updates(grown, trained, chunk_bytes=32)
    assert not broken["passed"] and broken["coverage_passed"]
    assert any(not row["passed"] for row in broken["tensors"] if row["kind"] == "frozen")
    # Shape and dtype mismatches are explicit failures, not broadcast comparisons.
    from safetensors import safe_open
    with safe_open(trained / "model.safetensors", framework="pt") as reader:
        state = {key: reader.get_tensor(key) for key in reader.keys()}
    name = "model.trunk.0.ffn.router.weight"
    state[name] = state[name].double()
    save_file(state, trained / "model.safetensors")
    mismatch = verify_updates(grown, trained, chunk_bytes=32)
    assert not mismatch["passed"]
    assert next(row for row in mismatch["tensors"] if row["name"] == name)["error"] == "shape_or_dtype_mismatch"
    state[name] = state[name].float()[:1]
    save_file(state, trained / "model.safetensors")
    mismatch = verify_updates(grown, trained, chunk_bytes=32)
    assert next(row for row in mismatch["tensors"] if row["name"] == name)["error"] == "shape_differs_from_architecture"
