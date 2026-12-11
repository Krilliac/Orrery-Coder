"""CPU tests for ``activation_sparsity.py`` and the paired comparison of ``ckpt_average_eval.py`` (tiny random model)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import activation_sparsity as sp  # noqa: E402
import ckpt_average_eval as ce  # noqa: E402

BOS = 5
L, H, KV, HD, D, I, V = 3, 4, 2, 8, 32, 48, 64


def _model() -> torch.nn.Module:
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    cfg = dict(
        vocab_size=V, hidden_size=D, intermediate_size=I, num_prelude_layers=0, num_trunk_layers=L,
        num_coda_layers=0, num_recursions=1, max_recursions=1, num_attention_heads=H, num_key_value_heads=KV,
        head_dim=HD, trunk_layer_types=["gqa"] * L, use_loop_cond=False, logit_softcap=0.0,
        max_position_embeddings=64, bos_token_id=BOS, tie_word_embeddings=True,
        intra_doc_mask=True, attn_value_residual=True,
    )
    torch.manual_seed(7)
    model = OrreryForCausalLM(OrreryConfig(**cfg)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model


def test_layer_sparsity_counts_on_a_hand_built_tensor() -> None:
    a = torch.zeros(2, 10)
    a[0, 0] = 100.0         # token 0: max 100; 1% = 1, 5% = 5, 10% = 10
    a[0, 1] = 0.5           # < 1%
    a[0, 2] = 3.0           # < 5% not < 1%
    a[0, 3] = -7.0          # < 10% not < 5%
    a[1] = torch.arange(1, 11, dtype=torch.float32)   # max 10: 1% = .1 (0 below), 5% = .5 (0), 10% = 1 (0: 1 < 1 false)
    s = sp.LayerSparsity(sp.FRACTIONS)
    s.add(a)
    out = s.summary()
    # token 0 zeros: 6 exact zeros (< any threshold); plus 0.5 (<1%), 3.0 (<5%), 7.0 (<10%)
    assert out["exact_zero"] == pytest.approx(6 / 20)
    assert out["below_1pct"] == pytest.approx((6 + 1) / 20)
    assert out["below_5pct"] == pytest.approx((6 + 2) / 20)
    assert out["below_10pct"] == pytest.approx((6 + 3) / 20)
    assert out["tokens"] == 2


def test_measure_matches_manual_mlp_activations() -> None:
    import torch.nn.functional as F

    model = _model()
    ids = [BOS, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    rows = sp.measure_sparsity(model, [ids])
    assert len(rows) == L
    # Independent recomputation of layer 0: record the MLP *input* x with a pre-hook on the mlp module itself (not
    # on down_proj, which measure_sparsity uses), then compute silu(gate(x)) * up(x) from the module weights.
    mlp = model.model.trunk[0].ffn.ffn
    assert hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj")
    mlp_inputs: list[torch.Tensor] = []
    down_inputs: list[torch.Tensor] = []
    h1 = mlp.register_forward_pre_hook(lambda m, args: mlp_inputs.append(args[0][0].detach().float().clone()))
    h2 = mlp.down_proj.register_forward_pre_hook(lambda m, args: down_inputs.append(args[0][0].detach().float().clone()))
    with torch.no_grad():
        model(input_ids=torch.tensor([ids]), packed_doc_mask=True)
    h1.remove()
    h2.remove()
    with torch.no_grad():
        a = F.silu(mlp.gate_proj(mlp_inputs[0])) * mlp.up_proj(mlp_inputs[0])
    # the tensor measure_sparsity sees (down_proj input) is exactly the SwiGLU product
    assert torch.allclose(down_inputs[0], a, rtol=1e-5, atol=1e-6)
    peak = a.abs().amax(dim=-1, keepdim=True)
    for frac, key in zip(sp.FRACTIONS, ("below_1pct", "below_5pct", "below_10pct")):
        assert rows[0][key] == pytest.approx(float((a.abs() < frac * peak).float().mean()))
    assert rows[0]["exact_zero"] == pytest.approx(float((a == 0).float().mean()))
    assert rows[0]["tokens"] == len(ids)
    for r in rows:
        assert 0.0 <= r["below_1pct"] <= r["below_5pct"] <= r["below_10pct"] <= 1.0
        assert 0.0 < r["neurons_for_90pct_energy"] <= 1.0
    # a dense random tensor is not sparse: a few percent at most below 1% of the max
    assert rows[0]["below_1pct"] < 0.2
    assert not model.training


def test_neurons_for_90pct_energy_hand_computed() -> None:
    # token 0: squares [9, 1, 0 ...] -> energy 0.9 / 0.1: the first neuron alone reaches exactly 90% (cum 0.9 is not < 0.9)
    # token 1: squares [4, 4, 4, 4, 4, 0...] -> cum .2 .4 .6 .8 1.0, four are below 0.9, so 5 neurons are needed
    # token 2: one non-zero neuron -> need 1
    a = torch.zeros(3, 10)
    a[0, 0], a[0, 1] = 3.0, 1.0
    a[1, :5] = torch.tensor([2.0, -2.0, 2.0, -2.0, 2.0])
    a[2, 7] = -5.0
    s = sp.LayerSparsity(sp.FRACTIONS)
    s.add(a)
    fracs = torch.cat(s.energy_fracs)
    assert fracs.tolist() == pytest.approx([1 / 10, 5 / 10, 1 / 10])
    assert s.summary()["neurons_for_90pct_energy"] == pytest.approx(0.1)     # median of [0.1, 0.5, 0.1]


def test_compare_paired_statistics() -> None:
    b = [{"nll_nats": 10.0 * (i + 1), "bytes": 20 * (i + 1)} for i in range(4)]
    a = [{"nll_nats": r["nll_nats"] * f, "bytes": r["bytes"]} for r, f in zip(b, (0.9, 0.9, 1.1, 0.9))]
    out = ce.compare(a, b)
    base = 10.0 / (20 * math.log(2))             # bpb of every b row is identical
    diffs = [base * (f - 1.0) for f in (0.9, 0.9, 1.1, 0.9)]
    mean = sum(diffs) / 4
    var = sum((d - mean) ** 2 for d in diffs) / 3
    assert out["a_wins"] == 3 and out["b_wins"] == 1 and out["ties"] == 0
    assert out["mean_diff_bpb_a_minus_b"] == pytest.approx(mean)
    assert out["std_error"] == pytest.approx(math.sqrt(var / 4))
    with pytest.raises(ValueError):
        ce.compare(a, b[:3])
    with pytest.raises(ValueError):
        ce.compare(a, [{"nll_nats": 1.0, "bytes": 1}] * 4)
