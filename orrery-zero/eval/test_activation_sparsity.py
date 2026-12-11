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
    model = _model()
    ids = [BOS, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    rows = sp.measure_sparsity(model, [ids])
    assert len(rows) == L
    # independent recomputation of layer 0's activation from the module weights and a captured input
    captured: dict[str, torch.Tensor] = {}
    mlp = model.model.trunk[0].ffn.ffn
    h = mlp.down_proj.register_forward_pre_hook(lambda m, args: captured.setdefault("a", args[0][0].float().clone()))
    with torch.no_grad():
        model(input_ids=torch.tensor([ids]), packed_doc_mask=True)
    h.remove()
    a = captured["a"]
    peak = a.abs().amax(dim=-1, keepdim=True)
    for frac, key in zip(sp.FRACTIONS, ("below_1pct", "below_5pct", "below_10pct")):
        assert rows[0][key] == pytest.approx(float((a.abs() < frac * peak).float().mean()))
    assert rows[0]["tokens"] == len(ids)
    for r in rows:
        assert 0.0 <= r["below_1pct"] <= r["below_5pct"] <= r["below_10pct"] <= 1.0
        assert 0.0 < r["neurons_for_90pct_energy"] <= 1.0
    # a dense random tensor is not sparse: a few percent at most below 1% of the max
    assert rows[0]["below_1pct"] < 0.2
    assert not model.training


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
