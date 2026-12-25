"""Tests for frozen FP8 weight-generation/scale-sync bypass, QKNorm backward frozen-norm skip, and MixedFamilyLoader ROCm varlen BOS forwarding."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from orrery.data_pipeline import PinnedShardLoader
from orrery.family_mix import FamilyMember, MixedFamilyLoader
from orrery.fused_rocm_ops import (
    _hip_qknorm_rope_qkv_packed_bwd_impl,
    _hip_qknorm_rope_qkv_packed_fwd_impl,
    rocm_fused_ops_available,
)
from orrery.lowprec_training import (
    OrreryFP8Linear,
    bump_ocp_fp8_weight_generation,
    get_ocp_fp8_weight_scale_cache_stats,
    invalidate_ocp_fp8_weight_scale_cache,
    refresh_ocp_fp8_weight_scales,
)


class _MixedFrozenTrainableNet(nn.Module):
    def __init__(self, recipe: str = "tensorwise", cache_weights: bool = True) -> None:
        super().__init__()
        self.frozen = OrreryFP8Linear(
            64,
            64,
            bias=False,
            recipe=recipe,
            cache_weight_scales=True,
            cache_fp8_weights=cache_weights,
            cache_weights_mode="bwd",
        )
        self.frozen.weight.requires_grad_(False)
        self.trainable = OrreryFP8Linear(
            64,
            64,
            bias=False,
            recipe=recipe,
            cache_weight_scales=True,
            cache_fp8_weights=cache_weights,
            cache_weights_mode="bwd",
        )


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_bump_weight_generation_trainable_only_preserves_frozen_cache_and_skips_buffer_resync(
    monkeypatch: pytest.MonkeyPatch, recipe: str
) -> None:
    torch.manual_seed(0)
    net = _MixedFrozenTrainableNet(recipe=recipe, cache_weights=(recipe == "tensorwise")).to(dtype=torch.bfloat16)
    refresh_ocp_fp8_weight_scales(net)
    stats0 = get_ocp_fp8_weight_scale_cache_stats(net)
    assert stats0["misses"] == 2
    assert net.frozen.weight_generation == 0
    assert net.trainable.weight_generation == 0

    sync_calls = {"frozen_scale": 0, "frozen_weight": 0, "trainable_scale": 0, "trainable_weight": 0}
    orig_frozen_scale = net.frozen._sync_scale_buffers
    orig_frozen_weight = net.frozen._sync_weight_buffers
    orig_train_scale = net.trainable._sync_scale_buffers
    orig_train_weight = net.trainable._sync_weight_buffers

    def _wrap_fs(*a, **kw):
        sync_calls["frozen_scale"] += 1
        return orig_frozen_scale(*a, **kw)

    def _wrap_fw(*a, **kw):
        sync_calls["frozen_weight"] += 1
        return orig_frozen_weight(*a, **kw)

    def _wrap_ts(*a, **kw):
        sync_calls["trainable_scale"] += 1
        return orig_train_scale(*a, **kw)

    def _wrap_tw(*a, **kw):
        sync_calls["trainable_weight"] += 1
        return orig_train_weight(*a, **kw)

    monkeypatch.setattr(net.frozen, "_sync_scale_buffers", _wrap_fs)
    monkeypatch.setattr(net.frozen, "_sync_weight_buffers", _wrap_fw)
    monkeypatch.setattr(net.trainable, "_sync_scale_buffers", _wrap_ts)
    monkeypatch.setattr(net.trainable, "_sync_weight_buffers", _wrap_tw)

    # Start-of-step refresh without bump must be a 100% cache hit with zero buffer copy calls.
    refresh_ocp_fp8_weight_scales(net)
    assert sync_calls == {"frozen_scale": 0, "frozen_weight": 0, "trainable_scale": 0, "trainable_weight": 0}

    # Post-optimizer step with trainable_only=True bumps only trainable module.
    bumped = bump_ocp_fp8_weight_generation(net, trainable_only=True)
    assert bumped == 1
    assert net.frozen.weight_generation == 0
    assert net.trainable.weight_generation == 1

    with torch.no_grad():
        net.trainable.weight.mul_(1.25)
    refresh_ocp_fp8_weight_scales(net)
    assert sync_calls["frozen_scale"] == 0
    assert sync_calls["frozen_weight"] == 0
    assert sync_calls["trainable_scale"] == 1
    if recipe == "tensorwise":
        assert sync_calls["trainable_weight"] == 1

    # In-place mutation of a frozen weight (e.g. external weight sync) increments _version and auto-refreshes!
    prev_sw = net.frozen._buffers["_fp8_sw_buf"].clone()
    with torch.no_grad():
        net.frozen.weight.mul_(4.0)
    refresh_ocp_fp8_weight_scales(net)
    assert sync_calls["frozen_scale"] == 1
    if recipe == "tensorwise":
        assert sync_calls["frozen_weight"] == 1
    assert not torch.equal(net.frozen._buffers["_fp8_sw_buf"], prev_sw)

    # Full invalidation (DiLoCo / checkpoint load) bumps both frozen and trainable modules.
    bumped_all = invalidate_ocp_fp8_weight_scale_cache(net)
    assert bumped_all == 2
    assert net.frozen.weight_generation == 1
    assert net.trainable.weight_generation == 2


def test_bump_weight_generation_trainable_only_preserves_mxfp8_wcache_key() -> None:
    net = _MixedFrozenTrainableNet(recipe="mxfp8", cache_weights=True).to(dtype=torch.bfloat16)
    frozen_key = (
        id(net.frozen.weight),
        int(net.frozen.weight.data_ptr()),
        int(net.frozen.weight._version),
        int(net.frozen.weight_generation),
    )
    train_key = (
        id(net.trainable.weight),
        int(net.trainable.weight.data_ptr()),
        int(net.trainable.weight._version),
        int(net.trainable.weight_generation),
    )
    net.frozen._fp8_wcache_key = frozen_key
    net.trainable._fp8_wcache_key = train_key

    assert bump_ocp_fp8_weight_generation(net, trainable_only=True) == 1
    now_frozen_key = (
        id(net.frozen.weight),
        int(net.frozen.weight.data_ptr()),
        int(net.frozen.weight._version),
        int(net.frozen.weight_generation),
    )
    now_train_key = (
        id(net.trainable.weight),
        int(net.trainable.weight.data_ptr()),
        int(net.trainable.weight._version),
        int(net.trainable.weight_generation),
    )
    assert now_frozen_key == frozen_key
    assert now_train_key != train_key


@pytest.mark.parametrize("need_dqw", [True, False])
@pytest.mark.parametrize("need_dkw", [True, False])
@pytest.mark.parametrize("compile_fn", [False, True])
def test_qknorm_rope_qkv_packed_autograd_frozen_norm_combinations_cpu(
    need_dqw: bool, need_dkw: bool, compile_fn: bool
) -> None:
    torch.manual_seed(42)
    B, T, H_q, H_kv, D = 2, 19, 4, 2, 128
    total_dim = (H_q + 2 * H_kv) * D
    qkv_ref = torch.randn((B, T, total_dim), dtype=torch.bfloat16, requires_grad=True)
    qw_ref = torch.randn((D,), dtype=torch.float32, requires_grad=True)
    kw_ref = torch.randn((D,), dtype=torch.float32, requires_grad=True)
    cos = torch.randn((1, T, D), dtype=torch.float32)
    sin = torch.randn((1, T, D), dtype=torch.float32)

    q_ref, k_ref, v_ref, _, _ = torch.ops.orrery.rocm_qknorm_rope_qkv_packed_fwd(
        qkv_ref, qw_ref, kw_ref, cos, sin, H_q, H_kv, 1e-6
    )
    dq = torch.randn_like(q_ref)
    dk = torch.randn_like(k_ref)
    dv = torch.randn_like(v_ref)
    loss_ref = (q_ref.float() * dq.float()).sum() + (k_ref.float() * dk.float()).sum() + (v_ref.float() * dv.float()).sum()
    loss_ref.backward()

    qkv = qkv_ref.detach().clone().requires_grad_(True)
    qw = qw_ref.detach().clone().requires_grad_(need_dqw)
    kw = kw_ref.detach().clone().requires_grad_(need_dkw)

    def _run(x, wq, wk):
        q, k, v, _, _ = torch.ops.orrery.rocm_qknorm_rope_qkv_packed_fwd(
            x, wq, wk, cos, sin, H_q, H_kv, 1e-6
        )
        return (q.float() * dq.float()).sum() + (k.float() * dk.float()).sum() + (v.float() * dv.float()).sum()

    fn = torch.compile(_run, backend="aot_eager", fullgraph=True) if compile_fn else _run
    loss = fn(qkv, qw, kw)
    loss.backward()

    assert torch.equal(qkv.grad, qkv_ref.grad)
    if need_dqw:
        assert qw.grad is not None and torch.equal(qw.grad, qw_ref.grad)
    else:
        assert qw.grad is None
    if need_dkw:
        assert kw.grad is not None and torch.equal(kw.grad, kw_ref.grad)
    else:
        assert kw.grad is None

    # Direct op check: skipped weight-grad outputs have shape (0,) matching @register_fake.
    with torch.no_grad():
        _, _, _, rq, rk = _hip_qknorm_rope_qkv_packed_fwd_impl(qkv.detach(), qw.detach(), kw.detach(), cos, sin, H_q, H_kv, 1e-6)
        dqkv_d, dqw_d, dkw_d = torch.ops.orrery.rocm_qknorm_rope_qkv_packed_bwd(
            dq, dk, dv, qkv.detach(), qw.detach(), kw.detach(), cos, sin, rq, rk, H_q, H_kv, need_dqw, need_dkw
        )
        assert dqkv_d.shape == qkv.shape
        assert dqw_d.shape == ((D,) if need_dqw else (0,))
        assert dkw_d.shape == ((D,) if need_dkw else (0,))


@pytest.mark.skipif(not rocm_fused_ops_available(), reason="ROCm RDNA4 HIP kernels unavailable")
@pytest.mark.parametrize("need_dqw", [True, False])
@pytest.mark.parametrize("need_dkw", [True, False])
@pytest.mark.parametrize("T", [19, 256])
def test_rocm_hip_qknorm_rope_qkv_packed_bwd_frozen_norm_parity(
    need_dqw: bool, need_dkw: bool, T: int
) -> None:
    torch.manual_seed(77)
    dev = torch.device("cuda")
    B, H_q, H_kv, D = 1, 16, 4, 128
    total_dim = (H_q + 2 * H_kv) * D
    qkv_ref = torch.randn((B, T, total_dim), device=dev, dtype=torch.bfloat16, requires_grad=True)
    qw_ref = torch.randn((D,), device=dev, dtype=torch.float32, requires_grad=True)
    kw_ref = torch.randn((D,), device=dev, dtype=torch.float32, requires_grad=True)
    cos = torch.randn((1, T, D), device=dev, dtype=torch.float32)
    sin = torch.randn((1, T, D), device=dev, dtype=torch.float32)

    q_r, k_r, v_r, _, _ = torch.ops.orrery.rocm_qknorm_rope_qkv_packed_fwd(
        qkv_ref, qw_ref, kw_ref, cos, sin, H_q, H_kv, 1e-6
    )
    dq = torch.randn_like(q_r)
    dk = torch.randn_like(k_r)
    dv = torch.randn_like(v_r)
    ((q_r.float() * dq.float()).sum() + (k_r.float() * dk.float()).sum() + (v_r.float() * dv.float()).sum()).backward()

    qkv = qkv_ref.detach().clone().requires_grad_(True)
    qw = qw_ref.detach().clone().requires_grad_(need_dqw)
    kw = kw_ref.detach().clone().requires_grad_(need_dkw)
    q, k, v, _, _ = torch.ops.orrery.rocm_qknorm_rope_qkv_packed_fwd(
        qkv, qw, kw, cos, sin, H_q, H_kv, 1e-6
    )
    ((q.float() * dq.float()).sum() + (k.float() * dk.float()).sum() + (v.float() * dv.float()).sum()).backward()

    assert torch.equal(qkv.grad, qkv_ref.grad)
    if need_dqw:
        assert qw.grad is not None and torch.allclose(qw.grad, qw_ref.grad, rtol=1e-4, atol=1e-4)
    else:
        assert qw.grad is None
    if need_dkw:
        assert kw.grad is not None and torch.allclose(kw.grad, kw_ref.grad, rtol=1e-4, atol=1e-4)
    else:
        assert kw.grad is None


def test_mixed_family_loader_forwards_rocm_varlen_bos_id_to_children(tmp_path: Path) -> None:
    members: list[FamilyMember] = []
    for idx, name in enumerate(("fam_a", "fam_b")):
        fam_dir = tmp_path / name
        fam_dir.mkdir()
        shard_path = fam_dir / "train_000.bin"
        tokens = np.arange(512, dtype=np.uint16) + idx * 10
        tokens[::32] = 15  # <|file_sep|>
        tokens.tofile(shard_path)
        manifest = {
            "tokenizer_json_sha256": "a" * 64,
            "vocab_size": 32768,
            "dtype": "uint16",
            "shards": {
                "train": [{"filename": "train_000.bin", "num_tokens": int(tokens.size)}],
                "val": {"filename": "train_000.bin", "num_tokens": int(tokens.size)},
            },
        }
        (fam_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        ld = PinnedShardLoader(
            shard_path,
            batch_size=1,
            seq_len=64,
            allow_epochs=True,
            pin_memory=False,
        )
        assert getattr(ld, "_rocm_varlen_bos_id", None) is None
        members.append(
            FamilyMember(
                name=name,
                loader=ld,
                weight=0.5,
                tokenizer_sha256="a" * 64,
                manifest_sha256="b" * 64,
            )
        )

    mix = MixedFamilyLoader(members, seed=123, exhaustion="wrap")
    try:
        assert mix._rocm_varlen_bos_id is None
        mix._rocm_varlen_bos_id = 15
        assert mix._rocm_varlen_bos_id == 15
        for ld in mix._loaders:
            assert ld._rocm_varlen_bos_id == 15
    finally:
        mix.close()
