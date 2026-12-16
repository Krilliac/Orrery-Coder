"""CPU unit tests for ROCm RDNA 4 (gfx12*) OCP FP8 recipe guard and flex operand stride normalization."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.lowprec_training as lp
import orrery.modeling_orrery as modeling


def _patch_rocm_arch(monkeypatch, hip_version: str | None, arch_name: str | None) -> None:
    monkeypatch.setattr(torch.version, "hip", hip_version, raising=False)
    if arch_name is None:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: (_ for _ in ()).throw(RuntimeError("no cuda")),
        )
    else:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: SimpleNamespace(gcnArchName=arch_name),
        )


def test_is_rocm_rdna4_device_detection(monkeypatch):
    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1200:xnack-")
    assert lp.is_rocm_rdna4_device(torch.device("cuda:0")) is True
    assert lp.is_rocm_rdna4_device("cuda") is True
    assert lp.is_rocm_rdna4_device(torch.device("cpu")) is False
    assert lp.is_rocm_rdna4_device(None) is False

    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1201")
    assert lp.is_rocm_rdna4_device("cuda") is True

    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1100")
    assert lp.is_rocm_rdna4_device("cuda") is False

    _patch_rocm_arch(monkeypatch, None, "gfx1200")
    assert lp.is_rocm_rdna4_device("cuda") is False


def test_resolve_ocp_fp8_recipe_switches_rowwise_to_tensorwise_on_rdna4(monkeypatch):
    monkeypatch.delenv("ORRERY_ALLOW_ROCM_ROWWISE_FP8", raising=False)
    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1200")

    recipe, note = lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0"))
    assert recipe == "tensorwise"
    assert note is not None and "hipBLASLt" in note

    # Already tensorwise -> unchanged with no warning.
    recipe2, note2 = lp.resolve_ocp_fp8_recipe("tensorwise", torch.device("cuda:0"))
    assert recipe2 == "tensorwise"
    assert note2 is None

    # Explicit opt-out via kwarg or env var keeps rowwise.
    recipe3, note3 = lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0"), allow_rocm_rowwise=True)
    assert recipe3 == "rowwise" and note3 is None

    monkeypatch.setenv("ORRERY_ALLOW_ROCM_ROWWISE_FP8", "1")
    recipe4, note4 = lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0"))
    assert recipe4 == "rowwise" and note4 is None


def test_resolve_ocp_fp8_recipe_untouched_off_rdna4(monkeypatch):
    monkeypatch.delenv("ORRERY_ALLOW_ROCM_ROWWISE_FP8", raising=False)
    _patch_rocm_arch(monkeypatch, None, None)
    assert lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0")) == ("rowwise", None)
    assert lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cpu")) == ("rowwise", None)

    with pytest.raises(ValueError, match="ocp_fp8_recipe"):
        lp.resolve_ocp_fp8_recipe("invalid", torch.device("cpu"))


def test_flex_operands_normalizes_strided_v_on_hip_only(monkeypatch):
    qkv = torch.randn(1, 16, 6 * 8, dtype=torch.bfloat16)
    q_raw, k_raw, v_raw = qkv.split([32, 8, 8], dim=-1)
    q = q_raw.view(1, 16, 4, 8).transpose(1, 2).float()
    k = k_raw.view(1, 16, 1, 8).transpose(1, 2).float()
    v_strided = v_raw.view(1, 16, 1, 8).transpose(1, 2)
    assert not v_strided.is_contiguous()

    # Non-HIP path returns exact original tensor objects.
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    fq, fk, fv = modeling._flex_operands(q, k, v_strided)
    assert fq is q and fk is k and fv is v_strided

    # HIP path casts q/k to v.dtype and normalizes strides to contiguous (B, H, T, D).
    monkeypatch.setattr(torch.version, "hip", "7.16.26385", raising=False)
    hq, hk, hv = modeling._flex_operands(q, k, v_strided)
    assert hq.dtype == torch.bfloat16 and hk.dtype == torch.bfloat16 and hv.dtype == torch.bfloat16
    assert hq.is_contiguous() and hk.is_contiguous() and hv.is_contiguous()
    assert hv.stride() == v_strided.contiguous().stride()
    assert torch.equal(hv, v_strided)
