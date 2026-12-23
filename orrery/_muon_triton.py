"""Triton kernels for the Muon optimizer (SR-BF16 weight update, momentum update kernels).

Kept in a module WITHOUT `from __future__ import annotations` so that `tl.constexpr` annotations stay real objects:
with string annotations the TRITON_INTERPRET=1 interpreter does not recognise constexpr parameters. Compiled GPU
behaviour is unchanged. Import only when triton is importable (orrery.muon guards the import).
"""
import triton as _triton
import triton.language as _tl


@_triton.jit
def _triton_sr_muon_update_kernel(
    p_ptr,
    upd_ptr,
    n_elements,
    decay_mul,
    step_alpha,
    seed,
    CAUTIOUS_WD: _tl.constexpr,
    LR_WD,
    BLOCK_SIZE: _tl.constexpr,
):
    pid = _tl.program_id(0)
    offs = pid * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    p_f32 = _tl.load(p_ptr + offs, mask=mask, other=0.0).to(_tl.float32)
    u_f32 = _tl.load(upd_ptr + offs, mask=mask, other=0.0).to(_tl.float32)
    if CAUTIOUS_WD:
        agree = (p_f32 * u_f32) > 0.0
        p_f32 = _tl.where(agree, p_f32 - p_f32 * LR_WD, p_f32)
    else:
        p_f32 = p_f32 * decay_mul
    p_f32 = p_f32 + u_f32 * step_alpha

    bits = p_f32.to(_tl.uint32, bitcast=True)
    is_finite = (bits & 0x7F800000) != 0x7F800000
    sign = bits & 0x80000000
    mag = bits & 0x7FFFFFFF
    noise = _tl.randint(seed, offs).to(_tl.uint32) & 0xFFFF
    rounded_mag = (mag + noise) & 0x7FFF0000
    rounded_mag = _tl.where(rounded_mag > 0x7F7F0000, 0x7F7F0000, rounded_mag)
    rounded_bits = sign | rounded_mag
    out_f32 = _tl.where(is_finite, rounded_bits, bits).to(_tl.float32, bitcast=True)
    _tl.store(p_ptr + offs, out_f32.to(_tl.bfloat16), mask=mask)

@_triton.jit
def _triton_momentum_fp32_to_bf16_kernel(
    buf_ptr,
    g_ptr,
    out_ptr,
    n_elements,
    mom,
    NESTEROV: _tl.constexpr,
    BLOCK_SIZE: _tl.constexpr,
):
    pid = _tl.program_id(0)
    offs = pid * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    b = _tl.load(buf_ptr + offs, mask=mask, other=0.0).to(_tl.float32)
    g = _tl.load(g_ptr + offs, mask=mask, other=0.0).to(_tl.float32)
    b_new = b * mom + g
    _tl.store(buf_ptr + offs, b_new, mask=mask)
    upd = (g + b_new * mom) if NESTEROV else b_new
    _tl.store(out_ptr + offs, upd.to(_tl.bfloat16), mask=mask)

@_triton.jit
def _triton_momentum_bf16_sr_to_bf16_kernel(
    buf_ptr,
    g_ptr,
    out_ptr,
    n_elements,
    mom,
    seed,
    NESTEROV: _tl.constexpr,
    BLOCK_SIZE: _tl.constexpr,
):
    pid = _tl.program_id(0)
    offs = pid * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    b = _tl.load(buf_ptr + offs, mask=mask, other=0.0).to(_tl.float32)
    g = _tl.load(g_ptr + offs, mask=mask, other=0.0).to(_tl.float32)
    b_new = b * mom + g
    upd = (g + b_new * mom) if NESTEROV else b_new
    _tl.store(out_ptr + offs, upd.to(_tl.bfloat16), mask=mask)
    bits = b_new.to(_tl.uint32, bitcast=True)
    is_finite = (bits & 0x7F800000) != 0x7F800000
    sign = bits & 0x80000000
    mag = bits & 0x7FFFFFFF
    noise = _tl.randint(seed, offs).to(_tl.uint32) & 0xFFFF
    rounded_mag = (mag + noise) & 0x7FFF0000
    rounded_mag = _tl.where(rounded_mag > 0x7F7F0000, 0x7F7F0000, rounded_mag)
    rounded_bits = sign | rounded_mag
    b_out = _tl.where(is_finite, rounded_bits, bits).to(_tl.float32, bitcast=True)
    _tl.store(buf_ptr + offs, b_out.to(_tl.bfloat16), mask=mask)

@_triton.jit
def _triton_momentum_int8_to_bf16_kernel(
    q_ptr,
    s_ptr,
    g_ptr,
    out_ptr,
    n_elements,
    mom,
    NESTEROV: _tl.constexpr,
    BLOCK_SIZE: _tl.constexpr,
    IS_HIP: _tl.constexpr,
):
    bid = _tl.program_id(0)
    offs = bid * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    s_old = _tl.load(s_ptr + bid).to(_tl.float32)
    q_old = _tl.load(q_ptr + offs, mask=mask, other=0).to(_tl.float32)
    g = _tl.load(g_ptr + offs, mask=mask, other=0.0).to(_tl.float32)
    b_new = q_old * s_old * mom + g
    upd = (g + b_new * mom) if NESTEROV else b_new
    _tl.store(out_ptr + offs, upd.to(_tl.bfloat16), mask=mask)

    # Symmetric blockwise INT8 quantization matching quantize_blockwise_int8
    b_masked = _tl.where(mask, b_new, 0.0)
    amax = _tl.max(_tl.abs(b_masked), axis=0)
    raw_scale = amax / 127.0
    # Finite and > 0 check via bit pattern
    rs_bits = raw_scale.to(_tl.uint32, bitcast=True)
    rs_finite = (rs_bits & 0x7F800000) != 0x7F800000
    safe_scale = _tl.where(rs_finite & (raw_scale > 0.0), raw_scale, 1.0)
    _tl.store(s_ptr + bid, safe_scale)
    scaled = b_masked / safe_scale
    # Match quantize_blockwise_int8: map NaN -> 0.0 and let ±Inf clamp to [-127, 127]
    sc_bits = scaled.to(_tl.uint32, bitcast=True)
    sc_nan = (sc_bits & 0x7FFFFFFF) > 0x7F800000
    sc_clean = _tl.where(sc_nan, 0.0, scaled)
    sc_clamped = _tl.maximum(_tl.minimum(sc_clean, 127.0), -127.0)
    if IS_HIP:
        q_new = _tl.extra.hip.libdevice.rint(sc_clamped).to(_tl.int8)
    else:
        q_new = _tl.extra.cuda.libdevice.rint(sc_clamped).to(_tl.int8)
    _tl.store(q_ptr + offs, q_new, mask=mask)
