"""Self-contained pure-Python GGUF v3 exporter for Orrery checkpoints.

Maps trained Orrery Hugging Face directories (safetensors or PyTorch) directly into
standard GGUF v3 files compatible with Sonder-Inference (`sonder-infer plan/serve/bench`)
and mainline/PrismML `llama.cpp` (`llama-server`, `llama-quantize`):

  - Dense pure-GQA stack (`num_experts == 1`) -> `general.architecture = "qwen3"`
  - FlexOlmo MoE (`num_experts > 1`, shared + routed SwiGLU experts) -> `general.architecture = "glm4moe"`

Dense exports with `attn_value_residual=True` and multiple GQA layers require a runtime
that implements the `qwen3.attention.value_residual` GGUF extension. A single GQA layer
has no residual blend and exports as plain Qwen3.

Both mappings reproduce PyTorch `OrreryForCausalLM` exactly in these respects (the one exception, the
final logit softcap, follows the list):
  - Half-split RoPE (`LLAMA_ROPE_TYPE_NEOX`), QK-RMSNorm applied BEFORE RoPE
  - Pre-norm RMSNorm (`eps = rms_norm_eps`), SwiGLU (`silu(gate) * up`), tied or untied LM head
  - Exact Softmax top-k MoE routing (`expert_gating_func = 1`, `expert_weights_norm = top_k > 1`,
    `expert_weights_scale = 1.0`, zero `exp_probs_b.bias`, plus `shared_expert` sum)
  - Exact folding of non-zero `loop_cond` (`gamma[0]`, `beta[0]`) into `token_embd.weight` when
    `num_prelude_layers == 0` and `loop_lora_rank == 0` (unties `output.weight` automatically)

Neither GGUF architecture carries a final logit softcap: export refuses a softcap > 0 unless
`allow_softcap_drop` is set, in which case the exported logits differ from PyTorch.

Per-tensor precision: `--outtype` (F32 / F16 / BF16) applies to the 2-D weight matrices only. Norm gains
(`attn_norm`, `ffn_norm` / `post_attention_norm`, `output_norm`), Q/K norms, value-residual lambdas
(`attn_v_residual`) and MoE routers (`ffn_gate_inp`) are always written as F32 from the checkpoint's own values.
`gguf_tensor_names` is the parameter -> GGUF tensor schema; the numeric release gate
(`orrery-zero/eval/quant_release_gate.py`) uses it with the GGUF's recorded tensor types to round each reference
parameter to the type it is actually stored in.

Fails closed on unsupported features (`use_engram=True`, `num_recursions > 1`, `"deltanet"`
layers, `use_prelude_injection`, `use_mor_gating`, `use_value_residual`, `attn_output_gate`,
`kv_short_conv`, `embed_norm`, or `logit_softcap > 0`
unless `--allow-softcap-drop` is explicitly passed).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from collections.abc import Callable, KeysView, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from orrery import formats

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types (gguf.h)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor quantization types (ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# llama_ftype (llama.h -> general.file_type)
LLAMA_FTYPE_ALL_F32 = 0
LLAMA_FTYPE_MOSTLY_F16 = 1
LLAMA_FTYPE_MOSTLY_Q4_0 = 2
LLAMA_FTYPE_MOSTLY_BF16 = 32

# llama_token_type (llama-vocab.h)
LLAMA_TOKEN_TYPE_NORMAL = 1
LLAMA_TOKEN_TYPE_UNKNOWN = 2
LLAMA_TOKEN_TYPE_CONTROL = 3
LLAMA_TOKEN_TYPE_USER_DEFINED = 4
LLAMA_TOKEN_TYPE_UNUSED = 5

# llama_expert_gating_func_type (llama-hparams.h)
LLAMA_EXPERT_GATING_SOFTMAX = 1

# Emits no BOS: when ``tokenizer.ggml.add_bos_token`` is true llama.cpp prepends it while tokenizing the
# rendered prompt, and when it is false the model was not given one by its HF tokenizer either.
DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] + ': ' + message['content'] + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)

OUTTYPE_MAP = {
    "f32": (GGML_TYPE_F32, LLAMA_FTYPE_ALL_F32),
    "f16": (GGML_TYPE_F16, LLAMA_FTYPE_MOSTLY_F16),
    "bf16": (GGML_TYPE_BF16, LLAMA_FTYPE_MOSTLY_BF16),
    "q4_q8_cpu": (GGML_TYPE_Q8_0, LLAMA_FTYPE_MOSTLY_Q4_0),
}


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def quantize_q8_0_bytes(tensor: torch.Tensor) -> bytes:
    """Quantize a tensor to GGML Q8_0 (32-element blocks: ``<f2`` scale + 32 ``int8``, 34 bytes/block)."""
    t = tensor.detach().cpu().to(torch.float32)
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise ValueError("Q8_0 quantization requires finite tensor values")
    x = t.contiguous().numpy().reshape(-1)
    if x.size % 32 != 0:
        raise ValueError(f"Q8_0 quantization requires numel divisible by 32, got {x.size}")
    if x.size == 0:
        return b""
    blocks = x.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype("<f2")
    d_f32 = d.astype(np.float32)
    inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -128, 127).astype(np.int8)
    out = np.empty(blocks.shape[0], dtype=[("d", "<f2"), ("qs", "i1", (32,))])
    out["d"] = d
    out["qs"] = qs
    return out.tobytes()


def quantize_q4_0_bytes(tensor: torch.Tensor) -> bytes:
    """Quantize a tensor to GGML Q4_0 (32-element blocks: ``<f2`` scale + 16 packed nibble bytes, 18 bytes/block)."""
    t = tensor.detach().cpu().to(torch.float32)
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise ValueError("Q4_0 quantization requires finite tensor values")
    x = t.contiguous().numpy().reshape(-1)
    if x.size % 32 != 0:
        raise ValueError(f"Q4_0 quantization requires numel divisible by 32, got {x.size}")
    if x.size == 0:
        return b""
    blocks = x.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    max_signed = blocks[np.arange(blocks.shape[0]), idx]
    d = (max_signed / -8.0).astype("<f2")
    d_f32 = d.astype(np.float32)
    inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)
    xi = np.clip(np.trunc(blocks * inv_d[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = (xi[:, :16] | (xi[:, 16:] << 4)).astype(np.uint8)
    out = np.empty(blocks.shape[0], dtype=[("d", "<f2"), ("qs", "u1", (16,))])
    out["d"] = d
    out["qs"] = packed
    return out.tobytes()


def _select_tensor_ggml_type(
    gguf_name: str,
    pytorch_shape: tuple[int, ...],
    requested_type: int,
    outtype_key: str,
) -> int:
    """Select per-tensor GGML dtype for ``outtype='q4_q8_cpu'`` (leaving F32 tensors untouched)."""
    if outtype_key != "q4_q8_cpu" or requested_type == GGML_TYPE_F32:
        return requested_type
    if len(pytorch_shape) < 2 or int(pytorch_shape[-1]) % 32 != 0:
        return GGML_TYPE_F32
    if ".ffn_" in gguf_name and ("_exps." in gguf_name or "_shexp." in gguf_name):
        return GGML_TYPE_Q4_0
    return GGML_TYPE_Q8_0


def _tensor_to_ggml_bytes(tensor: torch.Tensor, ggml_type: int) -> bytes:
    """Convert a PyTorch tensor into contiguous little-endian raw bytes for GGML."""
    t = tensor.detach().cpu()
    if ggml_type == GGML_TYPE_F32:
        arr = t.to(torch.float32).contiguous().numpy().astype("<f4", copy=False)
        return arr.tobytes()
    if ggml_type == GGML_TYPE_F16:
        arr = t.to(torch.float16).contiguous().numpy().astype("<f2", copy=False)
        return arr.tobytes()
    if ggml_type == GGML_TYPE_BF16:
        # Pure-PyTorch bfloat16 bit view (zero external ml_dtypes dependency)
        arr = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().astype("<u2", copy=False)
        return arr.tobytes()
    if ggml_type == GGML_TYPE_Q8_0:
        return quantize_q8_0_bytes(t)
    if ggml_type == GGML_TYPE_Q4_0:
        return quantize_q4_0_bytes(t)
    raise ValueError(f"Unsupported output ggml_type={ggml_type}")


_GGML_ITEM_BYTES = {
    GGML_TYPE_F32: 4,
    GGML_TYPE_F16: 2,
    GGML_TYPE_BF16: 2,
}

_GGML_BLOCK_SPEC: dict[int, tuple[int, int]] = {
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q8_0: (32, 34),
}


@dataclass
class _TensorRecord:
    name: str
    ggml_dims: tuple[int, ...]
    ggml_type: int
    nbytes: int
    producer: Callable[[], bytes]
    offset: int = 0


class GGUFWriter:
    """Minimal, spec-compliant streaming GGUF v3 binary writer (32-byte aligned)."""

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT):
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"GGUF alignment must be a power of two, got {alignment}")
        self.alignment = alignment
        self._kv: list[tuple[str, int, bytes]] = []
        self._tensors: list[_TensorRecord] = []

    def add_uint32(self, key: str, value: int) -> None:
        self._kv.append((key, GGUF_TYPE_UINT32, struct.pack("<I", int(value))))

    def add_int32(self, key: str, value: int) -> None:
        self._kv.append((key, GGUF_TYPE_INT32, struct.pack("<i", int(value))))

    def add_float32(self, key: str, value: float) -> None:
        self._kv.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", float(value))))

    def add_bool(self, key: str, value: bool) -> None:
        self._kv.append((key, GGUF_TYPE_BOOL, struct.pack("<B", 1 if value else 0)))

    def add_string(self, key: str, value: str) -> None:
        self._kv.append((key, GGUF_TYPE_STRING, _pack_string(value)))

    def add_string_array(self, key: str, values: list[str]) -> None:
        parts = [struct.pack("<IQ", GGUF_TYPE_STRING, len(values))]
        parts.extend(_pack_string(v) for v in values)
        self._kv.append((key, GGUF_TYPE_ARRAY, b"".join(parts)))

    def add_int32_array(self, key: str, values: list[int]) -> None:
        arr = np.asarray(values, dtype="<i4")
        payload = struct.pack("<IQ", GGUF_TYPE_INT32, len(values)) + arr.tobytes()
        self._kv.append((key, GGUF_TYPE_ARRAY, payload))

    def add_tensor(self, name: str, tensor: torch.Tensor, ggml_type: int) -> None:
        shape = tuple(int(d) for d in tensor.shape)
        self.add_lazy_tensor(name, shape, ggml_type, lambda t=tensor, dt=ggml_type: _tensor_to_ggml_bytes(t, dt))

    def add_lazy_tensor(
        self,
        name: str,
        pytorch_shape: tuple[int, ...],
        ggml_type: int,
        producer: Callable[[], bytes],
    ) -> None:
        if len(pytorch_shape) == 0 or len(pytorch_shape) > 4:
            raise ValueError(f"Tensor {name!r} has unsupported rank {len(pytorch_shape)}")
        # PyTorch C-contiguous shape (d_{k-1}, ..., d_0) maps to GGML ne = (d_0, ..., d_{k-1})
        ggml_dims = tuple(int(d) for d in reversed(pytorch_shape))
        numel = 1
        for d in pytorch_shape:
            numel *= int(d)
        if ggml_type in _GGML_ITEM_BYTES:
            nbytes = numel * _GGML_ITEM_BYTES[ggml_type]
        elif ggml_type in _GGML_BLOCK_SPEC:
            block_elems, block_bytes = _GGML_BLOCK_SPEC[ggml_type]
            if int(pytorch_shape[-1]) % block_elems != 0 or numel % block_elems != 0:
                raise ValueError(
                    f"Tensor {name!r} shape {pytorch_shape} is not divisible by block size {block_elems} "
                    f"for ggml_type={ggml_type}"
                )
            nbytes = (numel // block_elems) * block_bytes
        else:
            raise ValueError(f"Unsupported output ggml_type={ggml_type}")
        self._tensors.append(
            _TensorRecord(name=name, ggml_dims=ggml_dims, ggml_type=ggml_type, nbytes=nbytes, producer=producer)
        )

    def write(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        total_bytes = self.write_to_path(tmp_path)
        tmp_path.replace(path)
        return total_bytes

    def write_to_path(self, target_path: Path) -> int:
        """Write GGUF v3 bytes directly to ``target_path`` (O_CREAT|O_EXCL|O_NOFOLLOW; caller owns temp naming & replace)."""
        import stat as _stat
        from orrery.cplm_lexical import _assert_no_symlink_or_reparse_chain

        _assert_no_symlink_or_reparse_chain(target_path.parent, label="GGUF output directory")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink_or_reparse_chain(target_path, label="GGUF staging path")

        # Assign aligned offsets relative to the start of the tensor data section
        cur_offset = 0
        for rec in self._tensors:
            cur_offset = _align_up(cur_offset, self.alignment)
            rec.offset = cur_offset
            cur_offset += rec.nbytes

        wr_flags = (
            os.O_CREAT
            | os.O_EXCL
            | os.O_WRONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.open(str(target_path), wr_flags, 0o600)
        try:
            if not _stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"GGUF staging target is not a regular file: {target_path}")
            f_ctx = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with f_ctx as f:
            # 1. File header
            f.write(GGUF_MAGIC)
            f.write(struct.pack("<IQQ", GGUF_VERSION, len(self._tensors), len(self._kv)))

            # 2. Metadata KV section
            for key, vtype, payload in self._kv:
                f.write(_pack_string(key))
                f.write(struct.pack("<I", vtype))
                f.write(payload)

            # 3. Tensor info table
            for rec in self._tensors:
                f.write(_pack_string(rec.name))
                f.write(struct.pack("<I", len(rec.ggml_dims)))
                for d in rec.ggml_dims:
                    f.write(struct.pack("<Q", d))
                f.write(struct.pack("<IQ", rec.ggml_type, rec.offset))

            # 4. Align to data section start
            header_end = f.tell()
            data_start = _align_up(header_end, self.alignment)
            if data_start > header_end:
                f.write(b"\x00" * (data_start - header_end))

            # 5. Stream tensor payloads one by one (low peak RAM even at 9B scale)
            for rec in self._tensors:
                target_pos = data_start + rec.offset
                pos = f.tell()
                if target_pos > pos:
                    f.write(b"\x00" * (target_pos - pos))
                raw = rec.producer()
                if len(raw) != rec.nbytes:
                    raise RuntimeError(
                        f"Tensor {rec.name!r} produced {len(raw)} bytes, expected {rec.nbytes}"
                    )
                f.write(raw)

            f.flush()
            os.fsync(f.fileno())
            return f.tell()


def _resolve_contained_shard_path(ckpt_dir: Path, ckpt_root: Path, shard_name: Any) -> Path:
    """Validate that a safetensors ``weight_map`` shard name is a direct file inside ``ckpt_dir``."""
    if not isinstance(shard_name, str) or not shard_name or "\x00" in shard_name:
        raise ValueError(f"Invalid shard filename in weight_map: {shard_name!r}")
    if (
        "/" in shard_name
        or "\\" in shard_name
        or ":" in shard_name
        or shard_name in (".", "..")
        or ".." in Path(shard_name).parts
        or os.path.isabs(shard_name)
    ):
        raise ValueError(f"Rejected unsafe shard path in weight_map: {shard_name!r}")
    shard_path = Path(shard_name)
    if shard_path.is_absolute() or shard_path.drive or shard_path.root or shard_path.name != shard_name:
        raise ValueError(f"Rejected non-local shard filename in weight_map: {shard_name!r}")
    root_base = os.path.realpath(str(ckpt_root))
    root_prefix = root_base if root_base.endswith(os.sep) else root_base + os.sep
    resolved_str = os.path.realpath(os.path.join(root_base, shard_name))
    if (
        not resolved_str.startswith(root_prefix)
        or not os.path.normcase(resolved_str).startswith(os.path.normcase(root_prefix))
        or os.path.normcase(os.path.dirname(resolved_str)) != os.path.normcase(root_base)
    ):
        raise ValueError(f"Checkpoint shard {shard_name!r} resolves outside checkpoint root {root_base}")
    if not os.path.isfile(resolved_str):
        raise FileNotFoundError(f"Checkpoint shard {shard_name!r} does not exist in {ckpt_dir}")
    return Path(resolved_str)


class _CheckpointTensorStore:
    """Lazy tensor reader supporting single/sharded safetensors and fallback .bin checkpoints."""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = ckpt_dir
        self._handles: list[Any] = []
        self._key_map: dict[str, tuple[Any, str]] = {}
        self._pt_dict: dict[str, torch.Tensor] | None = None

        ckpt_root = ckpt_dir.resolve()
        index_path = ckpt_dir / "model.safetensors.index.json"
        single_st = ckpt_dir / "model.safetensors"
        single_bin = ckpt_dir / "pytorch_model.bin"

        if index_path.is_file():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = idx.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid or empty weight_map in {index_path}")
            shard_handles: dict[str, Any] = {}
            _root_base = os.path.realpath(str(ckpt_root))
            _root_prefix = _root_base if _root_base.endswith(os.sep) else (_root_base + os.sep)
            for raw_key, shard_name in weight_map.items():
                if not isinstance(shard_name, str) or shard_name in ("", ".", "..") or any(
                    ch in shard_name for ch in ("/", "\\", ":", "\x00")
                ):
                    raise ValueError(f"Unsafe shard name: {shard_name!r}")
                if shard_name not in shard_handles:
                    import stat as _stat

                    _raw_shard = os.path.normpath(os.path.join(_root_base, shard_name))
                    if (
                        not _raw_shard.startswith(_root_prefix)
                        or not os.path.normcase(_raw_shard).startswith(os.path.normcase(_root_prefix))
                        or os.path.normcase(os.path.dirname(_raw_shard)) != os.path.normcase(_root_base)
                    ):
                        raise ValueError(f"Shard resolves outside {_root_base}: {shard_name!r}")
                    _st = os.lstat(_raw_shard)
                    _reparse = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
                    if _stat.S_ISLNK(_st.st_mode) or bool(getattr(_st, "st_file_attributes", 0) & _reparse):
                        raise ValueError(f"Refusing symlink/reparse shard: {shard_name!r}")
                    shard_path = _resolve_contained_shard_path(ckpt_dir, ckpt_root, shard_name)
                    _shard_str = os.path.realpath(str(shard_path))
                    if (
                        not _shard_str.startswith(_root_prefix)
                        or not os.path.normcase(_shard_str).startswith(os.path.normcase(_root_prefix))
                        or os.path.normcase(os.path.dirname(_shard_str)) != os.path.normcase(_root_base)
                    ):
                        raise ValueError(f"Shard resolves outside {_root_base}: {shard_name!r}")
                    h = safe_open(_shard_str, framework="pt", device="cpu", backend="pread")
                    shard_handles[shard_name] = h
                    self._handles.append(h)
                clean = raw_key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
                self._key_map[clean] = (shard_handles[shard_name], raw_key)
        elif single_st.is_file():
            h = safe_open(str(single_st), framework="pt", device="cpu", backend="pread")
            self._handles.append(h)
            for raw_key in h.keys():  # noqa: SIM118
                clean = raw_key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
                self._key_map[clean] = (h, raw_key)
        elif single_bin.is_file():
            raw_sd = torch.load(single_bin, map_location="cpu", weights_only=True)
            self._pt_dict = {
                k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
                for k, v in raw_sd.items()
            }
        else:
            raise FileNotFoundError(
                f"No model.safetensors, model.safetensors.index.json, or pytorch_model.bin found in {ckpt_dir}"
            )

    def __contains__(self, key: str) -> bool:
        if self._pt_dict is not None:
            return key in self._pt_dict
        return key in self._key_map

    def keys(self) -> KeysView[str]:
        if self._pt_dict is not None:
            return self._pt_dict.keys()
        return self._key_map.keys()

    def get(self, key: str) -> torch.Tensor:
        if self._pt_dict is not None:
            return self._pt_dict[key]
        h, raw_key = self._key_map[key]
        return h.get_tensor(raw_key)

    def get_row_slice(self, key: str, start: int, end: int) -> torch.Tensor:
        """Read dim-0 rows ``[start:end]`` of a 2D tensor lazily (uses safetensors slice when available)."""
        if self._pt_dict is not None:
            return self._pt_dict[key][start:end].contiguous()
        h, raw_key = self._key_map[key]
        return h.get_slice(raw_key)[start:end].contiguous()

    def shape(self, key: str) -> tuple[int, ...]:
        if self._pt_dict is not None:
            return tuple(int(d) for d in self._pt_dict[key].shape)
        h, raw_key = self._key_map[key]
        return tuple(int(d) for d in h.get_slice(raw_key).get_shape())

    def close(self) -> None:
        self._handles.clear()
        self._key_map.clear()
        self._pt_dict = None


def _post_processor_adds_bos(post_processor: Any, bos_token: str, bos_id: int) -> bool:
    """True when a ``tokenizers`` post-processor block starts every single sequence with the BOS token.

    Understands ``TemplateProcessing`` (what ``train_lm.build_or_load_tokenizer`` writes), also inside a
    ``Sequence`` of post-processors. Pure function of the parsed JSON.
    """
    if not isinstance(post_processor, dict):
        return False
    kind = post_processor.get("type")
    if kind == "Sequence":
        return any(_post_processor_adds_bos(sub, bos_token, bos_id) for sub in post_processor.get("processors") or [])
    if kind != "TemplateProcessing":
        return False
    single = post_processor.get("single") or []
    first = single[0] if single and isinstance(single[0], dict) else {}
    special = first.get("SpecialToken")
    if not isinstance(special, dict):
        return False
    name = special.get("id")
    if name == bos_token:
        return True
    mapped = (post_processor.get("special_tokens") or {}).get(name) or {}
    return list(mapped.get("ids") or []) == [bos_id]


def _require_gpt2_bytelevel_components(tok_data: dict[str, Any]) -> str:
    """Refuse a tokenizer whose pipeline llama.cpp's pre-tokenizer would not reproduce; return its ``ggml.pre`` name.

    Accepted pipelines (both with ``normalizer: null`` and a ByteLevel decoder):

    * ``gpt-2``: a single ByteLevel pre-tokenizer (``use_regex`` true, no prefix space), GPT-2 regex splitting;
    * ``llama-bpe``: exactly ``Sequence([Split(formats.LLAMA3_PRETOKENIZE_REGEX, Isolated, invert=false),
      ByteLevel(add_prefix_space=false, use_regex=false)])``, the Llama-3 pipeline.

    Anything else (any other Split regex included) would tokenize differently in llama.cpp than in Hugging Face,
    so the export fails instead of silently writing metadata that does not describe it.
    """
    normalizer = tok_data.get("normalizer")
    if normalizer is not None:
        raise ValueError(
            f"Unsupported tokenizer normalizer {normalizer.get('type', normalizer) if isinstance(normalizer, dict) else normalizer!r}: "
            f"the GGUF 'gpt-2' / 'llama-bpe' pre-tokenizers apply no normalizer (tokenizer.json 'normalizer' must be null)."
        )
    pre = tok_data.get("pre_tokenizer")
    decoder = tok_data.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        kind = decoder.get("type") if isinstance(decoder, dict) else decoder
        raise ValueError(f"Unsupported tokenizer decoder {kind!r}: the GGUF 'gpt-2' vocabulary needs a ByteLevel decoder.")
    if isinstance(pre, dict) and pre.get("type") == "Sequence":
        parts = pre.get("pretokenizers") or []
        split = parts[0] if len(parts) == 2 and isinstance(parts[0], dict) else {}
        byte_level = parts[1] if len(parts) == 2 and isinstance(parts[1], dict) else {}
        regex = (split.get("pattern") or {}).get("Regex") if isinstance(split.get("pattern"), dict) else None
        if split.get("type") != "Split" or byte_level.get("type") != "ByteLevel":
            raise ValueError(
                "Unsupported tokenizer pre_tokenizer Sequence: only [Split(llama3 regex), ByteLevel(use_regex=false)] "
                "maps to the GGUF 'llama-bpe' pre-tokenizer."
            )
        if regex != formats.LLAMA3_PRETOKENIZE_REGEX:
            raise ValueError(
                "Unsupported tokenizer pre_tokenizer: Split regex differs from the Llama-3 regex that llama.cpp's "
                f"'llama-bpe' pre-tokenizer implements (got {regex!r})."
            )
        if str(split.get("behavior")) != "Isolated" or split.get("invert", False):
            raise ValueError("Unsupported tokenizer pre_tokenizer: the llama-bpe Split must be behavior=Isolated, invert=false.")
        if byte_level.get("use_regex", True) or byte_level.get("add_prefix_space", False):
            raise ValueError(
                "Unsupported tokenizer pre_tokenizer: the llama-bpe ByteLevel needs use_regex=false and add_prefix_space=false."
            )
        return "llama-bpe"
    if not isinstance(pre, dict) or pre.get("type") != "ByteLevel":
        kind = pre.get("type") if isinstance(pre, dict) else pre
        raise ValueError(
            f"Unsupported tokenizer pre_tokenizer {kind!r}: the GGUF 'gpt-2' pre-tokenizer needs a single "
            f"ByteLevel pre-tokenizer (or the Llama-3 Split+ByteLevel Sequence for 'llama-bpe')."
        )
    if not pre.get("use_regex", True):
        raise ValueError(
            "Unsupported tokenizer pre_tokenizer: ByteLevel with use_regex=false does not apply the GPT-2 "
            "regex split that llama.cpp's 'gpt-2' pre-tokenizer does."
        )
    if pre.get("add_prefix_space", False):
        raise ValueError(
            "Unsupported tokenizer pre_tokenizer: ByteLevel with add_prefix_space=true; llama.cpp's 'gpt-2' "
            "pre-tokenizer adds no prefix space."
        )
    return "gpt-2"


def read_chat_template(ckpt_dir: Path, tok_cfg: dict[str, Any] | None = None) -> str | None:
    """The checkpoint's chat template: ``chat_template.jinja`` (transformers >= 5 writes it there) or the config key."""
    jinja = Path(ckpt_dir) / "chat_template.jinja"
    if jinja.is_file():
        text = jinja.read_bytes().decode("utf-8").replace("\r\n", "\n")  # Windows save_pretrained writes CRLF
        if text.strip():
            return text
    if tok_cfg is None:
        cfg_path = Path(ckpt_dir) / "tokenizer_config.json"
        tok_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    template = tok_cfg.get("chat_template")
    return template if isinstance(template, str) and template.strip() else None


def _load_tokenizer_payload(
    ckpt_dir: Path, vocab_size: int, cfg: dict[str, Any], role: str = "auto"
) -> dict[str, Any]:
    """Extract canonical ByteLevel BPE tokenizer metadata (``pre``: ``gpt-2`` or ``llama-bpe``) from tokenizer.json.

    ``add_bos_token`` follows the tokenizer, so llama.cpp tokenizes a prompt the way the HF tokenizer
    does: true when ``tokenizer.json``'s post-processor prepends BOS (every tokenizer built by
    ``train_lm.build_or_load_tokenizer``), else ``tokenizer_config.json``'s ``add_bos_token`` when it is
    a boolean, else false (older tokenizers with neither).

    ``role`` is ``chat`` (post-trained: stop on ``<|im_end|>``, the template renders the whole prompt, so
    llama.cpp must not add BOS), ``base`` (stop on ``<eos>``, BOS as above; a chat template that writes BOS
    itself is refused there, because llama.cpp would add a second one) or ``auto`` (``chat`` when the vocabulary has
    ``<|im_end|>`` and the tokenizer carries a chat template).
    """
    tok_json_path = ckpt_dir / "tokenizer.json"
    if not tok_json_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {ckpt_dir}; required for self-contained GGUF export.")
    tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    tok_cfg: dict[str, Any] = {}
    tok_cfg_path = ckpt_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    saved_template = read_chat_template(ckpt_dir, tok_cfg)

    model_block = tok_data.get("model") or {}
    model_type = str(model_block.get("type", "")).upper()
    if model_type != "BPE":
        raise ValueError(f"Unsupported tokenizer model type {model_type!r}; expected 'BPE'.")

    pre_name = _require_gpt2_bytelevel_components(tok_data)

    vocab: dict[str, int] = model_block.get("vocab") or {}
    added_tokens: list[dict[str, Any]] = tok_data.get("added_tokens") or []

    id_to_token: dict[int, str] = {int(tid): tok for tok, tid in vocab.items()}
    special_ids: set[int] = set()
    user_defined_ids: set[int] = set()
    for entry in added_tokens:
        tid = int(entry["id"])
        id_to_token[tid] = str(entry["content"])
        if entry.get("special"):
            special_ids.add(tid)
        else:
            user_defined_ids.add(tid)

    max_tok_id = max(id_to_token.keys(), default=-1)
    effective_vocab = max(vocab_size, max_tok_id + 1)
    if effective_vocab != vocab_size:
        raise ValueError(
            f"Tokenizer max id ({max_tok_id}) exceeds config.vocab_size ({vocab_size})."
        )

    def _resolve_special_id(name_key: str, cfg_key: str, default_str: str, fallback_id: int) -> int:
        tok_str = tok_cfg.get(name_key)
        if isinstance(tok_str, dict):
            tok_str = tok_str.get("content")
        if isinstance(tok_str, str) and tok_str in vocab:
            return int(vocab[tok_str])
        for entry in added_tokens:
            if tok_str and entry.get("content") == tok_str:
                return int(entry["id"])
            if not tok_str and entry.get("content") == default_str:
                return int(entry["id"])
        if cfg.get(cfg_key) is not None:
            return int(cfg[cfg_key])
        return fallback_id

    name_to_id = {tok: tid for tid, tok in id_to_token.items()}
    im_end_id = name_to_id.get(formats.IM_END)
    if role not in ("auto", "chat", "base"):
        raise ValueError(f"role must be 'auto', 'chat' or 'base', got {role!r}")
    if role == "auto":
        role = "chat" if im_end_id is not None and saved_template else "base"
    if role == "chat" and im_end_id is None:
        raise ValueError(f"role='chat' needs the {formats.IM_END} token in the tokenizer vocabulary.")
    # Qwen3 ships these as ordinary added tokens; llama.cpp tool-call parsing needs them rendered in the output.
    text_visible_ids = {name_to_id[n] for n in formats.TEXT_VISIBLE_MARKERS if n in name_to_id}

    pad_id = _resolve_special_id("pad_token", "pad_token_id", "<pad>", 0)
    bos_id = _resolve_special_id("bos_token", "bos_token_id", "<bos>", 1)
    eos_id = _resolve_special_id("eos_token", "eos_token_id", "<eos>", 2)
    unk_id = _resolve_special_id("unk_token", "unk_token_id", "<unk>", 3)

    # Wave-14A Rank 8: single validated BOS boundary across GGUF and CPLM sidecar.
    tok_bos_id: int | None = None
    if "bos_token" in tok_cfg and tok_cfg.get("bos_token") is not None:
        tok_bos_str = tok_cfg.get("bos_token")
        if isinstance(tok_bos_str, dict):
            tok_bos_str = tok_bos_str.get("content")
        if not isinstance(tok_bos_str, str) or not tok_bos_str:
            raise ValueError(f"Invalid tokenizer_config.json bos_token: {tok_cfg.get('bos_token')!r}")
        if tok_bos_str in vocab:
            tok_bos_id = int(vocab[tok_bos_str])
        else:
            for entry in added_tokens:
                if entry.get("content") == tok_bos_str:
                    tok_bos_id = int(entry["id"])
                    break
        if tok_bos_id is None:
            raise ValueError(
                f"Export refused: tokenizer_config.json bos_token={tok_bos_str!r} is missing from tokenizer vocabulary."
            )
    if "bos_token_id" in tok_cfg and tok_cfg.get("bos_token_id") is not None:
        raw_tbid = tok_cfg.get("bos_token_id")
        if isinstance(raw_tbid, bool) or not isinstance(raw_tbid, int):
            raise ValueError(f"Invalid tokenizer_config.json bos_token_id: {raw_tbid!r}")
        if tok_bos_id is not None and tok_bos_id != int(raw_tbid):
            raise ValueError(
                f"Export refused: tokenizer_config.json bos_token ({tok_bos_id}) disagrees with "
                f"tokenizer_config.json bos_token_id ({int(raw_tbid)})."
            )
        tok_bos_id = int(raw_tbid)
    cfg_bos_raw = cfg.get("bos_token_id")
    if cfg_bos_raw is not None:
        if isinstance(cfg_bos_raw, bool) or not isinstance(cfg_bos_raw, int):
            raise ValueError(f"Invalid config.bos_token_id: {cfg_bos_raw!r}")
        cfg_bos_id = int(cfg_bos_raw)
        if not (0 <= cfg_bos_id < vocab_size):
            raise ValueError(f"config.bos_token_id={cfg_bos_id} out of range [0, {vocab_size - 1}]")
        if tok_bos_id is not None and tok_bos_id != cfg_bos_id:
            raise ValueError(
                f"Export refused: tokenizer BOS/doc-reset token id ({tok_bos_id}) disagrees with "
                f"config.bos_token_id ({cfg_bos_id}); refusing to write mismatched GGUF vs .cplm.safetensors metadata."
            )
        bos_id = cfg_bos_id
    elif tok_bos_id is not None:
        if not (0 <= tok_bos_id < vocab_size):
            raise ValueError(f"tokenizer bos_token_id={tok_bos_id} out of range [0, {vocab_size - 1}]")
        bos_id = tok_bos_id

    tokens: list[str] = []
    token_types: list[int] = []
    for tid in range(vocab_size):
        if tid in id_to_token:
            tokens.append(id_to_token[tid])
            if tid == unk_id:
                token_types.append(LLAMA_TOKEN_TYPE_UNKNOWN)
            elif tid in text_visible_ids:
                token_types.append(LLAMA_TOKEN_TYPE_USER_DEFINED)
            elif tid in special_ids or tid in (pad_id, bos_id, eos_id):
                token_types.append(LLAMA_TOKEN_TYPE_CONTROL)
            elif tid in user_defined_ids:
                token_types.append(LLAMA_TOKEN_TYPE_USER_DEFINED)
            else:
                token_types.append(LLAMA_TOKEN_TYPE_NORMAL)
        else:
            tokens.append(f"<extra_unused_{tid}>")
            token_types.append(LLAMA_TOKEN_TYPE_UNUSED)

    raw_merges = model_block.get("merges") or []
    merges: list[str] = []
    for m in raw_merges:
        if isinstance(m, (list, tuple)) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")
        else:
            merges.append(str(m))

    chat_template = saved_template
    if not chat_template:
        has_chatml = formats.IM_START in name_to_id and im_end_id is not None
        chat_template = formats.CHAT_TEMPLATE_JINJA if has_chatml else DEFAULT_CHAT_TEMPLATE

    bos_token = id_to_token.get(bos_id, "<bos>")
    if _post_processor_adds_bos(tok_data.get("post_processor"), bos_token, bos_id):
        add_bos_token = True
    elif isinstance(tok_cfg.get("add_bos_token"), bool):
        add_bos_token = bool(tok_cfg["add_bos_token"])
    else:
        add_bos_token = False
    template_writes_bos = bos_token in str(chat_template) or "bos_token" in str(chat_template)
    if role == "chat":
        # The template renders the complete prompt (v1 renders no BOS, the pre-v1 template writes its own), so the
        # runtime must not prepend one: with add_bos_token true llama.cpp would add a second BOS or a stray first one.
        add_bos_token = False
    elif add_bos_token and template_writes_bos:
        raise ValueError(
            f"The chat template in {tok_cfg_path} writes the BOS token itself, but this tokenizer already adds "
            f"BOS (tokenizer.ggml.add_bos_token = true), so llama.cpp would produce two. Remove BOS from the "
            f"chat template."
        )

    return {
        "tokens": tokens,
        "token_types": token_types,
        "merges": merges,
        "pre": pre_name,
        "bos_token_id": bos_id,
        # A template that renders {{ eos_token }} (the pre-v1 chat template) needs the vocab EOS to stay <eos>;
        # stopping on <|im_end|> is carried by eot_token_id.
        "eos_token_id": im_end_id if role == "chat" and "eos_token" not in str(chat_template) else eos_id,
        "base_eos_token_id": eos_id,
        "eot_token_id": im_end_id,
        "fim_token_ids": {
            key: name_to_id[name]
            for key, name in (
                ("fim_pre", formats.FIM_PREFIX), ("fim_suf", formats.FIM_SUFFIX), ("fim_mid", formats.FIM_MIDDLE),
                ("fim_pad", formats.FIM_PAD), ("fim_rep", formats.REPO_NAME), ("fim_sep", formats.FILE_SEP),
            )
            if name in name_to_id
        },
        "role": role,
        "pad_token_id": pad_id,
        "unk_token_id": unk_id,
        "add_bos_token": add_bos_token,
        "add_eos_token": False,
        "chat_template": str(chat_template),
    }


def find_llama_quantize(explicit_bin: Path | None = None) -> Path:
    """Resolve llama-quantize: explicit path, else ``ORRERY_LLAMA_BIN_DIR``, else PATH.

    No install location is guessed. Raises ``FileNotFoundError`` naming the env var and PATH when nothing resolves.
    """
    if explicit_bin is not None:
        if not explicit_bin.is_file():
            raise FileNotFoundError(f"--quantize-bin not found: {explicit_bin}")
        return explicit_bin
    exe = "llama-quantize.exe" if sys.platform == "win32" else "llama-quantize"
    env_dir = os.environ.get("ORRERY_LLAMA_BIN_DIR")
    if env_dir:
        cand = Path(env_dir) / exe
        if not cand.is_file():
            raise FileNotFoundError(f"ORRERY_LLAMA_BIN_DIR={env_dir} does not contain {exe}")
        return cand
    on_path = shutil.which("llama-quantize")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError(
        "llama-quantize binary not found. Pass --quantize-bin PATH, set ORRERY_LLAMA_BIN_DIR to the directory "
        "holding it, or put it on PATH; or export without --quantize."
    )


def _collect_layer_prefixes(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ordered (tensor_prefix, layer_type) across prelude, trunk, and coda."""
    out: list[tuple[str, str]] = []
    for i, lt in enumerate(cfg.get("prelude_layer_types") or []):
        out.append((f"model.prelude.{i}", str(lt)))
    for i, lt in enumerate(cfg.get("trunk_layer_types") or []):
        out.append((f"model.trunk.{i}", str(lt)))
    for i, lt in enumerate(cfg.get("coda_layer_types") or []):
        out.append((f"model.coda.{i}", str(lt)))
    return out


def check_exportable_config(
    cfg: Mapping[str, Any] | Any,
    *,
    allow_softcap_drop: bool = False,
    allow_attn_value_residual: bool = False,
    allow_per_head_value_residual: bool = False,
    allow_cplm_sidecar: bool = False,
) -> float:
    """Refuse Orrery config features the target cannot reproduce; return the softcap.

    Only the GGUF exporter has the attention value residual extension. The Hugging
    Face exporter targets stock ``Qwen3ForCausalLM``.
    """
    use_hero = bool(
        cfg.get("use_hero_router", False)
        if isinstance(cfg, Mapping)
        else getattr(cfg, "use_hero_router", False)
    )
    if not isinstance(cfg, Mapping):
        cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else vars(cfg)
    if bool(cfg.get("use_hero_router", False)) or use_hero:
        raise ValueError(
            "Cannot export checkpoint with use_hero_router=True "
            "(HERO cross-layer router fusion has no standard GGUF/llama.cpp representation)."
        )
    warm_append_mode = cfg.get("warm_append_mode", None)
    if warm_append_mode is not None:
        if not isinstance(warm_append_mode, str) or warm_append_mode not in ("A1", "A2"):
            raise ValueError(
                f"Cannot export checkpoint with unsupported warm_append_mode={warm_append_mode!r}; "
                "expected 'A1', 'A2', or null/omitted."
            )
        raw_base = cfg.get("warm_append_base", None)
        num_experts = cfg.get("num_experts", None)
        num_experts_per_tok = cfg.get("num_experts_per_tok", 1)
        if isinstance(raw_base, bool) or not isinstance(raw_base, int):
            raise ValueError(
                f"Cannot export {warm_append_mode} warm-append checkpoint with invalid "
                f"warm_append_base={raw_base!r}; expected an integer base expert count."
            )
        if isinstance(num_experts_per_tok, bool) or not isinstance(num_experts_per_tok, int):
            raise ValueError(
                f"Cannot export {warm_append_mode} warm-append checkpoint with invalid "
                f"num_experts_per_tok={num_experts_per_tok!r}."
            )
        if raw_base < max(1, num_experts_per_tok):
            raise ValueError(
                f"Cannot export {warm_append_mode} warm-append checkpoint with invalid "
                f"warm_append_base={raw_base} (must be >= max(1, num_experts_per_tok={num_experts_per_tok}))."
            )
        if isinstance(num_experts, bool) or not isinstance(num_experts, int) or raw_base >= num_experts:
            raise ValueError(
                f"Cannot export {warm_append_mode} warm-append checkpoint with invalid "
                f"warm_append_base={raw_base} for num_experts={num_experts!r} "
                "(requires integer num_experts > warm_append_base)."
            )
        raw_progress = cfg.get("warm_append_progress", None)
        if isinstance(raw_progress, bool) or not isinstance(raw_progress, (int, float)):
            raise ValueError(
                f"Cannot export {warm_append_mode} warm-append checkpoint with invalid "
                f"warm_append_progress={raw_progress!r}; finish the warm-append ramp to 1.0 before export."
            )
        progress = float(raw_progress)
        if not math.isfinite(progress) or not (0.0 <= progress <= 1.0):
            raise ValueError(
                f"Cannot export {warm_append_mode} warm-append checkpoint with non-finite or out-of-range "
                f"warm_append_progress={raw_progress!r}; expected finite progress == 1.0."
            )
        if progress != 1.0:
            raise ValueError(
                f"Cannot export incomplete {warm_append_mode} warm-append checkpoint "
                f"(warm_append_progress={progress}, warm_append_base={raw_base}): "
                "a partial ramp uses a different expert-selection contract than ordinary serving routing. "
                "Finish training with --append-ramp-steps until warm_append_progress == 1.0 before exporting."
            )
    if bool(cfg.get("moe_use_domain_posterior_router", False)):
        raise ValueError(
            "Cannot export checkpoint with moe_use_domain_posterior_router=True "
            "(ordinary-dispatch domain-posterior router bias has no standard GGUF/llama.cpp representation)."
        )
    if int(cfg.get("moe_ordinary_shared_adapter_rank", 0) or 0) > 0:
        raise ValueError(
            "Cannot export checkpoint with moe_ordinary_shared_adapter_rank > 0 "
            "(conditional ordinary-dispatch shared-expert adapter cannot be represented in stock glm4moe GGUF "
            "without breaking forced-solo parity)."
        )
    if cfg.get("use_engram", False):
        raise ValueError(
            "Cannot export Orrery checkpoint with use_engram=True to stock llama.cpp GGUF "
            "(hashed Engram conditional memory has no llama.cpp op). "
            "Use an Engram-free GGUF-native preset (`1b-gguf-core` or `1b-gguf`) and let "
            "Sonder-Inference handle Host-RAM MoE offloading via `--n-cpu-moe`."
        )
    if int(cfg.get("num_recursions", 1)) != 1:
        raise ValueError(
            f"Cannot export recursive checkpoint (num_recursions={cfg.get('num_recursions')}) to GGUF; "
            "requires num_recursions == 1."
        )
    for flag in ("use_prelude_injection", "use_mor_gating", "use_value_residual"):
        if cfg.get(flag, False):
            raise ValueError(f"Cannot export checkpoint with {flag}=True to standard GGUF.")
    if str(cfg.get("mlp_act", "swiglu")) != "swiglu":
        raise ValueError(
            f"Cannot export checkpoint with mlp_act={cfg.get('mlp_act')!r}: Qwen3 / llama.cpp only implement the "
            "gated SwiGLU MLP."
        )
    for flag in ("attn_output_gate", "embed_norm"):
        if cfg.get(flag, False):
            raise ValueError(f"Cannot export checkpoint with {flag}=True to GGUF: {flag} is not exportable yet.")
    if cfg.get("attn_value_residual_per_head", False) and not cfg.get("attn_value_residual", False):
        raise ValueError("Invalid config: attn_value_residual_per_head=True requires attn_value_residual=True.")
    if cfg.get("attn_value_residual_dynamic", False):
        raise ValueError(
            "Cannot export checkpoint with attn_value_residual_dynamic=True to GGUF / Qwen3: "
            "dynamic token-gated value residuals have no standard GGUF op."
        )
    if cfg.get("use_cplm_head", False) and not allow_cplm_sidecar:
        raise ValueError(
            "Cannot export checkpoint with use_cplm_head=True to stock Qwen3 without CPLM sidecar support."
        )
    if cfg.get("attn_value_residual", False):
        if not allow_attn_value_residual:
            raise ValueError("Cannot export checkpoint with attn_value_residual=True to stock Qwen3.")
        if cfg.get("attn_value_residual_per_head", False) and not allow_per_head_value_residual:
            raise ValueError(
                "Cannot export checkpoint with attn_value_residual_per_head=True (MHAR) without "
                "--allow-per-head-value-residual (stock qwen3/glm4moe GGUF loaders expect scalar [1] attn_v_residual.weight)."
            )
        layers = _collect_layer_prefixes(cfg)
        if not layers or any(lt != "gqa" for _, lt in layers):
            raise ValueError("attn_value_residual=True requires an all-GQA checkpoint for GGUF export.")
    # Residual-pathway options (U-Net skips, token smear, value embeddings) add paths a Qwen3 graph does not have.
    for flag in ("unet_skips", "smear_gate"):
        if cfg.get(flag, False):
            raise ValueError(f"Cannot export checkpoint with {flag}=True to GGUF / Qwen3: {flag} has no counterpart there.")
    if int(cfg.get("value_embeds", 0) or 0) > 0:
        raise ValueError(
            f"Cannot export checkpoint with value_embeds={cfg.get('value_embeds')} to GGUF / Qwen3: "
            "value_embeds has no counterpart there."
        )
    if int(cfg.get("kv_short_conv", 0) or 0) > 0:
        raise ValueError(
            f"Cannot export checkpoint with kv_short_conv={cfg.get('kv_short_conv')} to GGUF: "
            "kv_short_conv is not exportable yet."
        )

    # Delta / v3 pillars add heads, memories and loops that change the logits and have no llama.cpp or Qwen3 op.
    for flag in (
        "use_adaptive_loop", "use_delta_head", "use_pkm_memory", "use_mental_compiler",
        "use_span_delta", "use_boundary_deliberation", "use_line_critic", "use_key_ridge_vault",
    ):
        if cfg.get(flag, False):
            raise ValueError(f"Cannot export checkpoint with {flag}=True: it has no GGUF / Qwen3 counterpart.")

    softcap = float(cfg.get("logit_softcap", 0.0))
    if softcap > 0.0 and not allow_softcap_drop:
        raise ValueError(
            f"Checkpoint has logit_softcap={softcap}, which `qwen3`/`glm4moe` in llama.cpp do not apply. "
            "Train with a GGUF-native preset (`1b-gguf-core`, `1b-gguf`, `tiny-gguf`, or `--logit-softcap 0.0`) "
            "for exact logit parity, or pass `--allow-softcap-drop` to export without softcap."
        )
    return softcap


def validate_gguf_exportable(
    cfg: Mapping[str, Any] | Any,
    *,
    allow_softcap_drop: bool = False,
    allow_attn_value_residual: bool = True,
    allow_per_head_value_residual: bool = False,
    allow_cplm_sidecar: bool = True,
) -> float:
    """Validate that ``cfg`` (dict or OrreryConfig) is exportable to GGUF v3; raises ValueError on blockers."""
    return check_exportable_config(
        cfg,
        allow_softcap_drop=allow_softcap_drop,
        allow_attn_value_residual=allow_attn_value_residual,
        allow_per_head_value_residual=allow_per_head_value_residual,
        allow_cplm_sidecar=allow_cplm_sidecar,
    )


_DENSE_FFN_GGUF = {
    "ffn.ffn.gate_proj.weight": ("ffn_gate.weight",),
    "ffn.ffn.up_proj.weight": ("ffn_up.weight",),
    "ffn.ffn.gate_up_proj.weight": ("ffn_gate.weight", "ffn_up.weight"),
    "ffn.ffn.down_proj.weight": ("ffn_down.weight",),
}
_MOE_PROJ_GGUF = {
    "gate_proj.weight": ("ffn_gate",),
    "up_proj.weight": ("ffn_up",),
    "gate_up_proj.weight": ("ffn_gate", "ffn_up"),
    "down_proj.weight": ("ffn_down",),
}


def gguf_tensor_names(param_name: str, cfg: dict[str, Any], *, loop_cond_folded: bool = False) -> tuple[str, ...]:
    """The GGUF tensor(s) ``export_orrery_to_gguf`` writes from model parameter ``param_name`` (the export schema).

    ``param_name`` is a ``named_parameters`` / state-dict name of an ``OrreryForCausalLM`` built from ``cfg`` (a
    ``torch.compile`` ``_orig_mod.`` prefix is ignored), in the canonical or the fused (``qkv_proj`` / ``gate_up_proj``)
    layout; a fused parameter maps to every slice written from it. ``loop_cond_folded`` is the GGUF's
    ``orrery.loop_cond_folded``: a folded export also writes the (tied) embedding to ``output.weight``. Returns ``()``
    for a parameter that has no tensor of its own (``loop_cond`` gamma / beta / LoRA, folded into
    ``token_embd.weight``). Raises ValueError for a parameter the export has no place for. Pure; no I/O.
    """
    name = param_name.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
    tied = bool(cfg.get("tie_word_embeddings", True))
    if name == "model.embed_tokens.weight" or (name == "lm_head.weight" and tied):
        return ("token_embd.weight", "output.weight") if tied and loop_cond_folded else ("token_embd.weight",)
    if name == "lm_head.weight":
        return ("output.weight",)
    if name == "model.norm.weight":
        return ("output_norm.weight",)
    if name.startswith(("model.loop_cond.", "mtp_heads.", "cplm_head.")):
        return ()
    layers = _collect_layer_prefixes(cfg)
    for il, (prefix, _) in enumerate(layers):
        if name.startswith(prefix + "."):
            rest = name[len(prefix) + 1:]
            break
    else:
        raise ValueError(f"Parameter {param_name!r} has no tensor in the GGUF export schema (not a layer parameter).")
    is_moe = int(cfg.get("num_experts", 1)) > 1
    value_residual = bool(cfg.get("attn_value_residual", False)) and len(layers) > 1
    local: tuple[str, ...] | None = {
        "attn_norm.weight": ("attn_norm.weight",),
        "mixer.q_proj.weight": ("attn_q.weight",),
        "mixer.k_proj.weight": ("attn_k.weight",),
        "mixer.v_proj.weight": ("attn_v.weight",),
        "mixer.qkv_proj.weight": ("attn_q.weight", "attn_k.weight", "attn_v.weight"),
        "mixer.o_proj.weight": ("attn_output.weight",),
        "mixer.q_norm.weight": ("attn_q_norm.weight",),
        "mixer.k_norm.weight": ("attn_k_norm.weight",),
        "ffn_norm.weight": ("post_attention_norm.weight",) if is_moe else ("ffn_norm.weight",),
    }.get(rest)
    if local is None and rest == "mixer.value_lam" and value_residual and il > 0:
        local = ("attn_v_residual.weight",)
    if local is None and not is_moe:
        local = _DENSE_FFN_GGUF.get(rest)
    if local is None and is_moe:
        if rest == "ffn.router.weight":
            local = ("ffn_gate_inp.weight",)
        elif rest == "ffn.exp_probs_b":
            local = ("exp_probs_b.bias",)
        elif rest.startswith("ffn.shared_expert.") and rest[len("ffn.shared_expert."):] in _MOE_PROJ_GGUF:
            local = tuple(f"{t}_shexp.weight" for t in _MOE_PROJ_GGUF[rest[len("ffn.shared_expert."):]])
        elif rest.startswith("ffn.experts."):
            expert, _, proj = rest[len("ffn.experts."):].partition(".")
            if expert.isdigit() and int(expert) < int(cfg["num_experts"]) and proj in _MOE_PROJ_GGUF:
                local = tuple(f"{t}_exps.weight" for t in _MOE_PROJ_GGUF[proj])
    if local is None:
        raise ValueError(f"Parameter {param_name!r} has no tensor in the GGUF export schema.")
    return tuple(f"blk.{il}.{t}" for t in local)


def _check_value_lam_keys(store: _CheckpointTensorStore, layers: list[tuple[str, str]], enabled: bool) -> None:
    expected = {f"{prefix}.mixer.value_lam" for prefix, _ in layers[1:]} if enabled else set()
    actual = {key for key in store.keys() if "value_lam" in key.split(".")}  # noqa: SIM118
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(f"Invalid attn_value_residual checkpoint tensors: missing {missing}, unexpected {unexpected}.")


def _read_value_lam(store: _CheckpointTensorStore, key: str, *, expected_len: int = 1) -> torch.Tensor:
    shape = store.shape(key)
    if shape != (expected_len,):
        raise ValueError(f"Checkpoint tensor {key!r} must have shape ({expected_len},), got {shape}.")
    coefficient = store.get(key)
    if not coefficient.is_floating_point():
        raise ValueError(f"Checkpoint tensor {key!r} must be floating-point, got {coefficient.dtype}.")
    coefficient = coefficient.to(torch.float32)
    if not torch.isfinite(coefficient).all():
        raise ValueError(f"Checkpoint tensor {key!r} must be finite in F32.")
    return coefficient


def _read_exp_probs_b(store: _CheckpointTensorStore, key: str, num_experts: int) -> torch.Tensor:
    shape = store.shape(key)
    if shape != (num_experts,):
        raise ValueError(f"Checkpoint tensor {key!r} must have shape ({num_experts},), got {shape}.")
    bias = store.get(key)
    if not bias.is_floating_point():
        raise ValueError(f"Checkpoint tensor {key!r} must be floating-point, got {bias.dtype}.")
    bias = bias.to(torch.float32)
    if not torch.isfinite(bias).all():
        raise ValueError(f"Checkpoint tensor {key!r} must be finite in F32.")
    return bias


def fold_loop_cond(
    store: _CheckpointTensorStore,
    cfg: dict[str, Any],
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Fold a non-zero ``loop_cond`` (``x * (1 + gamma[0]) + beta[0]``) exactly into the token embedding.

    Returns ``(embed_w, lm_head_w, folded)``; a folded model gets an untied head holding the original embedding.
    Refuses a non-zero ``lora_b`` and a non-zero fold when prelude layers exist.
    """
    loop_cond_folded = False
    if "model.loop_cond.gamma" in store or "model.loop_cond.beta" in store:
        gamma0 = store.get("model.loop_cond.gamma")[0].float() if "model.loop_cond.gamma" in store else None
        beta0 = store.get("model.loop_cond.beta")[0].float() if "model.loop_cond.beta" in store else None
        lora_b = store.get("model.loop_cond.lora_b")[0].float() if "model.loop_cond.lora_b" in store else None

        gamma_nonzero = gamma0 is not None and float(gamma0.abs().max().item()) > 0.0
        beta_nonzero = beta0 is not None and float(beta0.abs().max().item()) > 0.0
        lora_nonzero = lora_b is not None and float(lora_b.abs().max().item()) > 0.0

        if lora_nonzero:
            raise ValueError(
                "Checkpoint has non-zero loop_cond.lora_b weights, which cannot be represented in standard GGUF / Qwen3."
            )
        if gamma_nonzero or beta_nonzero:
            if int(cfg.get("num_prelude_layers", 0)) > 0:
                raise ValueError(
                    "Cannot fold non-zero loop_cond into token_embd when num_prelude_layers > 0."
                )
            # Preserve exact untied lm_head from the original embedding before folding affine loop_cond
            if lm_head_w is None:
                lm_head_w = embed_w.clone()
            folded = embed_w.float()
            if gamma0 is not None:
                folded = folded * (1.0 + gamma0.unsqueeze(0))
            if beta0 is not None:
                folded = folded + beta0.unsqueeze(0)
            # Keep folded result in FP32 so _tensor_to_ggml_bytes casts once to weight_ggml_type
            embed_w = folded
            loop_cond_folded = True
    return embed_w, lm_head_w, loop_cond_folded


_HIGH_PRECISION_QUANTS = frozenset({"F32", "F16", "BF16", "Q8_0"})


def resformer_quantize_tensor_types(
    value_lambdas: Mapping[int, float | Sequence[float]],
    *,
    quantize: str | None = None,
    amp_threshold: float = 1.5,
    v0_type: str = "f16",
    upper_v_type: str = "q8_0",
) -> list[tuple[str, str]]:
    """Build ``llama-quantize --tensor-type`` overrides protecting ResFormer value-residual amplification.

    Because layer ``l`` mixes ``v_l <- lam_l * v_l + (1 - lam_l) * v_0``, negative upper-layer ``lam_l``
    (e.g. ``-2.05``) amplifies ``blk.0.attn_v.weight`` quantization variance by ``(1 - lam_l)^2`` (~9.31x).
    Pin ``blk.0.attn_v.weight`` to F16 (+1 MB) and high-amplification upper-layer ``attn_v`` tensors to Q8_0.
    Supports both scalar ``float`` lambdas and per-head MHAR sequences (triggers if ANY head exceeds threshold).
    """
    if not value_lambdas:
        return []
    q_upper = (quantize or "").strip().upper()
    if q_upper in {"F32", "F16", "BF16"}:
        return []
    overrides: list[tuple[str, str]] = [("blk.0.attn_v.weight", v0_type)]
    if q_upper not in _HIGH_PRECISION_QUANTS:
        for il in sorted(value_lambdas):
            if il <= 0:
                continue
            raw_val = value_lambdas[il]
            if isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes)):
                lams = [float(x) for x in raw_val]
            else:
                lams = [float(raw_val)]
            if any(abs(1.0 - lam) >= amp_threshold or abs(lam) >= 1.0 for lam in lams):
                overrides.append((f"blk.{il}.attn_v.weight", upper_v_type))
    return overrides


def moe_quantize_tensor_types(
    num_experts: int,
    num_layers: int,
    *,
    quantize: str | None = None,
) -> list[tuple[str, str]]:
    """Build ``llama-quantize --tensor-type`` overrides keeping MoE router weights in F32."""
    q_upper = (quantize or "").strip().upper()
    if int(num_experts) <= 1 or int(num_layers) <= 0 or not q_upper or q_upper == "F32":
        return []
    return [(f"blk.{il}.ffn_gate_inp.weight", "f32") for il in range(int(num_layers))]


def export_orrery_to_gguf(
    ckpt_dir: Path,
    out_path: Path,
    *,
    outtype: str = "bf16",
    model_name: str | None = None,
    allow_softcap_drop: bool = False,
    allow_per_head_value_residual: bool = False,
    quantize: str | None = None,
    quantize_bin: Path | None = None,
    imatrix: Path | None = None,
    protect_value_residual: bool = True,
    keep_unquantized: bool = False,
    role: str = "auto",
    write_modelfile: bool = True,
    cplm_lex_format: str = "csr_v1",
    richgate_receipt: Path | None = None,
    tree2_draft_receipt: Path | None = None,
    tree2_budget_receipt: Path | None = None,
    tree2_lazy_pregate_receipt: Path | None = None,
    allowed_root: Path | None = None,
    tensor_store: Any | None = None,
    source_step: int | None = None,
) -> dict[str, Any]:
    """Export an Orrery HF checkpoint directory to a GGUF v3 file.

    ``role`` selects the stop token: ``chat`` (``<|im_end|>``; post-trained models), ``base`` (``<eos>``) or
    ``auto`` (``chat`` when the tokenizer has ``<|im_end|>`` and a chat template). Unless ``write_modelfile`` is
    false, an Ollama ``<out stem>.Modelfile`` is written next to the GGUF.

    Returns a structured dictionary with architecture, tensor counts, file size,
    and optional quantization artifact details.
    """
    ckpt_dir = Path(ckpt_dir)
    out_path = Path(out_path)
    cplm_lex_format_key = cplm_lex_format.strip().lower()
    if cplm_lex_format_key not in ("csr_v1", "csr_u32", "dense_v1", "rans_v1"):
        raise ValueError(
            f"cplm_lex_format must be one of ('csr_v1', 'csr_u32', 'dense_v1', 'rans_v1'), got {cplm_lex_format!r}"
        )
    outtype_key = outtype.lower()
    if outtype_key not in OUTTYPE_MAP:
        raise ValueError(f"outtype must be one of {sorted(OUTTYPE_MAP)}, got {outtype!r}")
    weight_ggml_type, file_type_id = OUTTYPE_MAP[outtype_key]

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("model_type") != "orrery":
        raise ValueError(f"Expected model_type='orrery', got {cfg.get('model_type')!r}")
    if ckpt_dir.is_dir() and cfg.get("document_start") is None:
        from types import SimpleNamespace

        from orrery.document_prompts import restore_release_document_start

        cfg_ns = SimpleNamespace(model_type=cfg.get("model_type"), document_start=None)
        restore_release_document_start(cfg_ns, str(ckpt_dir), local_files_only=True)
        if cfg_ns.document_start is not None:
            cfg["document_start"] = cfg_ns.document_start

    # Fail-closed compatibility validation (shared with export_hf_qwen3)
    softcap = check_exportable_config(
        cfg,
        allow_softcap_drop=allow_softcap_drop,
        allow_attn_value_residual=True,
        allow_per_head_value_residual=allow_per_head_value_residual,
        allow_cplm_sidecar=True,
    )
    attn_value_residual = bool(cfg.get("attn_value_residual", False))
    attn_value_residual_per_head = bool(cfg.get("attn_value_residual_per_head", False)) and attn_value_residual

    layers = _collect_layer_prefixes(cfg)
    if not layers:
        raise ValueError("Checkpoint has 0 transformer blocks.")
    bad_mixers = sorted({lt for _, lt in layers if lt != "gqa"})
    if bad_mixers:
        raise ValueError(
            f"Unsupported layer mixer(s) for GGUF export: {bad_mixers}. "
            "Currently supported: pure GQA layers (`gqa`) for exact `qwen3`/`glm4moe` export."
        )
    if attn_value_residual and len(layers) == 1:
        attn_value_residual = False
        print("Value residuals have no effect with one GQA layer. Exporting plain Qwen3.", file=sys.stderr)

    vocab_size = int(cfg["vocab_size"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or (hidden_size // num_heads))
    max_pos = int(cfg.get("max_position_embeddings", 2048))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    num_experts = int(cfg.get("num_experts", 1))
    active_experts = cfg.get("num_experts_per_tok", 1)
    shared_ff = int(cfg.get("shared_expert_intermediate_size") or intermediate_size)
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", True))

    is_moe = num_experts > 1
    if is_moe:
        if type(active_experts) is not int or not 1 <= active_experts <= num_experts:
            raise ValueError(
                f"glm4moe GGUF requires num_experts_per_tok to be an integer in [1, {num_experts}], "
                f"got {active_experts!r}."
            )
        if shared_ff <= 0 or shared_ff % intermediate_size != 0:
            raise ValueError(
                f"glm4moe GGUF requires shared_expert_intermediate_size ({shared_ff}) to be a multiple "
                f"of intermediate_size ({intermediate_size})."
            )
        n_expert_shared = shared_ff // intermediate_size
        arch = "glm4moe"
    else:
        n_expert_shared = 0
        arch = "qwen3"
    num_experts_per_tok = int(active_experts)

    tok_payload = _load_tokenizer_payload(ckpt_dir, vocab_size=vocab_size, cfg=cfg, role=role)
    owns_store = tensor_store is None
    store = _CheckpointTensorStore(ckpt_dir) if owns_store else tensor_store

    try:
        if any(key.endswith(".ffn.hero_alpha") for key in store.keys()):  # noqa: SIM118
            raise ValueError(
                "Cannot export checkpoint containing hero_alpha weights: "
                "use_hero_router=True (HERO cross-layer router fusion has no standard GGUF/llama.cpp representation)."
            )
        _check_value_lam_keys(store, layers, attn_value_residual)
        # Check whether loop_cond exists and is non-zero; fold exactly into token_embd if possible
        loop_cond_folded = False
        embed_w = store.get("model.embed_tokens.weight")
        if not tie_word_embeddings:
            if "lm_head.weight" not in store:
                raise ValueError(
                    "Checkpoint has tie_word_embeddings=False but is missing 'lm_head.weight'; "
                    "refusing to silently tie output.weight to token_embd.weight."
                )
            lm_head_w = store.get("lm_head.weight")
        else:
            lm_head_w = None

        embed_w, lm_head_w, loop_cond_folded = fold_loop_cond(store, cfg, embed_w, lm_head_w)

        writer = GGUFWriter(alignment=GGUF_DEFAULT_ALIGNMENT)

        # --- General metadata ---
        resolved_name = model_name or ckpt_dir.name
        writer.add_string("general.architecture", arch)
        writer.add_string("general.type", "model")
        writer.add_string("general.name", resolved_name)
        writer.add_string("general.basename", "Orrery")
        writer.add_uint32("general.file_type", file_type_id)
        writer.add_uint32("general.quantization_version", 2)
        writer.add_uint32("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        writer.add_string("orrery.model_type", "orrery")
        writer.add_bool("orrery.loop_cond_folded", loop_cond_folded)
        if source_step is not None:
            writer.add_int32("orrery.training.source_step", int(source_step))
        ds = cfg.get("document_start")
        if isinstance(ds, dict):
            ds_kind = ds.get("kind")
            if isinstance(ds_kind, str) and ds_kind:
                writer.add_string("orrery.document_start.kind", ds_kind)
            ds_id = ds.get("id")
            if isinstance(ds_id, int) and not isinstance(ds_id, bool):
                writer.add_int32("orrery.document_start.id", ds_id)

        # --- Architecture hyperparameters ---
        writer.add_uint32(f"{arch}.context_length", max_pos)
        writer.add_uint32(f"{arch}.embedding_length", hidden_size)
        writer.add_uint32(f"{arch}.block_count", len(layers))
        writer.add_uint32(f"{arch}.feed_forward_length", intermediate_size)
        writer.add_uint32(f"{arch}.attention.head_count", num_heads)
        writer.add_uint32(f"{arch}.attention.head_count_kv", num_kv_heads)
        writer.add_uint32(f"{arch}.attention.key_length", head_dim)
        writer.add_uint32(f"{arch}.attention.value_length", head_dim)
        if attn_value_residual:
            writer.add_bool(f"{arch}.attention.value_residual", True)
            if attn_value_residual_per_head:
                writer.add_bool(f"{arch}.attention.value_residual_per_head", True)
        writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
        writer.add_float32(f"{arch}.rope.freq_base", rope_theta)
        writer.add_uint32(f"{arch}.rope.dimension_count", head_dim)
        writer.add_uint32(f"{arch}.vocab_size", vocab_size)

        if is_moe:
            writer.add_uint32(f"{arch}.expert_count", num_experts)
            writer.add_uint32(f"{arch}.expert_used_count", num_experts_per_tok)
            writer.add_uint32(f"{arch}.expert_feed_forward_length", intermediate_size)
            writer.add_uint32(f"{arch}.expert_shared_count", n_expert_shared)
            writer.add_uint32(f"{arch}.leading_dense_block_count", 0)
            writer.add_bool(f"{arch}.expert_weights_norm", num_experts_per_tok > 1)
            writer.add_float32(f"{arch}.expert_weights_scale", 1.0)
            writer.add_uint32(f"{arch}.expert_gating_func", LLAMA_EXPERT_GATING_SOFTMAX)
            writer.add_uint32(f"{arch}.nextn_predict_layers", 0)

        # --- Tokenizer metadata (ByteLevel BPE; pre = gpt-2 or llama-bpe) ---
        writer.add_string("tokenizer.ggml.model", "gpt2")
        writer.add_string("tokenizer.ggml.pre", tok_payload["pre"])
        writer.add_string_array("tokenizer.ggml.tokens", tok_payload["tokens"])
        writer.add_int32_array("tokenizer.ggml.token_type", tok_payload["token_types"])
        writer.add_string_array("tokenizer.ggml.merges", tok_payload["merges"])
        writer.add_uint32("tokenizer.ggml.bos_token_id", tok_payload["bos_token_id"])
        writer.add_uint32("tokenizer.ggml.eos_token_id", tok_payload["eos_token_id"])
        writer.add_uint32("tokenizer.ggml.unknown_token_id", tok_payload["unk_token_id"])
        writer.add_uint32("tokenizer.ggml.padding_token_id", tok_payload["pad_token_id"])
        if tok_payload["eot_token_id"] is not None:
            writer.add_uint32("tokenizer.ggml.eot_token_id", tok_payload["eot_token_id"])
        for fim_key, fim_id in tok_payload["fim_token_ids"].items():
            writer.add_uint32(f"tokenizer.ggml.{fim_key}_token_id", fim_id)
        writer.add_bool("tokenizer.ggml.add_bos_token", tok_payload["add_bos_token"])
        writer.add_bool("tokenizer.ggml.add_eos_token", tok_payload["add_eos_token"])
        writer.add_string("tokenizer.chat_template", tok_payload["chat_template"])

        # --- Tensors (streamed lazily so peak RAM stays small even for 9B models) ---
        # Always keep 1D norms/biases and MoE router gates in F32 for llama.cpp kernel precision
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        def _add_store_tensor(gguf_name: str, store_key: str, ggml_type: int) -> None:
            t_shape = store.shape(store_key)
            eff_type = _select_tensor_ggml_type(gguf_name, t_shape, ggml_type, outtype_key)
            writer.add_lazy_tensor(
                gguf_name,
                t_shape,
                eff_type,
                lambda k=store_key, dt=eff_type: _tensor_to_ggml_bytes(store.get(k), dt),
            )

        def _add_sliced_store_tensor(
            gguf_name: str, store_key: str, start: int, end: int, ggml_type: int
        ) -> None:
            full_shape = store.shape(store_key)
            slice_shape = (end - start,) + full_shape[1:]
            eff_type = _select_tensor_ggml_type(gguf_name, slice_shape, ggml_type, outtype_key)
            writer.add_lazy_tensor(
                gguf_name,
                slice_shape,
                eff_type,
                lambda k=store_key, s=start, e=end, dt=eff_type: _tensor_to_ggml_bytes(
                    store.get_row_slice(k, s, e), dt
                ),
            )

        def _add_stacked_experts(gguf_name: str, keys: list[str], ggml_type: int) -> None:
            first_shape = store.shape(keys[0])
            stacked_shape = (len(keys),) + first_shape
            eff_type = _select_tensor_ggml_type(gguf_name, stacked_shape, ggml_type, outtype_key)

            def _produce(ks: list[str] = keys, dt: int = eff_type) -> bytes:
                # Stream expert-by-expert into contiguous stacked bytes without holding full 3D copy
                return b"".join(_tensor_to_ggml_bytes(store.get(k), dt) for k in ks)

            writer.add_lazy_tensor(gguf_name, stacked_shape, eff_type, _produce)

        def _add_stacked_sliced_experts(
            gguf_name: str, keys: list[str], start: int, end: int, ggml_type: int
        ) -> None:
            first_shape = store.shape(keys[0])
            stacked_shape = (len(keys), end - start) + first_shape[1:]
            eff_type = _select_tensor_ggml_type(gguf_name, stacked_shape, ggml_type, outtype_key)

            def _produce(ks: list[str] = keys, s: int = start, e: int = end, dt: int = eff_type) -> bytes:
                return b"".join(_tensor_to_ggml_bytes(store.get_row_slice(k, s, e), dt) for k in ks)

            writer.add_lazy_tensor(gguf_name, stacked_shape, eff_type, _produce)

        embed_type = _select_tensor_ggml_type(
            "token_embd.weight", tuple(int(d) for d in embed_w.shape), weight_ggml_type, outtype_key
        )
        writer.add_tensor("token_embd.weight", embed_w, embed_type)
        _add_store_tensor("output_norm.weight", "model.norm.weight", GGML_TYPE_F32)
        if lm_head_w is not None:
            out_type = _select_tensor_ggml_type(
                "output.weight", tuple(int(d) for d in lm_head_w.shape), weight_ggml_type, outtype_key
            )
            writer.add_tensor("output.weight", lm_head_w, out_type)

        value_lambdas: dict[int, float | list[float]] = {}
        for il, (prefix, _) in enumerate(layers):
            _add_store_tensor(f"blk.{il}.attn_norm.weight", f"{prefix}.attn_norm.weight", GGML_TYPE_F32)
            q_key = f"{prefix}.mixer.q_proj.weight"
            k_key = f"{prefix}.mixer.k_proj.weight"
            v_key = f"{prefix}.mixer.v_proj.weight"
            qkv_key = f"{prefix}.mixer.qkv_proj.weight"
            if q_key in store or k_key in store or v_key in store:
                if qkv_key in store:
                    raise ValueError(f"Checkpoint has both {qkv_key!r} and unfused Q/K/V keys")
                _add_store_tensor(f"blk.{il}.attn_q.weight", q_key, weight_ggml_type)
                _add_store_tensor(f"blk.{il}.attn_k.weight", k_key, weight_ggml_type)
                _add_store_tensor(f"blk.{il}.attn_v.weight", v_key, weight_ggml_type)
            elif qkv_key in store:
                expected_qkv = (q_dim + 2 * kv_dim, hidden_size)
                if store.shape(qkv_key) != expected_qkv:
                    raise ValueError(f"Tensor {qkv_key!r} has shape {store.shape(qkv_key)}, expected {expected_qkv}")
                _add_sliced_store_tensor(f"blk.{il}.attn_q.weight", qkv_key, 0, q_dim, weight_ggml_type)
                _add_sliced_store_tensor(f"blk.{il}.attn_k.weight", qkv_key, q_dim, q_dim + kv_dim, weight_ggml_type)
                _add_sliced_store_tensor(
                    f"blk.{il}.attn_v.weight", qkv_key, q_dim + kv_dim, q_dim + 2 * kv_dim, weight_ggml_type
                )
            else:
                _add_store_tensor(f"blk.{il}.attn_q.weight", q_key, weight_ggml_type)
                _add_store_tensor(f"blk.{il}.attn_k.weight", k_key, weight_ggml_type)
                _add_store_tensor(f"blk.{il}.attn_v.weight", v_key, weight_ggml_type)
            if attn_value_residual and il > 0:
                expected_len = num_kv_heads if attn_value_residual_per_head else 1
                coefficient = _read_value_lam(store, f"{prefix}.mixer.value_lam", expected_len=expected_len)
                value_lambdas[il] = (
                    [float(x) for x in coefficient.tolist()]
                    if attn_value_residual_per_head
                    else float(coefficient.item())
                )
                writer.add_tensor(f"blk.{il}.attn_v_residual.weight", coefficient, GGML_TYPE_F32)
            _add_store_tensor(f"blk.{il}.attn_output.weight", f"{prefix}.mixer.o_proj.weight", weight_ggml_type)
            _add_store_tensor(f"blk.{il}.attn_q_norm.weight", f"{prefix}.mixer.q_norm.weight", GGML_TYPE_F32)
            _add_store_tensor(f"blk.{il}.attn_k_norm.weight", f"{prefix}.mixer.k_norm.weight", GGML_TYPE_F32)

            if not is_moe:
                _add_store_tensor(f"blk.{il}.ffn_norm.weight", f"{prefix}.ffn_norm.weight", GGML_TYPE_F32)
                g_key = f"{prefix}.ffn.ffn.gate_proj.weight"
                u_key = f"{prefix}.ffn.ffn.up_proj.weight"
                gu_key = f"{prefix}.ffn.ffn.gate_up_proj.weight"
                if g_key in store or u_key in store:
                    if gu_key in store:
                        raise ValueError(f"Checkpoint has both {gu_key!r} and unfused gate/up keys")
                    _add_store_tensor(f"blk.{il}.ffn_gate.weight", g_key, weight_ggml_type)
                    _add_store_tensor(f"blk.{il}.ffn_up.weight", u_key, weight_ggml_type)
                elif gu_key in store:
                    expected_gu = (2 * intermediate_size, hidden_size)
                    if store.shape(gu_key) != expected_gu:
                        raise ValueError(f"Tensor {gu_key!r} has shape {store.shape(gu_key)}, expected {expected_gu}")
                    _add_sliced_store_tensor(f"blk.{il}.ffn_gate.weight", gu_key, 0, intermediate_size, weight_ggml_type)
                    _add_sliced_store_tensor(
                        f"blk.{il}.ffn_up.weight", gu_key, intermediate_size, 2 * intermediate_size, weight_ggml_type
                    )
                else:
                    _add_store_tensor(f"blk.{il}.ffn_gate.weight", g_key, weight_ggml_type)
                    _add_store_tensor(f"blk.{il}.ffn_up.weight", u_key, weight_ggml_type)
                _add_store_tensor(f"blk.{il}.ffn_down.weight", f"{prefix}.ffn.ffn.down_proj.weight", weight_ggml_type)
            else:
                _add_store_tensor(f"blk.{il}.post_attention_norm.weight", f"{prefix}.ffn_norm.weight", GGML_TYPE_F32)
                _add_store_tensor(f"blk.{il}.ffn_gate_inp.weight", f"{prefix}.ffn.router.weight", GGML_TYPE_F32)
                exp_b_key = f"{prefix}.ffn.exp_probs_b"
                if exp_b_key in store:
                    bias_f32 = _read_exp_probs_b(store, exp_b_key, num_experts)
                    writer.add_tensor(f"blk.{il}.exp_probs_b.bias", bias_f32, GGML_TYPE_F32)
                elif bool(cfg.get("use_aux_loss_free_router", False)):
                    raise ValueError(
                        f"Checkpoint with use_aux_loss_free_router=True is missing required tensor {exp_b_key!r}."
                    )
                else:
                    # glm4moe requires blk.{il}.exp_probs_b.bias; all zeros preserves exact Softmax routing
                    writer.add_lazy_tensor(
                        f"blk.{il}.exp_probs_b.bias",
                        (num_experts,),
                        GGML_TYPE_F32,
                        lambda n=num_experts: bytes(4 * n),
                    )
                exp_g_keys = [f"{prefix}.ffn.experts.{e}.gate_proj.weight" for e in range(num_experts)]
                exp_u_keys = [f"{prefix}.ffn.experts.{e}.up_proj.weight" for e in range(num_experts)]
                exp_gu_keys = [f"{prefix}.ffn.experts.{e}.gate_up_proj.weight" for e in range(num_experts)]
                if any(k in store for k in exp_g_keys) or any(k in store for k in exp_u_keys):
                    if any(k in store for k in exp_gu_keys):
                        raise ValueError(f"Checkpoint has both fused and unfused MoE expert gate/up keys at {prefix!r}")
                    _add_stacked_experts(f"blk.{il}.ffn_gate_exps.weight", exp_g_keys, weight_ggml_type)
                    _add_stacked_experts(f"blk.{il}.ffn_up_exps.weight", exp_u_keys, weight_ggml_type)
                elif exp_gu_keys[0] in store:
                    expected_egu = (2 * intermediate_size, hidden_size)
                    for k in exp_gu_keys:
                        if store.shape(k) != expected_egu:
                            raise ValueError(f"Tensor {k!r} has shape {store.shape(k)}, expected {expected_egu}")
                    _add_stacked_sliced_experts(
                        f"blk.{il}.ffn_gate_exps.weight", exp_gu_keys, 0, intermediate_size, weight_ggml_type
                    )
                    _add_stacked_sliced_experts(
                        f"blk.{il}.ffn_up_exps.weight",
                        exp_gu_keys,
                        intermediate_size,
                        2 * intermediate_size,
                        weight_ggml_type,
                    )
                else:
                    _add_stacked_experts(f"blk.{il}.ffn_gate_exps.weight", exp_g_keys, weight_ggml_type)
                    _add_stacked_experts(f"blk.{il}.ffn_up_exps.weight", exp_u_keys, weight_ggml_type)
                _add_stacked_experts(
                    f"blk.{il}.ffn_down_exps.weight",
                    [f"{prefix}.ffn.experts.{e}.down_proj.weight" for e in range(num_experts)],
                    weight_ggml_type,
                )
                sh_g_key = f"{prefix}.ffn.shared_expert.gate_proj.weight"
                sh_u_key = f"{prefix}.ffn.shared_expert.up_proj.weight"
                sh_gu_key = f"{prefix}.ffn.shared_expert.gate_up_proj.weight"
                if sh_g_key in store or sh_u_key in store:
                    if sh_gu_key in store:
                        raise ValueError(f"Checkpoint has both {sh_gu_key!r} and unfused shared_expert gate/up keys")
                    _add_store_tensor(f"blk.{il}.ffn_gate_shexp.weight", sh_g_key, weight_ggml_type)
                    _add_store_tensor(f"blk.{il}.ffn_up_shexp.weight", sh_u_key, weight_ggml_type)
                elif sh_gu_key in store:
                    expected_sgu = (2 * shared_ff, hidden_size)
                    if store.shape(sh_gu_key) != expected_sgu:
                        raise ValueError(
                            f"Tensor {sh_gu_key!r} has shape {store.shape(sh_gu_key)}, expected {expected_sgu}"
                        )
                    _add_sliced_store_tensor(f"blk.{il}.ffn_gate_shexp.weight", sh_gu_key, 0, shared_ff, weight_ggml_type)
                    _add_sliced_store_tensor(
                        f"blk.{il}.ffn_up_shexp.weight", sh_gu_key, shared_ff, 2 * shared_ff, weight_ggml_type
                    )
                else:
                    _add_store_tensor(f"blk.{il}.ffn_gate_shexp.weight", sh_g_key, weight_ggml_type)
                    _add_store_tensor(f"blk.{il}.ffn_up_shexp.weight", sh_u_key, weight_ggml_type)
                _add_store_tensor(
                    f"blk.{il}.ffn_down_shexp.weight",
                    f"{prefix}.ffn.shared_expert.down_proj.weight",
                    weight_ggml_type,
                )

        # Wave-14A Rank 5: prepare & validate the complete CPLM sidecar (including lexical/rans_v1
        # encoding and receipt binding) BEFORE staging or replacing the destination GGUF file.
        cplm_sidecar_path: Path | None = None
        cplm_sidecar_tensors = 0
        cplm_sidecar_bytes = 0
        cplm_raw_bytes: bytes | None = None
        cplm_lex_meta_summary: dict[str, str] = {}
        if not bool(cfg.get("use_cplm_head", False)) and richgate_receipt is not None:
            raise ValueError("Cannot apply --richgate-receipt: checkpoint has use_cplm_head=False")
        if not bool(cfg.get("use_cplm_head", False)) and (
            tree2_draft_receipt is not None or tree2_budget_receipt is not None or tree2_lazy_pregate_receipt is not None
        ):
            raise ValueError("Cannot apply TREE2 draft/budget/lazy-pregate receipt: checkpoint has use_cplm_head=False")
        if bool(cfg.get("use_cplm_head", False)):
            import hashlib as _hashlib

            cplm_keys = sorted(k for k in store.keys() if k.startswith("cplm_head."))
            if not cplm_keys:
                raise ValueError("Checkpoint has use_cplm_head=True, but no 'cplm_head.*' tensors were found.")
            cplm_dict: dict[str, torch.Tensor] = {}
            for ck in cplm_keys:
                ct = store.get(ck).detach().cpu().contiguous()
                if ct.is_floating_point() and not torch.isfinite(ct.float()).all():
                    raise ValueError(f"CPLM sidecar tensor {ck!r} contains non-finite values.")
                cplm_dict[ck] = ct
            use_support_tilt_cfg = bool(cfg.get("cplm_use_support_tilt", False))
            use_novel_lex_cfg = bool(cfg.get("cplm_use_novel_lexical_mem", False))
            use_dirichlet_backoff_cfg = bool(cfg.get("cplm_use_dirichlet_backoff", False))
            use_mkn_backoff_cfg = bool(cfg.get("cplm_use_mkn_backoff", False))
            use_skip_bigram_cfg = bool(cfg.get("cplm_use_skip_bigram", False))
            use_rich_lex_gate_cfg = bool(cfg.get("cplm_use_rich_lex_gate", False))
            use_subword_morph_cfg = bool(cfg.get("cplm_use_subword_morphology", False))
            use_induction_cfg = bool(cfg.get("cplm_use_induction", True))
            use_uncertainty_gate_cfg = bool(cfg.get("cplm_use_uncertainty_gate", False))
            raw_lex_top_k = cfg.get("cplm_lexical_top_k", 32)
            if isinstance(raw_lex_top_k, bool) or not isinstance(raw_lex_top_k, int) or not (1 <= raw_lex_top_k <= 256):
                raise ValueError(
                    f"export_gguf: cplm_lexical_top_k must be an int in [1, 256], got {raw_lex_top_k!r}"
                )
            lex_top_k_cfg = raw_lex_top_k
            if use_mkn_backoff_cfg and use_dirichlet_backoff_cfg:
                raise ValueError(
                    "export_gguf: cplm_use_mkn_backoff=True is mutually exclusive with cplm_use_dirichlet_backoff=True."
                )
            if (use_mkn_backoff_cfg or use_skip_bigram_cfg or use_rich_lex_gate_cfg) and (
                not use_novel_lex_cfg or not use_uncertainty_gate_cfg or not use_induction_cfg
            ):
                raise ValueError(
                    "export_gguf: cplm_use_mkn_backoff / cplm_use_skip_bigram / cplm_use_rich_lex_gate require "
                    "cplm_use_novel_lexical_mem=True, cplm_use_uncertainty_gate=True, and cplm_use_induction=True."
                )
            if use_subword_morph_cfg and (not use_uncertainty_gate_cfg or not use_induction_cfg):
                raise ValueError(
                    "export_gguf: cplm_use_subword_morphology=True requires "
                    "cplm_use_uncertainty_gate=True and cplm_use_induction=True."
                )
            from orrery.cplm_lexical import (
                SCORE_ENCODING_MKN_U16,
                SCORE_ENCODING_RAW,
                compute_lexical_receipt_body_sha256,
                compute_lexical_table_sha256,
                cplm_novel_lex_gate_in_features,
                validate_subword_morphology_csr,
            )

            dirichlet_keys = ("cplm_head.raw_dirichlet_tau", "cplm_head.raw_count_gamma")
            if use_dirichlet_backoff_cfg:
                if not use_novel_lex_cfg or not use_uncertainty_gate_cfg or not use_induction_cfg:
                    raise ValueError(
                        "export_gguf: cplm_use_dirichlet_backoff=True requires "
                        "cplm_use_novel_lexical_mem=True, cplm_use_uncertainty_gate=True, "
                        "and cplm_use_induction=True."
                    )
                for req_k in dirichlet_keys:
                    if req_k not in cplm_dict:
                        raise ValueError(
                            f"Checkpoint has cplm_use_dirichlet_backoff=True, missing required sidecar tensor {req_k!r}."
                        )
                    dt = cplm_dict[req_k]
                    if not dt.is_floating_point():
                        raise ValueError(
                            f"Checkpoint Dirichlet tensor {req_k!r} must be floating-point, got dtype={dt.dtype}."
                        )
                    if tuple(dt.shape) not in ((), (1,)):
                        raise ValueError(
                            f"Checkpoint has invalid Dirichlet tensor {req_k!r} shape {tuple(dt.shape)}; expected () or (1,)."
                        )
                    if not torch.isfinite(dt.float()).all():
                        raise ValueError(f"CPLM Dirichlet tensor {req_k!r} contains non-finite values.")
                    cplm_dict[req_k] = dt.detach().cpu().to(dtype=torch.float32).contiguous()
            else:
                for stray_k in dirichlet_keys:
                    if stray_k in cplm_dict:
                        raise ValueError(
                            f"Checkpoint has cplm_use_dirichlet_backoff=False, but unexpected Dirichlet tensor {stray_k!r} is present."
                        )

            def _validate_fp32_scalar(key_name: str, label: str) -> None:
                if key_name not in cplm_dict:
                    raise ValueError(f"Checkpoint requires sidecar tensor {key_name!r} ({label}).")
                dt = cplm_dict[key_name]
                if not dt.is_floating_point():
                    raise ValueError(f"Checkpoint {label} tensor {key_name!r} must be floating-point, got dtype={dt.dtype}.")
                if tuple(dt.shape) not in ((), (1,)):
                    raise ValueError(f"Checkpoint {label} tensor {key_name!r} shape {tuple(dt.shape)}; expected () or (1,).")
                if not torch.isfinite(dt.float()).all():
                    raise ValueError(f"CPLM {label} tensor {key_name!r} contains non-finite values.")
                cplm_dict[key_name] = dt.detach().cpu().to(dtype=torch.float32).contiguous()

            if use_skip_bigram_cfg and use_dirichlet_backoff_cfg:
                _validate_fp32_scalar("cplm_head.raw_skip_tau", "skip Dirichlet precision")
                if "cplm_head.raw_beta_skip" in cplm_dict:
                    raise ValueError("Unexpected cplm_head.raw_beta_skip when cplm_use_dirichlet_backoff=True.")
            elif use_skip_bigram_cfg:
                _validate_fp32_scalar("cplm_head.raw_beta_skip", "skip-bigram scale")
                if "cplm_head.raw_skip_tau" in cplm_dict:
                    raise ValueError("Unexpected cplm_head.raw_skip_tau when cplm_use_dirichlet_backoff=False.")
            else:
                for stray_sk in ("cplm_head.raw_skip_tau", "cplm_head.raw_beta_skip"):
                    if stray_sk in cplm_dict:
                        raise ValueError(
                            f"Checkpoint has cplm_use_skip_bigram=False, but unexpected skip scalar {stray_sk!r} is present."
                        )

            morph_req_keys = (
                "cplm_head.morph_stem_of_tok",
                "cplm_head.morph_indptr",
                "cplm_head.morph_members",
                "cplm_head.morph_gate_proj.weight",
                "cplm_head.morph_gate_proj.bias",
            )
            # Single validated BOS boundary shared with GGUF metadata (Rank 8).
            eff_bos_id = int(tok_payload["bos_token_id"])
            if use_subword_morph_cfg:
                for req_k in morph_req_keys:
                    if req_k not in cplm_dict:
                        raise ValueError(
                            f"Checkpoint has cplm_use_subword_morphology=True, missing required sidecar tensor {req_k!r}."
                        )
                validate_subword_morphology_csr(
                    cplm_dict["cplm_head.morph_stem_of_tok"],
                    cplm_dict["cplm_head.morph_indptr"],
                    cplm_dict["cplm_head.morph_members"],
                    vocab_size=vocab_size,
                    sep_token_id=eff_bos_id,
                    require_nonempty=True,
                )
                mw = cplm_dict["cplm_head.morph_gate_proj.weight"]
                mb = cplm_dict["cplm_head.morph_gate_proj.bias"]
                if tuple(mw.shape) != (1, 14) or not mw.is_floating_point() or not bool(torch.isfinite(mw.float()).all()):
                    raise ValueError(f"Checkpoint has invalid morph_gate_proj.weight shape {tuple(mw.shape)} / dtype {mw.dtype}; expected finite float (1, 14).")
                if tuple(mb.shape) != (1,) or not mb.is_floating_point() or not bool(torch.isfinite(mb.float()).all()):
                    raise ValueError(f"Checkpoint has invalid morph_gate_proj.bias shape {tuple(mb.shape)} / dtype {mb.dtype}; expected finite float (1,).")
                cplm_dict["cplm_head.morph_gate_proj.weight"] = mw.detach().cpu().to(dtype=torch.float32).contiguous()
                cplm_dict["cplm_head.morph_gate_proj.bias"] = mb.detach().cpu().to(dtype=torch.float32).contiguous()
            else:
                for stray_mk in sorted(k for k in cplm_dict if k.startswith("cplm_head.morph_")):
                    raise ValueError(
                        f"Checkpoint has cplm_use_subword_morphology=False, but unexpected morphology tensor {stray_mk!r} is present."
                    )
            if not (use_novel_lex_cfg and use_skip_bigram_cfg):
                for stray_sb in (
                    "cplm_head.lex_skip_keys",
                    "cplm_head.lex_skip_ids",
                    "cplm_head.lex_skip_cnts",
                ):
                    if stray_sb in cplm_dict:
                        raise ValueError(
                            f"Checkpoint has cplm_use_skip_bigram={use_skip_bigram_cfg} / novel_lex={use_novel_lex_cfg}, "
                            f"but unexpected skip buffer {stray_sb!r} is present."
                        )
            if use_support_tilt_cfg:
                for req_k in ("cplm_head.support_tilt_proj.weight", "cplm_head.support_tilt_proj.bias"):
                    if req_k not in cplm_dict:
                        raise ValueError(f"Checkpoint has cplm_use_support_tilt=True, missing required sidecar tensor {req_k!r}.")
                if tuple(cplm_dict["cplm_head.support_tilt_proj.weight"].shape) != (1, 12):
                    raise ValueError(
                        "Checkpoint has invalid support_tilt_proj.weight shape "
                        f"{tuple(cplm_dict['cplm_head.support_tilt_proj.weight'].shape)}; expected (1, 12)."
                    )
                if tuple(cplm_dict["cplm_head.support_tilt_proj.bias"].shape) != (1,):
                    raise ValueError(
                        "Checkpoint has invalid support_tilt_proj.bias shape "
                        f"{tuple(cplm_dict['cplm_head.support_tilt_proj.bias'].shape)}; expected (1,)."
                    )
            if cplm_lex_format_key == "dense_v1" and (
                use_mkn_backoff_cfg or use_skip_bigram_cfg or use_subword_morph_cfg
            ):
                raise ValueError(
                    "export_gguf: cplm_lex_format='dense_v1' does not support "
                    "use_mkn_backoff, use_skip_bigram, or use_subword_morphology; "
                    "use 'csr_v1' or 'rans_v1'."
                )
            if cplm_lex_format_key == "rans_v1" and not (
                use_novel_lex_cfg and use_mkn_backoff_cfg and use_skip_bigram_cfg and use_subword_morph_cfg
            ):
                raise ValueError(
                    "export_gguf: cplm_lex_format='rans_v1' requires use_novel_lexical_mem=True, "
                    "use_mkn_backoff=True, use_skip_bigram=True, and use_subword_morphology=True."
                )
            if cplm_lex_format_key == "rans_v1" and (vocab_size > 32768 or lex_top_k_cfg > 32):
                raise ValueError(
                    f"export_gguf: cplm_lex_format='rans_v1' requires vocab_size <= 32768 and top_k <= 32 "
                    f"(got vocab_size={vocab_size}, top_k={lex_top_k_cfg})."
                )
            cplm_sidecar_path = out_path.with_suffix(out_path.suffix + ".cplm.safetensors")
            score_enc_meta = (
                SCORE_ENCODING_MKN_U16
                if use_mkn_backoff_cfg
                else (SCORE_ENCODING_RAW if use_novel_lex_cfg else "none")
            )
            cplm_meta = {
                "format": "pt",
                "orrery_cplm_dim": str(int(cfg.get("cplm_dim", 64))),
                "orrery_cplm_use_induction": "1" if bool(cfg.get("cplm_use_induction", True)) else "0",
                "orrery_cplm_use_pmi_prior": "1" if bool(cfg.get("cplm_use_pmi_prior", False)) else "0",
                "orrery_cplm_use_uncertainty_gate": "1" if bool(cfg.get("cplm_use_uncertainty_gate", False)) else "0",
                "orrery_cplm_use_support_tilt": "1" if use_support_tilt_cfg else "0",
                "orrery_cplm_use_novel_lexical_mem": "1" if use_novel_lex_cfg else "0",
                "orrery_cplm_use_dirichlet_backoff": "1" if use_dirichlet_backoff_cfg else "0",
                "orrery_cplm_use_mkn_backoff": "1" if use_mkn_backoff_cfg else "0",
                "orrery_cplm_use_skip_bigram": "1" if use_skip_bigram_cfg else "0",
                "orrery_cplm_use_rich_lex_gate": "1" if use_rich_lex_gate_cfg else "0",
                "orrery_cplm_use_subword_morphology": "1" if use_subword_morph_cfg else "0",
                "orrery_cplm_lex_score_encoding": score_enc_meta,
                "orrery_cplm_lexical_top_k": str(lex_top_k_cfg),
                "orrery_rope_theta": str(float(rope_theta)),
                "orrery_rms_norm_eps": str(float(rms_eps)),
                "orrery_bos_token_id": str(eff_bos_id),
            }
            lex_table_sha256: str | None = None
            if use_novel_lex_cfg:
                req_lex = (
                    "cplm_head.novel_lex_gate_proj.weight",
                    "cplm_head.novel_lex_gate_proj.bias",
                    "cplm_head.lex_uni_keys",
                    "cplm_head.lex_uni_ids",
                    "cplm_head.lex_uni_cnts",
                    "cplm_head.lex_bi_keys",
                    "cplm_head.lex_bi_ids",
                    "cplm_head.lex_bi_cnts",
                )
                if use_skip_bigram_cfg:
                    req_lex = (
                        *req_lex,
                        "cplm_head.lex_skip_keys",
                        "cplm_head.lex_skip_ids",
                        "cplm_head.lex_skip_cnts",
                    )
                for req_k in req_lex:
                    if req_k not in cplm_dict:
                        raise ValueError(f"Checkpoint has cplm_use_novel_lexical_mem=True, missing required sidecar tensor {req_k!r}.")
                expected_gate_in = cplm_novel_lex_gate_in_features(
                    use_dirichlet_backoff=use_dirichlet_backoff_cfg,
                    use_mkn_backoff=use_mkn_backoff_cfg,
                    use_skip_bigram=use_skip_bigram_cfg,
                    use_rich_lex_gate=use_rich_lex_gate_cfg,
                )
                if tuple(cplm_dict["cplm_head.novel_lex_gate_proj.weight"].shape) != (1, expected_gate_in):
                    raise ValueError(
                        "Checkpoint has invalid novel_lex_gate_proj.weight shape "
                        f"{tuple(cplm_dict['cplm_head.novel_lex_gate_proj.weight'].shape)}; expected (1, {expected_gate_in})."
                    )
                if tuple(cplm_dict["cplm_head.novel_lex_gate_proj.bias"].shape) != (1,):
                    raise ValueError(
                        "Checkpoint has invalid novel_lex_gate_proj.bias shape "
                        f"{tuple(cplm_dict['cplm_head.novel_lex_gate_proj.bias'].shape)}; expected (1,)."
                    )
                lex_groups = ("uni", "bi", "skip") if use_skip_bigram_cfg else ("uni", "bi")
                for grp in lex_groups:
                    gk = cplm_dict[f"cplm_head.lex_{grp}_keys"]
                    gi = cplm_dict[f"cplm_head.lex_{grp}_ids"]
                    gc = cplm_dict[f"cplm_head.lex_{grp}_cnts"]
                    if gk.ndim != 1 or gi.shape != (gk.shape[0], lex_top_k_cfg) or gc.shape != (gk.shape[0], lex_top_k_cfg):
                        raise ValueError(
                            f"Invalid CPLM lexical {grp} buffer shapes for top_k={lex_top_k_cfg}: "
                            f"keys={tuple(gk.shape)}, ids={tuple(gi.shape)}, cnts={tuple(gc.shape)}"
                        )
                if use_skip_bigram_cfg and int(cplm_dict["cplm_head.lex_skip_keys"].numel()) == 0:
                    raise ValueError("Checkpoint has cplm_use_skip_bigram=True, but lex_skip_keys is empty.")
                if (
                    int(cplm_dict["cplm_head.lex_uni_keys"].numel()) == 0
                    and int(cplm_dict["cplm_head.lex_bi_keys"].numel()) == 0
                    and (not use_skip_bigram_cfg or int(cplm_dict["cplm_head.lex_skip_keys"].numel()) == 0)
                ):
                    raise ValueError("Checkpoint has cplm_use_novel_lexical_mem=True, but all lexical tables are empty.")
                # Wave-14A Rank 7: always bind lexical table content SHA-256 separately from receipt JSON SHA-256.
                lex_table_sha256 = compute_lexical_table_sha256(cplm_dict)
                cplm_meta["orrery_cplm_lex_content_sha256"] = lex_table_sha256
                if cplm_lex_format_key == "rans_v1":
                    import stat as _stat
                    from orrery.cplm_lexical import (
                        _assert_no_symlink_or_reparse_chain,
                        encode_lexical_tables_rans,
                    )

                    _tok_raw_path = ckpt_dir / "tokenizer.json"
                    _assert_no_symlink_or_reparse_chain(_tok_raw_path, label="tokenizer.json")
                    _ckpt_norm = os.path.normcase(os.path.realpath(str(ckpt_dir)))
                    _ckpt_pfx = _ckpt_norm if _ckpt_norm.endswith(os.sep) else _ckpt_norm + os.sep
                    _tok_real = os.path.normcase(os.path.realpath(str(_tok_raw_path)))
                    if not _tok_real.startswith(_ckpt_pfx) or os.path.dirname(_tok_real) != _ckpt_norm:
                        raise ValueError(f"tokenizer.json resolves outside checkpoint directory: {_tok_raw_path}")
                    _tok_fd = os.open(_tok_real, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
                    try:
                        if not _stat.S_ISREG(os.fstat(_tok_fd).st_mode):
                            raise ValueError(f"tokenizer.json is not a regular file: {_tok_raw_path}")
                        _tok_sz = int(os.fstat(_tok_fd).st_size)
                        if _tok_sz <= 0 or _tok_sz > 64 * 1024 * 1024:
                            raise ValueError(f"tokenizer.json size out of bounds ({_tok_sz} bytes): {_tok_raw_path}")
                        with os.fdopen(_tok_fd, "rb") as _tfh:
                            _tok_fd = -1
                            tok_json_bytes = _tfh.read(_tok_sz + 1)
                    finally:
                        if _tok_fd >= 0:
                            os.close(_tok_fd)
                    if len(tok_json_bytes) != _tok_sz:
                        raise ValueError(f"tokenizer.json size changed during read: {_tok_raw_path}")
                    tok_sha_digest = _hashlib.sha256(tok_json_bytes).digest()
                    rans_tensors, rans_meta = encode_lexical_tables_rans(
                        uni_keys=cplm_dict.pop("cplm_head.lex_uni_keys"),
                        uni_ids=cplm_dict.pop("cplm_head.lex_uni_ids"),
                        uni_cnts=cplm_dict.pop("cplm_head.lex_uni_cnts"),
                        bi_keys=cplm_dict.pop("cplm_head.lex_bi_keys"),
                        bi_ids=cplm_dict.pop("cplm_head.lex_bi_ids"),
                        bi_cnts=cplm_dict.pop("cplm_head.lex_bi_cnts"),
                        skip_keys=cplm_dict.pop("cplm_head.lex_skip_keys"),
                        skip_ids=cplm_dict.pop("cplm_head.lex_skip_ids"),
                        skip_cnts=cplm_dict.pop("cplm_head.lex_skip_cnts"),
                        morph_stem_of_tok=cplm_dict.pop("cplm_head.morph_stem_of_tok"),
                        morph_indptr=cplm_dict.pop("cplm_head.morph_indptr"),
                        morph_members=cplm_dict.pop("cplm_head.morph_members"),
                        vocab_size=vocab_size,
                        top_k=lex_top_k_cfg,
                        sep_token_id=eff_bos_id,
                        tokenizer_sha256=tok_sha_digest,
                    )
                    cplm_dict.update(rans_tensors)
                    cplm_meta.update(rans_meta)
                    cplm_lex_meta_summary = {
                        "format": rans_meta["orrery_cplm_lex_format"],
                        "score_encoding": rans_meta["orrery_cplm_lex_score_encoding"],
                        "rans_raw_bytes": rans_meta["orrery_cplm_lex_rans_raw_bytes"],
                        "rans_blob_bytes": str(int(rans_tensors["cplm_head.lex_rans_v1_blob"].numel())),
                        "rans_payload_sha256": rans_meta["orrery_cplm_lex_rans_payload_sha256"],
                        "uni_rows": rans_meta["orrery_cplm_lex_uni_rows"],
                        "bi_rows": rans_meta["orrery_cplm_lex_bi_rows"],
                        "skip_rows": rans_meta["orrery_cplm_lex_skip_rows"],
                    }
                elif cplm_lex_format_key in ("csr_v1", "csr_u32"):
                    from orrery.cplm_lexical import encode_lexical_tables_csr

                    csr_tensors, csr_meta = encode_lexical_tables_csr(
                        uni_keys=cplm_dict.pop("cplm_head.lex_uni_keys"),
                        uni_ids=cplm_dict.pop("cplm_head.lex_uni_ids"),
                        uni_cnts=cplm_dict.pop("cplm_head.lex_uni_cnts"),
                        bi_keys=cplm_dict.pop("cplm_head.lex_bi_keys"),
                        bi_ids=cplm_dict.pop("cplm_head.lex_bi_ids"),
                        bi_cnts=cplm_dict.pop("cplm_head.lex_bi_cnts"),
                        skip_keys=cplm_dict.pop("cplm_head.lex_skip_keys") if use_skip_bigram_cfg else None,
                        skip_ids=cplm_dict.pop("cplm_head.lex_skip_ids") if use_skip_bigram_cfg else None,
                        skip_cnts=cplm_dict.pop("cplm_head.lex_skip_cnts") if use_skip_bigram_cfg else None,
                        vocab_size=vocab_size,
                        top_k=lex_top_k_cfg,
                        counts_mode=("u32" if cplm_lex_format_key == "csr_u32" else "auto"),
                        score_encoding=score_enc_meta,
                    )
                    cplm_dict.update(csr_tensors)
                    cplm_meta.update(csr_meta)
                    cplm_lex_meta_summary = {
                        "format": csr_meta["orrery_cplm_lex_format"],
                        "score_encoding": csr_meta["orrery_cplm_lex_score_encoding"],
                        "uni_cnts_dtype": csr_meta["orrery_cplm_lex_uni_cnts_dtype"],
                        "bi_cnts_dtype": csr_meta["orrery_cplm_lex_bi_cnts_dtype"],
                        "ids_dtype": csr_meta["orrery_cplm_lex_ids_dtype"],
                        "uni_rows": csr_meta["orrery_cplm_lex_uni_rows"],
                        "bi_rows": csr_meta["orrery_cplm_lex_bi_rows"],
                        "uni_nnz": csr_meta["orrery_cplm_lex_uni_nnz"],
                        "bi_nnz": csr_meta["orrery_cplm_lex_bi_nnz"],
                    }
                    if use_skip_bigram_cfg:
                        cplm_lex_meta_summary.update(
                            {
                                "skip_cnts_dtype": csr_meta["orrery_cplm_lex_skip_cnts_dtype"],
                                "skip_rows": csr_meta["orrery_cplm_lex_skip_rows"],
                                "skip_nnz": csr_meta["orrery_cplm_lex_skip_nnz"],
                            }
                        )
                else:
                    cplm_meta["orrery_cplm_lex_format"] = "dense_v1"
                    cplm_meta["orrery_cplm_lex_vocab_size"] = str(vocab_size)
                    cplm_meta["orrery_cplm_lex_uni_rows"] = str(int(cplm_dict["cplm_head.lex_uni_keys"].numel()))
                    cplm_meta["orrery_cplm_lex_bi_rows"] = str(int(cplm_dict["cplm_head.lex_bi_keys"].numel()))
                    cplm_lex_meta_summary = {
                        "format": "dense_v1",
                        "score_encoding": score_enc_meta,
                        "uni_rows": cplm_meta["orrery_cplm_lex_uni_rows"],
                        "bi_rows": cplm_meta["orrery_cplm_lex_bi_rows"],
                    }
                    if use_skip_bigram_cfg:
                        cplm_meta["orrery_cplm_lex_skip_rows"] = str(int(cplm_dict["cplm_head.lex_skip_keys"].numel()))
                        cplm_lex_meta_summary["skip_rows"] = cplm_meta["orrery_cplm_lex_skip_rows"]
            ckpt_base = os.path.realpath(str(ckpt_dir))
            ckpt_prefix = ckpt_base if ckpt_base.endswith(os.sep) else ckpt_base + os.sep
            rc_candidate = os.path.join(ckpt_base, "cplm_lexical_receipt.json")
            if os.path.lexists(rc_candidate):
                rc_real = os.path.realpath(rc_candidate)
                if not rc_real.startswith(ckpt_prefix) or os.path.dirname(rc_real) != ckpt_base:
                    raise ValueError(
                        f"CPLM lexical receipt resolves outside checkpoint directory {ckpt_base}: {rc_candidate}"
                    )
                if not os.path.isfile(rc_real):
                    raise ValueError(f"CPLM lexical receipt is not a regular file: {rc_real}")
                rc_size = int(os.path.getsize(rc_real))
                if rc_size > 1_048_576:
                    raise ValueError(f"CPLM lexical receipt exceeds 1 MiB limit ({rc_size} bytes): {rc_real}")
                _lr = json.loads(Path(rc_real).read_text(encoding="utf-8"))
                if not isinstance(_lr, dict) or not isinstance(_lr.get("disjointness"), dict):
                    raise ValueError(f"Invalid CPLM lexical receipt structure in {rc_real}")
                _ov = _lr["disjointness"].get("overlap_detected")
                if not isinstance(_ov, bool):
                    raise ValueError(f"CPLM lexical receipt missing bool disjointness.overlap_detected in {rc_real}")
                if _ov:
                    raise ValueError(
                        f"Refusing GGUF export: CPLM lexical receipt reports overlap_detected=True in {rc_real}"
                    )
                _tok_read = _lr.get("total_tokens_read")
                if isinstance(_tok_read, bool) or not isinstance(_tok_read, int) or _tok_read < 0:
                    raise ValueError(f"Invalid total_tokens_read={_tok_read!r} in CPLM lexical receipt {rc_real}")
                _rc_sha = _lr.get("receipt_sha256")
                if not isinstance(_rc_sha, str) or not _rc_sha:
                    raise ValueError(f"Missing receipt_sha256 in CPLM lexical receipt {rc_real}")
                if _lr.get("schema") != "orrery_cplm_lexical_receipt_v1":
                    raise ValueError(
                        f"Unsupported or missing CPLM lexical receipt schema in {rc_real}: {_lr.get('schema')!r}"
                    )
                expected_rc_sha = compute_lexical_receipt_body_sha256(_lr)
                if _rc_sha != expected_rc_sha:
                    raise ValueError(
                        f"CPLM lexical receipt SHA-256 mismatch in {rc_real}: "
                        f"recorded={_rc_sha}, recomputed={expected_rc_sha}"
                    )
                if "lexical_table_sha256" in _lr and lex_table_sha256 is not None:
                    if _lr["lexical_table_sha256"] != lex_table_sha256:
                        raise ValueError(
                            f"CPLM lexical receipt table digest mismatch in {rc_real}: "
                            f"receipt={_lr['lexical_table_sha256']}, checkpoint={lex_table_sha256}"
                        )
                cplm_meta["orrery_cplm_lex_receipt_sha256"] = _rc_sha
                cplm_meta["orrery_cplm_lex_tokens_read"] = str(_tok_read)
                cplm_meta["orrery_cplm_lex_overlap_detected"] = "0"
                _min_cnt = _lr.get("min_count")
                if isinstance(_min_cnt, int) and not isinstance(_min_cnt, bool) and _min_cnt >= 1:
                    cplm_meta["orrery_cplm_lex_min_count"] = str(_min_cnt)

            if (
                richgate_receipt is not None
                or tree2_draft_receipt is not None
                or tree2_budget_receipt is not None
                or tree2_lazy_pregate_receipt is not None
            ):
                import stat as _rg_stat
                from orrery.cplm_lexical import (
                    CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
                    CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA,
                    CPLM_TREE2_LAZY_PREGATE_SCHEMA,
                    TREE2_BUDGET_SCHEMA,
                    TREE2_DRAFT_GATE_SCHEMA,
                    _assert_no_symlink_or_reparse_chain as _rg_check_chain,
                    build_cplm_lex_activation_envelope,
                )

                def _read_confined_receipt_json(rpath: Path, *, label: str) -> dict[str, Any]:
                    rg_root_raw = Path(allowed_root) if allowed_root is not None else ckpt_dir
                    _rg_check_chain(rg_root_raw, label="CPLM receipt allowed_root")
                    rg_root_real = os.path.realpath(str(rg_root_raw))
                    rg_root_pfx = rg_root_real if rg_root_real.endswith(os.sep) else rg_root_real + os.sep
                    rg_root_pfx_nc = os.path.normcase(rg_root_pfx)
                    _rg_check_chain(rpath, label=label, allowed_root=rg_root_real)
                    r_real = os.path.realpath(str(rpath))
                    if not r_real.startswith(rg_root_pfx) or not os.path.normcase(r_real).startswith(rg_root_pfx_nc):
                        raise ValueError(f"{label} escapes allowed_root: {rpath}")
                    r_fd = os.open(
                        r_real, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                    )
                    try:
                        r_st = os.fstat(r_fd)
                        if not _rg_stat.S_ISREG(r_st.st_mode):
                            raise ValueError(f"{label} is not a regular file: {rpath}")
                        r_sz = int(r_st.st_size)
                        if r_sz <= 0 or r_sz > 1_048_576:
                            raise ValueError(f"{label} size out of bounds ({r_sz} bytes): {rpath}")
                        with os.fdopen(r_fd, "rb", closefd=False) as _rfh:
                            r_raw = _rfh.read(r_sz + 1)
                        if len(r_raw) != r_sz:
                            raise ValueError(f"{label} size changed during read: {rpath}")
                    finally:
                        os.close(r_fd)
                    try:
                        doc = json.loads(r_raw.decode("utf-8"))
                    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
                        raise ValueError(f"Malformed JSON in {label}: {exc}") from exc
                    if not isinstance(doc, dict):
                        raise ValueError(f"{label} must be a JSON object")
                    return doc

                rg_doc = (
                    _read_confined_receipt_json(Path(richgate_receipt), label="CPLM richgate receipt")
                    if richgate_receipt is not None
                    else None
                )
                t2_doc = (
                    _read_confined_receipt_json(Path(tree2_draft_receipt), label="CPLM TREE2 draft receipt")
                    if tree2_draft_receipt is not None
                    else None
                )
                tb_doc = (
                    _read_confined_receipt_json(Path(tree2_budget_receipt), label="CPLM TREE2 budget controller receipt")
                    if tree2_budget_receipt is not None
                    else None
                )
                tlp_doc = (
                    _read_confined_receipt_json(
                        Path(tree2_lazy_pregate_receipt), label="CPLM TREE2 lazy pregate receipt"
                    )
                    if tree2_lazy_pregate_receipt is not None
                    else None
                )
                env_json = build_cplm_lex_activation_envelope(
                    cplm_meta.get("orrery_cplm_lex_receipt_sha256"),
                    richgate_fit_doc=rg_doc,
                    tree2_draft_doc=t2_doc,
                    tree2_budget_doc=tb_doc,
                    tree2_lazy_pregate_doc=tlp_doc,
                )
                env_obj = json.loads(env_json)
                cplm_meta["orrery_cplm_lex_receipt_json"] = env_json
                rg_sha = (
                    env_obj.get("richgate_sha256")
                    or env_obj.get("richgate_10f_noc3_sha256")
                    or env_obj.get("richgate_12f_decl_sha256")
                )
                if isinstance(rg_sha, str) and rg_sha:
                    cplm_meta["orrery_cplm_richgate_sha256"] = rg_sha
                    cplm_lex_meta_summary["richgate_sha256"] = rg_sha
                if env_obj.get("contextual_richgate_12f_decl") is not None and env_obj.get("contextual_richgate_6f") is None:
                    cplm_lex_meta_summary["richgate_schema"] = CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA
                elif env_obj.get("contextual_richgate_10f_noc3") is not None and env_obj.get("contextual_richgate_6f") is None:
                    cplm_lex_meta_summary["richgate_schema"] = CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA
                elif env_obj.get("contextual_richgate_6f") is not None:
                    cplm_lex_meta_summary["richgate_schema"] = env_obj["contextual_richgate_6f"]["schema_version"]
                t2_sha = env_obj.get("tree2_draft_sha256")
                if isinstance(t2_sha, str) and t2_sha:
                    cplm_meta["orrery_cplm_tree2_draft_sha256"] = t2_sha
                    cplm_lex_meta_summary["tree2_draft_sha256"] = t2_sha
                    cplm_lex_meta_summary["tree2_draft_schema"] = TREE2_DRAFT_GATE_SCHEMA
                tb_sha = env_obj.get("tree2_budget_sha256")
                if isinstance(tb_sha, str) and tb_sha:
                    cplm_meta["orrery_cplm_tree2_budget_sha256"] = tb_sha
                    cplm_lex_meta_summary["tree2_budget_sha256"] = tb_sha
                    cplm_lex_meta_summary["tree2_budget_schema"] = TREE2_BUDGET_SCHEMA
                tlp_sha = env_obj.get("tree2_lazy_pregate_sha256")
                if isinstance(tlp_sha, str) and tlp_sha:
                    cplm_meta["orrery_cplm_tree2_lazy_pregate_sha256"] = tlp_sha
                    cplm_lex_meta_summary["tree2_lazy_pregate_sha256"] = tlp_sha
                    cplm_lex_meta_summary["tree2_lazy_pregate_schema"] = CPLM_TREE2_LAZY_PREGATE_SCHEMA

            from safetensors.torch import save as _save_safetensors_bytes

            cplm_raw_bytes = _save_safetensors_bytes(cplm_dict, metadata=cplm_meta)
            cplm_sidecar_tensors = len(cplm_dict)
            cplm_sidecar_bytes = len(cplm_raw_bytes)

        # Stage base GGUF, optional quantized GGUF, and optional CPLM sidecar to sibling .tmp files first,
        # then publish them together so a late failure never corrupts an existing destination pair.
        import secrets as _secrets
        from orrery.cplm_lexical import _assert_no_symlink_or_reparse_chain

        nonce = f"{os.getpid()}-{_secrets.token_hex(4)}"
        _assert_no_symlink_or_reparse_chain(out_path.parent, label="GGUF output directory")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink_or_reparse_chain(out_path, label="GGUF output path")
        if cplm_sidecar_path is not None:
            _assert_no_symlink_or_reparse_chain(cplm_sidecar_path, label="CPLM sidecar output path")
        if quantize:
            base_gguf = out_path.with_name(f"{out_path.stem}.{outtype_key}.tmp.gguf")
            if keep_unquantized:
                _assert_no_symlink_or_reparse_chain(base_gguf, label="retained base GGUF output path")
            tmp_base_gguf = base_gguf.with_name(f"{base_gguf.name}.{nonce}.tmp")
            tmp_quant_out: Path | None = out_path.with_name(f"{out_path.name}.{nonce}.qtmp")
        else:
            base_gguf = out_path
            tmp_base_gguf = out_path.with_name(f"{out_path.name}.{nonce}.tmp")
            tmp_quant_out = None
        tmp_sidecar: Path | None = (
            cplm_sidecar_path.with_name(f"{cplm_sidecar_path.name}.{nonce}.tmp")
            if cplm_sidecar_path is not None and cplm_raw_bytes is not None
            else None
        )
        tmp_flags = (
            os.O_CREAT
            | os.O_EXCL
            | os.O_WRONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        created_tmps: list[Path] = []
        backup_gguf: Path | None = None
        backup_sidecar: Path | None = None
        backup_base_gguf: Path | None = None
        published_gguf = False
        published_sidecar = False
        published_base_gguf = False
        committed_all = False
        q_bytes = 0
        qbin: Path | None = None
        vr_overrides: list[tuple[str, str]] = []
        moe_overrides: list[tuple[str, str]] = []
        try:
            created_tmps.append(tmp_base_gguf)
            base_bytes = writer.write_to_path(tmp_base_gguf)

            if tmp_sidecar is not None and cplm_raw_bytes is not None:
                tmp_fd: int | None = os.open(str(tmp_sidecar), tmp_flags, 0o600)
                created_tmps.append(tmp_sidecar)
                try:
                    with os.fdopen(tmp_fd, "wb") as _sf:
                        tmp_fd = None
                        _sf.write(cplm_raw_bytes)
                        _sf.flush()
                        os.fsync(_sf.fileno())
                finally:
                    if tmp_fd is not None:
                        os.close(tmp_fd)

            if quantize:
                assert tmp_quant_out is not None
                qbin = find_llama_quantize(quantize_bin)
                vr_overrides = (
                    resformer_quantize_tensor_types(value_lambdas, quantize=quantize)
                    if protect_value_residual
                    else []
                )
                moe_overrides = moe_quantize_tensor_types(
                    num_experts, len(layers), quantize=quantize
                )
                q_cmd = [str(qbin)]
                if imatrix is not None:
                    q_cmd.extend(["--imatrix", str(imatrix)])
                for pat, qtype in [*vr_overrides, *moe_overrides]:
                    q_cmd.extend(["--tensor-type", f"{pat}={qtype}"])
                q_cmd.extend([str(tmp_base_gguf), str(tmp_quant_out), quantize])
                created_tmps.append(tmp_quant_out)
                proc = subprocess.run(
                    q_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"llama-quantize failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
                    )
                q_bytes = int(tmp_quant_out.stat().st_size)

            # Atomic group publish: retain backups for GGUF, sidecar, and retained base
            # until every output has been replaced; roll back the entire group on failure.
            final_gguf_src = tmp_quant_out if tmp_quant_out is not None else tmp_base_gguf
            has_retained_base = bool(quantize and keep_unquantized and tmp_base_gguf.exists())
            has_sidecar = bool(tmp_sidecar is not None and cplm_sidecar_path is not None)
            _link_kw = {"follow_symlinks": False} if os.link in os.supports_follow_symlinks else {}
            if (has_sidecar or has_retained_base) and out_path.exists():
                _assert_no_symlink_or_reparse_chain(out_path, label="GGUF output path")
                backup_gguf = out_path.with_name(f"{out_path.name}.{nonce}.bak")
                try:
                    os.link(out_path, backup_gguf, **_link_kw)
                except OSError:
                    os.replace(out_path, backup_gguf)
            if has_sidecar and cplm_sidecar_path is not None and cplm_sidecar_path.exists():
                _assert_no_symlink_or_reparse_chain(cplm_sidecar_path, label="CPLM sidecar output path")
                backup_sidecar = cplm_sidecar_path.with_name(f"{cplm_sidecar_path.name}.{nonce}.bak")
                try:
                    os.link(cplm_sidecar_path, backup_sidecar, **_link_kw)
                except OSError:
                    os.replace(cplm_sidecar_path, backup_sidecar)
            if has_retained_base and base_gguf.exists():
                _assert_no_symlink_or_reparse_chain(base_gguf, label="retained base GGUF output path")
                backup_base_gguf = base_gguf.with_name(f"{base_gguf.name}.{nonce}.bak")
                try:
                    os.link(base_gguf, backup_base_gguf, **_link_kw)
                except OSError:
                    os.replace(base_gguf, backup_base_gguf)

            # Verify written temp sidecar BEFORE replacing the GGUF so corrupt exports never swap outputs.
            _verified_tmp_sidecar: str | None = None
            if has_sidecar and tmp_sidecar is not None and cplm_sidecar_path is not None:
                import stat as _stat
                from orrery.cplm_lexical import load_cplm_lexical_sidecar

                _sc_root_base = os.path.realpath(str(tmp_sidecar.parent))
                _sc_root_prefix = _sc_root_base if _sc_root_base.endswith(os.sep) else (_sc_root_base + os.sep)
                _sc_raw = os.path.join(_sc_root_base, tmp_sidecar.name)
                if tmp_sidecar.name in ("", ".", "..") or any(
                    ch in tmp_sidecar.name for ch in ("/", "\\", ":", "\x00")
                ):
                    raise ValueError(f"Unsafe temp CPLM sidecar name: {tmp_sidecar.name!r}")
                _sc_st = os.lstat(_sc_raw)
                _reparse = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
                if _stat.S_ISLNK(_sc_st.st_mode) or bool(getattr(_sc_st, "st_file_attributes", 0) & _reparse):
                    raise ValueError(f"Refusing symlink/reparse temp CPLM sidecar: {tmp_sidecar.name!r}")
                _sc_real = os.path.realpath(_sc_raw)
                if (
                    not _sc_real.startswith(_sc_root_prefix)
                    or not os.path.normcase(_sc_real).startswith(os.path.normcase(_sc_root_prefix))
                    or os.path.normcase(os.path.dirname(_sc_real)) != os.path.normcase(_sc_root_base)
                ):
                    raise ValueError(f"Temp CPLM sidecar resolves outside {_sc_root_base}: {tmp_sidecar}")
                load_cplm_lexical_sidecar(
                    Path(_sc_real),
                    expected_vocab_size=vocab_size,
                    expected_top_k=lex_top_k_cfg,
                    allowed_root=_sc_root_base,
                )
                _verified_tmp_sidecar = _sc_real

            os.replace(final_gguf_src, out_path)
            published_gguf = True
            if final_gguf_src in created_tmps:
                created_tmps.remove(final_gguf_src)
            if _verified_tmp_sidecar is not None and tmp_sidecar is not None and cplm_sidecar_path is not None:
                os.replace(_verified_tmp_sidecar, cplm_sidecar_path)
                published_sidecar = True
                if tmp_sidecar in created_tmps:
                    created_tmps.remove(tmp_sidecar)
            if quantize and keep_unquantized and tmp_base_gguf.exists():
                os.replace(tmp_base_gguf, base_gguf)
                published_base_gguf = True
                if tmp_base_gguf in created_tmps:
                    created_tmps.remove(tmp_base_gguf)
            committed_all = True
        except BaseException:
            if not committed_all:
                for _pub, _bak, _dst in (
                    (published_base_gguf, backup_base_gguf, base_gguf),
                    (published_sidecar, backup_sidecar, cplm_sidecar_path),
                    (published_gguf, backup_gguf, out_path),
                ):
                    if _dst is None:
                        continue
                    if _bak is not None and _bak.exists():
                        try:
                            os.replace(_bak, _dst)
                        except OSError:
                            pass
                    elif _pub:
                        try:
                            if _dst.exists():
                                _dst.unlink()
                        except OSError:
                            pass
                for leftover in created_tmps:
                    try:
                        if leftover.exists():
                            leftover.unlink()
                    except OSError:
                        pass
            raise
        else:
            if backup_gguf is not None and backup_gguf.exists():
                try:
                    backup_gguf.unlink()
                except OSError:
                    pass
                backup_gguf = None
            if backup_sidecar is not None and backup_sidecar.exists():
                try:
                    backup_sidecar.unlink()
                except OSError:
                    pass
                backup_sidecar = None
            if backup_base_gguf is not None and backup_base_gguf.exists():
                try:
                    backup_base_gguf.unlink()
                except OSError:
                    pass
                backup_base_gguf = None
            for leftover in created_tmps:
                try:
                    if leftover.exists():
                        leftover.unlink()
                except OSError:
                    pass

        modelfile_path: Path | None = None
        modelfile_skipped_reason: str | None = None
        if write_modelfile:
            if tok_payload["role"] == "chat" and not formats.is_v1_chat_template(str(tok_payload["chat_template"])):
                # The Ollama TEMPLATE is the v1 format; a checkpoint trained on another chat format would silently mismatch.
                modelfile_skipped_reason = (
                    "Modelfile not written: the checkpoint's chat template is not the Orrery runtime format v1 "
                    "(pre-v1 checkpoint); the v1 Ollama TEMPLATE would not match the format it was trained on."
                )
                print(modelfile_skipped_reason, file=sys.stderr)
            else:
                modelfile_path = out_path.with_name(f"{out_path.stem}.Modelfile")
                modelfile_path.write_text(
                    formats.build_ollama_modelfile(out_path.name, max_pos, tok_payload["role"]), encoding="utf-8", newline="\n"
                )
        result: dict[str, Any] = {
            "output_path": str(out_path.resolve()),
            "architecture": arch,
            "outtype": outtype_key,
            "num_layers": len(layers),
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok if is_moe else 0,
            "tensor_count": len(writer._tensors),
            "kv_count": len(writer._kv),
            "role": tok_payload["role"],
            "modelfile_path": str(modelfile_path.resolve()) if modelfile_path is not None else None,
            "modelfile_skipped_reason": modelfile_skipped_reason,
            "tied_output": lm_head_w is None,
            "loop_cond_folded": loop_cond_folded,
            "softcap_dropped": softcap > 0.0,
            "cplm_sidecar_path": str(cplm_sidecar_path.resolve()) if cplm_sidecar_path is not None else None,
            "cplm_sidecar_tensors": cplm_sidecar_tensors,
            "cplm_sidecar_bytes": cplm_sidecar_bytes,
            "cplm_lex_meta": cplm_lex_meta_summary or None,
            "file_size_bytes": base_bytes,
            "file_size_mb": round(base_bytes / (1024 ** 2), 2),
        }

        if quantize:
            assert qbin is not None
            result["quantize"] = quantize
            result["quantize_bin"] = str(qbin)
            result["imatrix"] = str(imatrix) if imatrix is not None else None
            result["value_residual_protected_tensors"] = [[p, t] for p, t in vr_overrides]
            if moe_overrides:
                result["moe_router_protected_tensors"] = [[p, t] for p, t in moe_overrides]
            result["unquantized_size_bytes"] = base_bytes
            result["file_size_bytes"] = q_bytes
            result["file_size_mb"] = round(q_bytes / (1024 ** 2), 2)
            result["compression_ratio"] = round(base_bytes / max(1, q_bytes), 2)
            if keep_unquantized:
                result["unquantized_path"] = str(base_gguf.resolve())

        return result
    finally:
        if owns_store:
            store.close()


_MAX_GGUF_STR_BYTES = 16 * 1024 * 1024
_MAX_GGUF_KV_COUNT = 65_536
_MAX_GGUF_TENSOR_COUNT = 65_536
_MAX_GGUF_TENSOR_DIMS = 8
_MAX_GGUF_ARRAY_COUNT = 1_048_576
_MAX_GGUF_ALIGNMENT = 1 << 20


def read_gguf_header(path: Path, *, stream: Any | None = None) -> dict[str, Any]:
    """Minimal pure-Python GGUF v2/v3 header parser for verification & unit tests.

    When ``stream`` is supplied, reads directly from that already-opened binary stream
    (avoiding a second path-based ``open()`` and any TOCTOU window).
    """
    scalar_fmts: dict[int, tuple[str, int]] = {
        GGUF_TYPE_UINT8: ("<B", 1),
        GGUF_TYPE_INT8: ("<b", 1),
        GGUF_TYPE_UINT16: ("<H", 2),
        GGUF_TYPE_INT16: ("<h", 2),
        GGUF_TYPE_UINT32: ("<I", 4),
        GGUF_TYPE_INT32: ("<i", 4),
        GGUF_TYPE_FLOAT32: ("<f", 4),
        GGUF_TYPE_BOOL: ("<B", 1),
        GGUF_TYPE_UINT64: ("<Q", 8),
        GGUF_TYPE_INT64: ("<q", 8),
        GGUF_TYPE_FLOAT64: ("<d", 8),
    }

    def _parse(f: Any) -> dict[str, Any]:
        def read_exact(n: int) -> bytes:
            if n < 0:
                raise ValueError("Invalid negative GGUF read length")
            raw = f.read(n)
            if len(raw) != n:
                raise ValueError("Truncated GGUF header")
            return raw

        magic = read_exact(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", read_exact(20))
        if n_kv > _MAX_GGUF_KV_COUNT:
            raise ValueError(f"GGUF kv_count ({n_kv}) exceeds limit ({_MAX_GGUF_KV_COUNT})")
        if n_tensors > _MAX_GGUF_TENSOR_COUNT:
            raise ValueError(f"GGUF tensor_count ({n_tensors}) exceeds limit ({_MAX_GGUF_TENSOR_COUNT})")

        def read_str() -> str:
            (n,) = struct.unpack("<Q", read_exact(8))
            if n > _MAX_GGUF_STR_BYTES:
                raise ValueError(f"GGUF string length ({n}) exceeds limit ({_MAX_GGUF_STR_BYTES})")
            return read_exact(n).decode("utf-8")

        def read_scalar(vt: int) -> Any:
            fmt, sz = scalar_fmts[vt]
            val = struct.unpack(fmt, read_exact(sz))[0]
            return bool(val) if vt == GGUF_TYPE_BOOL else val

        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = read_str()
            (vt,) = struct.unpack("<I", read_exact(4))
            if vt == GGUF_TYPE_STRING:
                kv[key] = read_str()
            elif vt == GGUF_TYPE_ARRAY:
                item_vt, count = struct.unpack("<IQ", read_exact(12))
                if count > _MAX_GGUF_ARRAY_COUNT:
                    raise ValueError(f"GGUF array count ({count}) exceeds limit ({_MAX_GGUF_ARRAY_COUNT})")
                if item_vt == GGUF_TYPE_STRING:
                    kv[key] = [read_str() for _ in range(count)]
                else:
                    kv[key] = [read_scalar(item_vt) for _ in range(count)]
            else:
                kv[key] = read_scalar(vt)

        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            name = read_str()
            (n_dims,) = struct.unpack("<I", read_exact(4))
            if n_dims > _MAX_GGUF_TENSOR_DIMS:
                raise ValueError(f"GGUF tensor rank ({n_dims}) exceeds limit ({_MAX_GGUF_TENSOR_DIMS})")
            dims = list(struct.unpack(f"<{n_dims}Q", read_exact(8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", read_exact(12))
            tensors[name] = {"dims": dims, "type": ggml_type, "offset": offset}

        alignment = kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        if (
            isinstance(alignment, bool)
            or not isinstance(alignment, int)
            or alignment <= 0
            or alignment > _MAX_GGUF_ALIGNMENT
            or (alignment & (alignment - 1)) != 0
        ):
            raise ValueError(f"Invalid GGUF general.alignment: {alignment!r}")
        data_offset = _align_up(f.tell(), alignment)

        return {
            "version": version,
            "tensor_count": n_tensors,
            "kv_count": n_kv,
            "data_offset": data_offset,
            "metadata": kv,
            "tensors": tensors,
        }

    if stream is not None:
        return _parse(stream)
    with Path(path).open("rb") as f:
        return _parse(f)


def _read_config_json_bounded(
    ckpt_dir: Path,
    *,
    allowed_root: Path | None = None,
    max_bytes: int = 1 << 20,
) -> dict[str, Any]:
    """Read ``ckpt_dir/config.json`` via confined regular-file no-follow bounded fd read (zero weight shards opened)."""
    import stat as _stat

    reparse_flag = int(getattr(os, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
    root_real = os.path.realpath(str(allowed_root if allowed_root is not None else ckpt_dir))
    root_pfx_raw = root_real.rstrip("\\/") + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx = root_nc.rstrip("\\/") + os.sep
    ckpt_real = os.path.realpath(str(ckpt_dir))
    ckpt_nc = os.path.normcase(ckpt_real)
    if (ckpt_real != root_real and not ckpt_real.startswith(root_pfx_raw)) or (
        ckpt_nc != root_nc and not ckpt_nc.startswith(root_pfx)
    ):
        raise ValueError(f"--ckpt resolves outside --allowed-root {root_real}: {ckpt_dir}")
    cfg_cand = os.path.normpath(os.path.join(ckpt_real, "config.json"))
    if not cfg_cand.startswith(root_pfx_raw) or not os.path.normcase(cfg_cand).startswith(root_pfx):
        raise ValueError(f"config.json escapes allowed root {root_real}: {cfg_cand}")
    if os.path.lexists(cfg_cand):
        st_cand = os.lstat(cfg_cand)
        if _stat.S_ISLNK(st_cand.st_mode) or (int(getattr(st_cand, "st_file_attributes", 0) or 0) & reparse_flag):
            raise ValueError(f"Refusing symlink/reparse config.json: {cfg_cand}")
    cfg_real = os.path.realpath(cfg_cand)
    if (
        not cfg_real.startswith(root_pfx_raw)
        or not os.path.normcase(cfg_real).startswith(root_pfx)
        or os.path.normcase(os.path.dirname(cfg_real)) != ckpt_nc
    ):
        raise ValueError(f"config.json escapes checkpoint directory {ckpt_real}: {cfg_real}")
    if not os.path.lexists(cfg_real):
        raise FileNotFoundError(f"Missing config.json in {ckpt_real}")
    st_l = os.lstat(cfg_real)
    if _stat.S_ISLNK(st_l.st_mode) or (int(getattr(st_l, "st_file_attributes", 0) or 0) & reparse_flag):
        raise ValueError(f"Refusing symlink/reparse config.json: {cfg_real}")
    if not _stat.S_ISREG(st_l.st_mode):
        raise ValueError(f"config.json must be a regular file: {cfg_real}")
    if int(st_l.st_size) > max_bytes:
        raise ValueError(f"config.json ({st_l.st_size} bytes) exceeds cap ({max_bytes})")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(cfg_real, flags)
    try:
        st_f = os.fstat(fd)
        if not _stat.S_ISREG(st_f.st_mode) or (st_f.st_dev, st_f.st_ino, st_f.st_size) != (
            st_l.st_dev, st_l.st_ino, st_l.st_size
        ):
            raise ValueError(f"config.json changed during open: {cfg_real}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes or len(raw) != int(st_f.st_size):
            raise ValueError(f"config.json changed or exceeded cap during read: {cfg_real}")
    finally:
        os.close(fd)
    cfg = json.loads(raw.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("config.json must contain a JSON object")
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Input Orrery HF checkpoint directory")
    parser.add_argument("--out", type=Path, default=None, help="Output .gguf file path (required unless --preflight-config)")
    parser.add_argument(
        "--preflight-config",
        action="store_true",
        help="Validate config.json exportability via validate_gguf_exportable without opening weights or output files.",
    )
    parser.add_argument("--outtype", choices=["f32", "f16", "bf16"], default="bf16", help="Unquantized tensor dtype")
    parser.add_argument("--name", type=str, default=None, help="Optional general.name metadata override")
    parser.add_argument(
        "--allow-softcap-drop",
        action="store_true",
        help="Allow exporting checkpoints trained with logit_softcap > 0 (drops softcap in llama.cpp)",
    )
    parser.add_argument(
        "--allow-per-head-value-residual",
        action="store_true",
        help="Allow exporting per-head MHAR value_lam [num_kv_heads] tensors (requires MHAR-capable GGUF runtime)",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        default=None,
        help="Optional llama-quantize target (e.g. Q8_0, Q4_K_M, TQ1_0, TQ2_0, NVFP4)",
    )
    parser.add_argument("--quantize-bin", type=Path, default=None, help="Explicit path to llama-quantize executable")
    parser.add_argument("--imatrix", type=Path, default=None, help="Optional llama-imatrix .dat path for --quantize")
    parser.add_argument(
        "--no-protect-value-residual",
        action="store_true",
        help="Disable automatic --tensor-type F16/Q8_0 protection on blk.0.attn_v and amplified upper-layer attn_v",
    )
    parser.add_argument("--keep-unquantized", action="store_true", help="Keep intermediate unquantized GGUF")
    parser.add_argument(
        "--role",
        choices=["auto", "chat", "base"],
        default="auto",
        help="chat: stop on <|im_end|> and let the chat template own the prompt (post-trained models); "
        "base: stop on <eos>; auto: chat when the tokenizer has <|im_end|> and a chat template",
    )
    parser.add_argument("--no-modelfile", action="store_true", help="Do not write the Ollama Modelfile next to the GGUF")
    parser.add_argument(
        "--cplm-lex-format",
        choices=["csr_v1", "csr_u32", "dense_v1", "rans_v1"],
        default="csr_v1",
        help="Encoding for CPLM novel lexical memory tables inside .cplm.safetensors "
        "(default: csr_v1 with auto u16/u32 lossless counts; rans_v1 packs OCSR14 C2 rANS).",
    )
    parser.add_argument(
        "--richgate-receipt",
        type=Path,
        default=None,
        help="Optional fit_richgate_6f (or 10f_noc3) receipt JSON to embed in .cplm.safetensors "
        "orrery_cplm_lex_receipt_json so Sonder-Inference activates contextual gating automatically.",
    )
    parser.add_argument(
        "--tree2-draft-receipt",
        type=Path,
        default=None,
        help="Optional cplm_tree2_draft_gate_2x16_v1 (128-byte D2_routed TREE2 draft gate) receipt JSON "
        "to bundle in .cplm.safetensors orrery_cplm_lex_receipt_json alongside richgate metadata.",
    )
    parser.add_argument(
        "--tree2-budget-receipt",
        type=Path,
        default=None,
        help="Optional cplm_tree2_budget_controller_v1 (96-byte dynamic TREE2 budget controller) receipt JSON "
        "to bundle in .cplm.safetensors orrery_cplm_lex_receipt_json.",
    )
    parser.add_argument(
        "--tree2-lazy-pregate-receipt",
        type=Path,
        default=None,
        help="Optional cplm_tree2_lazy_pregate_v1 (1,056-byte Two-Stage Lazy TREE2 pre-gate) receipt JSON "
        "to bundle in .cplm.safetensors orrery_cplm_lex_receipt_json.",
    )
    parser.add_argument(
        "--build-turnkey-cplm-companion",
        type=Path,
        default=None,
        help="Optional Wave-24 lane08 turnkey JSON config to build and verify a self-contained "
        ".cplm.safetensors companion via orrery.cplm_turnkey (zero mmap).",
    )
    parser.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="Optional confinement root for --richgate-receipt / --tree2-draft-receipt / --tree2-budget-receipt / turnkey (defaults to --ckpt when omitted).",
    )
    args = parser.parse_args(argv)

    if args.preflight_config:
        try:
            cfg = _read_config_json_bounded(args.ckpt, allowed_root=args.allowed_root)
            if cfg.get("model_type") != "orrery":
                raise ValueError(f"Expected model_type='orrery', got {cfg.get('model_type')!r}")
            softcap = validate_gguf_exportable(
                cfg,
                allow_softcap_drop=args.allow_softcap_drop,
                allow_attn_value_residual=True,
                allow_per_head_value_residual=args.allow_per_head_value_residual,
                allow_cplm_sidecar=True,
            )
            preflight = {
                "schema": "orrery_gguf_export_preflight_v1",
                "exportable": True,
                "config_softcap": float(softcap),
                "effective_softcap": 0.0 if args.allow_softcap_drop else float(softcap),
                "allow_softcap_drop": bool(args.allow_softcap_drop),
                "allow_per_head_value_residual": bool(args.allow_per_head_value_residual),
            }
            print(json.dumps(preflight, indent=2))
            return 0
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            err_doc = {
                "schema": "orrery_gguf_export_preflight_v1",
                "exportable": False,
                "error": str(exc),
                "allow_softcap_drop": bool(args.allow_softcap_drop),
                "allow_per_head_value_residual": bool(args.allow_per_head_value_residual),
            }
            print(json.dumps(err_doc, indent=2))
            return 2

    if args.out is None:
        parser.error("--out is required unless --preflight-config is set")

    if args.build_turnkey_cplm_companion is not None:
        from orrery.cplm_turnkey import build_turnkey_from_config

        turnkey_info = build_turnkey_from_config(
            args.build_turnkey_cplm_companion,
            allowed_root=args.allowed_root,
        )
        print(json.dumps(turnkey_info, indent=2))
        return 0

    info = export_orrery_to_gguf(
        args.ckpt,
        args.out,
        outtype=args.outtype,
        model_name=args.name,
        allow_softcap_drop=args.allow_softcap_drop,
        allow_per_head_value_residual=args.allow_per_head_value_residual,
        quantize=args.quantize,
        quantize_bin=args.quantize_bin,
        imatrix=args.imatrix,
        protect_value_residual=not args.no_protect_value_residual,
        keep_unquantized=args.keep_unquantized,
        role=args.role,
        write_modelfile=not args.no_modelfile,
        cplm_lex_format=args.cplm_lex_format,
        richgate_receipt=args.richgate_receipt,
        tree2_draft_receipt=args.tree2_draft_receipt,
        tree2_budget_receipt=args.tree2_budget_receipt,
        tree2_lazy_pregate_receipt=args.tree2_lazy_pregate_receipt,
        allowed_root=args.allowed_root,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
