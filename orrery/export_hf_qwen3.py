"""Convert a dense Orrery checkpoint into a plain Hugging Face ``Qwen3ForCausalLM`` folder.

The output loads with stock ``transformers``, vLLM, SGLang and LM Studio with no ``trust_remote_code``:
``config.json`` has ``model_type = "qwen3"``, the weights use Qwen3 tensor names, and the tokenizer folder carries
the Orrery runtime-format chat template (``orrery.formats``), the special tokens and a ``generation_config.json``.

Why the mapping is exact (checked against ``modeling_orrery.py`` and by ``tests/test_export_hf_qwen3.py``):

- RMSNorm: ``weight * (x / rms(x)).to(dtype)`` in both, eps = ``rms_norm_eps``; pre-norm blocks.
- Attention: bias-free q/k/v/o, per-head QK-RMSNorm applied BEFORE RoPE, half-split (NEOX) RoPE with
  ``cat(freqs, freqs)`` and ``theta = rope_theta``, GQA, SDPA scale ``head_dim ** -0.5``, causal.
- MLP: ``down(silu(gate(x)) * up(x))``.
- Embedding: plain lookup (``embed_norm`` is refused), final RMSNorm, tied or untied bias-free head, no softcap.
- A non-zero ``loop_cond`` (``x * (1 + gamma) + beta``) is folded into the embedding exactly, like the GGUF export.

Anything Qwen3 cannot express (MoE, DeltaNet layers, engram, value residual, attention gates, KV short-conv,
recursion, delta/v3 pillars, a logit softcap, ...) raises ``ValueError``; nothing is silently dropped. The
auxiliary multi-token-prediction heads (``mtp_steps > 0``) never touch the main logits, so they are left out and
reported in the returned ``dropped_training_only`` list.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import PreTrainedTokenizerFast

from orrery import formats
from orrery.export_gguf import _CheckpointTensorStore, check_exportable_config, fold_loop_cond, read_chat_template

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def _layer_prefixes(cfg: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for group in ("prelude", "trunk", "coda"):
        for i, kind in enumerate(cfg.get(f"{group}_layer_types") or []):
            if str(kind) != "gqa":
                raise ValueError(
                    f"Unsupported layer mixer {kind!r} in {group}: only pure GQA layers map to Qwen3ForCausalLM."
                )
            out.append(f"model.{group}.{i}")
    return out


def build_qwen3_config(
    cfg: dict[str, Any], role: str, dtype_name: str, eos_token_id: int | None = None
) -> dict[str, Any]:
    """``config.json`` content for the exported model (every Qwen3 field mapped explicitly).

    ``eos_token_id`` overrides the role default (``<|im_end|>`` for chat, ``<eos>`` for base); the exporter passes
    the id of the tokenizer's eos token so config.json agrees with the template that will be written.
    """
    hidden = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or hidden // heads)
    layers = len(_layer_prefixes(cfg))
    theta = float(cfg.get("rope_theta", 10000.0))
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": int(cfg["vocab_size"]),
        "hidden_size": hidden,
        "intermediate_size": int(cfg["intermediate_size"]),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": int(cfg.get("max_position_embeddings", 2048)),
        "initializer_range": float(cfg.get("initializer_range", 0.02)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "use_cache": True,
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", True)),
        # Both spellings: transformers >= 5 reads rope_parameters, older transformers / vLLM read rope_theta.
        "rope_theta": theta,
        "rope_scaling": None,
        "rope_parameters": {"rope_type": "default", "rope_theta": theta},
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_sliding_window": False,
        "sliding_window": None,
        "max_window_layers": layers,
        "layer_types": ["full_attention"] * layers,
        "bos_token_id": formats.BOS_ID,
        "eos_token_id": eos_token_id if eos_token_id is not None else (formats.IM_END_ID if role == "chat" else formats.EOS_ID),
        "pad_token_id": formats.PAD_ID,
        "dtype": dtype_name,
    }


def _convert_tensors(
    store: _CheckpointTensorStore, cfg: dict[str, Any], dtype: torch.dtype | None
) -> tuple[dict[str, torch.Tensor], bool, str]:
    """Return ``(tensors, loop_cond_folded, dtype_name)`` with Qwen3 names."""
    prefixes = _layer_prefixes(cfg)
    if not prefixes:
        raise ValueError("Checkpoint has 0 transformer blocks.")
    tie = bool(cfg.get("tie_word_embeddings", True))
    embed_w = store.get("model.embed_tokens.weight")
    lm_head_w = None
    if not tie:
        if "lm_head.weight" not in store:
            raise ValueError(
                "Checkpoint has tie_word_embeddings=False but is missing 'lm_head.weight'; "
                "refusing to silently tie it to the embedding."
            )
        lm_head_w = store.get("lm_head.weight")
    embed_w, lm_head_w, folded = fold_loop_cond(store, cfg, embed_w, lm_head_w)

    target = dtype if dtype is not None else embed_w.dtype
    if target not in _DTYPES.values():
        raise ValueError(f"Unsupported checkpoint dtype {target}; pass --dtype float32|bfloat16|float16")
    dtype_name = next(name for name, d in _DTYPES.items() if d is target)

    def cast(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to("cpu", target).contiguous().clone()

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": cast(embed_w),
        "model.norm.weight": cast(store.get("model.norm.weight")),
    }
    if lm_head_w is not None:
        tensors["lm_head.weight"] = cast(lm_head_w)
    hidden = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or hidden // heads)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    inter = int(cfg["intermediate_size"])

    direct_names = {
        "attn_norm.weight": "input_layernorm.weight",
        "mixer.o_proj.weight": "self_attn.o_proj.weight",
        "mixer.q_norm.weight": "self_attn.q_norm.weight",
        "mixer.k_norm.weight": "self_attn.k_norm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "ffn.ffn.down_proj.weight": "mlp.down_proj.weight",
    }
    for il, prefix in enumerate(prefixes):
        for src, dst in direct_names.items():
            key = f"{prefix}.{src}"
            if key not in store:
                raise ValueError(f"Checkpoint is missing tensor {key!r}")
            tensors[f"model.layers.{il}.{dst}"] = cast(store.get(key))

        # Attention Q/K/V: accept either standard unfused keys or fused mixer.qkv_proj.weight.
        q_key = f"{prefix}.mixer.q_proj.weight"
        k_key = f"{prefix}.mixer.k_proj.weight"
        v_key = f"{prefix}.mixer.v_proj.weight"
        qkv_key = f"{prefix}.mixer.qkv_proj.weight"
        if q_key in store or k_key in store or v_key in store:
            if qkv_key in store:
                raise ValueError(f"Checkpoint has both {qkv_key!r} and unfused Q/K/V keys")
            for key, dst in ((q_key, "self_attn.q_proj.weight"), (k_key, "self_attn.k_proj.weight"), (v_key, "self_attn.v_proj.weight")):
                if key not in store:
                    raise ValueError(f"Checkpoint is missing tensor {key!r}")
                tensors[f"model.layers.{il}.{dst}"] = cast(store.get(key))
        elif qkv_key in store:
            qkv = store.get(qkv_key)
            expected = (q_dim + 2 * kv_dim, hidden)
            if tuple(qkv.shape) != expected:
                raise ValueError(f"Tensor {qkv_key!r} has shape {tuple(qkv.shape)}, expected {expected}")
            q_w, k_w, v_w = qkv.split((q_dim, kv_dim, kv_dim), dim=0)
            tensors[f"model.layers.{il}.self_attn.q_proj.weight"] = cast(q_w)
            tensors[f"model.layers.{il}.self_attn.k_proj.weight"] = cast(k_w)
            tensors[f"model.layers.{il}.self_attn.v_proj.weight"] = cast(v_w)
        else:
            raise ValueError(f"Checkpoint is missing tensor {q_key!r}")

        # SwiGLU gate/up: accept either standard unfused keys or fused ffn.ffn.gate_up_proj.weight.
        g_key = f"{prefix}.ffn.ffn.gate_proj.weight"
        u_key = f"{prefix}.ffn.ffn.up_proj.weight"
        gu_key = f"{prefix}.ffn.ffn.gate_up_proj.weight"
        if g_key in store or u_key in store:
            if gu_key in store:
                raise ValueError(f"Checkpoint has both {gu_key!r} and unfused gate/up keys")
            for key, dst in ((g_key, "mlp.gate_proj.weight"), (u_key, "mlp.up_proj.weight")):
                if key not in store:
                    raise ValueError(f"Checkpoint is missing tensor {key!r}")
                tensors[f"model.layers.{il}.{dst}"] = cast(store.get(key))
        elif gu_key in store:
            gu = store.get(gu_key)
            expected = (2 * inter, hidden)
            if tuple(gu.shape) != expected:
                raise ValueError(f"Tensor {gu_key!r} has shape {tuple(gu.shape)}, expected {expected}")
            g_w, u_w = gu.chunk(2, dim=0)
            tensors[f"model.layers.{il}.mlp.gate_proj.weight"] = cast(g_w)
            tensors[f"model.layers.{il}.mlp.up_proj.weight"] = cast(u_w)
        else:
            raise ValueError(f"Checkpoint is missing tensor {g_key!r}")
    return tensors, folded, dtype_name


def _check_shapes(tensors: dict[str, torch.Tensor], qcfg: dict[str, Any]) -> None:
    h, hd = qcfg["hidden_size"], qcfg["head_dim"]
    q, kv = qcfg["num_attention_heads"] * hd, qcfg["num_key_value_heads"] * hd
    expect = {
        "model.embed_tokens.weight": (qcfg["vocab_size"], h),
        "model.norm.weight": (h,),
        "lm_head.weight": (qcfg["vocab_size"], h),
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "self_attn.q_proj.weight": (q, h),
        "self_attn.k_proj.weight": (kv, h),
        "self_attn.v_proj.weight": (kv, h),
        "self_attn.o_proj.weight": (h, q),
        "self_attn.q_norm.weight": (hd,),
        "self_attn.k_norm.weight": (hd,),
        "mlp.gate_proj.weight": (qcfg["intermediate_size"], h),
        "mlp.up_proj.weight": (qcfg["intermediate_size"], h),
        "mlp.down_proj.weight": (h, qcfg["intermediate_size"]),
    }
    for name, tensor in tensors.items():
        suffix = name if name in expect else name.split(".", 3)[3]
        if tuple(tensor.shape) != expect[suffix]:
            raise ValueError(f"Tensor {name!r} has shape {tuple(tensor.shape)}, Qwen3 expects {expect[suffix]}")


def _saved_template(ckpt_dir: Path) -> str | None:
    cfg_path = ckpt_dir / "tokenizer_config.json"
    src_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    return read_chat_template(ckpt_dir, src_cfg)


def _eos_text(role: str, template: str | None) -> str:
    # A template that renders {{ eos_token }} (the pre-v1 chat template) needs eos_token to stay <eos>.
    return formats.IM_END if role == "chat" and "eos_token" not in str(template) else formats.EOS


def _has_im_end(ckpt_dir: Path) -> bool:
    tok_json = ckpt_dir / "tokenizer.json"
    if not tok_json.is_file():
        return False
    data = json.loads(tok_json.read_text(encoding="utf-8"))
    names = {t.get("content") for t in data.get("added_tokens", [])} | set(data.get("model", {}).get("vocab", {}) or {})
    return formats.IM_END in names


def _resolve_role(ckpt_dir: Path, role: str) -> str:
    """``auto`` -> ``chat`` only when a chat template was saved with the checkpoint (as ``export_gguf --role auto``)."""
    if role not in ("auto", "chat", "base"):
        raise ValueError(f"role must be 'auto', 'chat' or 'base', got {role!r}")
    if role == "base":
        return role
    has_template = _saved_template(ckpt_dir) is not None
    if role == "auto":
        # As export_gguf --role auto: chat needs both a saved template and <|im_end|> in the vocabulary.
        return "chat" if has_template and _has_im_end(ckpt_dir) else "base"
    if not has_template:
        raise ValueError(
            f"role='chat' needs a chat template saved with the checkpoint ({ckpt_dir}); "
            "post-train it first or export with role='base' (or 'auto')."
        )
    return role


def _write_tokenizer(ckpt_dir: Path, out_dir: Path, role: str) -> None:
    """tokenizer.json + tokenizer_config.json: Orrery chat template, Qwen3-style visibility of tool/think markers.

    The eos text written to the config is derived by the caller from the same saved template (``_eos_text``).
    """
    tok_json = ckpt_dir / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {ckpt_dir}")
    data = json.loads(tok_json.read_text(encoding="utf-8"))
    for entry in data.get("added_tokens") or []:
        if entry.get("content") in formats.TEXT_VISIBLE_MARKERS:
            entry["special"] = False
    if role == "chat":
        # Chat prompts are fully rendered by the template and carry no BOS (Qwen convention).
        data["post_processor"] = None
    cfg_path = ckpt_dir / "tokenizer_config.json"
    src_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    template = read_chat_template(ckpt_dir, src_cfg) or formats.CHAT_TEMPLATE_JINJA
    vocab = {e["content"]: int(e["id"]) for e in data.get("added_tokens") or []}
    vocab.update(data.get("model", {}).get("vocab") or {})
    if role == "chat" and formats.IM_END not in vocab:
        raise ValueError(f"role='chat' needs the {formats.IM_END} token in the tokenizer vocabulary.")
    # A template that renders {{ eos_token }} (the pre-v1 chat template) needs eos_token to stay <eos>; stopping on
    # <|im_end|> is carried by generation_config eos_token_id [5, 2].
    eos_text = _eos_text(role, template)
    with tempfile.TemporaryDirectory(prefix="orrery_hf_tok_") as tmp:
        tmp_json = Path(tmp) / "tokenizer.json"
        tmp_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        fast = PreTrainedTokenizerFast(
            tokenizer_file=str(tmp_json),
            bos_token=formats.BOS,
            eos_token=eos_text,
            pad_token=formats.PAD,
            unk_token=formats.UNK,
            clean_up_tokenization_spaces=False,
            chat_template=template,
        )
        fast.save_pretrained(out_dir)
    # transformers >= 5 writes tokenizer_class "TokenizersBackend", which older releases and vLLM cannot resolve.
    out_cfg_path = out_dir / "tokenizer_config.json"
    out_cfg = json.loads(out_cfg_path.read_text(encoding="utf-8"))
    out_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    out_cfg["model_max_length"] = int(src_cfg.get("model_max_length") or out_cfg.get("model_max_length") or 1_000_000)
    out_cfg["chat_template"] = template
    out_cfg_path.write_text(json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # transformers save_pretrained writes CRLF chat_template.jinja on Windows. Persist the same LF bytes
    # the native serving contract writes, so every export path carries identical template bytes.
    (out_dir / "chat_template.jinja").write_bytes(template.encode("utf-8"))


def export_orrery_to_hf_qwen3(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    role: str = "auto",
    dtype: str | None = None,
) -> dict[str, Any]:
    """Write a ``Qwen3ForCausalLM`` folder for the dense Orrery checkpoint in ``ckpt_dir``.

    ``role`` is ``auto`` (default: ``chat`` when a chat template was saved with the checkpoint, else ``base``),
    ``chat`` (``eos_token_id`` = ``<|im_end|>`` unless the saved template is pre-v1 and renders ``eos_token``, then
    ``<eos>``; generation stops on ``[5, 2]``; no BOS added by the tokenizer; refused without a saved template)
    or ``base`` (``<eos>``; tokenizer unchanged). ``dtype`` is ``float32``/``bfloat16``/``float16``
    (default: the checkpoint's own dtype). Returns a report dict.
    """
    ckpt_dir, out_dir = Path(ckpt_dir), Path(out_dir)
    if dtype is not None and dtype not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    role = _resolve_role(ckpt_dir, role)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("model_type") != "orrery":
        raise ValueError(f"Expected model_type='orrery', got {cfg.get('model_type')!r}")
    check_exportable_config(cfg, allow_softcap_drop=False, allow_attn_value_residual=False)
    if int(cfg.get("num_experts", 1)) > 1:
        raise ValueError("Qwen3ForCausalLM is dense: refusing a mixture-of-experts checkpoint (num_experts > 1).")
    qcfg_probe = build_qwen3_config(cfg, role, "float32")  # also validates the layer mixers

    store = _CheckpointTensorStore(ckpt_dir)
    try:
        tensors, folded, dtype_name = _convert_tensors(store, cfg, _DTYPES[dtype] if dtype else None)
    finally:
        store.close()
    eos_text = _eos_text(role, _saved_template(ckpt_dir))
    qcfg = build_qwen3_config(cfg, role, dtype_name, eos_token_id=formats.SPECIAL_TOKEN_IDS[eos_text])
    # Folding loop_cond can create a separate lm_head; the config must then say the embeddings are not tied.
    qcfg["tie_word_embeddings"] = "lm_head.weight" not in tensors
    _check_shapes(tensors, qcfg)
    dropped = ["mtp_heads"] if int(cfg.get("mtp_steps", 0) or 0) > 0 else []

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(qcfg, indent=2) + "\n", encoding="utf-8")
    eos = list(formats.GENERATION_EOS_TOKEN_IDS) if role == "chat" else [formats.EOS_ID]
    generation = {"bos_token_id": formats.BOS_ID, "eos_token_id": eos, "pad_token_id": formats.PAD_ID}
    (out_dir / "generation_config.json").write_text(json.dumps(generation, indent=2) + "\n", encoding="utf-8")
    _write_tokenizer(ckpt_dir, out_dir, role)
    for extra in ("LICENSE", "LICENSE.md", "NOTICE"):
        if (ckpt_dir / extra).is_file():
            shutil.copy2(ckpt_dir / extra, out_dir / extra)
    return {
        "output_dir": str(out_dir.resolve()),
        "architecture": qcfg_probe["architectures"][0],
        "model_type": "qwen3",
        "role": role,
        "dtype": dtype_name,
        "num_hidden_layers": qcfg["num_hidden_layers"],
        "tensor_count": len(tensors),
        "tied_embeddings": qcfg["tie_word_embeddings"],
        "loop_cond_folded": folded,
        "dropped_training_only": dropped,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True, help="Input dense Orrery checkpoint directory")
    parser.add_argument("--out", type=Path, required=True, help="Output Qwen3ForCausalLM directory")
    parser.add_argument("--role", choices=["auto", "chat", "base"], default="auto")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default=None, help="Output dtype (default: checkpoint dtype)")
    args = parser.parse_args(argv)
    info = export_orrery_to_hf_qwen3(args.ckpt, args.out, role=args.role, dtype=args.dtype)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
