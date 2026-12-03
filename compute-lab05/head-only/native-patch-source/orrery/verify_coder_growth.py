"""Verify reloaded growth parity and sparse-update coverage on local exports."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import json
import math
from pathlib import Path
import re

import torch

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.stream_grow_coder import _schema, _slabs, _source_tensors


_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8,
                "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
_EXPERT = re.compile(r"^(.*\.ffn)\.experts\.(\d+)\.down_proj\.weight$")
_TOKENS = ((1, 3, 5, 7), (1, 4, 6, 8, 10, 12, 14, 16, 18),
           (1, 3, 9, 4, 8, 5, 7, 6, 11, 13, 15, 17, 19, 21, 23, 25))


def _configuration(path: Path) -> OrreryConfig:
    return OrreryConfig.from_pretrained(path, local_files_only=True)


def _forward_export(path, device, dtype, sequences):
    """Return only CPU logits; destroy this model before loading its counterpart."""
    from orrery.train_lm import place_model_on_device

    model = OrreryForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=dtype)
    try:
        place_model_on_device(model, device, "cpu" if model.config.use_engram else "off")
        model.tie_weights()
        set_attention_backend(model, "math")
        model.eval()
        outputs = []
        with torch.inference_mode():
            for sequence in sequences:
                ids = torch.tensor([sequence], dtype=torch.long, device=device)
                logits = model(input_ids=ids, use_cache=False, return_logits=True).logits
                outputs.append(logits.detach().float().cpu().clone())
        return outputs
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def verify_parity(dense: Path, grown: Path, *, device="cuda", dtype="auto", atol=0.0, rtol=0.0):
    """Check fixed synthetic token IDs, not a language benchmark or generation test."""
    dense, grown = Path(dense).resolve(strict=True), Path(grown).resolve(strict=True)
    if any(not math.isfinite(t) or t < 0 for t in (atol, rtol)):
        raise ValueError("Parity tolerances must be finite and nonnegative")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Parity device must be cpu or cuda")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    dtype_name = ("bfloat16" if target.type == "cuda" else "float32") if dtype == "auto" else dtype
    if dtype_name not in ("float32", "bfloat16", "float16"):
        raise ValueError("Unsupported parity dtype")
    tensor_dtype = getattr(torch, dtype_name)
    configs = [_configuration(path) for path in (dense, grown)]
    if configs[0].vocab_size != configs[1].vocab_size:
        raise ValueError("Parity requires matching vocabularies")
    if configs[0].num_experts != 1 or configs[1].num_experts <= 1:
        raise ValueError("Parity requires a dense source and a grown routed model")
    if configs[0].vocab_size <= max(max(s) for s in _TOKENS):
        raise ValueError("Parity probe requires a vocabulary containing token IDs 0 through 25")
    if min(c.max_position_embeddings for c in configs) < max(map(len, _TOKENS)):
        raise ValueError("Parity probe exceeds the configured context")
    # Disable reduced-precision matmul policies consistently for both reloads.
    old_matmul, old_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        before = _forward_export(dense, target, tensor_dtype, _TOKENS)
        after = _forward_export(grown, target, tensor_dtype, _TOKENS)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    comparisons = []
    for tokens, left, right in zip(_TOKENS, before, after, strict=True):
        compatible = left.shape == right.shape
        finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
        delta = (left - right).abs() if compatible and finite else None
        comparisons.append({
            "token_ids": list(tokens), "dense_shape": list(left.shape), "grown_shape": list(right.shape),
            "finite": finite, "exact_equal": compatible and finite and torch.equal(left, right),
            "within_tolerance": compatible and finite and torch.allclose(left, right, atol=atol, rtol=rtol),
            "max_abs_diff": float(delta.max()) if delta is not None else None,
            "mean_abs_diff": float(delta.mean()) if delta is not None else None,
            "differing_elements": int(torch.count_nonzero(delta)) if delta is not None else None,
            "argmax_equal": bool(torch.equal(left.argmax(-1), right.argmax(-1))) if compatible and finite else False,
        })
    return {"check": "reloaded-growth-logit-parity", "dense": str(dense), "grown": str(grown),
            "device": str(target), "dtype": dtype_name, "attention_backend": "math", "tf32": False,
            "atol": atol, "rtol": rtol, "sequential_model_loads": True,
            "probe": "Three fixed synthetic token-ID sequences; no external prompts or benchmark input.",
            "passed": all(row["within_tolerance"] for row in comparisons), "sequences": comparisons}


def _trainable_kind(name):
    if name.endswith(".ffn.router.weight"):
        return "router", name.removesuffix(".router.weight"), None
    match = _EXPERT.fullmatch(name)
    if match:
        return "expert_down", match[1], int(match[2])
    return "frozen", None, None


def _logical_tensors(tensors, config):
    tensors = dict(tensors)
    aliases = {}
    if config.tie_word_embeddings and "lm_head.weight" not in tensors and "model.embed_tokens.weight" in tensors:
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
        aliases["lm_head.weight"] = "model.embed_tokens.weight"
    return tensors, aliases


def _compare_tensor(left, right, chunk_bytes):
    lview, lshape, ldtype = left
    rview, rshape, rdtype = right
    result = {"grown_shape": list(lshape), "trained_shape": list(rshape),
              "grown_dtype": ldtype, "trained_dtype": rdtype, "changed": None,
              "finite": None, "differing_elements": None, "elements": math.prod(lshape)}
    if lshape != rshape or ldtype != rdtype:
        result["error"] = "shape_or_dtype_mismatch"
        return result
    if ldtype not in _DTYPE_BYTES:
        result["error"] = "unsupported_dtype"
        return result
    changed, finite, count = False, True, 0
    for index, _ in _slabs(lshape, max(1, chunk_bytes // _DTYPE_BYTES[ldtype])):
        a, b = lview[index], rview[index]
        finite = finite and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        differences = int(torch.count_nonzero(a != b))
        count += differences
        changed = changed or differences > 0
        del a, b
    result.update(changed=changed, finite=finite, differing_elements=count)
    return result


def verify_updates(grown: Path, trained: Path, *, chunk_bytes=8 * 1024 * 1024):
    """CPU sliced reads; require every selected parameter changed and the base equal."""
    if chunk_bytes < 8:
        raise ValueError("Chunk byte budget must be at least eight")
    grown, trained = Path(grown).resolve(strict=True), Path(trained).resolve(strict=True)
    config = _configuration(grown)
    if config.num_experts <= 1 or not math.isfinite(config.router_aux_loss_coef) or config.router_aux_loss_coef <= 0:
        raise ValueError("Expected routed experts with a positive router objective")
    expected, _ = _schema(config)  # Meta tensors only; no model-weight allocation.
    trained_config = _configuration(trained)
    trained_schema, _ = _schema(trained_config)
    ignored = {"_name_or_path", "transformers_version", "torch_dtype", "dtype", "architectures", "auto_map", "engram_device"}
    left_config, right_config = config.to_dict(), trained_config.to_dict()
    config_differences = sorted(k for k in left_config.keys() | right_config.keys()
                                if k not in ignored and left_config.get(k) != right_config.get(k))
    trainable = {name for name in expected if _trainable_kind(name)[0] != "frozen"}
    if not trainable:
        raise ValueError("No expected trainable router or routed output tensors")
    records, layers = [], {}
    with ExitStack() as stack:
        initial, initial_files = _source_tensors(grown, stack)
        final, final_files = _source_tensors(trained, stack)
        initial, initial_aliases = _logical_tensors(initial, config)
        final, final_aliases = _logical_tensors(final, trained_config)
        missing_grown, missing_trained = sorted(set(expected) - initial.keys()), sorted(set(expected) - final.keys())
        extra_grown, extra_trained = sorted(initial.keys() - set(expected)), sorted(final.keys() - set(expected))
        for name in sorted(set(expected) & initial.keys() & final.keys()):
            kind, layer, expert = _trainable_kind(name)
            row = dict(name=name, kind=kind, **_compare_tensor(initial[name], final[name], chunk_bytes))
            if tuple(row["grown_shape"]) != expected[name] or tuple(row["trained_shape"]) != expected[name]:
                row["error"] = "shape_differs_from_architecture"
            row["passed"] = not row.get("error") and row["finite"] is True and row["changed"] is (kind != "frozen")
            records.append(row)
            if layer is not None:
                entry = layers.setdefault(layer, {"router_changed": False, "experts": {}})
                if kind == "router":
                    entry["router_changed"] = row["passed"]
                else:
                    entry["experts"][str(expert)] = {"changed": row["changed"], "passed": row["passed"]}
    expected_blocks = config.num_prelude_layers + config.num_trunk_layers + config.num_coda_layers
    coverage = len(layers) == expected_blocks and all(
        layer["router_changed"] and len(layer["experts"]) == config.num_experts
        and all(expert["passed"] for expert in layer["experts"].values()) for layer in layers.values())
    missing_or_extra = bool(missing_grown or missing_trained or extra_grown or extra_trained)
    return {"check": "sparse-router-and-expert-output-updates", "grown": str(grown), "trained": str(trained),
            "device": "cpu", "chunk_bytes": chunk_bytes, "grown_shards": initial_files, "trained_shards": final_files,
            "logical_tied_aliases": {"grown": initial_aliases, "trained": final_aliases},
            "config_differences": config_differences, "architecture_shapes_equal": expected == trained_schema,
            "missing_grown": missing_grown, "missing_trained": missing_trained,
            "extra_grown": extra_grown, "extra_trained": extra_trained,
            "expected_trainable_tensors": len(trainable), "expected_blocks": expected_blocks,
            "trainable_changed": sum(row["passed"] for row in records if row["kind"] != "frozen"),
            "frozen_equal": sum(row["passed"] for row in records if row["kind"] == "frozen"),
            "coverage_passed": coverage, "layers": layers, "tensors": records,
            "passed": not missing_or_extra and not config_differences and expected == trained_schema
                      and coverage and all(row["passed"] for row in records)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    parity = commands.add_parser("parity")
    parity.add_argument("--dense", required=True, type=Path)
    parity.add_argument("--grown", required=True, type=Path)
    parity.add_argument("--out", required=True, type=Path)
    parity.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parity.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parity.add_argument("--atol", type=float, default=0.0)
    parity.add_argument("--rtol", type=float, default=0.0)
    updates = commands.add_parser("updates")
    updates.add_argument("--grown", required=True, type=Path)
    updates.add_argument("--trained", required=True, type=Path)
    updates.add_argument("--out", required=True, type=Path)
    updates.add_argument("--chunk-mib", type=int, default=8)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a fresh receipt path")
    if args.command == "parity":
        report = verify_parity(args.dense, args.grown, device=args.device, dtype=args.dtype, atol=args.atol, rtol=args.rtol)
    else:
        report = verify_updates(args.grown, args.trained, chunk_bytes=args.chunk_mib * 1024 * 1024)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"check": report["check"], "passed": report["passed"], "receipt": str(args.out)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
