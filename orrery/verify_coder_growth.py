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
_LAYER_ORDER = re.compile(r"^model\.(prelude|trunk|coda)\.(\d+)\.")
_GROUP_RANK = {"prelude": 0, "trunk": 1, "coda": 2}


def _layer_sort_key(name: str) -> tuple[int, int, str]:
    m = _LAYER_ORDER.match(name)
    if not m:
        return (99, 0, name)
    return (_GROUP_RANK[m.group(1)], int(m.group(2)), name)


def _fmt_norm(value: float) -> float:
    if value == 0.0:
        return 0.0
    return round(value, 6) if abs(value) >= 1e-4 else float(f"{value:.6g}")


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
    c0, c1 = configs
    shared_core_fields = (
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_prelude_layers",
        "num_coda_layers",
        "num_recursions",
        "prelude_layer_types",
        "coda_layer_types",
    )
    core_matches = all(getattr(c0, f, None) == getattr(c1, f, None) for f in shared_core_fields)
    vr0 = bool(getattr(c0, "attn_value_residual", False))
    vr1 = bool(getattr(c1, "attn_value_residual", False))
    ph0 = bool(getattr(c0, "attn_value_residual_per_head", False))
    ph1 = bool(getattr(c1, "attn_value_residual_per_head", False))

    grew_experts = (
        core_matches
        and c0.num_experts == 1
        and c1.num_experts > 1
        and c0.num_trunk_layers == c1.num_trunk_layers
        and c0.trunk_layer_types == c1.trunk_layer_types
        and c1.shared_expert_intermediate_size == c0.intermediate_size
        and 1 <= c1.intermediate_size <= c0.intermediate_size
        and vr0 == vr1
        and ph0 == ph1
    )
    grew_depth = (
        core_matches
        and c0.num_experts == c1.num_experts
        and c0.num_experts_per_tok == c1.num_experts_per_tok
        and c0.intermediate_size == c1.intermediate_size
        and c0.shared_expert_intermediate_size == c1.shared_expert_intermediate_size
        and c0.use_engram == c1.use_engram
        and c1.num_trunk_layers > c0.num_trunk_layers
        and set(c0.trunk_layer_types) == set(c1.trunk_layer_types) == {"gqa"}
        and vr0 == vr1
        and ph0 == ph1
    )
    upgraded_mhar = (
        core_matches
        and c0.num_experts == c1.num_experts
        and c0.num_experts_per_tok == c1.num_experts_per_tok
        and c0.intermediate_size == c1.intermediate_size
        and c0.shared_expert_intermediate_size == c1.shared_expert_intermediate_size
        and c0.use_engram == c1.use_engram
        and c0.num_trunk_layers == c1.num_trunk_layers
        and c0.trunk_layer_types == c1.trunk_layer_types
        and vr0
        and vr1
        and (not ph0)
        and ph1
    )
    if not (grew_experts or grew_depth or upgraded_mhar):
        raise ValueError(
            "Parity requires a valid function-preserving growth pair "
            "(dense->MoE, all-GQA depth upcycle, or scalar->MHAR upgrade with matching non-grown architecture)"
        )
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
    if name.endswith(".ffn.exp_probs_b"):
        return "router_bias", name.removesuffix(".exp_probs_b"), None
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


def _compare_tensor(left, right, chunk_bytes, *, compute_norms: bool = False):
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
    grown_norm = trained_norm = delta_norm = 0.0
    for index, _ in _slabs(lshape, max(1, chunk_bytes // _DTYPE_BYTES[ldtype])):
        a, b = lview[index], rview[index]
        finite = finite and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        differences = int(torch.count_nonzero(a != b))
        count += differences
        changed = changed or differences > 0
        if compute_norms and finite:
            af, bf = a.to(dtype=torch.float64), b.to(dtype=torch.float64)
            grown_norm = math.hypot(grown_norm, float(torch.linalg.vector_norm(af).item()))
            trained_norm = math.hypot(trained_norm, float(torch.linalg.vector_norm(bf).item()))
            delta_norm = math.hypot(delta_norm, float(torch.linalg.vector_norm(bf - af).item()))
            del af, bf
        del a, b
    result.update(changed=changed, finite=finite, differing_elements=count)
    if compute_norms and finite:
        if not all(math.isfinite(v) for v in (grown_norm, trained_norm, delta_norm)):
            result["error"] = "nonfinite_norm"
            return result
        result["grown_frob"] = grown_norm
        result["trained_frob"] = trained_norm
        result["delta_frob"] = delta_norm
    return result


def verify_updates(grown: Path, trained: Path, *, chunk_bytes=8 * 1024 * 1024):
    """CPU sliced reads; require every selected parameter changed and the base equal."""
    if chunk_bytes < 8:
        raise ValueError("Chunk byte budget must be at least eight")
    grown, trained = Path(grown).resolve(strict=True), Path(trained).resolve(strict=True)
    config = _configuration(grown)
    use_alf = bool(getattr(config, "use_aux_loss_free_router", False))
    if config.num_experts <= 1 or not math.isfinite(config.router_aux_loss_coef):
        raise ValueError("Expected routed experts with a finite router objective")
    if not use_alf and config.router_aux_loss_coef <= 0:
        raise ValueError("Expected routed experts with a positive router objective (or use_aux_loss_free_router=True)")
    if use_alf and config.router_aux_loss_coef < 0:
        raise ValueError("Expected non-negative router_aux_loss_coef under use_aux_loss_free_router=True")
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
            if kind == "router_bias":
                expect_bias_move = float(getattr(config, "router_bias_update_speed", 0.0)) > 0.0
                row["passed"] = (
                    not row.get("error")
                    and row["finite"] is True
                    and (row["changed"] if expect_bias_move else True)
                )
            else:
                row["passed"] = not row.get("error") and row["finite"] is True and row["changed"] is (kind != "frozen")
            records.append(row)
            if layer is not None:
                entry = layers.setdefault(layer, {"router_changed": False, "experts": {}})
                if kind == "router":
                    entry["router_changed"] = row["passed"]
                elif kind == "router_bias":
                    entry["router_bias_passed"] = row["passed"]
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


def _is_zero_and_finite(view, shape, dtype, chunk_bytes):
    if dtype not in _DTYPE_BYTES:
        return False, False
    finite, nonzero = True, 0
    for index, _ in _slabs(shape, max(1, chunk_bytes // _DTYPE_BYTES[dtype])):
        a = view[index]
        finite = finite and bool(torch.isfinite(a).all())
        nonzero += int(torch.count_nonzero(a))
        del a
    return finite, nonzero == 0


def _compare_router_prefix(left, right, old_experts, chunk_bytes):
    lview, lshape, ldtype = left
    rview, rshape, rdtype = right
    if ldtype != rdtype or len(lshape) != 2 or len(rshape) != 2:
        return {"error": "shape_or_dtype_mismatch", "passed": False}
    if lshape[0] != old_experts or rshape[0] <= old_experts or lshape[1] != rshape[1]:
        return {"error": "unexpected_router_shapes", "passed": False}
    if ldtype not in _DTYPE_BYTES:
        return {"error": "unsupported_dtype", "passed": False}
    prefix_equal, finite = True, True
    row_elems = max(1, chunk_bytes // _DTYPE_BYTES[ldtype])
    for index, _ in _slabs((old_experts, lshape[1]), row_elems):
        a, b = lview[index], rview[index]
        finite = finite and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        if not torch.equal(a, b):
            prefix_equal = False
        del a, b
    new_finite = True
    for index, _ in _slabs((rshape[0] - old_experts, rshape[1]), row_elems):
        shifted = (index[0] + old_experts if isinstance(index[0], int)
                   else slice((index[0].start or 0) + old_experts, (index[0].stop or (rshape[0] - old_experts)) + old_experts),
                   *index[1:])
        b = rview[shifted]
        new_finite = new_finite and bool(torch.isfinite(b).all())
        del b
    return {"prefix_equal": prefix_equal, "finite": finite and new_finite,
            "passed": prefix_equal and finite and new_finite}


def _compare_exp_probs_b_prefix(left, right, old_experts):
    lview, lshape, ldtype = left
    rview, rshape, rdtype = right
    if ldtype != rdtype or len(lshape) != 1 or len(rshape) != 1:
        return {"error": "shape_or_dtype_mismatch", "passed": False}
    if lshape[0] != old_experts or rshape[0] <= old_experts:
        return {"error": "unexpected_exp_probs_b_shapes", "passed": False}
    a = lview[:]
    b_pref = rview[:old_experts]
    b_tail = rview[old_experts:]
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b_pref).all() and torch.isfinite(b_tail).all())
    prefix_equal = bool(torch.equal(a, b_pref))
    tail_zero = int(torch.count_nonzero(b_tail)) == 0
    return {
        "prefix_equal": prefix_equal,
        "tail_zero": tail_zero,
        "finite": finite,
        "passed": prefix_equal and tail_zero and finite,
    }


def verify_append_base(prev: Path, grown: Path, *, chunk_bytes=8 * 1024 * 1024):
    """Streaming check for N -> M expert append: old core/experts/router[:N] bit-identical, new down_proj zero."""
    if chunk_bytes < 8:
        raise ValueError("Chunk byte budget must be at least eight")
    prev, grown = Path(prev).resolve(strict=True), Path(grown).resolve(strict=True)
    old_cfg, new_cfg = _configuration(prev), _configuration(grown)
    if old_cfg.num_experts <= 1 or new_cfg.num_experts <= old_cfg.num_experts:
        raise ValueError("Expected an MoE expansion N -> M with 1 < N < M")
    ignored = {"_name_or_path", "transformers_version", "torch_dtype", "dtype", "architectures", "auto_map", "num_experts"}
    old_d, new_d = old_cfg.to_dict(), new_cfg.to_dict()
    config_differences = sorted(k for k in old_d.keys() | new_d.keys() if k not in ignored and old_d.get(k) != new_d.get(k))
    old_expected, _ = _schema(old_cfg)
    new_expected, _ = _schema(new_cfg)
    checked_preserved, checked_router, checked_new_zero, failures = 0, 0, 0, []
    with ExitStack() as stack:
        old_t, _ = _source_tensors(prev, stack)
        new_t, _ = _source_tensors(grown, stack)
        old_t, _ = _logical_tensors(old_t, old_cfg)
        new_t, _ = _logical_tensors(new_t, new_cfg)
        if set(old_t) != set(old_expected) or set(new_t) != set(new_expected):
            failures.append({"error": "tensor_key_mismatch"})
        for name in sorted(set(new_expected) & new_t.keys()):
            if name.endswith(".ffn.router.weight"):
                if name not in old_t:
                    failures.append({"name": name, "error": "missing_prev_router"})
                    continue
                res = _compare_router_prefix(old_t[name], new_t[name], old_cfg.num_experts, chunk_bytes)
                checked_router += 1
                if not res["passed"]:
                    failures.append({"name": name, **res})
            elif name.endswith(".ffn.exp_probs_b"):
                if name in old_t:
                    res = _compare_exp_probs_b_prefix(old_t[name], new_t[name], old_cfg.num_experts)
                    checked_router += 1
                    if not res["passed"]:
                        failures.append({"name": name, **res})
                else:
                    fin, is_zero = _is_zero_and_finite(*new_t[name], chunk_bytes)
                    checked_router += 1
                    if not (fin and is_zero):
                        failures.append({"name": name, "finite": fin, "is_zero": is_zero})
            elif ".ffn.experts." in name:
                exp_idx = int(name.split(".ffn.experts.")[1].split(".", 1)[0])
                if exp_idx < old_cfg.num_experts:
                    res = _compare_tensor(old_t[name], new_t[name], chunk_bytes)
                    checked_preserved += 1
                    if res.get("error") or not res["finite"] or res["changed"]:
                        failures.append({"name": name, **res})
                elif ".down_proj." in name:
                    fin, is_zero = _is_zero_and_finite(*new_t[name], chunk_bytes)
                    checked_new_zero += 1
                    if not (fin and is_zero):
                        failures.append({"name": name, "finite": fin, "is_zero": is_zero})
            else:
                if name not in old_t:
                    failures.append({"name": name, "error": "missing_prev_tensor"})
                    continue
                res = _compare_tensor(old_t[name], new_t[name], chunk_bytes)
                checked_preserved += 1
                if res.get("error") or not res["finite"] or res["changed"]:
                    failures.append({"name": name, **res})
    return {
        "check": "moe-append-base-parity",
        "prev": str(prev), "grown": str(grown),
        "prev_num_experts": old_cfg.num_experts, "grown_num_experts": new_cfg.num_experts,
        "config_differences": config_differences,
        "preserved_tensors_checked": checked_preserved,
        "routers_checked": checked_router,
        "new_down_proj_zero_checked": checked_new_zero,
        "failures": failures,
        "passed": not config_differences and not failures and checked_router > 0 and checked_new_zero > 0,
    }


def verify_append_updates(grown: Path, trained: Path, *, expert_indices: list[int],
                          router_trained: bool = False, chunk_bytes=8 * 1024 * 1024):
    """Streaming check that only target appended experts (and optionally routers) changed."""
    if chunk_bytes < 8:
        raise ValueError("Chunk byte budget must be at least eight")
    if not expert_indices:
        raise ValueError("Provide at least one target expert index")
    grown, trained = Path(grown).resolve(strict=True), Path(trained).resolve(strict=True)
    cfg, tr_cfg = _configuration(grown), _configuration(trained)
    targets = set(expert_indices)
    if any(i < 0 or i >= cfg.num_experts for i in targets):
        raise ValueError(f"expert_indices {sorted(targets)} out of range [0, {cfg.num_experts})")
    expected, _ = _schema(cfg)
    tr_expected, _ = _schema(tr_cfg)
    changed_by_expert = {i: 0 for i in targets}
    down_proj_norms_by_expert: dict[int, list[dict[str, object]]] = {i: [] for i in targets}
    routers_changed, router_biases_changed, frozen_equal, failures = 0, 0, 0, []
    with ExitStack() as stack:
        left, _ = _source_tensors(grown, stack)
        right, _ = _source_tensors(trained, stack)
        left, _ = _logical_tensors(left, cfg)
        right, _ = _logical_tensors(right, tr_cfg)
        if expected != tr_expected or set(left) != set(expected) or set(right) != set(tr_expected):
            failures.append({"error": "schema_or_key_mismatch"})
        for name in sorted(set(expected) & left.keys() & right.keys()):
            m_down = _EXPERT.fullmatch(name)
            want_norms = bool(m_down and int(m_down[2]) in targets)
            res = _compare_tensor(left[name], right[name], chunk_bytes, compute_norms=want_norms)
            if res.get("error") or not res["finite"]:
                failures.append({"name": name, **res})
                continue
            if ".ffn.experts." in name:
                idx = int(name.split(".ffn.experts.")[1].split(".", 1)[0])
                if idx in targets:
                    if res["changed"]:
                        changed_by_expert[idx] += 1
                    if want_norms:
                        down_proj_norms_by_expert[idx].append({
                            "name": name,
                            "grown_frob": _fmt_norm(res["grown_frob"]),
                            "trained_frob": _fmt_norm(res["trained_frob"]),
                            "delta_frob": _fmt_norm(res["delta_frob"]),
                            "_raw_delta_frob": float(res["delta_frob"]),
                            "_changed": bool(res["changed"]),
                        })
                elif res["changed"]:
                    failures.append({"name": name, "error": "non_target_expert_changed"})
                else:
                    frozen_equal += 1
            elif name.endswith(".ffn.router.weight"):
                if router_trained:
                    if res["changed"]:
                        routers_changed += 1
                elif res["changed"]:
                    failures.append({"name": name, "error": "router_changed_unexpectedly"})
                else:
                    frozen_equal += 1
            elif name.endswith(".ffn.exp_probs_b"):
                if router_trained:
                    if res["changed"]:
                        router_biases_changed += 1
                elif res["changed"]:
                    failures.append({"name": name, "error": "router_bias_changed_unexpectedly"})
                else:
                    frozen_equal += 1
            else:
                if res["changed"]:
                    failures.append({"name": name, "error": "frozen_core_changed"})
                else:
                    frozen_equal += 1
    silent_death_audit: dict[str, dict[str, object]] = {}
    for idx in sorted(targets):
        rows = sorted(down_proj_norms_by_expert[idx], key=lambda r: _layer_sort_key(str(r["name"])))
        raw_deltas = [float(r.pop("_raw_delta_frob")) for r in rows]
        raw_changed = [bool(r.pop("_changed")) for r in rows]
        down_proj_norms_by_expert[idx] = rows
        if raw_deltas:
            n_early = max(1, len(raw_deltas) // 4)
            early_mean = sum(raw_deltas[:n_early]) / n_early
            late_mean = sum(raw_deltas[-n_early:]) / n_early
            silent_death_audit[str(idx)] = {
                "layers": len(raw_deltas),
                "min_delta_frob": _fmt_norm(min(raw_deltas)),
                "max_delta_frob": _fmt_norm(max(raw_deltas)),
                "early_layers_mean_delta_frob": _fmt_norm(early_mean),
                "late_layers_mean_delta_frob": _fmt_norm(late_mean),
                "early_to_late_ratio": round(early_mean / late_mean, 4) if late_mean > 0 else None,
                "zero_delta_layers": sum(1 for d, ch in zip(raw_deltas, raw_changed, strict=True) if (not ch) or d == 0.0),
            }
    all_targets_moved = all(count > 0 for count in changed_by_expert.values())
    routers_ok = (not router_trained) or routers_changed > 0
    return {
        "check": "moe-append-updates",
        "grown": str(grown), "trained": str(trained),
        "target_experts": sorted(targets),
        "router_trained": router_trained,
        "changed_tensors_by_expert": changed_by_expert,
        "routers_changed": routers_changed,
        "router_biases_changed": router_biases_changed,
        "frozen_equal": frozen_equal,
        "expert_down_proj_norms_by_expert": {str(k): down_proj_norms_by_expert[k] for k in sorted(targets)},
        "silent_expert_death_audit": silent_death_audit,
        "failures": failures,
        "passed": not failures and all_targets_moved and routers_ok,
    }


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
    app_base = commands.add_parser("append-base")
    app_base.add_argument("--prev", required=True, type=Path)
    app_base.add_argument("--grown", required=True, type=Path)
    app_base.add_argument("--out", required=True, type=Path)
    app_base.add_argument("--chunk-mib", type=int, default=8)
    app_upd = commands.add_parser("append-updates")
    app_upd.add_argument("--grown", required=True, type=Path)
    app_upd.add_argument("--trained", required=True, type=Path)
    app_upd.add_argument("--experts", required=True, help="Comma-separated target expert indices, e.g. 3,4,5")
    app_upd.add_argument("--router-trained", action="store_true")
    app_upd.add_argument("--out", required=True, type=Path)
    app_upd.add_argument("--chunk-mib", type=int, default=8)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a fresh receipt path")
    if args.command == "parity":
        report = verify_parity(args.dense, args.grown, device=args.device, dtype=args.dtype, atol=args.atol, rtol=args.rtol)
    elif args.command == "updates":
        report = verify_updates(args.grown, args.trained, chunk_bytes=args.chunk_mib * 1024 * 1024)
    elif args.command == "append-base":
        report = verify_append_base(args.prev, args.grown, chunk_bytes=args.chunk_mib * 1024 * 1024)
    else:
        exp_indices = [int(tok.strip()) for tok in args.experts.split(",") if tok.strip()]
        report = verify_append_updates(
            args.grown, args.trained, expert_indices=exp_indices,
            router_trained=args.router_trained, chunk_bytes=args.chunk_mib * 1024 * 1024,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"check": report["check"], "passed": report["passed"], "receipt": str(args.out)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
