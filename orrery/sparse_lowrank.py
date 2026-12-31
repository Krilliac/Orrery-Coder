"""FP32 low-rank routed-output tuning with bounded native merged HF exports.

Training modules retain native base-weight names. Only A/B factors, routers and
an optional Engram value projection train. Exports contain ordinary Orrery
weights and require no adapter module or PEFT package for inference.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from orrery.checkpointing import clean_state_dict, load_state_file
from orrery.modeling_orrery import FlexOlmoMoEFFN, unwrap_compiled_model
from orrery.release_hygiene import audit_release_json, copy_remote_code, scrub_release_files
from orrery.serving_contract import persist_chat_serving_contract
from orrery.sparse_adapters import base_model_identity, sparse_parameter_state
from orrery.stream_grow_coder import _slabs

_DTYPES = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.bool: "BOOL",
}


class FP32TrainableLinear(nn.Linear):
    """Keep small parameter masters FP32, computing in the input/autocast dtype."""

    @classmethod
    def from_linear(cls, base):
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.in_features, result.out_features = base.in_features, base.out_features
        result.weight = nn.Parameter(base.weight.detach().float(), requires_grad=True)
        result.bias = (
            nn.Parameter(base.bias.detach().float(), requires_grad=True) if base.bias is not None else None
        )
        return result

    def forward(self, value):
        return F.linear(
            value, self.weight.to(value.dtype), self.bias.to(value.dtype) if self.bias is not None else None
        )


class LowRankDownProjection(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.lora_A = nn.Parameter(
            torch.empty(rank, self.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.rank = rank
        self.scale = 1.0  # alpha == rank; persist the rule in the run config.

    def forward(self, value):
        base = F.linear(value, self.weight, self.bias)
        delta = F.linear(F.linear(value, self.lora_A.to(value.dtype)), self.lora_B.to(value.dtype))
        return base + delta.to(base.dtype) * self.scale


def configure_sparse_lowrank(model, rank=8, train_engram_val_proj=False):
    if type(rank) is not int or rank not in (8, 16):
        raise ValueError("Sparse low-rank rank must be 8 or 16")
    if getattr(model, "_orrery_sparse_lowrank", None) is not None:
        raise ValueError("Sparse low-rank adapters are already configured")
    modules = [(name, module) for name, module in model.named_modules() if isinstance(module, FlexOlmoMoEFFN)]
    expected = model.config.num_prelude_layers + model.config.num_trunk_layers + model.config.num_coda_layers
    if (
        model.config.num_experts <= 1
        or len(modules) != expected
        or any(m.num_experts != model.config.num_experts for _, m in modules)
    ):
        raise ValueError("Sparse low-rank requires routed experts in every block")
    use_alf = bool(getattr(model.config, "use_aux_loss_free_router", False))
    if not use_alf and any(not math.isfinite(m.router_aux_loss_coef) or m.router_aux_loss_coef <= 0 for _, m in modules):
        raise ValueError("Sparse low-rank requires a positive finite router auxiliary objective (or use_aux_loss_free_router=True)")
    if use_alf and any(not math.isfinite(m.router_aux_loss_coef) or m.router_aux_loss_coef < 0 for _, m in modules):
        raise ValueError("router_aux_loss_coef must be finite and non-negative")
    if train_engram_val_proj and model.model.engram is None:
        raise ValueError("Engram value-projection tuning requires an Engram module")
    native_total = sum(p.numel() for p in model.parameters())
    model.requires_grad_(False)
    native_dtypes = {}
    adapter_count = router_count = val_count = 0
    for name, module in modules:
        module._active_branch_expert = None
        native_dtypes[name + ".router.weight"] = module.router.weight.dtype
        module.router = FP32TrainableLinear.from_linear(module.router)
        router_count += sum(p.numel() for p in module.router.parameters())
        for expert in module.experts:
            expert.down_proj = LowRankDownProjection(expert.down_proj, rank)
            adapter_count += expert.down_proj.lora_A.numel() + expert.down_proj.lora_B.numel()
    if model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
        model.config.engram_device = "cpu"
        if train_engram_val_proj:
            value = model.model.engram.val_proj
            native_dtypes["model.engram.val_proj.weight"] = value.weight.dtype
            model.model.engram.val_proj = FP32TrainableLinear.from_linear(value)
            val_count = sum(p.numel() for p in model.model.engram.val_proj.parameters())
    counts = {
        "low_rank_factors": adapter_count,
        "routers": router_count,
        "engram_val_proj": val_count,
        "trainable": adapter_count + router_count + val_count,
        "frozen": native_total - router_count - val_count,
        "native_parameters": native_total,
        "total": native_total + adapter_count,
        "rank": rank,
        "routed_blocks": len(modules),
        "routed_experts": len(modules) * model.config.num_experts,
        "adapter_matrices": 2 * len(modules) * model.config.num_experts,
    }
    model._orrery_sparse_lowrank = {
        "rank": rank,
        "scale": 1.0,
        "native_dtypes": native_dtypes,
        "train_engram_val_proj": bool(train_engram_val_proj),
        "counts": counts,
    }
    return counts


def lowrank_base_identity(directory):
    identity = base_model_identity(Path(directory))
    index = Path(directory) / "model.safetensors.index.json"
    if index.is_file():
        identity["sha256"][index.name] = _file_sha(index)
    return identity


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parameter_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()).cast("B"))
    return digest.hexdigest()


def _native_state(model):
    raw = unwrap_compiled_model(model)
    tuning = getattr(raw, "_orrery_sparse_lowrank", None)
    if tuning is None:
        raise ValueError("Expected a configured sparse-low-rank model")
    state = clean_state_dict(raw.state_dict())
    native = {name: value for name, value in state.items() if not name.endswith((".lora_A", ".lora_B"))}
    if raw.config.tie_word_embeddings:
        if raw.get_input_embeddings().weight is not raw.get_output_embeddings().weight:
            raise ValueError("Declared tied embeddings are not shared")
        native.pop("lm_head.weight", None)
    entries = []
    for name, value in sorted(native.items()):
        dtype = tuning["native_dtypes"].get(name, value.dtype)
        if dtype not in _DTYPES:
            raise ValueError(f"Unsupported native export dtype: {dtype}")
        entries.append(
            {
                "name": name,
                "tensor": value,
                "shape": tuple(value.shape),
                "dtype": dtype,
                "dtype_name": _DTYPES[dtype],
                "bytes": value.numel() * torch.empty((), dtype=dtype).element_size(),
            }
        )
    return raw, tuning, state, entries


def _native_chunks(item, state, chunk_bytes, stats):
    name, value, dtype = item["name"], item["tensor"], item["dtype"]
    factor_prefix = name.removesuffix(".weight")
    a = state.get(factor_prefix + ".lora_A")
    b = state.get(factor_prefix + ".lora_B")
    merged = a is not None or b is not None
    if merged and (a is None or b is None or value.ndim != 2):
        raise ValueError("Incomplete routed low-rank factors")
    # Merge uses FP32 base/delta and a native result. This conservative bound
    # allows 16 bytes per element plus one expert's small FP32 factors.
    max_elements = max(1, chunk_bytes // (16 if merged else max(1, value.element_size())))
    for selection, _ in _slabs(item["shape"], max_elements):
        if merged:
            row, col = selection
            left = b[row].detach().cpu().float()
            if left.ndim == 1:
                left = left.unsqueeze(0)
            right = a[:, col].detach().cpu().float()
            delta = left @ right
            # .to(cpu, float32) can return the original FP32 CPU storage.
            # The merge must own its slab before the in-place addition.
            part = value[selection].detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            part.add_(delta.reshape(part.shape))
            part = part.to(dtype)
            stats["max_merge_slab_elements"] = max(stats["max_merge_slab_elements"], part.numel())
        else:
            part = value[selection].detach().to(device="cpu", dtype=dtype).contiguous()
        if not torch.isfinite(part).all().item():
            raise ValueError(f"Nonfinite native export tensor: {name}")
        stats["max_native_chunk_bytes"] = max(
            stats["max_native_chunk_bytes"], part.numel() * part.element_size()
        )
        stats["chunks_written"] += 1
        yield part.reshape(-1).view(torch.uint8).numpy()


def _hash_tensor_header(digest, item):
    digest.update(json.dumps([item["name"], str(item["dtype"]), list(item["shape"])]).encode())


def _verify_export_integrity(directory):
    """Check the sealed flat file set and exact bytes before numeric checks."""
    directory = Path(directory)
    receipt_path = directory / "export_integrity.json"
    if not receipt_path.is_file() or receipt_path.is_symlink():
        raise ValueError("Native export integrity receipt is missing or invalid")
    receipt = json.loads(receipt_path.read_text(encoding="utf8"))
    files = receipt.get("files") if isinstance(receipt, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError("Native export integrity file manifest is invalid")
    required = {
        "config.json",
        "model.safetensors.index.json",
        "posttraining.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "configuration_orrery.py",
        "modeling_orrery.py",
    }
    if not required.issubset(files) or not any(name.endswith(".safetensors") for name in files):
        raise ValueError("Native export integrity manifest omits required assets")
    for name, value in files.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name == "export_integrity.json"
            or not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError("Native export integrity manifest contains an invalid file or digest")
    entries = list(directory.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise ValueError("Native export integrity file set contains an unexpected entry")
    actual = {path.name for path in entries if path.name != "export_integrity.json"}
    if actual != set(files):
        raise ValueError("Native export integrity file set differs from the sealed manifest")
    for name, value in sorted(files.items()):
        if _file_sha(directory / name) != value:
            raise ValueError(f"Native export integrity checksum mismatch: {name}")
    return {
        "passed": True,
        "verified_files": len(files),
        "receipt_sha256": _file_sha(receipt_path),
        "scope": "Exact sealed file set and SHA-256 of every native shard, index, configuration and sidecar.",
    }


def export_sparse_lowrank(
    model, tokenizer, directory, metadata, *, role, chunk_bytes=8 * 1024**2, shard_bytes=256 * 1024**2
):
    """Stream immutable base + learned deltas to ordinary native HF safetensors.

    No base weight is modified. No full CPU state copy or GPU delta matrix is
    formed. A single tensor may exceed the soft shard-file limit; slabs remain
    bounded, including the CPU lookup table.
    """
    if type(chunk_bytes) is not int or chunk_bytes < 64 or shard_bytes < 64 or role not in ("best", "last"):
        raise ValueError("Invalid low-rank export bounds or role")
    directory = Path(directory)
    raw, tuning, state, entries = _native_state(model)
    trainable = sparse_parameter_state(raw)
    adapter_sha = parameter_fingerprint(trainable)
    stable = {
        key: value for key, value in metadata.items() if key not in ("initial", "initial_validation_loss")
    }
    small_identity = {
        "method": "native-merged-sparse-low-rank-v1",
        "adapter_sha256": adapter_sha,
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "chat_template": tokenizer.chat_template,
        "metadata": stable,
        "role": role,
    }
    if directory.exists():
        receipt_path = directory / "export_integrity.json"
        if not receipt_path.is_file():
            raise ValueError("Existing low-rank export lacks an integrity receipt")
        receipt = json.loads(receipt_path.read_text())
        actual = {p.name for p in directory.iterdir() if p.is_file() and p.name != "export_integrity.json"}
        native_hash = hashlib.sha256()
        check_stats = {"max_native_chunk_bytes": 0, "max_merge_slab_elements": 0, "chunks_written": 0}
        for item in entries:
            _hash_tensor_header(native_hash, item)
            for chunk in _native_chunks(item, state, chunk_bytes, check_stats):
                native_hash.update(memoryview(chunk))
        expected_identity = {**small_identity, "native_weights_sha256": native_hash.hexdigest()}
        if (
            receipt.get("identity") != expected_identity
            or actual != set(receipt.get("files", {}))
            or any(_file_sha(directory / name) != value for name, value in receipt.get("files", {}).items())
        ):
            raise ValueError("Existing low-rank export belongs to different weights or failed integrity")
        return receipt.get("merge", {})
    directory.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "chunk_bytes": chunk_bytes,
        "max_native_chunk_bytes": 0,
        "max_merge_slab_elements": 0,
        "chunks_written": 0,
        "cpu_merge": True,
        "full_model_copy": False,
        "gpu_delta_matrix": False,
        "soft_shard_bytes": shard_bytes,
    }
    groups = []
    current = []
    size = 0
    for entry in entries:
        if current and size + entry["bytes"] > shard_bytes:
            groups.append(current)
            current = []
            size = 0
        current.append(entry)
        size += entry["bytes"]
    if current:
        groups.append(current)
    with tempfile.TemporaryDirectory(prefix=".orrery-lowrank-export-", dir=directory.parent) as scratch:
        pending = Path(scratch) / "model"
        pending.mkdir()
        mapping = {}
        total = 0
        native_hash = hashlib.sha256()
        for number, group in enumerate(groups, 1):
            name = f"model-{number:05d}-of-{len(groups):05d}.safetensors"
            path = pending / name
            header = {"__metadata__": {"format": "pt"}}
            offset = 0
            for item in group:
                header[item["name"]] = {
                    "dtype": item["dtype_name"],
                    "shape": list(item["shape"]),
                    "data_offsets": [offset, offset + item["bytes"]],
                }
                offset += item["bytes"]
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            with path.open("xb") as stream:
                stream.write(struct.pack("<Q", len(encoded)))
                stream.write(encoded)
                for item in group:
                    _hash_tensor_header(native_hash, item)
                    for chunk in _native_chunks(item, state, chunk_bytes, stats):
                        stream.write(memoryview(chunk))
                        native_hash.update(memoryview(chunk))
                    mapping[item["name"]] = name
                stream.flush()
                os.fsync(stream.fileno())
            if path.stat().st_size != 8 + len(encoded) + offset:
                raise ValueError("Native shard length differs from its header")
            with safe_open(path, framework="pt", device="cpu") as reader:
                if set(reader.keys()) != {item["name"] for item in group}:
                    raise ValueError("Native shard key set differs")
            total += offset
        (pending / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": mapping}, indent=2) + "\n"
        )
        raw.config.save_pretrained(pending)
        if getattr(raw, "generation_config", None) is not None:
            raw.generation_config.save_pretrained(pending)
        tokenizer.save_pretrained(pending)
        copy_remote_code(pending)
        scrub_release_files(pending)
        persist_chat_serving_contract(pending, chat_template=getattr(tokenizer, "chat_template", None))
        problems = audit_release_json(pending)
        if problems:
            raise ValueError("; ".join(problems))
        document = {
            **metadata,
            "low_rank_export": {
                "role": role,
                "rank": tuning["rank"],
                "scale": 1.0,
                "adapter_sha256": adapter_sha,
                "native_merge": True,
                "engram_val_proj_trained": tuning["train_engram_val_proj"],
                **stats,
            },
        }
        (pending / "posttraining.json").write_text(json.dumps(document, indent=2) + "\n")
        (pending / "README.md").write_text(
            "# Orrery merged low-rank coding adaptation\n\nNative routed-expert weights; no adapter runtime dependency. Only routed down-projection factors, routers and the explicitly recorded optional Engram value projection trained. The lookup table and remaining base weights stayed frozen. Training and coverage evidence is in posttraining.json; coding quality needs independent evaluation.\n"
        )
        receipt = {
            "identity": {**small_identity, "native_weights_sha256": native_hash.hexdigest()},
            "merge": stats,
            "files": {p.name: _file_sha(p) for p in pending.iterdir() if p.is_file()},
        }
        (pending / "export_integrity.json").write_text(json.dumps(receipt, indent=2) + "\n")
        pending.rename(directory)
    return stats


def _verify_selected_merge(base, trained, weights, records, chunk_bytes):
    """Recompute selected native tensors from the immutable base and FP32 state."""
    from orrery.stream_grow_coder import _source_tensors

    checks = []
    with ExitStack() as stack:
        initial, _ = _source_tensors(Path(base).resolve(), stack)
        final, _ = _source_tensors(Path(trained).resolve(), stack)
        for record in records:
            if record["kind"] == "frozen":
                continue
            name = record["name"]
            passed = True
            exact = True
            largest = 0.0
            dtype = next(dtype for dtype, label in _DTYPES.items() if label == final[name][2])
            # GEMM tiling/thread differences can change a final BF16 rounding
            # decision. Frozen tensors remain bitwise comparisons; merged
            # factors have an explicitly reported native-precision tolerance.
            rtol = float(torch.finfo(dtype).eps) if dtype in (torch.bfloat16, torch.float16) else 1e-5
            atol = 1e-7
            for selection, _ in _slabs(initial[name][1], max(1, chunk_bytes // 16)):
                actual = final[name][0][selection]
                if record["kind"] == "expert_down":
                    prefix = name.removesuffix(".weight")
                    row, col = selection
                    a = weights[prefix + ".lora_A"][:, col].float()
                    b = weights[prefix + ".lora_B"][row].float()
                    if b.ndim == 1:
                        b = b.unsqueeze(0)
                    original = initial[name][0][selection].float()
                    expected = (original + (b @ a).reshape(original.shape)).to(dtype)
                    passed = passed and torch.allclose(actual, expected, atol=atol, rtol=rtol)
                else:
                    expected = weights[name][selection].to(dtype)
                    passed = passed and torch.equal(actual, expected)
                exact = exact and torch.equal(actual, expected)
                largest = max(largest, float((actual.float() - expected.float()).abs().max()))
            checks.append(
                {
                    "name": name,
                    "kind": record["kind"],
                    "passed": bool(passed),
                    "exact": bool(exact),
                    "max_abs_difference": largest,
                    "atol": atol if record["kind"] == "expert_down" else 0,
                    "rtol": rtol if record["kind"] == "expert_down" else 0,
                }
            )
    return {
        "checked": len(checks),
        "passed": all(row["passed"] for row in checks),
        "checks": checks,
        "scope": "Selected adapter state recomputed against base; routed GEMM comparison uses reported native-precision tolerance, routers/value projection exact.",
    }


def verify_lowrank_updates(base, trained, *, adapter_state=None, chunk_bytes=8 * 1024**2):
    """Verify every merged routed output/router and exact frozen native tensors."""
    from orrery.verify_coder_growth import verify_updates

    base, trained = Path(base), Path(trained)
    integrity = _verify_export_integrity(trained)
    metadata = json.loads((trained / "posttraining.json").read_text())
    exported = metadata.get("low_rank_export", {})
    if exported.get("native_merge") is not True:
        raise ValueError("Expected a native merged low-rank export")
    report = verify_updates(base, trained, chunk_bytes=chunk_bytes)
    report["export_integrity"] = integrity
    if exported.get("engram_val_proj_trained"):
        matches = [row for row in report["tensors"] if row["name"] == "model.engram.val_proj.weight"]
        if len(matches) != 1:
            raise ValueError("Expected the declared Engram value projection")
        row = matches[0]
        row["kind"] = "engram_val_proj"
        row["passed"] = not row.get("error") and row["finite"] is True and row["changed"] is True
        report["expected_trainable_tensors"] += 1
    report["check"] = "native-merged-sparse-low-rank-updates"
    role_kinds = ("expert_down", "router", "engram_val_proj")
    if any(row["kind"] == "router_bias" for row in report["tensors"]):
        role_kinds = (*role_kinds, "router_bias")
    report["changed_roles"] = {
        kind: {
            "expected": sum(row["kind"] == kind for row in report["tensors"]),
            "changed": sum(row["kind"] == kind and row["changed"] is True for row in report["tensors"]),
            "verified": sum(row["kind"] == kind and row["passed"] for row in report["tensors"]),
        }
        for kind in role_kinds
    }
    report["trainable_changed"] = sum(row["passed"] for row in report["tensors"] if row["kind"] != "frozen")
    report["frozen_equal"] = sum(row["passed"] for row in report["tensors"] if row["kind"] == "frozen")
    report["passed"] = (
        not any(
            report[key]
            for key in (
                "missing_grown",
                "missing_trained",
                "extra_grown",
                "extra_trained",
                "config_differences",
            )
        )
        and report["architecture_shapes_equal"]
        and report["coverage_passed"]
        and all(row["passed"] for row in report["tensors"])
    )
    if adapter_state is not None:
        state_path = Path(adapter_state)
        saved = load_state_file(state_path, map_location="cpu", mmap=True)
        config = saved.get("run_config", {})
        if saved.get("model_state_kind") != "sparse-low-rank" or config.get(
            "base_model"
        ) != lowrank_base_identity(base):
            raise ValueError("Adapter state mode or exact base identity differs")
        weights = saved["model"]
        if exported.get("role") == "best":
            reference = saved.get("best_reference", {})
            name = reference.get("file")
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or _file_sha(state_path.parent / name) != reference.get("sha256")
            ):
                raise ValueError("Selected best adapter blob is missing or changed")
            weights = load_state_file(state_path.parent / name, map_location="cpu", mmap=True)
        rank = config.get("low_rank_rank")
        expected = {}
        expected_grad_keys: set[str] = set()
        if rank != exported.get("rank") or bool(config.get("low_rank_engram_val_proj")) != bool(
            exported.get("engram_val_proj_trained")
        ):
            raise ValueError("Exported adapter rank or Engram scope differs from its checkpoint")
        for row in report["tensors"]:
            if row["kind"] == "expert_down":
                out_features, in_features = row["grown_shape"]
                prefix = row["name"].removesuffix(".weight")
                expected[prefix + ".lora_A"] = (rank, in_features)
                expected[prefix + ".lora_B"] = (out_features, rank)
                expected_grad_keys.add(prefix + ".lora_A")
                expected_grad_keys.add(prefix + ".lora_B")
            elif row["kind"] in ("router", "engram_val_proj"):
                expected[row["name"]] = tuple(row["grown_shape"])
                expected_grad_keys.add(row["name"])
            elif row["kind"] == "router_bias":
                expected[row["name"]] = tuple(row["grown_shape"])
        valid = set(weights) == set(expected) and all(
            isinstance(value, torch.Tensor)
            and value.dtype == torch.float32
            and tuple(value.shape) == expected[name]
            and torch.isfinite(value).all().item()
            for name, value in weights.items()
        )
        coverage = saved.get("sparse_gradient_steps", {})
        covered = all(coverage.get(name, 0) > 0 for name in expected_grad_keys)
        fingerprint = valid and parameter_fingerprint(weights) == exported.get("adapter_sha256")
        report["adapter_checkpoint"] = {
            "tensor_count": len(weights),
            "expected_tensors": len(expected),
            "fp32_shapes_and_roles_valid": valid,
            "run_gradient_coverage_complete": covered,
            "selected_adapter_fingerprint_matches_export": fingerprint,
        }
        report["passed"] = report["passed"] and valid and covered and fingerprint
        if valid and fingerprint:
            merge = _verify_selected_merge(base, trained, weights, report["tensors"], chunk_bytes)
            report["adapter_merge_comparison"] = merge
            report["passed"] = report["passed"] and merge["passed"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--base", type=Path, required=True)
    verify.add_argument("--trained", type=Path, required=True)
    verify.add_argument("--adapter-state", type=Path)
    verify.add_argument("--out", type=Path, required=True)
    verify.add_argument("--chunk-mib", type=int, default=8)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("Choose a new verification receipt")
    report = verify_lowrank_updates(
        args.base, args.trained, adapter_state=args.adapter_state, chunk_bytes=args.chunk_mib * 1024**2
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "trainable_changed": report["trainable_changed"],
                "changed_roles": report["changed_roles"],
                "frozen_equal": report["frozen_equal"],
                "receipt": str(args.out),
            }
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
