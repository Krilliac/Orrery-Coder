"""Select and checkpoint routed expert output projections and their routers."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

from orrery.checkpointing import clean_state_dict
from orrery.modeling_orrery import FlexOlmoMoEFFN

__all__ = [
    "base_model_identity",
    "configure_cplm_head",
    "configure_routers_only",
    "configure_shared_expert",
    "configure_solo_safe_c3",
    "configure_sparse_expert_outputs",
    "load_sparse_parameter_state",
    "promote_trainable_to_fp32",
    "restore_param_dtypes",
    "sparse_gradient_names",
    "sparse_parameter_state",
    "sparse_parameters_finite",
]


def configure_cplm_head(model) -> dict[str, int]:
    """Freeze 100% of base embeddings, attention, routers and experts; train only ``model.cplm_head``."""
    cplm = getattr(model, "cplm_head", None)
    if cplm is None:
        raise ValueError("--tune cplm-head requires a model with use_cplm_head=True (model.cplm_head)")
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, FlexOlmoMoEFFN) and module.num_experts > 1:
            module._active_branch_expert = None
            module._force_active_branch_weight = None
            module.reset_expert_load_stats_()
    cplm.requires_grad_(True)
    if getattr(model, "model", None) is not None and model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
        model.config.engram_device = "cpu"
    total = sum(param.numel() for param in model.parameters())
    cplm_count = sum(param.numel() for param in cplm.parameters() if param.requires_grad)
    return {
        "cplm_head": cplm_count,
        "trainable": cplm_count,
        "frozen": total - cplm_count,
        "total": total,
        "routers": 0,
        "expert_outputs": 0,
        "routed_blocks": sum(1 for m in model.modules() if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1),
    }


def configure_routers_only(model) -> dict[str, int]:
    """Freeze all base and expert weights; train only MoE routers (and hero_alpha if present)."""
    if int(getattr(model.config, "num_experts", 1) or 1) <= 1:
        raise ValueError("--tune routers-only requires a model with routed experts (num_experts > 1)")
    modules = [
        module
        for module in model.modules()
        if isinstance(module, FlexOlmoMoEFFN) and module.num_experts > 1
    ]
    if not modules:
        raise ValueError("--tune routers-only requires at least one routed MoE block")
    if any(
        not math.isfinite(module.router_aux_loss_coef) or module.router_aux_loss_coef < 0
        for module in modules
    ):
        raise ValueError("router_aux_loss_coef must be finite and non-negative")
    model.requires_grad_(False)
    router_count = hero_alpha_count = 0
    for module in modules:
        module._active_branch_expert = None
        module._force_active_branch_weight = None
        module.reset_expert_load_stats_()
        router_dev = module.router.weight.device
        if router_dev.type != "meta":
            for expert in module.experts:
                first_p = next(expert.parameters(), None)
                if first_p is not None and first_p.device != router_dev:
                    expert.to(device=router_dev)
        module.router.requires_grad_(True)
        router_count += sum(param.numel() for param in module.router.parameters())
        hero_alpha = getattr(module, "hero_alpha", None)
        if hero_alpha is not None:
            hero_alpha.requires_grad = True
            hero_alpha_count += hero_alpha.numel()
    if getattr(model, "model", None) is not None and model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
        model.config.engram_device = "cpu"
    total = sum(param.numel() for param in model.parameters())
    trainable_count = router_count + hero_alpha_count
    return {
        "trainable": trainable_count,
        "frozen": total - trainable_count,
        "total": total,
        "routers": router_count,
        "hero_alpha": hero_alpha_count,
        "expert_outputs": 0,
        "routed_blocks": len(modules),
    }


def configure_sparse_expert_outputs(model) -> dict[str, int]:
    """Freeze the base and train every routed output projection plus its router."""
    if model.config.num_experts <= 1:
        raise ValueError("--tune sparse-expert-outputs requires a model with routed experts")
    modules = [module for module in model.modules() if isinstance(module, FlexOlmoMoEFFN)]
    if not modules or any(module.num_experts <= 1 for module in modules):
        raise ValueError("Every feed-forward block must contain routed experts")
    use_alf = bool(getattr(model.config, "use_aux_loss_free_router", False))
    if not use_alf and any(
        not math.isfinite(module.router_aux_loss_coef) or module.router_aux_loss_coef <= 0 for module in modules
    ):
        raise ValueError(
            "Sparse router tuning requires a positive finite router auxiliary loss coefficient "
            "(or use_aux_loss_free_router=True)"
        )
    if use_alf and any(
        not math.isfinite(module.router_aux_loss_coef) or module.router_aux_loss_coef < 0 for module in modules
    ):
        raise ValueError("router_aux_loss_coef must be finite and non-negative")
    model.requires_grad_(False)
    output_count = router_count = hero_alpha_count = 0
    for module in modules:
        module._active_branch_expert = None
        module._force_active_branch_weight = None
        module.reset_expert_load_stats_()
        module.router.requires_grad_(True)
        router_count += sum(param.numel() for param in module.router.parameters())
        hero_alpha = getattr(module, "hero_alpha", None)
        if hero_alpha is not None:
            hero_alpha.requires_grad = True
            hero_alpha_count += hero_alpha.numel()
        for expert in module.experts:
            expert.down_proj.requires_grad_(True)
            output_count += sum(param.numel() for param in expert.down_proj.parameters())
    if model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
        model.config.engram_device = "cpu"
    cplm_count = 0
    if getattr(model, "cplm_head", None) is not None:
        model.cplm_head.requires_grad_(True)
        cplm_count = sum(param.numel() for param in model.cplm_head.parameters())
    total = sum(param.numel() for param in model.parameters())
    trainable_count = output_count + router_count + hero_alpha_count + cplm_count
    counts = {
        "expert_outputs": output_count,
        "routers": router_count,
        "trainable": trainable_count,
        "frozen": total - trainable_count,
        "total": total,
        "routed_blocks": len(modules),
    }
    if hero_alpha_count > 0:
        counts["hero_alpha"] = hero_alpha_count
    if cplm_count > 0:
        counts["cplm_head"] = cplm_count
    return counts


def configure_shared_expert(model, *, outputs_only: bool = False) -> dict[str, int]:
    """Freeze routed experts, routers and attention; train only the MoE shared_expert (SEAL / Shared Expert Tuning)."""
    flag = "--tune shared-expert-outputs" if outputs_only else "--tune shared-expert"
    if model.config.num_experts <= 1:
        raise ValueError(f"{flag} requires a model with routed experts")
    modules = [module for module in model.modules() if isinstance(module, FlexOlmoMoEFFN)]
    if not modules or any(module.num_experts <= 1 for module in modules):
        raise ValueError("Every feed-forward block must contain routed experts")
    if any(getattr(module, "shared_expert", None) is None for module in modules):
        raise ValueError(f"{flag} requires a shared_expert on every MoE block")
    model.requires_grad_(False)
    shared_count = 0
    for module in modules:
        module._active_branch_expert = None
        module._force_active_branch_weight = None
        module.reset_expert_load_stats_()
        target = module.shared_expert.down_proj if outputs_only else module.shared_expert
        target.requires_grad_(True)
        shared_count += sum(param.numel() for param in target.parameters())
    if model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
        model.config.engram_device = "cpu"
    total = sum(param.numel() for param in model.parameters())
    return {
        "shared_expert": shared_count,
        "outputs_only": int(outputs_only),
        "trainable": shared_count,
        "frozen": total - shared_count,
        "total": total,
        "routed_blocks": len(modules),
    }


def configure_solo_safe_c3(model) -> dict[str, int]:
    """Freeze backbone, experts, shared_expert, and domain_posterior_proj; train only C3 ordinary-dispatch params.

    Trainable parameters: ``router``, ``router_domain_bias``, ``router_logit_bias``, ``router_log_temp``,
    ``ordinary_adapter_v``, and ``ordinary_adapter_u`` (promoted to FP32).
    """
    if int(getattr(model.config, "num_experts", 1) or 1) <= 1:
        raise ValueError("--tune solo-safe-c3 requires a model with routed experts (num_experts > 1)")
    modules = [
        module
        for module in model.modules()
        if isinstance(module, FlexOlmoMoEFFN) and module.num_experts > 1
    ]
    if not modules:
        raise ValueError("--tune solo-safe-c3 requires at least one routed MoE block")
    has_c3 = any(
        getattr(m, "router_domain_bias", None) is not None
        or getattr(m, "ordinary_adapter_v", None) is not None
        for m in modules
    )
    if not has_c3:
        raise ValueError(
            "--tune solo-safe-c3 requires moe_use_domain_posterior_router=True or "
            "moe_ordinary_shared_adapter_rank > 0 on the model"
        )
    model.requires_grad_(False)
    router_count = posterior_count = adapter_count = 0
    for module in modules:
        module._active_branch_expert = None
        module._force_active_branch_weight = None
        module.reset_expert_load_stats_()
        router_dev = module.router.weight.device
        if router_dev.type != "meta":
            for expert in module.experts:
                first_p = next(expert.parameters(), None)
                if first_p is not None and first_p.device != router_dev:
                    expert.to(device=router_dev)
        module.router.requires_grad_(True)
        if module.router.weight.dtype != torch.float32 and module.router.weight.device.type != "meta":
            module.router.weight.data = module.router.weight.data.to(dtype=torch.float32)
        router_count += sum(param.numel() for param in module.router.parameters())

        # Domain predictor stays frozen by design; only bias/temperature calibration heads train.
        dom_proj = getattr(module, "domain_posterior_proj", None)
        if dom_proj is not None:
            dom_proj.requires_grad_(False)
            if dom_proj.weight.device.type != "meta":
                dom_proj.float()
        for attr in ("router_domain_bias", "router_logit_bias", "router_log_temp"):
            obj = getattr(module, attr, None)
            if obj is None:
                continue
            if isinstance(obj, torch.nn.Parameter):
                if obj.dtype != torch.float32 and obj.device.type != "meta":
                    obj.data = obj.data.to(dtype=torch.float32)
                obj.requires_grad_(True)
                obj._no_weight_decay = True
                posterior_count += obj.numel()
            else:
                if obj.weight.device.type != "meta":
                    obj.float()
                obj.requires_grad_(True)
                for p in obj.parameters():
                    p._no_weight_decay = True
                    posterior_count += p.numel()
        for attr in ("ordinary_adapter_v", "ordinary_adapter_u"):
            obj = getattr(module, attr, None)
            if obj is None:
                continue
            if obj.weight.device.type != "meta":
                obj.float()
            obj.requires_grad_(True)
            for p in obj.parameters():
                adapter_count += p.numel()
    if getattr(model, "model", None) is not None and model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
        model.config.engram_device = "cpu"
    total = sum(param.numel() for param in model.parameters())
    trainable_count = router_count + posterior_count + adapter_count
    return {
        "trainable": trainable_count,
        "frozen": total - trainable_count,
        "total": total,
        "routers": router_count,
        "posterior_router": posterior_count,
        "ordinary_adapter": adapter_count,
        "expert_outputs": 0,
        "routed_blocks": len(modules),
    }


def promote_trainable_to_fp32(model) -> dict[str, torch.dtype]:
    """Cast requires_grad parameters to FP32 (preventing BF16 RTN update erasure) and return original dtypes."""
    original: dict[str, torch.dtype] = {}
    for name, param in clean_state_dict(dict(model.named_parameters())).items():
        if param.requires_grad:
            original[name] = param.dtype
            if param.dtype != torch.float32:
                param.data = param.data.to(dtype=torch.float32)
    return original


def restore_param_dtypes(model, original_dtypes: dict[str, torch.dtype]) -> None:
    """Restore parameters previously promoted to FP32 back to their checkpoint dtypes."""
    if not original_dtypes:
        return
    named = clean_state_dict(dict(model.named_parameters()))
    missing = [name for name in original_dtypes if name not in named]
    if missing:
        raise KeyError(f"restore_param_dtypes: parameter(s) not found on model: {missing[:5]}")
    with torch.no_grad():
        for name, dtype in original_dtypes.items():
            param = named[name]
            if param.dtype != dtype:
                param.data = param.data.to(dtype=dtype)


def _sparse_trainable_buffers(model) -> dict[str, torch.Tensor]:
    """Return trainable-router aux-loss-free bias (and PI integral) buffers keyed by native name."""
    active_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, FlexOlmoMoEFFN) and module.num_experts > 1 and module.exp_probs_b is not None:
            hero_alpha = getattr(module, "hero_alpha", None)
            if module.router.weight.requires_grad or (hero_alpha is not None and hero_alpha.requires_grad):
                active_ids.add(id(module.exp_probs_b))
                if getattr(module, "router_bias_mode", "sign") == "pi":
                    active_ids.add(id(module._expert_load_integral))
    if getattr(model, "cplm_head", None) is not None and getattr(model.cplm_head, "use_pmi_prior", False):
        if any(p.requires_grad for p in model.cplm_head.parameters()):
            active_ids.add(id(model.cplm_head.unigram_log_prior))
    if not active_ids:
        return {}
    return clean_state_dict({name: buf for name, buf in model.named_buffers() if id(buf) in active_ids})


def sparse_parameter_state(model) -> dict[str, torch.Tensor]:
    """Keep native names and copy only the parameters (and trainable-router exp_probs_b buffers) this mode can update."""
    selected = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}
    if not selected:
        raise ValueError("Sparse tuning has no trainable parameters")
    out = clean_state_dict(selected)
    for name, buf in _sparse_trainable_buffers(model).items():
        out[name] = buf.detach().cpu().clone()
    return out


def load_sparse_parameter_state(model, state) -> None:
    parameters = clean_state_dict({name: param for name, param in model.named_parameters() if param.requires_grad})
    parameters.update(_sparse_trainable_buffers(model))
    if state.keys() != parameters.keys():
        raise ValueError("Sparse state parameter names differ from the selected tuning mode")
    for name, value in state.items():
        target = parameters[name]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"Sparse state tensor differs in shape or dtype: {name}")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Sparse state contains nonfinite values: {name}")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)


def sparse_parameters_finite(model) -> bool:
    params_ok = all(torch.isfinite(param.detach()).all().item() for param in model.parameters() if param.requires_grad)
    bufs_ok = all(torch.isfinite(buf.detach()).all().item() for buf in _sparse_trainable_buffers(model).values())
    return params_ok and bufs_ok


def sparse_gradient_names(model) -> set[str]:
    """Observe dispatch coverage without copying gradient values to the host."""
    return set(clean_state_dict({name: param for name, param in model.named_parameters()
                                if param.requires_grad and param.grad is not None}))


def base_model_identity(directory: Path) -> dict:
    """Bind small adapter checkpoints to the exact local immutable base files."""
    directory = directory.resolve(strict=True)
    files = [directory / "config.json", *sorted(directory.glob("*.safetensors"))]
    if len(files) < 2 or not files[0].is_file():
        raise ValueError("Sparse tuning requires a local safetensors base with config.json")
    hashes = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    return {"path": str(directory), "sha256": hashes}
