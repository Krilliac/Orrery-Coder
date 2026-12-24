"""Select and checkpoint routed expert output projections and their routers."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

from orrery.checkpointing import clean_state_dict
from orrery.modeling_orrery import FlexOlmoMoEFFN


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
    output_count = router_count = 0
    for module in modules:
        module._active_branch_expert = None
        module._force_active_branch_weight = None
        module.router.requires_grad_(True)
        router_count += sum(param.numel() for param in module.router.parameters())
        for expert in module.experts:
            expert.down_proj.requires_grad_(True)
            output_count += sum(param.numel() for param in expert.down_proj.parameters())
    if model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
        model.config.engram_device = "cpu"
    total = sum(param.numel() for param in model.parameters())
    return {"expert_outputs": output_count, "routers": router_count,
            "trainable": output_count + router_count, "frozen": total - output_count - router_count,
            "total": total, "routed_blocks": len(modules)}


def sparse_parameter_state(model) -> dict[str, torch.Tensor]:
    """Keep native names and copy only the parameters this mode can update."""
    selected = {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}
    if not selected:
        raise ValueError("Sparse tuning has no trainable parameters")
    return clean_state_dict(selected)


def load_sparse_parameter_state(model, state) -> None:
    parameters = clean_state_dict({name: param for name, param in model.named_parameters() if param.requires_grad})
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
    return all(torch.isfinite(param.detach()).all().item() for param in model.parameters() if param.requires_grad)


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
