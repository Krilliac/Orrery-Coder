"""Fixed-seed CPU fp32 forward/backward cases and their bitwise hashes (``golden_forward_hashes.json``).

The fixture was produced from the code before the pipeline seams (817982e) and pins that ``forward`` stays bitwise the
same: loss and every parameter gradient are hashed (sha256 over the raw fp32 bytes). Hashes depend on the CPU kernels,
so they are only comparable on the torch version recorded in the fixture (the test skips otherwise); they are computed
single-threaded with "highest" fp32 matmul precision.

Regenerate (only when a change of forward's numerics is intended) from the tree whose numbers are wanted:
    git archive <rev> | tar -x -C <dir>
    python orrery/tests/golden_forward_cases.py <dir> orrery/tests/golden_forward_hashes.json
The script imports ``orrery`` from ``<dir>``; this file only uses the public config / model / forward API.
"""
from __future__ import annotations

import hashlib
import json
import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch

BOS = 1
IDS = torch.tensor(
    [[BOS, 5, 6, 7, 8, BOS, 9, 10, 11, 12, 13, BOS, 3, 4, 20, 21, 22, 23, 24, 25],
     [BOS, 30, 31, 32, BOS, 33, 34, 35, 36, 37, 38, 39, 40, BOS, 41, 42, 43, 44, 45, 46]]
)


def _base(**kw) -> dict[str, Any]:
    base = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_prelude_layers=0, num_trunk_layers=4,
        num_coda_layers=0, num_recursions=1, max_recursions=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, trunk_layer_types=["gqa"] * 4, use_loop_cond=False, logit_softcap=0.0,
        max_position_embeddings=64, bos_token_id=BOS, tie_word_embeddings=True,
    )
    base.update(kw)
    return base


# name -> (config kwargs, model attributes to set, model kwargs)
CASES: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {
    "c1": (_base(intra_doc_mask=True, attn_value_residual=True), {}, {}),
    "c1_ckpt_z_mtp": (_base(intra_doc_mask=True, attn_value_residual=True, mtp_steps=1),
                      {"z_loss_coef": 1e-3, "model.gradient_checkpointing": True}, {}),
    "moe": (_base(num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.01, attn_value_residual=True), {}, {}),
    "recursion2": (_base(num_recursions=2, num_prelude_layers=1, num_coda_layers=1, prelude_layer_types=["gqa"],
                         coda_layer_types=["gqa"], use_loop_cond=True, loop_lora_rank=4, use_prelude_injection=True,
                         use_mor_gating=True, use_value_residual=True), {}, {}),
    "pkm": (_base(use_pkm_memory=True, pkm_subkeys=16, pkm_top_k=4, pkm_dim=32), {}, {}),
    "adaptive_loop": (_base(use_adaptive_loop=True, adaptive_loop_range=(1, 3), adaptive_max_passes=2,
                            adaptive_msg_rank=16, adaptive_threshold=0.0), {}, {}),
}


@contextmanager
def deterministic_cpu() -> Iterator[None]:
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)


def _sha(t: torch.Tensor) -> str:
    t = t.detach()
    if t.is_sparse:  # e.g. a sparse embedding-table gradient: hash its dense value (index order free)
        t = t.coalesce().to_dense()
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def run_case(name: str, config_cls: Callable[..., Any], model_cls: Callable[..., Any]) -> dict[str, Any]:
    cfg_kw, attrs, call_kw = CASES[name]
    torch.manual_seed(0)
    model = model_cls(config_cls(**cfg_kw)).train()
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():  # off the default init, so every parameter (gates, lambdas) is in play
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=gen) * 0.05)
    for key, value in attrs.items():
        obj = model
        *path, last = key.split(".")
        for part in path:
            obj = getattr(obj, part)
        setattr(obj, last, value)
    torch.manual_seed(2)
    out = model(input_ids=IDS, labels=IDS, **call_kw)
    out.loss.backward()
    grads = {n: _sha(p.grad) for n, p in sorted(model.named_parameters()) if p.grad is not None}
    return {"loss": float(out.loss.detach()), "loss_sha256": _sha(out.loss), "grad_sha256": grads}


def main(argv: list[str]) -> int:
    root, out_path = argv[1], argv[2]
    sys.path.insert(0, root)
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    with deterministic_cpu():
        cases = {name: run_case(name, OrreryConfig, OrreryForCausalLM) for name in CASES}
    payload = {"torch_version": torch.__version__, "source": argv[3] if len(argv) > 3 else root, "cases": cases}
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
