"""Split-join ladder experiment: train two halves of a model independently, stitch them, finetune briefly, and compare
with normal end-to-end training (BASE) at equal tokens (SPLIT-EQ) and at equal wall-clock (SPLIT-WALL).

Arms (all on the C1 recipe of ``rungs_lane_split_join.json``; same data, tokenizer, seq 2048, tokens/step, seeds):

* ``SJ_base``: the full L-layer model, N steps. An ordinary ladder rung.
* ``SJ_split_eq``: bottom model (embedding + layers [0, L/2) + final norm + its own tied head) and top model (own
  embedding + layers [L/2, L) + final norm + own tied head) are each trained N steps as ordinary LMs with NO link between
  them, then joined and finetuned together for ``finetune_frac * N`` steps (default 0.1).
* ``SJ_split_wall``: equal wall-clock to BASE on main + Node1. The bottom trains on main for the steps that fit in
  BASE's wall time minus the finetune time; the top trains on "Node1" for ``top_ratio`` (0.3) times the bottom's steps.
  Everything runs on one GPU; Node1's slowness is simulated through the step count only.

Reuse, not a fork: every stage is one ``run_ladder.execute_run`` (so the training loop, the schedule, the evals and the
receipt are the ladder's own). The only thing this module adds is the starting weights of the joined model, injected by
temporarily replacing ``orrery.modeling_orrery.OrreryForCausalLM`` (looked up by ``run_one`` at call time) with a subclass
that applies the join right after construction. That replacement is process-global and restored in a ``finally``; this
module is single-threaded.

Join decisions (documented in the receipts under ``split_join.join``):

(a) Tied head. C1 ties the head to the embedding (``tie_word_embeddings``), and an untied joined model would add
    vocab x hidden parameters and no longer be the C1 architecture. So the joined model keeps the tie and ties to the
    BOTTOM embedding (the one its first layers were trained on). The top's own embedding / head is discarded. Mismatch:
    the top layers were trained to emit hidden states that read out through the TOP embedding, so the joined head starts
    mismatched; the finetune has to repair it. Two independently trained halves also have unrelated residual bases at the
    seam, so a large initial loss is expected: that is the thing under test.
(b) Value residual (``attn_value_residual``): the top model's layer 0 was its own "first" GQA layer (no ``value_lam``); in
    the joined model it is a "mix" layer and ``v_first`` comes from layer 0 of the bottom. The new ``value_lam`` of that
    seam layer starts at ``seam_lam`` (default 1.0: use its own values, exactly as the top model did). The other top layers
    keep their trained ``value_lam`` but now mix the bottom layer-0 values instead of the top's own first-layer values.
(c) Optional stitch adapter (flag ``--adapter``, default off): a bias-free linear layer, identity-initialised, applied to
    the residual stream entering the first top layer. It adds hidden^2 parameters, so it is a different architecture from
    C1 and gets its own arm ids (``*_adapter``). Its weight is a 2-D matrix, so it lands in the Muon group and receives
    Muon weight decay (``weight_decay``, 0.05 by default): the decay pulls it from the identity towards zero, a small
    bias against the adapter staying an identity unless the gradient asks otherwise.

Finetune schedule: the ladder's own WSD (5% warmup = ~8 steps at 153 steps, stable, 15% linear-to-zero decay) at the C1
peak LRs times ``join_lr_scale`` (default 1.0). The halves ended at LR 0 and the joined network starts at a seam that is
badly off, so a restart at the full C1 peak is the plain choice; ``--join-lr-scale`` is the knob if that diverges.
Finetune data order uses its own seed (``seed + JOIN_SEED_OFFSET``) so it does not replay the bottom's first batches.
``SJ_split_eq_lr0p3`` is ``SJ_split_eq`` with ``join_lr_scale`` 0.3 (fixed by the rung, see ``JOIN_LR_SCALE_OVERRIDE``); its
bottom and top stages are the SJ_split_eq ones (``STAGE_FAMILY``), so only its join stage trains.

Fairness framing (read before comparing arms). SPLIT-EQ trains two half-depth models for N steps each plus 0.1 N joint
steps: about 2.1x BASE's tokens and about 1.1x BASE's FLOPs (each half costs about half a full step in the layers; the
embedding / head matmul is paid twice). It is a concept test, not an equal-compute comparison. SPLIT-WALL is the equal
wall-clock arm on main + Node1 and sees about 1.55x N tokens in the bottom half alone (the half model's steps are faster,
so more of them fit in BASE's wall time). Every bottom / top stage whose token budget exceeds the train shards' token
count repeats data; ``data_repeat_warnings`` flags that in the log and in ``split_join.warnings`` instead of hiding it.

Equal wall-clock model (``wall_plan``), per seed: ``t_full`` = BASE steady seconds per step, ``t_half`` = the SPLIT-EQ
bottom's steady seconds per step (same GPU, same run), ``F = round(finetune_frac * N)``. Main has
``(N - F) * t_full`` seconds before the join, so ``bottom_steps = floor((N - F) * t_full / t_half)`` and
``top_steps = max(1, round(top_ratio * bottom_steps))`` (the Node1 stand-in). Modelled wall-clock is
``bottom_steps * t_half + F * t_full <= N * t_full``. Compile time and eval time are in neither side. The two-pass design
means SPLIT-EQ runs first (its bottom stage supplies ``t_half``); no separate calibration run is needed.

Receipts: the stage receipts go to ``<out>/stages/`` (not summarised). ``SJ_split_*`` receipts in ``<out>`` are copies of
the joint-finetune stage receipt with ``spec`` = the arm's rungs spec (BASE budget as ``tokens``, the comparison label) and
the matching ``spec_hash``, plus a ``split_join`` block with every stage. Standard fields only, so ``run_ladder
--summarize`` and ``decide`` compare them with ``SJ_base`` unchanged.

Usage::

    python split_join_exp.py --out-dir D:/OrreryRuns/splitjoin-2026-12-07 --data-dir <shards> --tokenizer-dir <tok> \\
        --heldout-lang-dir <shards> --device cuda:0
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from torch import nn  # noqa: E402

import run_ladder as L  # noqa: E402

FRAGMENT = HERE / "rungs_lane_split_join.json"
BASE_RUNG = "SJ_base"
EQ_RUNG = "SJ_split_eq"
WALL_RUNG = "SJ_split_wall"
LR03_RUNG = "SJ_split_eq_lr0p3"
ARMS = ("base", "eq", "wall", "eq_lr0p3")
# eq_lr0p3 shares SJ_split_eq's bottom and top stages (same stage rung ids, same stage specs) and fixes its own join LR scale.
STAGE_FAMILY = {LR03_RUNG: EQ_RUNG}
JOIN_LR_SCALE_OVERRIDE = {LR03_RUNG: 0.3}
TOP_SEED_OFFSET = 10_000  # the top half streams its own data order (a different machine would)
JOIN_SEED_OFFSET = 20_000  # the joint finetune does not replay the first batches the bottom saw
DEFAULT_FINETUNE_FRAC = 0.1
DEFAULT_TOP_RATIO = 0.3  # measured Node1 / main throughput is ~0.2-0.35
# value_lam is the only parameter a joined layer may lack in the checkpoint it is copied from (see decision (b))
_ALLOWED_MISSING = frozenset({"mixer.value_lam"})


# --------------------------------------------------------------------------------------------------------------
# step arithmetic (pure)
# --------------------------------------------------------------------------------------------------------------
def total_steps(tokens: int, tokens_per_step: int) -> int:
    """Same arithmetic as run_one: ``max(1, ceil(tokens / tokens_per_step))``."""
    return max(1, math.ceil(int(tokens) / int(tokens_per_step)))


def finetune_steps(n_steps: int, frac: float = DEFAULT_FINETUNE_FRAC) -> int:
    return max(1, round(float(frac) * int(n_steps)))


def wall_plan(
    n_steps: int, ft_steps: int, step_s_full: float, step_s_half: float, top_ratio: float = DEFAULT_TOP_RATIO
) -> dict[str, Any]:
    """Step counts of SPLIT-WALL (see the module docstring for the formula)."""
    if not (n_steps > ft_steps >= 1):
        raise ValueError(f"need n_steps > finetune_steps >= 1, got {n_steps}, {ft_steps}")
    if not (step_s_full > 0.0 and step_s_half > 0.0 and math.isfinite(step_s_full) and math.isfinite(step_s_half)):
        raise ValueError(f"step times must be positive and finite, got {step_s_full}, {step_s_half}")
    if not (0.0 < top_ratio):
        raise ValueError(f"top_ratio must be > 0, got {top_ratio}")
    main_budget_s = (n_steps - ft_steps) * step_s_full
    bottom = max(1, math.floor(main_budget_s / step_s_half))
    top = max(1, round(top_ratio * bottom))
    return {
        "n_steps": int(n_steps),
        "finetune_steps": int(ft_steps),
        "step_s_full": float(step_s_full),
        "step_s_half": float(step_s_half),
        "top_ratio": float(top_ratio),
        "main_budget_s": float(main_budget_s),
        "bottom_steps": int(bottom),
        "top_steps": int(top),
        "modelled_wall_s": float(bottom * step_s_half + ft_steps * step_s_full),
        "base_wall_s": float(n_steps * step_s_full),
    }


def step_seconds(rec: Mapping[str, Any]) -> float:
    """Steady-state seconds per optimizer step of a receipt (excludes warm-up/compile and eval)."""
    tr = rec["train"]
    if tr.get("steady_steps") and tr.get("steady_seconds"):
        return float(tr["steady_seconds"]) / int(tr["steady_steps"])
    return float(tr["train_seconds_total"]) / int(tr["steps"])  # runs too short to have a steady segment (CPU smoke)


# --------------------------------------------------------------------------------------------------------------
# layout, join
# --------------------------------------------------------------------------------------------------------------
def layout_from_config(cfg: Any) -> tuple[list[str], int]:
    """``(layer_types, n_bottom)`` of a plain trunk-only model; raises for layouts the join does not define."""
    if int(cfg.num_prelude_layers) != 0 or int(cfg.num_coda_layers) != 0 or list(cfg.prelude_layer_types) or list(cfg.coda_layer_types):
        raise ValueError("split-join needs a trunk-only model (no prelude / coda layers)")
    if int(cfg.num_recursions) != 1:
        raise ValueError("split-join needs num_recursions == 1")
    if not bool(cfg.tie_word_embeddings):
        raise ValueError("split-join keeps the C1 tied head: tie_word_embeddings must be True")
    types = [str(t) for t in cfg.trunk_layer_types]
    if len(types) < 2 or len(types) % 2:
        raise ValueError(f"split-join needs an even layer count >= 2, got {len(types)}")
    return types, len(types) // 2


def half_overrides(layer_types: Sequence[str], which: str) -> dict[str, Any]:
    """config_overrides (to merge into the spec's) that make the bottom or the top half model."""
    h = len(layer_types) // 2
    part = list(layer_types[:h]) if which == "bottom" else list(layer_types[h:])
    if which not in ("bottom", "top"):
        raise ValueError(which)
    return {"num_trunk_layers": len(part), "trunk_layer_types": part}


def load_half_state(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    """``model.safetensors`` of a stage checkpoint (``<stage>/ckpt/<rung>__s<seed>/final``) as a CPU state dict."""
    from safetensors.torch import load_file

    path = Path(ckpt_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"no stage weights at {path}")
    return load_file(str(path), device="cpu")


class SeamBlock(nn.Module):
    """A trunk block preceded by an identity-initialised bias-free linear layer (the optional stitch adapter).

    Owns ``seam`` (hidden x hidden, fp32) and holds the wrapped block as ``inner``. Exposes ``layer_type`` and ``mixer``
    so the trunk loop (value embeds, value residual) sees the wrapped block unchanged. Thread affinity: none.
    """

    def __init__(self, inner: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.inner = inner
        self.seam = nn.Linear(hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            self.seam.weight.copy_(torch.eye(hidden_size))

    @property
    def layer_type(self) -> str:
        return self.inner.layer_type

    @property
    def mixer(self) -> nn.Module:
        return self.inner.mixer

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        return self.inner(self.seam(hidden_states), *args, **kwargs)


def join_state(
    model: Any,
    bottom: Mapping[str, torch.Tensor],
    top: Mapping[str, torch.Tensor],
    *,
    n_bottom: int,
    seam_lam: float = 1.0,
    adapter: bool = False,
) -> dict[str, Any]:
    """Write the joined weights into ``model`` (a freshly built L-layer OrreryForCausalLM) in place.

    ``bottom`` / ``top`` are state dicts of the half models (``model.*`` keys; ``lm_head`` is ignored, it is tied).
    Copies: embedding <- bottom; trunk[i < n_bottom] <- bottom.trunk[i]; trunk[n_bottom + j] <- top.trunk[j]; final norm
    <- top. Every copy is an in-place ``copy_`` so the tie between embedding and head is preserved. Returns the report
    that goes into the receipt. Not thread-safe; mutates ``model``.
    """
    inner = model.model
    for attr in ("value_embeds", "unet_skip_gates", "smear", "embed_norm", "engram", "pkm", "adaptive_loop"):
        if getattr(inner, attr, None) is not None:
            raise ValueError(f"split-join does not define the join for models with {attr}")
    if getattr(model, "mtp_heads", None) is not None:
        raise ValueError("split-join does not define the join for models with MTP heads")
    if len(inner.trunk) != 2 * n_bottom:
        raise ValueError(f"joined model has {len(inner.trunk)} trunk layers, expected {2 * n_bottom}")
    if model.lm_head.weight is not inner.embed_tokens.weight:
        raise ValueError("the joined model's head is not tied to its embedding (C1 ties them)")

    def sub_state(src: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        return {k[len(prefix):]: v for k, v in src.items() if k.startswith(prefix)}

    seam_defaults: list[str] = []
    with torch.no_grad():
        inner.embed_tokens.weight.copy_(bottom["model.embed_tokens.weight"])
        for i, block in enumerate(inner.trunk):
            src, j = (bottom, i) if i < n_bottom else (top, i - n_bottom)
            res = block.load_state_dict(sub_state(src, f"model.trunk.{j}."), strict=False)
            if res.unexpected_keys or set(res.missing_keys) - _ALLOWED_MISSING:
                raise ValueError(f"trunk layer {i}: missing {res.missing_keys}, unexpected {res.unexpected_keys}")
            if res.missing_keys:  # the top's own first GQA layer had no value_lam; here it is a mix layer
                block.mixer.value_lam.fill_(float(seam_lam))
                seam_defaults.append(f"trunk.{i}.mixer.value_lam={float(seam_lam)}")
        inner.norm.weight.copy_(top["model.norm.weight"])
    if adapter:
        inner.trunk[n_bottom] = SeamBlock(inner.trunk[n_bottom], int(model.config.hidden_size))
    return {
        "n_layers": len(inner.trunk),
        "n_bottom": int(n_bottom),
        "embedding_from": "bottom",
        "head": "tied to the bottom embedding (C1 tie kept; the top's own embedding / head is discarded)",
        "final_norm_from": "top",
        "v_first": "layer 0 of the bottom model (the top's own first GQA layer becomes a mix layer)",
        "seam_value_lam_defaults": seam_defaults,
        "seam_lam": float(seam_lam),
        "adapter": bool(adapter),
    }


@contextlib.contextmanager
def patched_model_init(post_init: Callable[[Any], None] | None) -> Iterator[None]:
    """For the duration of the block, ``OrreryForCausalLM(cfg)`` as run_one builds it also runs ``post_init(model)``.

    ``run_one`` does ``from orrery.modeling_orrery import OrreryForCausalLM`` at call time, so swapping the module attribute
    is enough. The model is still on the CPU at that point (run_one moves it afterwards) and the optimizer is built after
    it, so the loaded weights and the adapter parameters are what the optimizer sees. Restored in ``finally``.
    """
    if post_init is None:
        yield
        return
    import orrery.modeling_orrery as M

    original = M.OrreryForCausalLM

    class _Joined(original):  # type: ignore[valid-type, misc]
        def __init__(self, config: Any) -> None:
            original.__init__(self, config)
            post_init(self)

    _Joined.__name__ = _Joined.__qualname__ = original.__name__
    M.OrreryForCausalLM = _Joined
    try:
        yield
    finally:
        M.OrreryForCausalLM = original


def eval_joined_step0(model: Any, spec: Mapping[str, Any], ctx: Any, device: Any) -> dict[str, Any]:
    """Full eval (val shard, held-out sets, per-language held-out when the spec has it) of the joined model BEFORE any
    finetune step. Same functions and sizes as the final eval of a run, so the numbers are comparable with ``final``.

    ``model`` is the freshly joined model, still on the CPU (see ``patched_model_init``); it is moved to ``device`` for the
    eval and back (parameters keep their identity, so the embedding / head tie survives), and left in train mode.

    The ladder applies the spec's attention / deltanet / intra-doc backends only after construction, i.e. after this
    hook. The shared defaults set ``attn_backend: "cudnn"``, so the step-0 eval applies the same three backends itself;
    otherwise step 0 and the final eval would be scored under different attention kernels. The ladder re-applies them
    afterwards (idempotent). The CPU and CUDA RNG states are saved and restored around the eval, so a backend self-check
    drawing random tensors cannot shift the finetune's RNG stream. Not thread-safe.
    """
    import orrery.modeling_orrery as M  # the same functions run_one applies after construction

    seq_len = int(spec["seq_len"])
    cpu_rng = torch.get_rng_state()
    on_cuda = torch.device(device).type == "cuda"
    cuda_rng = torch.cuda.get_rng_state_all() if on_cuda and torch.cuda.is_available() else None
    model.to(device)
    model.eval()
    try:
        M.set_attention_backend(model, spec["attn_backend"])
        M.set_deltanet_backend(model, spec["deltanet_backend"])
        M.configure_intra_doc_backend(
            model, spec["intra_doc_backend"], device, check_shape=(int(spec["batch_size"]), seq_len)
        )
        model.eval()
        with L.eager_blocks(model), torch.no_grad():
            val = L.eval_val_shard(
                model, ctx, seq_len=seq_len, batch_size=L.EVAL_BATCH_SIZE, min_tokens=int(spec["val_tokens"]),
                device=device, want_unigram=False,
            )
            ho = L.eval_heldout(model, ctx, seq_len=seq_len, device=device, names=list(ctx.heldout), max_docs=None)
            lang = None
            if spec.get("heldout_lang_dir") is not None:
                lang = L.eval_lang_heldout(
                    model, ctx, lang_dir=L.resolve_lang_dir(spec["heldout_lang_dir"]), seq_len=seq_len,
                    tokens_per_lang=int(spec["heldout_lang_tokens"]), device=device,
                )
    finally:
        model.to("cpu")
        model.train()
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    primary = ctx.heldout_primary
    return {
        "step": 0,
        "val_bpb": float(val["val_bpb"]),
        "heldout_primary_name": primary,
        "heldout_primary_bpb": float(ho[primary]["bpb"]) if primary else None,
        "lang_macro_bpb": float(lang["macro_bpb"]) if lang is not None else None,
    }


def train_token_count(ctx: Any) -> int | None:
    """Tokens in the train shards according to the manifest (``None`` when a shard record has no ``num_tokens``)."""
    from orrery.data_pipeline import manifest_train_shards

    infos = manifest_train_shards(ctx.manifest)
    if not infos or any("num_tokens" not in i for i in infos):
        return None
    return sum(int(i["num_tokens"]) for i in infos)


def data_repeat_warnings(stage_tokens: Mapping[str, int], shard_tokens: int | None) -> list[str]:
    """One message per stage whose token budget exceeds the train shards' token count (it will see data more than once)."""
    if shard_tokens is None:
        return []
    return [
        f"{name}: {int(tok):,} tokens exceed the {int(shard_tokens):,} train-shard tokens ({tok / shard_tokens:.2f} epochs): data repeats"
        for name, tok in stage_tokens.items()
        if int(tok) > int(shard_tokens)
    ]


# --------------------------------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------------------------------
class StageFailed(RuntimeError):
    pass


def _stage_meta(description: str, cli_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "kind": "quality", "export_cost": False, "compare_to": None, "description": description,
        "cli_overrides": dict(cli_overrides or {}),
    }


def stage_spec(base: Mapping[str, Any], rung: str, seed: int, steps: int, **changes: Any) -> dict[str, Any]:
    """``base`` with a new rung id / seed and ``steps`` optimizer steps (tokens = steps * tokens_per_step, exactly)."""
    spec = copy.deepcopy(dict(base))
    tps = int(spec["seq_len"]) * int(spec["batch_size"]) * int(spec["grad_accum"])
    spec.update(rung=rung, seed=int(seed), tokens=int(steps) * tps)
    for key, val in changes.items():
        spec[key] = val
    L.validate_spec(spec)
    return spec


def run_stage(
    spec: dict[str, Any],
    ctx: Any,
    device: Any,
    stage_dir: Path,
    *,
    meta: Mapping[str, Any],
    force: bool = False,
    upstream_fresh: bool = False,
    rerun_stale: bool = False,
    post_init: Callable[[Any], None] | None = None,
    extra: Mapping[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], bool]:
    """Run (or reuse) one stage through ``run_ladder.execute_run``; returns ``(receipt, ran_now)``.

    A MEASURED receipt with the current spec hash is reused unless ``force`` or ``upstream_fresh`` (an upstream stage ran
    in this invocation, so weights that feed this stage changed and the spec hash cannot see it). A MEASURED receipt for a
    different spec is STALE and raises, like the ladder, unless ``rerun_stale`` (the join stage: its spec carries the join
    identity, so a changed seam_lam / adapter / join_lr_scale / upstream weights means "run it again", and it overwrites the
    old receipt). ``extra`` is stored under ``split_join_stage`` in the receipt after the run; it may be a dict that
    ``post_init`` fills in while the model is built.
    """
    path = L.receipt_path(stage_dir, spec["rung"], spec["seed"])
    state = L.receipt_state(path, L.spec_hash(spec, ctx.fingerprint, device.type))
    if state == "STALE" and rerun_stale:
        log(f"[{spec['rung']} s{spec['seed']}] receipt is for a different spec; re-running this stage")
    elif state == "STALE" and not force:
        raise StageFailed(f"{path} is STALE (MEASURED for a different spec or data); re-run with --force or move it aside")
    if state == "MEASURED" and not force and not upstream_fresh:
        log(f"[{spec['rung']} s{spec['seed']}] reusing MEASURED stage receipt")
        return json.loads(path.read_text(encoding="utf-8")), False
    with patched_model_init(post_init):
        rec = L.execute_run(spec, dict(meta), ctx, device, stage_dir, log=log)
    if rec["status"] != "MEASURED":
        raise StageFailed(f"stage {spec['rung']} s{spec['seed']} FAILED: {(rec.get('error') or {}).get('message')}")
    if extra:
        rec["split_join_stage"] = json.loads(json.dumps(dict(extra), default=str))
        L.write_json_atomic(path, rec)
    return rec, True


def stage_ckpt_dir(stage_dir: Path, rec: Mapping[str, Any]) -> Path:
    return Path(stage_dir) / "ckpt" / f"{rec['rung']}__s{int(rec['seed'])}" / "final"


def stage_summary(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of a stage receipt that go into ``split_join.stages`` (its own eval, speed, step count)."""
    fin, tr = rec.get("final") or {}, rec["train"]
    ckpts = fin.get("checkpoints") or []
    return {
        "rung": rec["rung"],
        "seed": rec["seed"],
        "layers": len(rec["model"]["config"].get("trunk_layer_types") or []),
        "steps": tr["steps"],
        "tokens": tr["tokens"],
        "step_seconds": step_seconds(rec),
        "warm_tok_s": tr.get("warm_tok_s"),
        "train_ce_last50": fin.get("train_ce_last50"),
        "val_bpb": fin.get("val_bpb"),
        "heldout_primary_bpb": fin.get("heldout_primary_bpb"),
        "lang_macro_bpb": fin.get("heldout_lang_macro_bpb"),
        "weights_sha256": ckpts[-1]["weights_sha256"] if ckpts else None,
        "params_total": rec["model"]["params_total"],
    }


def make_arm_receipt(
    join_rec: Mapping[str, Any], arm_spec: Mapping[str, Any], arm_meta: Mapping[str, Any], ctx: Any, device: Any,
    split_join: Mapping[str, Any],
) -> dict[str, Any]:
    """The comparable receipt of an arm: the joint-finetune receipt re-labelled with the arm's rungs spec.

    ``train.warm_tok_s`` is set to None: the join stage's throughput is not the arm's (the arm trained three stages), and
    ``run_ladder.summarize`` would turn it into ``toks_cost``, which ``decide`` uses to double the KEEP bar above 10%. The
    true per-stage numbers are in ``split_join.stages`` and ``split_join.throughput_tok_s``.
    """
    from orrery.artifact_paths import portable_value

    rec = copy.deepcopy(dict(join_rec))
    rec.pop("split_join_stage", None)
    rec.update(
        rung=arm_spec["rung"],
        seed=int(arm_spec["seed"]),
        kind=arm_meta["kind"],
        export_cost=arm_meta["export_cost"],
        compare_to=arm_meta["compare_to"],
        description=arm_meta["description"],
    )
    rec["spec"] = portable_value(copy.deepcopy(dict(arm_spec)), L.WORK_ROOT)
    rec["spec_hash"] = L.spec_hash(dict(arm_spec), ctx.fingerprint, device.type, rec["reuse_identity"])
    rec["train"]["warm_tok_s"] = None
    rec["split_join"] = json.loads(json.dumps(dict(split_join), default=str))
    return rec


# --------------------------------------------------------------------------------------------------------------
# the experiment
# --------------------------------------------------------------------------------------------------------------
def arm_ids(adapter: bool) -> tuple[str, str]:
    suffix = "_adapter" if adapter else ""
    return EQ_RUNG + suffix, WALL_RUNG + suffix


def default_arms(adapter: bool) -> tuple[str, ...]:
    """All arms; the LR-scale arm has no adapter variant, so an adapter run leaves it out."""
    return tuple(a for a in ARMS if not (adapter and a == "eq_lr0p3"))


def _split_stages(
    arm_spec: dict[str, Any], arm_meta: dict[str, Any], *, ctx: Any, device: Any, out_dir: Path, stage_dir: Path,
    layer_types: Sequence[str], n_bottom: int, bottom_steps: int, top_steps: int, ft_steps: int, join_lr_scale: float,
    seam_lam: float, adapter: bool, force: bool, plan: Mapping[str, Any], log: Callable[[str], None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bottom, top, join + finetune, arm receipt for one arm. Returns ``(arm receipt, bottom stage receipt)``.

    Stage rung ids use the arm's ``STAGE_FAMILY`` (itself by default), so an arm that only changes the join (the LR-scale
    arm) finds the other arm's bottom and top receipts and checkpoints and reuses them. The join stage's spec carries a
    ``split_join_identity`` block (join_lr_scale, seam_lam, adapter and the sha256 of both half checkpoints), so changing
    any of them, or retraining a half, makes the join receipt STALE and it is re-run.
    """
    arm, seed = arm_spec["rung"], int(arm_spec["seed"])
    family = STAGE_FAMILY.get(arm, arm)
    join_lr_scale = float(JOIN_LR_SCALE_OVERRIDE.get(arm, join_lr_scale))
    no_mid = {"eval_points": 0}  # the halves need only their final eval ("for interest"); mid evals cost GPU time
    save = {"save_checkpoints": {"final": True}}
    cli = arm_meta.get("cli_overrides") or {}
    tps = int(arm_spec["seq_len"]) * int(arm_spec["batch_size"]) * int(arm_spec["grad_accum"])
    warnings = data_repeat_warnings(
        {"bottom": bottom_steps * tps, "top": top_steps * tps, "join": ft_steps * tps}, train_token_count(ctx)
    )
    for msg in warnings:
        log(f"[{arm} s{seed}] WARNING {msg}")

    def half(which: str, steps: int, hseed: int) -> dict[str, Any]:
        over = {**copy.deepcopy(arm_spec["config_overrides"]), **half_overrides(layer_types, which)}
        return stage_spec(arm_spec, f"{family}__{which}", hseed, steps, config_overrides=over, **no_mid, **save)

    b_spec = half("bottom", bottom_steps, seed)
    b_rec, b_new = run_stage(
        b_spec, ctx, device, stage_dir, force=force, log=log,
        meta=_stage_meta(f"{family}: bottom half ({n_bottom} layers), trained alone for {bottom_steps} steps", cli),
    )
    t_spec = half("top", top_steps, seed + TOP_SEED_OFFSET)
    t_rec, t_new = run_stage(
        t_spec, ctx, device, stage_dir, force=force, log=log,
        meta=_stage_meta(f"{family}: top half ({len(layer_types) - n_bottom} layers), trained alone for {top_steps} steps", cli),
    )
    bottom_sum, top_sum = stage_summary(b_rec), stage_summary(t_rec)
    bottom_sd = load_half_state(stage_ckpt_dir(stage_dir, b_rec))
    top_sd = load_half_state(stage_ckpt_dir(stage_dir, t_rec))

    j_spec = stage_spec(
        arm_spec, f"{arm}__join", seed + JOIN_SEED_OFFSET, ft_steps,
        muon_lr=float(arm_spec["muon_lr"]) * join_lr_scale, adam_lr=float(arm_spec["adam_lr"]) * join_lr_scale,
        **save,
    )
    j_spec["split_join_identity"] = {
        "join_lr_scale": join_lr_scale, "seam_lam": float(seam_lam), "adapter": bool(adapter),
        "bottom_weights_sha256": bottom_sum["weights_sha256"], "top_weights_sha256": top_sum["weights_sha256"],
        "step0_eval": True,
    }
    report: dict[str, Any] = {}
    step0: dict[str, Any] = {}

    def init(model: Any) -> None:
        report.update(join_state(model, bottom_sd, top_sd, n_bottom=n_bottom, seam_lam=seam_lam, adapter=adapter))
        step0.update(eval_joined_step0(model, j_spec, ctx, device))
        log(f"[{arm} s{seed}] joined model at step 0: {json.dumps(step0)}")

    j_rec, _ = run_stage(
        j_spec, ctx, device, stage_dir, force=force, upstream_fresh=b_new or t_new, rerun_stale=True, post_init=init,
        log=log, meta=_stage_meta(f"{arm}: joint finetune of the joined model for {ft_steps} steps", cli),
        extra={"bottom": bottom_sum, "top": top_sum, "join_report": report, "join_step0": step0},
    )
    stage_extra = j_rec.get("split_join_stage") or {}  # filled in by this run, or persisted by the run that made the receipt
    join_sum = stage_summary(j_rec)
    split_join = {
        "arm": arm,
        "plan": dict(plan),
        "join": {
            **(stage_extra.get("join_report") or {"note": "join report missing from the stage receipt"}),
            "join_lr_scale": join_lr_scale,
        },
        "join_step0": stage_extra.get("join_step0"),
        "stages": {"bottom": bottom_sum, "top": top_sum, "join": join_sum},
        "throughput_tok_s": {k: v["warm_tok_s"] for k, v in (("bottom", bottom_sum), ("top", top_sum), ("join", join_sum))},
        "warm_tok_s_note": "receipt.train.warm_tok_s is None for split arms: throughput is per stage, see throughput_tok_s",
        "stage_family": family,
        "warnings": warnings,
        "seeds": {"bottom": seed, "top": seed + TOP_SEED_OFFSET, "join": seed + JOIN_SEED_OFFSET},
        "tokens_label": "receipt.spec.tokens is the BASE budget N (comparison label); real tokens per stage are in stages",
        "total_tokens_trained": b_rec["train"]["tokens"] + t_rec["train"]["tokens"] + j_rec["train"]["tokens"],
    }
    arm_rec = make_arm_receipt(j_rec, arm_spec, arm_meta, ctx, device, split_join)
    L.write_json_atomic(L.receipt_path(out_dir, arm, seed), arm_rec)
    return arm_rec, b_rec


def run_experiment(
    doc: dict[str, Any],
    ctx: Any,
    device: Any,
    out_dir: Path,
    *,
    seeds: Sequence[int] | None = None,
    arms: Sequence[str] | None = None,
    finetune_frac: float = DEFAULT_FINETUNE_FRAC,
    top_ratio: float = DEFAULT_TOP_RATIO,
    join_lr_scale: float = 1.0,
    seam_lam: float = 1.0,
    adapter: bool = False,
    force: bool = False,
    heldout_lang_dir: Path | None = None,
    heldout_lang_tokens: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the selected arms for every seed. ``doc`` is a merged rungs doc holding the SJ rungs (see ``merged_doc``).

    Order per seed: base, eq, wall (wall needs base's and eq's measured step times, so it requires both arms), eq_lr0p3
    (reuses the eq arm's bottom and top stages; it has no adapter variant). ``arms=None`` runs every arm the adapter
    setting allows. Returns ``{(rung, seed): receipt}`` keyed as ``"<rung>__s<seed>"``.
    """
    arms = default_arms(adapter) if arms is None else tuple(arms)
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms {sorted(unknown)}; choose from {ARMS}")
    if "wall" in arms and not {"base", "eq"} <= set(arms):
        raise ValueError("the wall arm needs the base and eq arms of the same invocation (they supply the step times)")
    if adapter and "eq_lr0p3" in arms:
        raise ValueError("the eq_lr0p3 arm has no adapter variant; drop it from --arms when --adapter is set")
    eq_id, wall_id = arm_ids(adapter)
    out_dir, stage_dir = Path(out_dir), Path(out_dir) / "stages"
    runs = L.apply_lang_cli(L.expand_runs(doc, [BASE_RUNG, eq_id, wall_id, LR03_RUNG], seeds), heldout_lang_dir, heldout_lang_tokens)
    by_key = {(s["rung"], int(s["seed"])): (s, m) for s, m in runs}
    seed_list = sorted({int(s["seed"]) for s, _ in runs})
    results: dict[str, Any] = {}
    layer_types, n_bottom = layout_from_config(L.build_config(by_key[(BASE_RUNG, seed_list[0])][0], ctx))

    for seed in seed_list:
        base_spec, base_meta = by_key[(BASE_RUNG, seed)]
        tps = int(base_spec["seq_len"]) * int(base_spec["batch_size"]) * int(base_spec["grad_accum"])
        n_steps = total_steps(base_spec["tokens"], tps)
        ft = finetune_steps(n_steps, finetune_frac)
        if "base" in arms:
            base_rec, _ = run_stage(base_spec, ctx, device, out_dir, force=force, log=log, meta=base_meta)
            results[f"{BASE_RUNG}__s{seed}"] = base_rec
        if "eq" in arms:
            spec, meta = by_key[(eq_id, seed)]
            plan = {"arm": "eq", "n_steps": n_steps, "finetune_steps": ft, "bottom_steps": n_steps, "top_steps": n_steps}
            eq_rec, eq_bottom = _split_stages(
                spec, meta, ctx=ctx, device=device, out_dir=out_dir, stage_dir=stage_dir, layer_types=layer_types,
                n_bottom=n_bottom, bottom_steps=n_steps, top_steps=n_steps, ft_steps=ft, join_lr_scale=join_lr_scale,
                seam_lam=seam_lam, adapter=adapter, force=force, plan=plan, log=log,
            )
            results[f"{eq_id}__s{seed}"] = eq_rec
        if "wall" in arms:
            spec, meta = by_key[(wall_id, seed)]
            plan = wall_plan(n_steps, ft, step_seconds(base_rec), step_seconds(eq_bottom), top_ratio)
            plan["arm"] = "wall"
            log(f"[{wall_id} s{seed}] plan: {json.dumps(plan)}")
            wall_rec, _ = _split_stages(
                spec, meta, ctx=ctx, device=device, out_dir=out_dir, stage_dir=stage_dir, layer_types=layer_types,
                n_bottom=n_bottom, bottom_steps=plan["bottom_steps"], top_steps=plan["top_steps"], ft_steps=ft,
                join_lr_scale=join_lr_scale, seam_lam=seam_lam, adapter=adapter, force=force, plan=plan, log=log,
            )
            results[f"{wall_id}__s{seed}"] = wall_rec
        if "eq_lr0p3" in arms:
            spec, meta = by_key[(LR03_RUNG, seed)]
            plan = {"arm": "eq_lr0p3", "n_steps": n_steps, "finetune_steps": ft, "bottom_steps": n_steps, "top_steps": n_steps}
            lr_rec, _ = _split_stages(
                spec, meta, ctx=ctx, device=device, out_dir=out_dir, stage_dir=stage_dir, layer_types=layer_types,
                n_bottom=n_bottom, bottom_steps=n_steps, top_steps=n_steps, ft_steps=ft, join_lr_scale=join_lr_scale,
                seam_lam=seam_lam, adapter=False, force=force, plan=plan, log=log,
            )
            results[f"{LR03_RUNG}__s{seed}"] = lr_rec
    return results


def merged_doc(fragment: Path = FRAGMENT, base_rungs: Path = L.DEFAULT_RUNGS) -> dict[str, Any]:
    """rungs.json plus the fragment's rungs, validated through ``run_ladder.load_rungs``."""
    doc = json.loads(Path(base_rungs).read_text(encoding="utf-8"))
    frag = json.loads(Path(fragment).read_text(encoding="utf-8"))
    if frag.get("schema") != "orrery-ladder-rung-fragment-v1" or frag.get("lane") != "split-join":
        raise ValueError(f"{fragment}: not a split-join rung fragment")
    doc["rungs"] = doc["rungs"] + copy.deepcopy(frag["rungs"])
    return doc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rungs", type=Path, default=FRAGMENT, help="the split-join rung fragment")
    ap.add_argument("--out-dir", type=Path, default=L.WORK_ROOT / "orrery-zero" / "splitjoin_runs")
    ap.add_argument("--data-dir", type=Path, default=L.DEFAULT_DATA_DIR)
    ap.add_argument("--tokenizer-dir", type=Path, default=L.DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--heldout-dir", type=Path, default=None)
    ap.add_argument("--heldout-lang-dir", type=Path, default=None)
    ap.add_argument("--heldout-lang-tokens", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run MEASURED stages (also STALE ones)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=None, help="default: every arm (without eq_lr0p3 under --adapter)")
    ap.add_argument("--finetune-frac", type=float, default=DEFAULT_FINETUNE_FRAC)
    ap.add_argument("--top-ratio", type=float, default=DEFAULT_TOP_RATIO, help="Node1/main step ratio for SPLIT-WALL's top half")
    ap.add_argument("--join-lr-scale", type=float, default=1.0, help="multiplier on the C1 peak LRs of the joint finetune (the eq_lr0p3 arm fixes its own, 0.3)")
    ap.add_argument("--seam-lam", type=float, default=1.0, help="initial value_lam of the first top layer")
    ap.add_argument("--adapter", action="store_true", help="identity-initialised linear adapter at the seam (arms *_adapter)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(line_buffering=True)
    args = parse_args(argv)
    doc = merged_doc(args.rungs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    L.write_json_atomic(args.out_dir / "rungs_merged.json", doc)
    L.load_rungs(args.out_dir / "rungs_merged.json")
    device = L.resolve_device(args.device)
    ctx = L.DataContext(args.data_dir, args.tokenizer_dir, args.heldout_dir, verify=not args.no_verify)
    print(f"device={device} heldout={list(ctx.heldout)} primary={ctx.heldout_primary}", flush=True)
    try:
        results = run_experiment(
            doc, ctx, device, args.out_dir, seeds=args.seeds, arms=args.arms, finetune_frac=args.finetune_frac,
            top_ratio=args.top_ratio, join_lr_scale=args.join_lr_scale, seam_lam=args.seam_lam, adapter=args.adapter,
            force=args.force, heldout_lang_dir=args.heldout_lang_dir, heldout_lang_tokens=args.heldout_lang_tokens,
        )
    except StageFailed as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for key, rec in results.items():
        fin = rec["final"]
        print(f"{key}: val_bpb={fin.get('val_bpb')} heldout={fin.get('heldout_primary_bpb')} lang_macro={fin.get('heldout_lang_macro_bpb')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
