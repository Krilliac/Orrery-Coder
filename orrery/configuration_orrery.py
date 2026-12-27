"""Hugging Face PretrainedConfig for Orrery (with opt-in Orrery-Delta pillars)."""
from __future__ import annotations

import math
from typing import Any

from transformers import PretrainedConfig


# FFN activation: "swiglu" is the gated SiLU MLP (exports to Qwen3); "relu2" is the non-gated squared-ReLU MLP
# (down(relu(up(x))**2)); it has no Qwen3 / llama.cpp counterpart, so both exporters refuse it.
# Parameter parity with swiglu (3*d*i) needs intermediate_size_relu2 = 3*i/2 (62M preset: 1408 -> 2112).
MLP_ACTS = ("swiglu", "relu2")
ROUTER_BIAS_MODES = ("sign", "pi")


def normalize_attn_output_gate(value) -> bool | str:
    """Canonical attention-gate mode: False (off), "headwise" or "elementwise".

    False/None/"off" -> False, True -> "elementwise". Anything else raises ValueError. Used by the config and by
    the attention module, because HF sets unknown kwargs on a config as plain attributes after __init__
    (from_pretrained(..., attn_output_gate=True)), which bypasses the config's own validation.
    """
    if value is None or value is False or (isinstance(value, str) and value == "off"):
        return False
    if value is True:
        return "elementwise"
    if isinstance(value, str) and value in ("headwise", "elementwise"):
        return value
    raise ValueError(
        f"attn_output_gate must be False/'off', 'headwise' or 'elementwise' (True = 'elementwise'), got {value!r}"
    )


def validate_kv_short_conv(value) -> int:
    """kv_short_conv must be 0 (off) or an integer kernel size >= 2; returns it as an int."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"kv_short_conv must be an int (0 = off, else kernel size >= 2), got {value!r}")
    if value < 0 or value == 1:
        raise ValueError(f"kv_short_conv must be 0 (off) or a kernel size >= 2, got {value}")
    return value


def validate_core_v2_config(config: Any) -> None:
    """Validate the core-v2 flags (intra_doc_mask, attn_value_residual, resid_dropout, embed_dropout, unet_skips,
    smear_gate, value_embeds).

    Called by the config constructor and again by OrreryModel.__init__, because HF sets unknown kwargs on a config
    as plain attributes after __init__ (from_pretrained(..., intra_doc_mask=True)), which bypasses the constructor.
    Reads every field with getattr so configs saved before these flags existed still validate.
    """
    layer_types = (
        list(getattr(config, "prelude_layer_types", []) or [])
        + list(getattr(config, "trunk_layer_types", []) or [])
        + list(getattr(config, "coda_layer_types", []) or [])
    )
    for name in ("resid_dropout", "embed_dropout"):
        p = getattr(config, name, 0.0)
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not (0.0 <= float(p) < 1.0):
            raise ValueError(f"{name} must be a float in [0.0, 1.0), got {p!r}")
    has_adaptive = bool(
        getattr(config, "use_adaptive_loop", False) or getattr(config, "use_boundary_deliberation", False)
    )
    if getattr(config, "intra_doc_mask", False):
        if "deltanet" in layer_types:
            raise ValueError(
                "intra_doc_mask=True requires every layer to be 'gqa': a deltanet layer carries recurrent state "
                "across document boundaries, so documents in a packed row would leak into each other "
                f"(layer types: {sorted(set(layer_types))})."
            )
        if getattr(config, "kv_short_conv", 0):
            raise ValueError(
                "intra_doc_mask=True is incompatible with kv_short_conv: the K/V short convolution mixes the last "
                "tokens of the previous document into the first tokens of the next one."
            )
        if has_adaptive:
            raise ValueError(
                "intra_doc_mask=True is not supported together with the adaptive / boundary-deliberation middle loop."
            )
        if getattr(config, "use_delta_head", False) or getattr(config, "use_span_delta", False):
            # The copy pointer attends over every earlier position of the packed row and is not given document ids
            # (modeling prepare_copy_context), and the copy / span auxiliary losses match targets across the whole row.
            raise ValueError(
                "intra_doc_mask=True is incompatible with use_delta_head / use_span_delta: the copy pointer reads "
                "tokens of earlier documents in the packed row, so documents would leak into each other."
            )
    if getattr(config, "attn_value_residual", False):
        if "gqa" not in layer_types:
            raise ValueError("attn_value_residual=True acts on 'gqa' layers only, but this model has no gqa layer.")
        if has_adaptive:
            raise ValueError(
                "attn_value_residual=True is not supported together with the adaptive / boundary-deliberation middle loop."
            )
    vr_per_head = getattr(config, "attn_value_residual_per_head", False)
    if not isinstance(vr_per_head, bool):
        raise ValueError(f"attn_value_residual_per_head must be a bool, got {vr_per_head!r}")
    if vr_per_head and not getattr(config, "attn_value_residual", False):
        raise ValueError("attn_value_residual_per_head=True requires attn_value_residual=True.")
    vr_dynamic = getattr(config, "attn_value_residual_dynamic", False)
    if not isinstance(vr_dynamic, bool):
        raise ValueError(f"attn_value_residual_dynamic must be a bool, got {vr_dynamic!r}")
    if vr_dynamic and not getattr(config, "attn_value_residual", False):
        raise ValueError("attn_value_residual_dynamic=True requires attn_value_residual=True.")
    if vr_dynamic and vr_per_head:
        raise ValueError(
            "attn_value_residual_dynamic=True already produces per-KV-head dynamic gates; "
            "do not combine with static attn_value_residual_per_head=True."
        )
    for cplm_bool in (
        "use_cplm_head",
        "cplm_use_induction",
        "cplm_use_pmi_prior",
        "cplm_use_uncertainty_gate",
        "cplm_use_support_tilt",
        "cplm_use_novel_lexical_mem",
        "cplm_use_dirichlet_backoff",
        "cplm_use_mkn_backoff",
        "cplm_use_skip_bigram",
        "cplm_use_rich_lex_gate",
        "cplm_use_subword_morphology",
    ):
        val_b = getattr(config, cplm_bool, False if cplm_bool != "cplm_use_induction" else True)
        if not isinstance(val_b, bool):
            raise ValueError(f"{cplm_bool} must be a bool, got {val_b!r}")
    if getattr(config, "cplm_use_uncertainty_gate", False):
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_uncertainty_gate=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_uncertainty_gate=True requires cplm_use_induction=True.")
    if getattr(config, "cplm_use_support_tilt", False):
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_support_tilt=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_support_tilt=True requires cplm_use_induction=True.")
        if not getattr(config, "cplm_use_uncertainty_gate", False):
            raise ValueError("cplm_use_support_tilt=True requires cplm_use_uncertainty_gate=True.")
    if getattr(config, "cplm_use_novel_lexical_mem", False):
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_novel_lexical_mem=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_novel_lexical_mem=True requires cplm_use_induction=True.")
        if not getattr(config, "cplm_use_uncertainty_gate", False):
            raise ValueError("cplm_use_novel_lexical_mem=True requires cplm_use_uncertainty_gate=True.")
    if getattr(config, "cplm_use_dirichlet_backoff", False):
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_dirichlet_backoff=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_dirichlet_backoff=True requires cplm_use_induction=True.")
        if not getattr(config, "cplm_use_uncertainty_gate", False):
            raise ValueError("cplm_use_dirichlet_backoff=True requires cplm_use_uncertainty_gate=True.")
        if not getattr(config, "cplm_use_novel_lexical_mem", False):
            raise ValueError("cplm_use_dirichlet_backoff=True requires cplm_use_novel_lexical_mem=True.")
    if getattr(config, "cplm_use_mkn_backoff", False):
        if getattr(config, "cplm_use_dirichlet_backoff", False):
            raise ValueError("cplm_use_mkn_backoff=True is mutually exclusive with cplm_use_dirichlet_backoff=True.")
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_mkn_backoff=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_mkn_backoff=True requires cplm_use_induction=True.")
        if not getattr(config, "cplm_use_uncertainty_gate", False):
            raise ValueError("cplm_use_mkn_backoff=True requires cplm_use_uncertainty_gate=True.")
        if not getattr(config, "cplm_use_novel_lexical_mem", False):
            raise ValueError("cplm_use_mkn_backoff=True requires cplm_use_novel_lexical_mem=True.")
    if getattr(config, "cplm_use_skip_bigram", False):
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_skip_bigram=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_skip_bigram=True requires cplm_use_induction=True.")
        if not getattr(config, "cplm_use_uncertainty_gate", False):
            raise ValueError("cplm_use_skip_bigram=True requires cplm_use_uncertainty_gate=True.")
        if not getattr(config, "cplm_use_novel_lexical_mem", False):
            raise ValueError("cplm_use_skip_bigram=True requires cplm_use_novel_lexical_mem=True.")
    if getattr(config, "cplm_use_rich_lex_gate", False):
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_rich_lex_gate=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_rich_lex_gate=True requires cplm_use_induction=True.")
        if not getattr(config, "cplm_use_uncertainty_gate", False):
            raise ValueError("cplm_use_rich_lex_gate=True requires cplm_use_uncertainty_gate=True.")
        if not getattr(config, "cplm_use_novel_lexical_mem", False):
            raise ValueError("cplm_use_rich_lex_gate=True requires cplm_use_novel_lexical_mem=True.")
    if getattr(config, "cplm_use_subword_morphology", False):
        if not getattr(config, "use_cplm_head", False):
            raise ValueError("cplm_use_subword_morphology=True requires use_cplm_head=True.")
        if not getattr(config, "cplm_use_induction", True):
            raise ValueError("cplm_use_subword_morphology=True requires cplm_use_induction=True.")
        if not getattr(config, "cplm_use_uncertainty_gate", False):
            raise ValueError("cplm_use_subword_morphology=True requires cplm_use_uncertainty_gate=True.")
    cplm_lex_k = getattr(config, "cplm_lexical_top_k", 32)
    if isinstance(cplm_lex_k, bool) or not isinstance(cplm_lex_k, int) or not (1 <= cplm_lex_k <= 256):
        raise ValueError(f"cplm_lexical_top_k must be an int in [1, 256], got {cplm_lex_k!r}")
    cplm_dim = getattr(config, "cplm_dim", 64)
    if isinstance(cplm_dim, bool) or not isinstance(cplm_dim, int) or cplm_dim < 4 or (cplm_dim % 2) != 0:
        raise ValueError(f"cplm_dim must be an even int >= 4, got {cplm_dim!r}")
    cplm_tile = getattr(config, "cplm_query_tile_size", 256)
    if isinstance(cplm_tile, bool) or not isinstance(cplm_tile, int) or cplm_tile < 1:
        raise ValueError(f"cplm_query_tile_size must be an int >= 1, got {cplm_tile!r}")
    for cplm_flt in ("cplm_copy_bias_offset", "cplm_sink_bias"):
        val_f = getattr(config, cplm_flt, 0.0)
        if isinstance(val_f, bool) or not isinstance(val_f, (int, float)) or not math.isfinite(float(val_f)):
            raise ValueError(f"{cplm_flt} must be a finite float, got {val_f!r}")
    if getattr(config, "use_cplm_head", False):
        if getattr(config, "use_delta_head", False) or getattr(config, "use_span_delta", False):
            raise ValueError("use_cplm_head=True cannot be combined with use_delta_head or use_span_delta.")
        if has_adaptive:
            raise ValueError("use_cplm_head=True is not supported together with the adaptive / boundary-deliberation loop.")
    hero_router = getattr(config, "use_hero_router", False)
    if not isinstance(hero_router, bool):
        raise ValueError(f"use_hero_router must be a bool, got {hero_router!r}")  # noqa: TRY004
    if hero_router and int(getattr(config, "num_experts", 1) or 1) <= 1:
        raise ValueError("use_hero_router=True requires num_experts > 1")
    moe_dom_router = getattr(config, "moe_use_domain_posterior_router", False)
    if not isinstance(moe_dom_router, bool):
        raise ValueError(f"moe_use_domain_posterior_router must be a bool, got {moe_dom_router!r}")
    moe_num_domains = getattr(config, "moe_num_domains", 3)
    if isinstance(moe_num_domains, bool) or not isinstance(moe_num_domains, int) or moe_num_domains < 1:
        raise ValueError(f"moe_num_domains must be an int >= 1, got {moe_num_domains!r}")
    if moe_dom_router:
        if int(getattr(config, "num_experts", 1) or 1) <= 1:
            raise ValueError("moe_use_domain_posterior_router=True requires num_experts > 1")
        if moe_num_domains < 2:
            raise ValueError(
                f"moe_use_domain_posterior_router=True requires moe_num_domains >= 2, got {moe_num_domains}"
            )
    moe_adapter_rank = getattr(config, "moe_ordinary_shared_adapter_rank", 0)
    if isinstance(moe_adapter_rank, bool) or not isinstance(moe_adapter_rank, int) or not (0 <= moe_adapter_rank <= 256):
        raise ValueError(
            f"moe_ordinary_shared_adapter_rank must be an int in [0, 256], got {moe_adapter_rank!r}"
        )
    if moe_adapter_rank > 0 and int(getattr(config, "num_experts", 1) or 1) <= 1:
        raise ValueError("moe_ordinary_shared_adapter_rank > 0 requires num_experts > 1")
    rb_mode = getattr(config, "router_bias_mode", "sign")
    if not isinstance(rb_mode, str) or rb_mode not in ROUTER_BIAS_MODES:
        raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {rb_mode!r}")
    # Residual-pathway options (unet_skips / smear_gate / value_embeds). All default off and change inference math.
    for name in ("unet_skips", "smear_gate"):
        if not isinstance(getattr(config, name, False), bool):
            raise ValueError(f"{name} must be a bool, got {getattr(config, name)!r}")
    value_embeds = getattr(config, "value_embeds", 0)
    if isinstance(value_embeds, bool) or not isinstance(value_embeds, int) or value_embeds < 0:
        raise ValueError(f"value_embeds must be an int >= 0 (0 = off, else k = first/last k gqa layers), got {value_embeds!r}")
    recursions = int(getattr(config, "num_recursions", 1) or 1)
    if getattr(config, "unet_skips", False):
        if len(layer_types) < 2:
            raise ValueError("unet_skips=True needs at least 2 layers to mirror the first half onto the second.")
        if recursions != 1 or has_adaptive:
            raise ValueError(
                "unet_skips=True requires num_recursions == 1 and no adaptive / boundary-deliberation loop: "
                "the skip pairs are defined over one pass through the layer stack."
            )
    if value_embeds > 0:
        n_gqa = layer_types.count("gqa")
        if n_gqa < 2 * value_embeds:
            raise ValueError(
                f"value_embeds={value_embeds} puts an embedding on the first and the last {value_embeds} gqa layers "
                f"and needs at least {2 * value_embeds} gqa layers, but this model has {n_gqa}."
            )
        if recursions != 1 or has_adaptive:
            raise ValueError(
                "value_embeds requires num_recursions == 1 and no adaptive / boundary-deliberation loop: "
                "the per-layer tables are indexed by the layer's position in the stack."
            )


def resolve_adaptive_loop_range(
    num_trunk_layers: int,
    adaptive_loop_range: tuple[int, int] | list[int] | None,
) -> list[int]:
    """Resolve and validate the half-open `[start, end)` middle trunk slice."""
    if num_trunk_layers < 1:
        raise ValueError("use_adaptive_loop=True requires num_trunk_layers >= 1")
    if adaptive_loop_range is None:
        if num_trunk_layers >= 3:
            start = max(1, round(0.3 * num_trunk_layers))
            end = min(num_trunk_layers - 1, num_trunk_layers - start)
            if end <= start:
                start = max(0, (num_trunk_layers - 1) // 2)
                end = min(num_trunk_layers, start + 1)
            return [int(start), int(end)]
        return [0, int(num_trunk_layers)]

    if not isinstance(adaptive_loop_range, (tuple, list)) or len(adaptive_loop_range) != 2:
        raise ValueError(
            f"adaptive_loop_range must be a 2-element (start, end) range, got {adaptive_loop_range!r}"
        )
    start, end = int(adaptive_loop_range[0]), int(adaptive_loop_range[1])
    if start < 0 or end > num_trunk_layers or start >= end:
        raise ValueError(
            f"adaptive_loop_range=({start}, {end}) out of bounds for num_trunk_layers={num_trunk_layers}"
        )
    return [start, end]


def normalize_delta_config(config: Any) -> None:
    """Normalize and validate all 4 Orrery-Delta opt-in config attributes in-place."""
    use_adaptive = bool(getattr(config, "use_adaptive_loop", False))
    config.use_adaptive_loop = use_adaptive
    if use_adaptive:
        passes = int(getattr(config, "adaptive_max_passes", 0) or 0)
        config.adaptive_max_passes = 2 if passes == 0 else passes
        if config.adaptive_max_passes < 1:
            raise ValueError(
                f"adaptive_max_passes must be >= 1 when use_adaptive_loop=True, got {config.adaptive_max_passes}"
            )
        config.adaptive_loop_range = resolve_adaptive_loop_range(
            int(getattr(config, "num_trunk_layers", 0)),
            getattr(config, "adaptive_loop_range", None),
        )
        msg_rank = int(getattr(config, "adaptive_msg_rank", 64) or 64)
        if msg_rank < 1:
            raise ValueError(f"adaptive_msg_rank must be >= 1, got {msg_rank}")
        config.adaptive_msg_rank = msg_rank
        config.adaptive_threshold = float(getattr(config, "adaptive_threshold", 0.5))
    else:
        config.adaptive_max_passes = int(getattr(config, "adaptive_max_passes", 0) or 0)
        raw_range = getattr(config, "adaptive_loop_range", None)
        config.adaptive_loop_range = list(raw_range) if raw_range is not None else None
        config.adaptive_msg_rank = int(getattr(config, "adaptive_msg_rank", 64) or 64)
        config.adaptive_threshold = float(getattr(config, "adaptive_threshold", 0.5))

    use_delta_head = bool(getattr(config, "use_delta_head", False))
    config.use_delta_head = use_delta_head
    if use_delta_head:
        rank = int(getattr(config, "delta_rank", 0) or 0)
        config.delta_rank = 64 if rank == 0 else rank
        if config.delta_rank < 1:
            raise ValueError(f"delta_rank must be >= 1 when use_delta_head=True, got {config.delta_rank}")
    else:
        config.delta_rank = int(getattr(config, "delta_rank", 0) or 0)
    config.delta_suppress_context_repeats = bool(getattr(config, "delta_suppress_context_repeats", False))

    use_pkm = bool(getattr(config, "use_pkm_memory", False))
    config.use_pkm_memory = use_pkm
    if use_pkm:
        subkeys = int(getattr(config, "pkm_subkeys", 0) or 0)
        top_k = int(getattr(config, "pkm_top_k", 0) or 0)
        dim = int(getattr(config, "pkm_dim", 0) or 0)
        config.pkm_subkeys = 256 if subkeys == 0 else subkeys
        config.pkm_top_k = 8 if top_k == 0 else top_k
        config.pkm_dim = 128 if dim == 0 else dim
        if config.pkm_subkeys < 2:
            raise ValueError(f"pkm_subkeys must be >= 2, got {config.pkm_subkeys}")
        if config.pkm_top_k < 1:
            raise ValueError(f"pkm_top_k must be >= 1, got {config.pkm_top_k}")
        if config.pkm_dim < 2 or config.pkm_dim % 2 != 0:
            raise ValueError(f"pkm_dim must be an even integer >= 2, got {config.pkm_dim}")
    else:
        config.pkm_subkeys = int(getattr(config, "pkm_subkeys", 0) or 0)
        config.pkm_top_k = int(getattr(config, "pkm_top_k", 0) or 0)
        config.pkm_dim = int(getattr(config, "pkm_dim", 0) or 0)
    config.pkm_device = str(getattr(config, "pkm_device", "cpu") or "cpu")
    pkm_layer_idx = getattr(config, "pkm_layer_idx", None)
    config.pkm_layer_idx = int(pkm_layer_idx) if pkm_layer_idx is not None else None

    use_mc = bool(getattr(config, "use_mental_compiler", False))
    config.use_mental_compiler = use_mc
    if use_mc:
        mc_dim = int(getattr(config, "mental_compiler_hidden_dim", 0) or 0)
        if mc_dim == 0:
            hidden_size = int(getattr(config, "hidden_size", 576))
            mc_dim = max(64, min(256, hidden_size // 4))
        if mc_dim < 1:
            raise ValueError(f"mental_compiler_hidden_dim must be >= 1, got {mc_dim}")
        config.mental_compiler_hidden_dim = mc_dim
    else:
        config.mental_compiler_hidden_dim = int(getattr(config, "mental_compiler_hidden_dim", 0) or 0)
    min_margin = float(getattr(config, "mc_min_margin", 0.03))
    if min_margin < 0.0:
        raise ValueError(f"mc_min_margin must be >= 0.0, got {min_margin}")
    config.mc_min_margin = min_margin
    unc_thr = float(getattr(config, "mc_uncertainty_threshold", 1.01))
    if unc_thr < 0.0:
        raise ValueError(f"mc_uncertainty_threshold must be >= 0.0, got {unc_thr}")
    config.mc_uncertainty_threshold = unc_thr


def has_any_delta_pillar(config: Any) -> bool:
    return bool(
        getattr(config, "use_adaptive_loop", False)
        or getattr(config, "use_delta_head", False)
        or getattr(config, "use_pkm_memory", False)
        or getattr(config, "use_mental_compiler", False)
    )


def has_any_v3_pillar(config: Any) -> bool:
    return bool(
        getattr(config, "use_span_delta", False)
        or getattr(config, "use_boundary_deliberation", False)
        or getattr(config, "use_line_critic", False)
        or getattr(config, "use_key_ridge_vault", False)
    )


def normalize_v3_config(config: Any) -> None:
    """Normalize and validate all 5 Orrery-v3 opt-in config attributes in-place."""
    use_span = bool(getattr(config, "use_span_delta", False))
    config.use_span_delta = use_span
    span_max_len = int(getattr(config, "span_max_len", 64) or 64)
    if span_max_len < 2:
        raise ValueError(f"span_max_len must be >= 2, got {span_max_len}")
    config.span_max_len = span_max_len
    if use_span:
        config.use_delta_head = True
        if int(getattr(config, "delta_rank", 0) or 0) == 0:
            config.delta_rank = 64

    use_delib = bool(getattr(config, "use_boundary_deliberation", False))
    config.use_boundary_deliberation = use_delib
    if use_delib:
        config.use_adaptive_loop = True
        steps = int(getattr(config, "deliberation_max_steps", 0) or 0)
        config.deliberation_max_steps = 3 if steps == 0 else max(2, steps)
        if int(getattr(config, "adaptive_msg_rank", 0) or 0) == 0:
            config.adaptive_msg_rank = 64
        if int(getattr(config, "adaptive_max_passes", 0) or 0) < config.deliberation_max_steps:
            config.adaptive_max_passes = int(config.deliberation_max_steps)
    else:
        config.deliberation_max_steps = int(getattr(config, "deliberation_max_steps", 0) or 0)

    raw_bids = getattr(config, "deliberation_boundary_ids", None)
    config.deliberation_boundary_ids = [int(x) for x in raw_bids] if raw_bids is not None else None
    ponder_w = float(getattr(config, "deliberation_ponder_weight", 0.02))
    if ponder_w < 0.0:
        raise ValueError(f"deliberation_ponder_weight must be >= 0.0, got {ponder_w}")
    config.deliberation_ponder_weight = ponder_w

    use_critic = bool(getattr(config, "use_line_critic", False))
    config.use_line_critic = use_critic
    if use_critic:
        config.use_mental_compiler = True

    c_margin = float(getattr(config, "critic_min_margin", 0.025))
    if c_margin < 0.0:
        raise ValueError(f"critic_min_margin must be >= 0.0, got {c_margin}")
    config.critic_min_margin = c_margin

    c_unc = float(getattr(config, "critic_uncertainty_threshold", 0.88))
    if c_unc < 0.0:
        raise ValueError(f"critic_uncertainty_threshold must be >= 0.0, got {c_unc}")
    config.critic_uncertainty_threshold = c_unc

    c_flt = float(getattr(config, "critic_fault_ceiling", 0.35))
    if c_flt < 0.0:
        raise ValueError(f"critic_fault_ceiling must be >= 0.0, got {c_flt}")
    config.critic_fault_ceiling = c_flt

    use_kr = bool(getattr(config, "use_key_ridge_vault", False))
    config.use_key_ridge_vault = use_kr
    if use_kr:
        config.use_pkm_memory = True
    ridge_lam = float(getattr(config, "key_ridge_lambda", 0.05))
    if ridge_lam <= 0.0:
        raise ValueError(f"key_ridge_lambda must be > 0.0, got {ridge_lam}")
    config.key_ridge_lambda = ridge_lam


class OrreryConfig(PretrainedConfig):
    """Configuration class for Orrery (Consumer-Hardware-Native Modular Language Model).

    Default backbone reflects our controlled multi-seed RTX 5070 Ti ablations:
      - RoPE Grouped-Query Attention with QK-RMSNorm, SwiGLU FFN, and Logit Softcap.
      - First-class FLA-fused Mamba-2 Gated DeltaNet (`"deltanet"` in `trunk_layer_types`)
        for `Orrery-Long` (`8k+` context) variants with 2x-3x smaller KV cache.
      - Losslessly attachable Host-RAM Engram Conditional Memory (`use_engram=True`) and
        zero-sync FlexOlmo sparse experts (`num_experts > 1`) for 1B / 3B / 9B scaling.
      - Optional post-pretraining recursive depth (`num_recursions > 1`) with per-loop FiLM/LoRA.
      - Opt-in 4-Pillar `Orrery-Delta` extensions (`use_adaptive_loop`, `use_delta_head`,
        `use_pkm_memory`, `use_mental_compiler`), all defaulting to False/0.
    """

    model_type = "orrery"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 576,
        intermediate_size: int = 1536,
        num_prelude_layers: int = 0,
        num_trunk_layers: int = 6,
        num_coda_layers: int = 0,
        num_recursions: int = 1,
        max_recursions: int = 4,
        # Attention & Gated DeltaNet layout
        num_attention_heads: int = 9,
        num_key_value_heads: int = 3,
        head_dim: int | None = None,
        deltanet_heads: int = 9,
        deltanet_head_dim: int = 64,
        deltanet_conv_kernel: int = 4,
        deltanet_chunk_size: int = 64,
        deltanet_decay_mode: str = "mamba2",
        trunk_layer_types: list[str] | None = None,
        prelude_layer_types: list[str] | None = None,
        coda_layer_types: list[str] | None = None,
        # Optional post-pretraining recursive depth conditioning
        loop_lora_rank: int = 0,
        use_loop_cond: bool = True,
        use_prelude_injection: bool = False,
        use_mor_gating: bool = False,
        # Optional Engram Conditional Memory (host-RAM offloadable at >=1B scale)
        use_engram: bool = False,
        engram_num_buckets: int = 262144,
        engram_dim: int = 256,
        engram_num_heads: int = 4,
        engram_conv_kernel: int = 3,
        engram_device: str = "cpu",
        # Modular FlexOlmo / Branch-Train-Mix Experts
        num_experts: int = 1,
        num_experts_per_tok: int = 1,
        shared_expert_intermediate_size: int | None = None,
        router_aux_loss_coef: float = 0.01,
        use_aux_loss_free_router: bool = False,
        router_bias_update_speed: float = 0.001,
        router_bias_mode: str = "sign",
        use_hero_router: bool = False,
        # Opt-in Wave-13 Lane 06 C3 solo-safe ordinary-dispatch routing & shared-expert adapter (default off)
        moe_use_domain_posterior_router: bool = False,
        moe_num_domains: int = 3,
        moe_ordinary_shared_adapter_rank: int = 0,
        # Standard transformer & speedup hyperparameters
        max_position_embeddings: int = 2048,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        residual_init: str = "scaled",
        logit_softcap: float = 30.0,
        use_chunked_ce: bool = True,
        chunked_ce_size: int = 1024,
        mtp_steps: int = 0,
        mtp_loss_weight: float = 0.3,
        use_value_residual: bool = False,
        attn_output_gate: bool | str = False,
        kv_short_conv: int = 0,
        embed_norm: bool = False,
        # Core-v2 opt-in flags (all default off; with them off the forward pass is bit-identical).
        intra_doc_mask: bool = False,
        attn_value_residual: bool = False,
        attn_value_residual_per_head: bool = False,
        attn_value_residual_dynamic: bool = False,
        resid_dropout: float = 0.0,
        embed_dropout: float = 0.0,
        # Opt-in Wave-6/7 CPLM / Bifocal Induction Pointer Head (default off; sidecar-exportable for pure GGUF)
        use_cplm_head: bool = False,
        cplm_dim: int = 64,
        cplm_use_induction: bool = True,
        cplm_use_pmi_prior: bool = False,
        cplm_use_uncertainty_gate: bool = False,
        cplm_use_support_tilt: bool = False,
        cplm_use_novel_lexical_mem: bool = False,
        cplm_use_dirichlet_backoff: bool = False,
        cplm_use_mkn_backoff: bool = False,
        cplm_use_skip_bigram: bool = False,
        cplm_use_rich_lex_gate: bool = False,
        cplm_use_subword_morphology: bool = False,
        cplm_lexical_top_k: int = 32,
        cplm_copy_bias_offset: float = -2.2,
        cplm_sink_bias: float = 1.0,
        cplm_query_tile_size: int = 256,
        # Residual-pathway options (modded-nanogpt style). All default off; each changes inference math, so a model
        # trained with one is not exportable to Qwen3 / GGUF (the exporters refuse it).
        unet_skips: bool = False,  # first-half layer outputs -> mirrored second-half layer inputs, scalar gates init 0
        smear_gate: bool = False,  # previous token's embedding mixed into the current one (sigmoid gate, scale init 0)
        value_embeds: int = 0,  # k > 0: token-indexed value embeddings added to V of the first k and last k gqa layers
        # Opt-in Orrery-Delta 4-pillar flags (all default False/0 so Dense/MoE & GGUF are unchanged)
        use_adaptive_loop: bool = False,
        adaptive_loop_range: tuple[int, int] | list[int] | None = None,
        adaptive_max_passes: int = 0,
        adaptive_msg_rank: int = 64,
        adaptive_threshold: float = 0.5,
        use_delta_head: bool = False,
        delta_rank: int = 0,
        delta_suppress_context_repeats: bool = False,
        use_pkm_memory: bool = False,
        pkm_subkeys: int = 0,
        pkm_top_k: int = 0,
        pkm_dim: int = 0,
        pkm_device: str = "cpu",
        pkm_layer_idx: int | None = None,
        use_mental_compiler: bool = False,
        mental_compiler_hidden_dim: int = 0,
        mc_min_margin: float = 0.03,
        mc_uncertainty_threshold: float = 1.01,
        # Opt-in Orrery-v3 5-pillar flags (all default False so Dense/v1/v2 & GGUF stay identical)
        use_span_delta: bool = False,
        span_max_len: int = 64,
        use_boundary_deliberation: bool = False,
        deliberation_max_steps: int = 0,
        deliberation_boundary_ids: list[int] | None = None,
        deliberation_ponder_weight: float = 0.02,
        use_line_critic: bool = False,
        critic_min_margin: float = 0.025,
        critic_uncertainty_threshold: float = 0.88,
        critic_fault_ceiling: float = 0.35,
        use_key_ridge_vault: bool = False,
        key_ridge_lambda: float = 0.05,
        tie_word_embeddings: bool = True,
        mlp_act: str = "swiglu",
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        if mlp_act not in MLP_ACTS:
            raise ValueError(f"mlp_act must be one of {MLP_ACTS}, got {mlp_act!r}")
        self.mlp_act = str(mlp_act)
        self.num_prelude_layers = num_prelude_layers
        self.num_trunk_layers = num_trunk_layers
        self.num_coda_layers = num_coda_layers
        self.num_recursions = num_recursions
        self.max_recursions = max(max_recursions, num_recursions)

        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.deltanet_heads = deltanet_heads
        self.deltanet_head_dim = deltanet_head_dim
        self.deltanet_conv_kernel = deltanet_conv_kernel
        self.deltanet_chunk_size = deltanet_chunk_size
        if deltanet_decay_mode not in ("mamba2", "logsigmoid"):
            raise ValueError(
                f"deltanet_decay_mode must be 'mamba2' or 'logsigmoid', got {deltanet_decay_mode!r}"
            )
        self.deltanet_decay_mode = deltanet_decay_mode

        if trunk_layer_types is None:
            trunk_layer_types = ["gqa" for _ in range(num_trunk_layers)]
        if prelude_layer_types is None:
            prelude_layer_types = ["gqa" for _ in range(num_prelude_layers)]
        if coda_layer_types is None:
            coda_layer_types = ["gqa" for _ in range(num_coda_layers)]

        if len(trunk_layer_types) != num_trunk_layers:
            raise ValueError("len(trunk_layer_types) must equal num_trunk_layers")
        if len(prelude_layer_types) != num_prelude_layers:
            raise ValueError("len(prelude_layer_types) must equal num_prelude_layers")
        if len(coda_layer_types) != num_coda_layers:
            raise ValueError("len(coda_layer_types) must equal num_coda_layers")

        self.trunk_layer_types = list(trunk_layer_types)
        self.prelude_layer_types = list(prelude_layer_types)
        self.coda_layer_types = list(coda_layer_types)

        self.loop_lora_rank = loop_lora_rank
        self.use_loop_cond = bool(use_loop_cond)
        self.use_prelude_injection = use_prelude_injection
        self.use_mor_gating = use_mor_gating

        self.use_engram = use_engram
        self.engram_num_buckets = engram_num_buckets
        self.engram_dim = engram_dim
        self.engram_num_heads = engram_num_heads
        self.engram_conv_kernel = engram_conv_kernel
        self.engram_device = engram_device

        self.num_experts = num_experts
        self.num_experts_per_tok = min(num_experts_per_tok, max(1, num_experts))
        if self.mlp_act != "swiglu" and num_experts > 1:
            raise ValueError(f"mlp_act={self.mlp_act!r} is dense-only (num_experts must be 1)")
        self.shared_expert_intermediate_size = (
            shared_expert_intermediate_size
            if shared_expert_intermediate_size is not None
            else intermediate_size
        )
        self.router_aux_loss_coef = router_aux_loss_coef
        self.use_aux_loss_free_router = bool(use_aux_loss_free_router)
        speed = float(router_bias_update_speed)
        if not math.isfinite(speed) or speed < 0.0:
            raise ValueError(
                f"router_bias_update_speed must be finite and >= 0, got {router_bias_update_speed!r}"
            )
        self.router_bias_update_speed = speed
        if not isinstance(router_bias_mode, str) or router_bias_mode not in ROUTER_BIAS_MODES:
            raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {router_bias_mode!r}")
        self.router_bias_mode = str(router_bias_mode)
        if not isinstance(use_hero_router, bool):
            raise ValueError(f"use_hero_router must be a bool, got {use_hero_router!r}")  # noqa: TRY004
        if use_hero_router and num_experts <= 1:
            raise ValueError("use_hero_router=True requires num_experts > 1")
        self.use_hero_router = bool(use_hero_router)
        self.moe_use_domain_posterior_router = moe_use_domain_posterior_router
        self.moe_num_domains = moe_num_domains
        self.moe_ordinary_shared_adapter_rank = moe_ordinary_shared_adapter_rank

        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        if residual_init not in ("scaled", "uniform"):
            raise ValueError(f"residual_init must be 'scaled' or 'uniform', got {residual_init!r}")
        self.residual_init = residual_init
        self.logit_softcap = float(logit_softcap)
        self.use_chunked_ce = bool(use_chunked_ce)
        self.chunked_ce_size = int(chunked_ce_size)
        self.mtp_steps = int(mtp_steps)
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.use_value_residual = bool(use_value_residual)
        self.attn_output_gate = normalize_attn_output_gate(attn_output_gate)
        self.kv_short_conv = validate_kv_short_conv(kv_short_conv)
        self.embed_norm = bool(embed_norm)
        if (self.attn_output_gate or self.kv_short_conv) and "gqa" not in (
            self.prelude_layer_types + self.trunk_layer_types + self.coda_layer_types
        ):
            raise ValueError(
                "attn_output_gate / kv_short_conv act on 'gqa' layers only, but this model has no gqa layer "
                f"(layer types: {sorted(set(self.prelude_layer_types + self.trunk_layer_types + self.coda_layer_types))})"
            )

        self.intra_doc_mask = bool(intra_doc_mask)
        self.attn_value_residual = bool(attn_value_residual)
        self.attn_value_residual_per_head = attn_value_residual_per_head
        self.attn_value_residual_dynamic = attn_value_residual_dynamic
        self.resid_dropout = float(resid_dropout)
        self.embed_dropout = float(embed_dropout)
        self.use_cplm_head = use_cplm_head
        self.cplm_dim = cplm_dim
        self.cplm_use_induction = cplm_use_induction
        self.cplm_use_pmi_prior = cplm_use_pmi_prior
        self.cplm_use_uncertainty_gate = cplm_use_uncertainty_gate
        self.cplm_use_support_tilt = cplm_use_support_tilt
        self.cplm_use_novel_lexical_mem = cplm_use_novel_lexical_mem
        self.cplm_use_dirichlet_backoff = cplm_use_dirichlet_backoff
        self.cplm_use_mkn_backoff = cplm_use_mkn_backoff
        self.cplm_use_skip_bigram = cplm_use_skip_bigram
        self.cplm_use_rich_lex_gate = cplm_use_rich_lex_gate
        self.cplm_use_subword_morphology = cplm_use_subword_morphology
        self.cplm_lexical_top_k = cplm_lexical_top_k
        self.cplm_copy_bias_offset = (
            float(cplm_copy_bias_offset)
            if not isinstance(cplm_copy_bias_offset, bool) and isinstance(cplm_copy_bias_offset, (int, float))
            else cplm_copy_bias_offset
        )
        self.cplm_sink_bias = (
            float(cplm_sink_bias)
            if not isinstance(cplm_sink_bias, bool) and isinstance(cplm_sink_bias, (int, float))
            else cplm_sink_bias
        )
        self.cplm_query_tile_size = cplm_query_tile_size
        self.unet_skips = unet_skips
        self.smear_gate = smear_gate
        self.value_embeds = value_embeds
        self.use_adaptive_loop = use_adaptive_loop
        self.adaptive_loop_range = adaptive_loop_range
        self.adaptive_max_passes = adaptive_max_passes
        self.adaptive_msg_rank = adaptive_msg_rank
        self.adaptive_threshold = adaptive_threshold
        self.use_delta_head = use_delta_head
        self.delta_rank = delta_rank
        self.delta_suppress_context_repeats = bool(delta_suppress_context_repeats)
        self.use_pkm_memory = use_pkm_memory
        self.pkm_subkeys = pkm_subkeys
        self.pkm_top_k = pkm_top_k
        self.pkm_dim = pkm_dim
        self.pkm_device = pkm_device
        self.pkm_layer_idx = pkm_layer_idx
        self.use_mental_compiler = use_mental_compiler
        self.mental_compiler_hidden_dim = mental_compiler_hidden_dim
        self.mc_min_margin = float(mc_min_margin)
        self.mc_uncertainty_threshold = float(mc_uncertainty_threshold)
        self.use_span_delta = bool(use_span_delta)
        self.span_max_len = span_max_len
        self.use_boundary_deliberation = bool(use_boundary_deliberation)
        self.deliberation_max_steps = deliberation_max_steps
        self.deliberation_boundary_ids = deliberation_boundary_ids
        self.deliberation_ponder_weight = float(deliberation_ponder_weight)
        self.use_line_critic = bool(use_line_critic)
        self.critic_min_margin = float(critic_min_margin)
        self.critic_uncertainty_threshold = float(critic_uncertainty_threshold)
        self.critic_fault_ceiling = float(critic_fault_ceiling)
        self.use_key_ridge_vault = bool(use_key_ridge_vault)
        self.key_ridge_lambda = float(key_ridge_lambda)
        normalize_v3_config(self)
        normalize_delta_config(self)
        validate_core_v2_config(self)

        # Effective total layer count exposed for HF tooling introspection
        self.num_hidden_layers = (
            num_prelude_layers + num_trunk_layers * num_recursions + num_coda_layers
        )

        # Register trust_remote_code auto_map for direct Hugging Face Hub loading. Always the three local entries,
        # whatever the source config carried: an inherited cross-repository entry (``owner/repo--module.Class``)
        # or custom_pipelines would make a release load someone else's code.
        kwargs.pop("auto_map", None)
        kwargs.pop("custom_pipelines", None)
        kwargs["auto_map"] = {
            "AutoConfig": "configuration_orrery.OrreryConfig",
            "AutoModel": "modeling_orrery.OrreryModel",
            "AutoModelForCausalLM": "modeling_orrery.OrreryForCausalLM",
        }

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @classmethod
    def minimal_pretrain_core(
        cls,
        *,
        vocab_size: int = 32768,
        hidden_size: int = 512,
        intermediate_size: int = 1408,
        num_trunk_layers: int = 8,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int | None = None,
        trunk_layer_types: list[str] | None = None,
        deltanet_heads: int | None = None,
        deltanet_head_dim: int = 64,
        deltanet_conv_kernel: int = 4,
        deltanet_chunk_size: int = 64,
        deltanet_decay_mode: str = "mamba2",
        max_position_embeddings: int = 2048,
        rope_theta: float = 10000.0,
        chunked_ce_size: int = 1024,
        tie_word_embeddings: bool = True,
        **kwargs,
    ) -> "OrreryConfig":
        """Frozen minimal core config for pretraining (A2: dense GQA default, all add-ons/aux off)."""
        layers = list(trunk_layer_types) if trunk_layer_types is not None else ["gqa"] * int(num_trunk_layers)
        if len(layers) != int(num_trunk_layers):
            raise ValueError(
                f"Expected len(trunk_layer_types) == num_trunk_layers ({num_trunk_layers}), got {len(layers)}"
            )
        base_kwargs = dict(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            num_prelude_layers=0,
            num_trunk_layers=int(num_trunk_layers),
            num_coda_layers=0,
            num_recursions=1,
            max_recursions=1,
            num_attention_heads=int(num_attention_heads),
            num_key_value_heads=int(num_key_value_heads),
            head_dim=head_dim,
            deltanet_heads=int(num_attention_heads if deltanet_heads is None else deltanet_heads),
            deltanet_head_dim=int(deltanet_head_dim),
            deltanet_conv_kernel=int(deltanet_conv_kernel),
            deltanet_chunk_size=int(deltanet_chunk_size),
            deltanet_decay_mode=str(deltanet_decay_mode),
            trunk_layer_types=layers,
            loop_lora_rank=0,
            use_loop_cond=False,
            use_prelude_injection=False,
            use_mor_gating=False,
            use_engram=False,
            num_experts=1,
            num_experts_per_tok=1,
            shared_expert_intermediate_size=None,
            router_aux_loss_coef=0.0,
            router_bias_mode="sign",
            use_hero_router=False,
            moe_use_domain_posterior_router=False,
            moe_num_domains=3,
            moe_ordinary_shared_adapter_rank=0,
            max_position_embeddings=int(max_position_embeddings),
            rope_theta=float(rope_theta),
            logit_softcap=0.0,
            use_chunked_ce=True,
            chunked_ce_size=int(chunked_ce_size),
            mtp_steps=0,
            use_value_residual=False,
            attn_output_gate=False,
            kv_short_conv=0,
            embed_norm=False,
            intra_doc_mask=False,
            attn_value_residual=False,
            attn_value_residual_per_head=False,
            attn_value_residual_dynamic=False,
            resid_dropout=0.0,
            embed_dropout=0.0,
            use_cplm_head=False,
            cplm_use_uncertainty_gate=False,
            cplm_use_support_tilt=False,
            cplm_use_novel_lexical_mem=False,
            cplm_use_dirichlet_backoff=False,
            unet_skips=False,
            smear_gate=False,
            value_embeds=0,
            use_adaptive_loop=False,
            adaptive_loop_range=None,
            adaptive_max_passes=0,
            use_delta_head=False,
            delta_rank=0,
            delta_suppress_context_repeats=False,
            use_pkm_memory=False,
            use_mental_compiler=False,
            use_span_delta=False,
            use_boundary_deliberation=False,
            deliberation_max_steps=0,
            use_line_critic=False,
            use_key_ridge_vault=False,
            tie_word_embeddings=bool(tie_word_embeddings),
        )
        base_kwargs.update(kwargs)
        return cls(**base_kwargs)

    def effective_depth(self, num_recursions: int | None = None) -> int:
        r = self.num_recursions if num_recursions is None else num_recursions
        return self.num_prelude_layers + self.num_trunk_layers * r + self.num_coda_layers

    @property
    def has_delta_pillars(self) -> bool:
        return has_any_delta_pillar(self)

    @property
    def has_v3_pillars(self) -> bool:
        return has_any_v3_pillar(self)

    def pillar_summary(self) -> dict[str, Any]:
        return {
            "has_delta_pillars": bool(self.has_delta_pillars),
            "has_v3_pillars": bool(self.has_v3_pillars),
            "effective_depth": int(self.effective_depth()),
        }


OrreryConfig.register_for_auto_class()
