"""Hugging Face PretrainedConfig for Orrery."""
from __future__ import annotations

from transformers import PretrainedConfig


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


class OrreryConfig(PretrainedConfig):
    """Configuration class for Orrery (Consumer-Hardware-Native Modular Language Model).

    Default backbone reflects our controlled multi-seed RTX 5070 Ti ablations:
      - RoPE Grouped-Query Attention with QK-RMSNorm, SwiGLU FFN, and Logit Softcap.
      - First-class FLA-fused Mamba-2 Gated DeltaNet (`"deltanet"` in `trunk_layer_types`)
        for `Orrery-Long` (`8k+` context) variants with 2x-3x smaller KV cache.
      - Losslessly attachable Host-RAM Engram Conditional Memory (`use_engram=True`) and
        zero-sync FlexOlmo sparse experts (`num_experts > 1`) for 1B / 3B / 9B scaling.
      - Optional post-pretraining recursive depth (`num_recursions > 1`) with per-loop FiLM/LoRA.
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
        tie_word_embeddings: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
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

        # Default RoPE GQA backbone (attention-only layers; weight-tied recursion is the separate num_recursions setting, and embeddings are tied by default) (proven winner at seq<=2048; pass explicit 'deltanet' list for Orrery-Long)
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
        self.shared_expert_intermediate_size = (
            shared_expert_intermediate_size
            if shared_expert_intermediate_size is not None
            else intermediate_size
        )
        self.router_aux_loss_coef = router_aux_loss_coef

        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        # Init of residual-stream output projections (attention `o_proj`, FFN / expert `down_proj`):
        #   "scaled"  -> std = initializer_range / sqrt(2 * effective depth)  (GPT-2 scheme, default)
        #   "uniform" -> std = initializer_range, same as every other Linear (pre-2026-11-28 behaviour)
        # Only affects freshly initialised weights; loading a checkpoint is unaffected.
        if residual_init not in ("scaled", "uniform"):
            raise ValueError(f"residual_init must be 'scaled' or 'uniform', got {residual_init!r}")
        self.residual_init = residual_init
        self.logit_softcap = float(logit_softcap)
        self.use_chunked_ce = bool(use_chunked_ce)
        self.chunked_ce_size = int(chunked_ce_size)
        self.mtp_steps = int(mtp_steps)
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.use_value_residual = bool(use_value_residual)
        # Opt-in architecture features (all off by default; flags-off models are unchanged):
        #   attn_output_gate -> gate 2*sigmoid(W_g x + b_g) on the GQA output before o_proj. False = off,
        #                       "headwise" (one gate per head) or "elementwise" (per head channel);
        #                       True is accepted as "elementwise", "off"/None as False
        #   kv_short_conv    -> depthwise causal conv of this kernel size on the K and V projections (0 = off)
        #   embed_norm       -> RMSNorm on the token embeddings before the first block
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

    def effective_depth(self, num_recursions: int | None = None) -> int:
        r = self.num_recursions if num_recursions is None else num_recursions
        return self.num_prelude_layers + self.num_trunk_layers * r + self.num_coda_layers


OrreryConfig.register_for_auto_class()
