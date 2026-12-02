"""Hugging Face PretrainedConfig for Astra-MCR."""
from __future__ import annotations

from transformers import PretrainedConfig


class AstraMCRConfig(PretrainedConfig):
    """Configuration class for Astra-MCR (Modular Conditional-Memory & Recursive-Depth Hybrid).

    Architecture overview:
      1. Token embedding + Engram Conditional Memory (hashed N-gram table, optionally
         offloaded to host CPU RAM with gated residual fusion).
      2. Prelude stack (`num_prelude_layers` layers).
      3. Shared Recursive Trunk (`num_trunk_layers` unique layers, looped `num_recursions`
         times with Huginn-style prelude input injection, per-loop FiLM + low-rank
         modulation, and optional Mixture-of-Recursions token gating).
      4. Coda stack (`num_coda_layers` layers) + RMSNorm + LM head.
      5. Within each stack, layers follow a configurable hybrid pattern (default 3:1
         Gated DeltaNet linear recurrence to Full RoPE GQA attention) and optional
         pluggable FlexOlmo sparse SwiGLU experts.
    """

    model_type = "astra_mcr"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        intermediate_size: int = 2048,
        num_prelude_layers: int = 1,
        num_trunk_layers: int = 4,
        num_coda_layers: int = 1,
        num_recursions: int = 4,
        max_recursions: int = 8,
        # Attention & Gated DeltaNet layout
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        head_dim: int | None = None,
        deltanet_heads: int = 12,
        deltanet_head_dim: int = 64,
        deltanet_conv_kernel: int = 4,
        deltanet_chunk_size: int = 32,
        deltanet_decay_mode: str = "mamba2",
        trunk_layer_types: list[str] | None = None,
        prelude_layer_types: list[str] | None = None,
        coda_layer_types: list[str] | None = None,
        # Recursive depth conditioning
        loop_lora_rank: int = 16,
        use_prelude_injection: bool = True,
        use_mor_gating: bool = True,
        # Engram Conditional Memory (host-RAM offloadable)
        use_engram: bool = True,
        engram_num_buckets: int = 262144,
        engram_dim: int = 256,
        engram_num_heads: int = 4,
        engram_conv_kernel: int = 3,
        engram_device: str = "auto",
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
        logit_softcap: float = 0.0,
        use_chunked_ce: bool = True,
        chunked_ce_size: int = 1024,
        mtp_steps: int = 0,
        mtp_loss_weight: float = 0.3,
        use_value_residual: bool = False,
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

        # Default 3:1 Gated DeltaNet + Full GQA pattern in trunk
        if trunk_layer_types is None:
            trunk_layer_types = [
                "gqa" if (i + 1) % 4 == 0 else "deltanet"
                for i in range(num_trunk_layers)
            ]
            if "gqa" not in trunk_layer_types and num_trunk_layers > 0:
                trunk_layer_types[-1] = "gqa"
        if prelude_layer_types is None:
            prelude_layer_types = ["deltanet" for _ in range(num_prelude_layers)]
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
        self.logit_softcap = float(logit_softcap)
        self.use_chunked_ce = bool(use_chunked_ce)
        self.chunked_ce_size = int(chunked_ce_size)
        self.mtp_steps = int(mtp_steps)
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.use_value_residual = bool(use_value_residual)

        # Effective total layer count exposed for HF tooling introspection
        self.num_hidden_layers = (
            num_prelude_layers + num_trunk_layers * num_recursions + num_coda_layers
        )

        # Register trust_remote_code auto_map for direct Hugging Face Hub loading
        auto_map = kwargs.pop("auto_map", None) or {
            "AutoConfig": "configuration_astra_mcr.AstraMCRConfig",
            "AutoModel": "modeling_astra_mcr.AstraMCRModel",
            "AutoModelForCausalLM": "modeling_astra_mcr.AstraMCRForCausalLM",
        }
        kwargs["auto_map"] = auto_map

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


AstraMCRConfig.register_for_auto_class()
