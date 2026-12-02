"""Parameter-matched Standard Dense Transformer baseline (Llama-style RoPE + SwiGLU + AdamW).

Used strictly as an honest apples-to-apples control against Astra-MCR at matched
unique parameter count, vocabulary, data stream, and GPU budget.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_astra_mcr import RMSNorm, RotaryEmbedding, SwiGLUFFN, apply_rope


class DenseBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, intermediate_size: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.num_kv_groups = num_heads // num_kv_heads

        self.attn_norm = RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

        self.ffn_norm = RMSNorm(hidden_size)
        self.ffn = SwiGLUFFN(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.attn_norm(x)
        q = apply_rope(self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(y.transpose(1, 2).reshape(bsz, seq_len, dim))
        return x + self.ffn(self.ffn_norm(x))


class StandardDenseBaseline(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        max_position_embeddings: int = 2048,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.rotary_emb = RotaryEmbedding(hidden_size // num_heads, max_position_embeddings)
        self.layers = nn.ModuleList(
            [DenseBlock(hidden_size, num_heads, num_kv_heads, intermediate_size) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(pos, dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().float().view(-1, logits.size(-1)),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        return logits, loss
