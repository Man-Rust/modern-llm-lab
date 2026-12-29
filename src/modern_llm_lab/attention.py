from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from modern_llm_lab.rope import apply_rotary_emb


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand K/V heads from (B, n_kv_heads, T, head_dim) to match all Q heads."""
    if n_rep == 1:
        return x
    B, n_kv_heads, T, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(B, n_kv_heads, n_rep, T, head_dim)
        .reshape(B, n_kv_heads * n_rep, T, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    """Modern Causal Grouped-Query Attention (GQA) with RoPE and Flash SDPA.

    - n_kv_heads == n_heads -> standard Multi-Head Attention (MHA)
    - 1 < n_kv_heads < n_heads -> Grouped-Query Attention (GQA, Llama 3 / Qwen)
    - n_kv_heads == 1 -> Multi-Query Attention (MQA)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads

        # Bias-free projections (K and V are smaller when n_kv_heads < n_heads!)
        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = x.shape

        # Project and split into heads: (B, n_heads, T, head_dim)
        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Rotate Q and K only (injects relative position without touching V)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        # Share each K/V head across its group of Q heads
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # Built-in fused causal attention (uses exact head_dim**-0.5 scaling)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # Merge heads back to (B, T, d_model) and project out
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.w_o(out)
