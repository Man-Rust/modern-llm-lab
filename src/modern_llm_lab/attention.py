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


class KVCache:
    """Pre-allocated per-layer KV-Cache for zero-copy autoregressive decoding."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.max_seq_len = max_seq_len
        shape = (batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]
        self.v_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]
        self.seq_len = 0

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V slice into cache and return full [0 : start_pos + T] view."""
        t_new = k.shape[2]
        end_pos = start_pos + t_new
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV-Cache overflow: end_pos ({end_pos}) > max_seq_len ({self.max_seq_len})"
            )
        self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = k
        self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = v
        return (
            self.k_cache[layer_idx][:, :, :end_pos, :],
            self.v_cache[layer_idx][:, :, :end_pos, :],
        )


def _causal_mask_for_cache(
    q_len: int,
    kv_len: int,
    start_pos: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask (True = attend) for chunked prefill when start_pos > 0."""
    q_pos = torch.arange(start_pos, start_pos + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
    return k_pos <= q_pos


class GroupedQueryAttention(nn.Module):
    """Modern Causal Grouped-Query Attention (GQA) with RoPE, KV-Cache, and SDPA."""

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

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        B, T, C = x.shape

        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Rotate Q and K at their true sequence positions [start_pos : start_pos + T]
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        # Store compact KV heads BEFORE repeating across Q groups (saves 4x memory!)
        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v, start_pos=start_pos)

        k_full = repeat_kv(k, self.n_rep)
        v_full = repeat_kv(v, self.n_rep)
        kv_len = k_full.shape[2]

        if kv_cache is None or (start_pos == 0 and T == kv_len):
            # Training or initial full-prompt prefill
            out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
        elif T == 1:
            # Fast single-token decode: new token can attend to all cached tokens
            out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
        else:
            # Chunked multi-token prefill with existing cache: bottom-right causal mask
            mask = _causal_mask_for_cache(T, kv_len, start_pos, device=x.device)
            out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.w_o(out)
