from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from modern_llm_lab.attention import _causal_mask_for_cache
from modern_llm_lab.layers import RMSNorm
from modern_llm_lab.rope import apply_rotary_emb


class MLACache:
    """Compressed DeepSeek-style KV-Cache: stores only (c_kv, k_rope) per token."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        max_seq_len: int,
        d_kv_latent: int,
        d_rope: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.max_seq_len = max_seq_len
        self.c_kv_cache = [
            torch.zeros((batch_size, max_seq_len, d_kv_latent), dtype=dtype, device=device)
            for _ in range(n_layers)
        ]
        self.k_rope_cache = [
            torch.zeros((batch_size, 1, max_seq_len, d_rope), dtype=dtype, device=device)
            for _ in range(n_layers)
        ]
        self.seq_len = 0

    def update(
        self,
        layer_idx: int,
        c_kv: torch.Tensor,
        k_rope: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_new = c_kv.shape[1]
        end_pos = start_pos + t_new
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"MLACache overflow: end_pos ({end_pos}) > max_seq_len ({self.max_seq_len})"
            )
        self.c_kv_cache[layer_idx][:, start_pos:end_pos, :] = c_kv
        self.k_rope_cache[layer_idx][:, :, start_pos:end_pos, :] = k_rope
        return (
            self.c_kv_cache[layer_idx][:, :end_pos, :],
            self.k_rope_cache[layer_idx][:, :, :end_pos, :],
        )


class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) with Decoupled RoPE.

    Instead of caching full per-head K and V tensors, compresses KV into a small
    latent vector c_kv (plus one shared RoPE key vector k_rope), slashing KV-Cache
    memory by up to ~90% at long context lengths.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_nope: int,
        d_rope: int,
        d_v: int,
        d_kv_latent: int,
        d_q_latent: int | None = None,
    ) -> None:
        super().__init__()
        if d_rope % 2 != 0:
            raise ValueError(f"d_rope must be even for RoPE, got {d_rope}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_v = d_v
        self.d_kv_latent = d_kv_latent
        self.d_q_latent = d_q_latent if d_q_latent is not None else d_model // 2

        # Query low-rank compression -> content (NoPE) + position (RoPE)
        self.w_dq = nn.Linear(d_model, self.d_q_latent, bias=False)
        self.q_norm = RMSNorm(self.d_q_latent)
        self.w_uq = nn.Linear(self.d_q_latent, n_heads * d_nope, bias=False)
        self.w_qr = nn.Linear(self.d_q_latent, n_heads * d_rope, bias=False)

        # KV low-rank compression (ONLY c_kv and shared k_rope get cached!)
        self.w_dkv = nn.Linear(d_model, d_kv_latent, bias=False)
        self.kv_norm = RMSNorm(d_kv_latent)
        self.w_uk = nn.Linear(d_kv_latent, n_heads * d_nope, bias=False)
        self.w_uv = nn.Linear(d_kv_latent, n_heads * d_v, bias=False)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)  # 1 shared RoPE key head

        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mla_cache: MLACache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape

        # 1. Compressed Query -> (q_nope, q_rope)
        c_q = self.q_norm(self.w_dq(x))
        q_nope = self.w_uq(c_q).view(B, T, self.n_heads, self.d_nope).transpose(1, 2)
        q_rope = self.w_qr(c_q).view(B, T, self.n_heads, self.d_rope).transpose(1, 2)
        q_rope = apply_rotary_emb(q_rope, cos, sin)
        q = torch.cat([q_nope, q_rope], dim=-1)  # (B, n_heads, T, d_nope + d_rope)

        # 2. Compressed KV latent + shared RoPE key
        c_kv = self.kv_norm(self.w_dkv(x))  # (B, T, d_kv_latent)
        k_rope = self.w_kr(x).view(B, T, 1, self.d_rope).transpose(1, 2)  # (B, 1, T, d_rope)
        k_rope = apply_rotary_emb(k_rope, cos, sin)

        # 3. Cache ONLY tiny (c_kv, k_rope)
        if mla_cache is not None:
            c_kv, k_rope = mla_cache.update(layer_idx, c_kv, k_rope, start_pos=start_pos)

        kv_len = c_kv.shape[1]

        # 4. Up-project cached latent into full multi-head K_nope and V
        k_nope = self.w_uk(c_kv).view(B, kv_len, self.n_heads, self.d_nope).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, kv_len, self.n_heads, self.d_v).transpose(1, 2)
        k_rope_exp = k_rope.expand(B, self.n_heads, kv_len, self.d_rope)
        k = torch.cat([k_nope, k_rope_exp], dim=-1)  # (B, n_heads, kv_len, d_nope + d_rope)

        # 5. Causal SDPA (auto-scales by 1 / sqrt(d_nope + d_rope))
        if mla_cache is None or (start_pos == 0 and T == kv_len):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            mask = _causal_mask_for_cache(T, kv_len, start_pos, device=x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.w_o(out)
