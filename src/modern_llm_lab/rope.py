from __future__ import annotations

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embeddings (RoPE) using Llama's rotate-half layout."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # Different rotation speeds for each 2D pair (fast -> slow, like clock hands)
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)   # (max_seq_len, head_dim)

        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(
        self,
        seq_len: int,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) slices of shape (seq_len, head_dim)."""
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"Sequence end ({end_pos}) exceeds max_seq_len ({self.max_seq_len})"
            )
        return self.cos[start_pos:end_pos], self.sin[start_pos:end_pos]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split last dim in half: [x1, x2] -> [-x2, x1] for 2D rotation."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to Q or K tensor of shape (B, n_heads, T, head_dim)."""
    in_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    # Broadcast (T, head_dim) -> (1, 1, T, head_dim)
    cos_b = cos.unsqueeze(0).unsqueeze(0).to(torch.float32)
    sin_b = sin.unsqueeze(0).unsqueeze(0).to(torch.float32)
    out = (x_fp32 * cos_b) + (_rotate_half(x_fp32) * sin_b)
    return out.to(in_dtype)
