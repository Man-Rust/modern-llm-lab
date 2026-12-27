from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama 3 / Qwen / DeepSeek style).

    Skips mean subtraction and bias shift; upcasts to float32 internally so
    bfloat16/float16 inputs never overflow when squaring.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_fp32 * rms_inv * self.weight.to(torch.float32)
        return out.to(in_dtype)


def compute_swiglu_hidden_dim(d_model: int, multiple_of: int = 64) -> int:
    """Compute parameter-matched SwiGLU hidden dim (~8/3 * d_model), rounded for hardware."""
    raw_dim = int(8 * d_model / 3)
    return ((raw_dim + multiple_of - 1) // multiple_of) * multiple_of


class SwiGLU(nn.Module):
    """Gated Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x)), bias-free."""

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        multiple_of: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = (
            d_ff
            if d_ff is not None
            else compute_swiglu_hidden_dim(d_model, multiple_of=multiple_of)
        )
        self.w_gate = nn.Linear(d_model, self.d_ff, bias=False)
        self.w_up = nn.Linear(d_model, self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
