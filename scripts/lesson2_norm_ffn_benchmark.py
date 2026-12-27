import time

import torch
import torch.nn as nn

from modern_llm_lab.layers import RMSNorm, SwiGLU


class ClassicMLP(nn.Module):
    """2019 GPT-2 style 2-layer MLP (Linear -> GELU -> Linear)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def bench(module: nn.Module, x: torch.Tensor, runs: int = 50) -> float:
    with torch.no_grad():
        for _ in range(5):
            _ = module(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = module(x)
        return (time.perf_counter() - t0) / runs * 1000.0  # ms


def main() -> None:
    torch.manual_seed(42)
    B, T, d_model = 4, 128, 512
    x = torch.randn(B, T, d_model)

    ln = nn.LayerNorm(d_model)
    rms = RMSNorm(d_model)

    ln_ms = bench(ln, x, runs=200)
    rms_ms = bench(rms, x, runs=200)

    print("=== 1. Normalization Comparison (B=4, T=128, d_model=512) ===")
    print(f"LayerNorm (2019 GPT-2) | Params: {sum(p.numel() for p in ln.parameters()):,} | Mean: {ln_ms:.3f} ms")
    print(f"RMSNorm   (2025 Llama) | Params: {sum(p.numel() for p in rms.parameters()):,} | Mean: {rms_ms:.3f} ms")

    classic = ClassicMLP(d_model)
    swiglu = SwiGLU(d_model)

    classic_ms = bench(classic, x, runs=40)
    swiglu_ms = bench(swiglu, x, runs=40)

    print(f"\n=== 2. Feed-Forward Comparison (d_model={d_model}, SwiGLU d_ff={swiglu.d_ff}) ===")
    print(f"GPT-2 GELU MLP (2 mats) | Params: {sum(p.numel() for p in classic.parameters()):,} | Mean: {classic_ms:.3f} ms")
    print(f"Llama SwiGLU   (3 mats) | Params: {sum(p.numel() for p in swiglu.parameters()):,} | Mean: {swiglu_ms:.3f} ms")


if __name__ == "__main__":
    main()
