import torch
import torch.nn.functional as F

from modern_llm_lab.layers import RMSNorm, SwiGLU, compute_swiglu_hidden_dim


def test_rmsnorm_matches_pytorch_functional() -> None:
    torch.manual_seed(42)
    B, T, C = 2, 16, 128
    x = torch.randn(B, T, C)

    norm = RMSNorm(d_model=C, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(C))

    out_ours = norm(x)
    out_ref = F.rms_norm(x, (C,), norm.weight, eps=1e-6)
    torch.testing.assert_close(out_ours, out_ref, rtol=1e-5, atol=1e-6)


def test_rmsnorm_is_scale_invariant() -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 8, 64)
    norm = RMSNorm(d_model=64, eps=1e-8)

    out_1 = norm(x)
    out_10 = norm(x * 10.0)
    torch.testing.assert_close(out_1, out_10, rtol=1e-4, atol=1e-5)


def test_rmsnorm_handles_large_bfloat16_without_overflow() -> None:
    # Large bf16 values squared in bf16 can overflow; float32 upcast prevents NaN
    x = (torch.randn(2, 8, 64) * 1e3).to(torch.bfloat16)
    norm = RMSNorm(d_model=64).to(torch.bfloat16)

    out = norm(x)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


def test_swiglu_hidden_dim_shape_budget_and_gradients() -> None:
    torch.manual_seed(0)
    d_model = 256
    d_ff = compute_swiglu_hidden_dim(d_model, multiple_of=64)
    assert d_ff % 64 == 0
    assert d_ff == 704  # int(8 * 256 / 3) = 682 -> rounded up to 704

    ffn = SwiGLU(d_model=d_model)
    # Parameter count should closely match a standard 2-layer 4*d_model MLP (8 * d^2)
    swiglu_params = sum(p.numel() for p in ffn.parameters())
    classic_mlp_params = 2 * d_model * (4 * d_model)
    assert abs(swiglu_params - classic_mlp_params) / classic_mlp_params < 0.05

    x = torch.randn(2, 12, d_model, requires_grad=True)
    y = ffn(x)
    assert y.shape == (2, 12, d_model)

    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in ffn.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
