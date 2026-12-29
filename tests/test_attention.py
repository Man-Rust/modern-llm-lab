import torch
import torch.nn.functional as F

from modern_llm_lab.attention import GroupedQueryAttention, repeat_kv
from modern_llm_lab.rope import RotaryEmbedding, apply_rotary_emb


def test_rope_preserves_vector_norms() -> None:
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=32, max_seq_len=64)
    x = torch.randn(2, 4, 16, 32)
    cos, sin = rope(seq_len=16)

    x_rot = apply_rotary_emb(x, cos, sin)
    torch.testing.assert_close(
        x.norm(dim=-1),
        x_rot.norm(dim=-1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_rope_dot_product_depends_only_on_relative_distance() -> None:
    """Core RoPE proof: dot(R_m q, R_n k) == dot(R_{m+d} q, R_{n+d} k)."""
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=64, max_seq_len=128)
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)

    # Compare positions (m=5, n=2) vs shifted positions (m=35, n=32) — same gap of 3!
    cos_m1, sin_m1 = rope(seq_len=1, start_pos=5)
    cos_n1, sin_n1 = rope(seq_len=1, start_pos=2)
    dot_1 = (apply_rotary_emb(q, cos_m1, sin_m1) * apply_rotary_emb(k, cos_n1, sin_n1)).sum()

    cos_m2, sin_m2 = rope(seq_len=1, start_pos=35)
    cos_n2, sin_n2 = rope(seq_len=1, start_pos=32)
    dot_2 = (apply_rotary_emb(q, cos_m2, sin_m2) * apply_rotary_emb(k, cos_n2, sin_n2)).sum()

    torch.testing.assert_close(dot_1, dot_2, rtol=1e-5, atol=1e-5)


def test_gqa_matches_manual_causal_attention() -> None:
    """Verify GroupedQueryAttention matches explicit head_dim**-0.5 causal math."""
    torch.manual_seed(7)
    B, T, d_model, n_heads, n_kv_heads = 2, 10, 64, 8, 2
    head_dim = d_model // n_heads

    rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=32)
    attn = GroupedQueryAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads)
    x = torch.randn(B, T, d_model)
    cos, sin = rope(seq_len=T)

    out_fast = attn(x, cos, sin)

    # Manual reference calculation
    q = attn.w_q(x).view(B, T, n_heads, head_dim).transpose(1, 2)
    k = attn.w_k(x).view(B, T, n_kv_heads, head_dim).transpose(1, 2)
    v = attn.w_v(x).view(B, T, n_kv_heads, head_dim).transpose(1, 2)
    q = apply_rotary_emb(q, cos, sin)
    k = apply_rotary_emb(k, cos, sin)
    k = repeat_kv(k, n_heads // n_kv_heads)
    v = repeat_kv(v, n_heads // n_kv_heads)

    scores = (q @ k.transpose(-2, -1)) * (head_dim**-0.5)
    future_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(future_mask, float("-inf"))
    manual = F.softmax(scores, dim=-1) @ v
    out_manual = attn.w_o(manual.transpose(1, 2).contiguous().view(B, T, d_model))

    torch.testing.assert_close(out_fast, out_manual, rtol=1e-5, atol=1e-5)


def test_gqa_is_strictly_causal() -> None:
    """Mutating future tokens must NOT change any earlier token's output."""
    torch.manual_seed(13)
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    attn = GroupedQueryAttention(d_model=64, n_heads=4, n_kv_heads=2)

    x1 = torch.randn(1, 12, 64)
    x2 = x1.clone()
    x2[:, 5:, :] = 999.0  # Corrupt everything from position 5 onward

    cos, sin = rope(seq_len=12)
    y1 = attn(x1, cos, sin)
    y2 = attn(x2, cos, sin)

    # Positions 0..4 must be identical (zero peeking into the future!)
    torch.testing.assert_close(y1[:, :5, :], y2[:, :5, :], rtol=1e-5, atol=1e-5)


def test_gqa_param_savings_and_gradients() -> None:
    mha = GroupedQueryAttention(d_model=128, n_heads=8, n_kv_heads=8)
    gqa = GroupedQueryAttention(d_model=128, n_heads=8, n_kv_heads=2)

    kv_mha = mha.w_k.weight.numel() + mha.w_v.weight.numel()
    kv_gqa = gqa.w_k.weight.numel() + gqa.w_v.weight.numel()
    assert kv_mha == 4 * kv_gqa

    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    cos, sin = rope(seq_len=8)
    x = torch.randn(2, 8, 128, requires_grad=True)
    gqa(x, cos, sin).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in gqa.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
