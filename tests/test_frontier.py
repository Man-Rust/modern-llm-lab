import torch

from modern_llm_lab.mla import MLACache, MultiHeadLatentAttention
from modern_llm_lab.moe import SparseMoE
from modern_llm_lab.rope import RotaryEmbedding


def test_sparse_moe_shape_active_params_and_gradients() -> None:
    torch.manual_seed(42)
    moe = SparseMoE(d_model=64, n_experts=8, top_k=2, d_ff_expert=64, use_shared_expert=True)
    total_p, active_p = moe.count_parameters()
    # 8 routed + 1 shared = 9 experts total; only 2 routed + 1 shared = 3 active
    assert active_p < total_p * 0.4

    x = torch.randn(2, 16, 64, requires_grad=True)
    y, aux_loss = moe(x)
    assert y.shape == x.shape
    assert aux_loss.ndim == 0
    assert aux_loss.item() >= 0.9

    (y.sum() + 0.01 * aux_loss).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert moe.router.weight.grad is not None and torch.isfinite(moe.router.weight.grad).all()


def test_sparse_moe_aux_loss_penalizes_router_collapse() -> None:
    """Uniform routing should yield aux_loss ~ 1.0; collapsed routing -> ~ n_experts."""
    torch.manual_seed(0)
    moe = SparseMoE(d_model=32, n_experts=8, top_k=1, d_ff_expert=32, use_shared_expert=False)
    x = torch.randn(4, 32, 32)

    # Force router to strongly prefer Expert 0 for every token
    with torch.no_grad():
        moe.router.weight.zero_()
        x_bias = torch.ones(4, 32, 32)
        moe.router.weight[0].fill_(10.0)
        _, collapsed_loss = moe(x_bias)

    # Force near-uniform logits
    with torch.no_grad():
        moe.router.weight.zero_()
        _, uniform_loss = moe(x)

    assert collapsed_loss.item() > 7.5  # Near E = 8.0
    assert abs(uniform_loss.item() - 1.0) < 0.05


def test_mla_is_strictly_causal() -> None:
    torch.manual_seed(7)
    d_rope = 16
    rope = RotaryEmbedding(head_dim=d_rope, max_seq_len=64)
    mla = MultiHeadLatentAttention(
        d_model=64, n_heads=4, d_nope=16, d_rope=d_rope, d_v=16, d_kv_latent=16
    ).eval()

    x1 = torch.randn(1, 12, 64)
    x2 = x1.clone()
    x2[:, 5:, :] = 999.0

    cos, sin = rope(seq_len=12)
    y1 = mla(x1, cos, sin)
    y2 = mla(x2, cos, sin)
    torch.testing.assert_close(y1[:, :5, :], y2[:, :5, :], rtol=1e-5, atol=1e-5)


def test_mla_cache_matches_uncached_forward_exactly() -> None:
    torch.manual_seed(13)
    B, T, d_model, d_rope, d_kv_latent = 2, 12, 64, 16, 16
    rope = RotaryEmbedding(head_dim=d_rope, max_seq_len=64)
    mla = MultiHeadLatentAttention(
        d_model=d_model, n_heads=4, d_nope=16, d_rope=d_rope, d_v=16, d_kv_latent=d_kv_latent
    ).eval()

    x = torch.randn(B, T, d_model)
    cos_full, sin_full = rope(seq_len=T, start_pos=0)
    y_full = mla(x, cos_full, sin_full)

    # Incremental: prefill [0:6], chunk [6:11], decode 1 token [11:12]
    cache = MLACache(n_layers=1, batch_size=B, max_seq_len=64, d_kv_latent=d_kv_latent, d_rope=d_rope)
    c1, s1 = rope(seq_len=6, start_pos=0)
    y1 = mla(x[:, 0:6], c1, s1, mla_cache=cache, layer_idx=0, start_pos=0)

    c2, s2 = rope(seq_len=5, start_pos=6)
    y2 = mla(x[:, 6:11], c2, s2, mla_cache=cache, layer_idx=0, start_pos=6)

    c3, s3 = rope(seq_len=1, start_pos=11)
    y3 = mla(x[:, 11:12], c3, s3, mla_cache=cache, layer_idx=0, start_pos=11)

    y_cached = torch.cat([y1, y2, y3], dim=1)
    torch.testing.assert_close(y_full, y_cached, rtol=1e-4, atol=1e-4)
