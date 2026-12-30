from __future__ import annotations

from modern_llm_lab.model import ModelConfig


def estimate_model_params(cfg: ModelConfig) -> dict[str, int]:
    """Exact analytical parameter count for ModernLLM (no tensor allocation needed)."""
    assert cfg.d_ff is not None
    head_dim = cfg.d_model // cfg.n_heads

    emb_params = cfg.vocab_size * cfg.d_model
    lm_head_params = 0 if cfg.tie_embeddings else cfg.vocab_size * cfg.d_model

    # Per-layer attention (Q, K, V, O) + SwiGLU (gate, up, down) + 2 RMSNorms
    attn_per_layer = (
        cfg.d_model * (cfg.n_heads * head_dim)
        + 2 * cfg.d_model * (cfg.n_kv_heads * head_dim)
        + (cfg.n_heads * head_dim) * cfg.d_model
    )
    ffn_per_layer = 3 * cfg.d_model * cfg.d_ff
    norm_per_layer = 2 * cfg.d_model

    transformer_params = cfg.n_layers * (attn_per_layer + ffn_per_layer + norm_per_layer)
    final_norm_params = cfg.d_model
    total_params = emb_params + transformer_params + final_norm_params + lm_head_params
    non_emb_params = transformer_params + final_norm_params

    return {
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "emb_params": emb_params,
        "per_layer_params": attn_per_layer + ffn_per_layer + norm_per_layer,
    }


def estimate_flops_per_step(
    cfg: ModelConfig,
    batch_size: int,
    seq_len: int,
) -> dict[str, float]:
    """Exact forward & training FLOPs (2*M*K*N per matmul) vs. the 6ND rule."""
    assert cfg.d_ff is not None
    head_dim = cfg.d_model // cfg.n_heads
    tokens = batch_size * seq_len

    # 1. Attention linear projections (Q, K, V, O)
    q_flops = 2 * tokens * cfg.d_model * (cfg.n_heads * head_dim)
    kv_flops = 2 * (2 * tokens * cfg.d_model * (cfg.n_kv_heads * head_dim))
    o_flops = 2 * tokens * (cfg.n_heads * head_dim) * cfg.d_model

    # 2. Attention score matmul (Q @ K^T) + value aggregation (P @ V): 4 * B * H * T^2 * d_h
    sdpa_flops = 4 * batch_size * cfg.n_heads * (seq_len**2) * head_dim

    # 3. SwiGLU FFN (3 linear layers: gate, up, down)
    ffn_flops = 3 * (2 * tokens * cfg.d_model * cfg.d_ff)

    # 4. Output LM head (d_model -> vocab_size)
    lm_head_flops = 2 * tokens * cfg.d_model * cfg.vocab_size

    per_layer_fwd = q_flops + kv_flops + o_flops + sdpa_flops + ffn_flops
    forward_flops = cfg.n_layers * per_layer_fwd + lm_head_flops
    # Backward pass is ~2x forward -> full training step is ~3x forward
    train_step_flops = 3.0 * forward_flops

    # Classic Chinchilla / Kaplan approximation: 6 * N_active * tokens
    n_active = estimate_model_params(cfg)["non_emb_params"] + cfg.d_model * cfg.vocab_size
    approx_6nd_flops = 6.0 * n_active * tokens

    return {
        "forward_flops": float(forward_flops),
        "train_step_flops": float(train_step_flops),
        "approx_6nd_flops": float(approx_6nd_flops),
        "sdpa_share_pct": float(100.0 * (cfg.n_layers * sdpa_flops) / forward_flops),
    }


def estimate_memory_mb(
    cfg: ModelConfig,
    batch_size: int,
    seq_len: int,
) -> dict[str, float]:
    """Static training memory (fp32 master + grads + AdamW m/v = 16 B/param) & bf16 KV-Cache."""
    n_params = estimate_model_params(cfg)["total_params"]
    head_dim = cfg.d_model // cfg.n_heads
    mib = 1024.0**2

    weights_mb = (n_params * 4) / mib
    grads_mb = (n_params * 4) / mib
    adamw_states_mb = (n_params * 8) / mib  # m + v in fp32
    kv_cache_bf16_mb = (
        2 * cfg.n_layers * batch_size * cfg.n_kv_heads * seq_len * head_dim * 2
    ) / mib

    return {
        "weights_fp32_mb": weights_mb,
        "grads_fp32_mb": grads_mb,
        "adamw_states_mb": adamw_states_mb,
        "total_static_train_mb": weights_mb + grads_mb + adamw_states_mb,
        "kv_cache_bf16_mb": kv_cache_bf16_mb,
    }
