import time

import torch

from modern_llm_lab.attention import GroupedQueryAttention
from modern_llm_lab.rope import RotaryEmbedding, apply_rotary_emb


def kv_cache_mb(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    bytes_per_elem: int = 2,  # bfloat16 / fp16
) -> float:
    """Memory (MB) for 1 sequence's K+V cache across all layers."""
    total_bytes = 2 * n_layers * n_kv_heads * seq_len * head_dim * bytes_per_elem
    return total_bytes / (1024**2)


def main() -> None:
    torch.manual_seed(42)

    # 1. Live proof of RoPE's relative-position magic
    rope_demo = RotaryEmbedding(head_dim=64, max_seq_len=256)
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)

    print("=== 1. RoPE Relative-Position Proof (gap = 7 tokens) ===")
    for pos_q, pos_k in [(10, 3), (50, 43), (200, 193)]:
        cq, sq = rope_demo(1, start_pos=pos_q)
        ck, sk = rope_demo(1, start_pos=pos_k)
        score = (apply_rotary_emb(q, cq, sq) * apply_rotary_emb(k, ck, sk)).sum().item()
        print(f"  pos(Q)={pos_q:3d}, pos(K)={pos_k:3d} (diff={pos_q - pos_k}) -> dot product = {score:+.6f}")

    # 2. MHA vs GQA vs MQA comparison (parameters, KV-cache at 8k context, CPU speed)
    B, T, d_model, n_heads = 2, 128, 512, 8
    head_dim = d_model // n_heads
    rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=256)
    cos, sin = rope(seq_len=T)
    x = torch.randn(B, T, d_model)

    print("\n=== 2. MHA vs GQA vs MQA (d_model=512, n_heads=8, 32-layer KV-Cache @ 8k ctx) ===")
    configs = [
        ("MHA (2019 GPT-2)", 8),
        ("GQA (Llama 3 style)", 2),
        ("MQA (extreme)", 1),
    ]
    for label, n_kv in configs:
        attn = GroupedQueryAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv)
        params = sum(p.numel() for p in attn.parameters())
        kv_mb = kv_cache_mb(n_layers=32, n_kv_heads=n_kv, head_dim=head_dim, seq_len=8192)

        with torch.no_grad():
            for _ in range(5):
                _ = attn(x, cos, sin)
            t0 = time.perf_counter()
            for _ in range(40):
                _ = attn(x, cos, sin)
            ms = (time.perf_counter() - t0) / 40 * 1000.0

        print(
            f"  {label:<20} | kv_heads={n_kv} | Params: {params:9,} "
            f"| 8k KV-Cache: {kv_mb:6.1f} MB | CPU: {ms:.2f} ms"
        )


if __name__ == "__main__":
    main()
