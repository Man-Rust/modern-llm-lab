import torch

from modern_llm_lab.layers import SwiGLU
from modern_llm_lab.mla import MLACache, MultiHeadLatentAttention
from modern_llm_lab.moe import SparseMoE
from modern_llm_lab.rope import RotaryEmbedding


def main() -> None:
    torch.manual_seed(42)

    # 1. Dense SwiGLU vs. DeepSeek-style Sparse MoE
    d_model = 256
    dense = SwiGLU(d_model=d_model)
    moe = SparseMoE(d_model=d_model, n_experts=8, top_k=2, use_shared_expert=True)

    dense_params = sum(p.numel() for p in dense.parameters())
    moe_total, moe_active = moe.count_parameters()

    x = torch.randn(4, 64, d_model)  # 256 tokens
    y, aux_loss = moe(x)

    print("=== 1. Dense SwiGLU vs. 8-Expert Top-2 Sparse MoE (+1 Shared Expert) ===")
    print(f"  Dense SwiGLU | Total: {dense_params:9,} | Active/token: {dense_params:9,} (100.0%)")
    print(
        f"  Sparse MoE   | Total: {moe_total:9,} | Active/token: {moe_active:9,} "
        f"({100.0 * moe_active / moe_total:4.1f}% active)"
    )
    print(f"  Output shape : {tuple(y.shape)} | Load-balance aux_loss: {aux_loss.item():.4f} (ideal = 1.0)")
    print(f"  Token slots per expert (256 tokens x top-2 = 512 slots): {moe.last_expert_counts.tolist()}")

    # 2. DeepSeek-V2/V3 Scale KV-Cache Comparison @ 32k context, 32 layers, bf16 (2 bytes)
    print("\n=== 2. KV-Cache Footprint @ 32k Context, 32 Layers, 32 Heads (bf16, 1 User) ===")
    n_layers, n_heads, head_dim, seq_len, bpe = 32, 32, 128, 32768, 2
    mha_mb = (2 * n_layers * n_heads * seq_len * head_dim * bpe) / (1024**2)
    gqa_mb = (2 * n_layers * 8 * seq_len * head_dim * bpe) / (1024**2)  # Llama-3 8B uses 8 KV heads
    mla_mb = (n_layers * seq_len * (512 + 64) * bpe) / (1024**2)        # DeepSeek: d_kv_latent=512, d_rope=64

    print(f"  MHA (GPT-2 / Llama-1, 32 KV heads)  : {mha_mb:7.1f} MB  (1.0x baseline)")
    print(f"  GQA (Llama-3 8B,       8 KV heads)  : {gqa_mb:7.1f} MB  ({mha_mb / gqa_mb:.1f}x smaller)")
    print(
        f"  MLA (DeepSeek-V2/V3, latent 512+64) : {mla_mb:7.1f} MB  "
        f"({mha_mb / mla_mb:.1f}x smaller — {(1 - mla_mb / mha_mb) * 100:.1f}% saved!)"
    )

    # Quick live sanity run of our MLA module with compressed cache
    rope = RotaryEmbedding(head_dim=16, max_seq_len=128)
    mla = MultiHeadLatentAttention(
        d_model=256, n_heads=8, d_nope=32, d_rope=16, d_v=32, d_kv_latent=64
    ).eval()
    cache = MLACache(n_layers=1, batch_size=1, max_seq_len=128, d_kv_latent=64, d_rope=16)
    cos, sin = rope(seq_len=16, start_pos=0)
    with torch.no_grad():
        out = mla(torch.randn(1, 16, 256), cos, sin, mla_cache=cache, layer_idx=0, start_pos=0)
    print(f"\n  Live MLA forward + MLACache check OK | output shape: {tuple(out.shape)}")


if __name__ == "__main__":
    main()
