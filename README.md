# Modern LLM Lab — Frontier Transformer & DeepSeek Architecture from Scratch

A clean, modular, `pytest`-verified PyTorch implementation of modern 2025/2026 Large Language Model internals—built entirely from scratch (inspired by **Llama 3**, **DeepSeek-V2/V3**, and **Stanford CS336**).

---

## Architecture Stack Implemented From Scratch

| Module | File | Modern Frontier Upgrade (vs. 2019 GPT-2) |
| :--- | :--- | :--- |
| **Byte-Level BPE Tokenizer** | `src/modern_llm_lab/bpe.py` | GPT-4 (`cl100k_base`) Unicode regex pre-tokenization, zero-`<UNK>` UTF-8 byte base vocab, special tokens, JSON serialization |
| **Normalization & FFN** | `src/modern_llm_lab/layers.py` | Pre-Norm **RMSNorm** (float32 upcast for bf16 stability) + parameter-matched **SwiGLU** gated MLP ($\approx \frac{8}{3} d$, hardware-aligned) |
| **Rotary Position Embeddings** | `src/modern_llm_lab/rope.py` | **RoPE** precomputed $\cos/\sin$ buffers with rotate-half layout; proven norm-preserving & relative-distance invariant |
| **Grouped-Query Attention & KV-Cache** | `src/modern_llm_lab/attention.py` | **GQA** (`n_kv_heads < n_heads`) + pre-allocated zero-copy **`KVCache`** + fused SDPA with chunked-prefill causal masking |
| **Full Decoder Model** | `src/modern_llm_lab/model.py` | **`ModernLLM`** with depth-scaled residual init, optional weight tying, and exact bit-matched cached/uncached generation |
| **Sparse Mixture-of-Experts (MoE)** | `src/modern_llm_lab/moe.py` | Top-$K$ routed `SwiGLU` experts + DeepSeekMoE **shared expert** + Switch Transformer load-balancing auxiliary loss |
| **DeepSeek Multi-Head Latent Attention** | `src/modern_llm_lab/mla.py` | **MLA** low-rank KV compression (`c_kv`) + Decoupled RoPE + compressed **`MLACache`** |
| **Training & Resource Accounting** | `src/modern_llm_lab/train.py`<br>`src/modern_llm_lab/accounting.py` | Linear warmup + cosine LR, 2D-only AdamW weight decay, gradient accumulation, safe checkpointing, exact FLOPs & memory profiling |

---

## Measured Benchmarks (Local CPU — Intel i5-1335U, PyTorch CPU)

### 1. Byte-Level BPE Compression (TinyShakespeare, `vocab_size = 512`)
- **255 learned merges** in `11.6s` compressed `1,115,394` UTF-8 bytes to `547,756` tokens (**`2.04×` compression**).
- Lossless round-trip verified across English, code, Hindi (`नमस्ते`), emojis (`🚀🔥`), and special tokens (`<|endoftext|>`).

### 2. Autoregressive Decoding: Naive Uncached vs. Pre-Allocated `KVCache`
(`4.36M`-param `ModernLLM`: `6` layers, `d_model=256`, `8` Q heads / `2` KV heads, prompt=`32` tokens, bit-identical greedy outputs verified)

| New Tokens | Uncached Time (tok/s) | KV-Cache Time (tok/s) | Speedup |
| :---: | :---: | :---: | :---: |
| `+32` | `0.37s` (`87.1 tok/s`) | `0.10s` (`321.2 tok/s`) | **`3.69×`** |
| `+64` | `0.63s` (`101.6 tok/s`) | `0.18s` (`359.2 tok/s`) | **`3.54×`** |
| `+128` | `1.70s` (`75.2 tok/s`) | `0.37s` (`342.7 tok/s`) | **`4.55×`** |

### 3. Frontier Efficiency: KV-Cache Scaling & Sparse MoE
- **KV-Cache @ 32k context, 32 layers, 32 heads (`bf16`, 1 sequence):**
  - Standard **MHA** (`32` KV heads): `16,384 MB` (`1.0×`)
  - **GQA** (`8` KV heads, Llama-3 8B): `4,096 MB` (`4.0×` smaller)
  - **DeepSeek MLA** (`d_kv_latent=512`, `d_rope=64`): **`1,152 MB`** (**`14.2×` smaller — `93.0%` memory saved**)
- **8-Expert Top-2 Sparse MoE (+1 Shared Expert, `d_model=256`):**
  - `2,656,256` total params vs. **`886,784` active/token (`33.4%`)**; Switch load-balancing `aux_loss = 1.0073` (ideal `1.0`).

### 4. Exact Resource Accounting & CPU Pretraining Sanity Check
- Analytical accounting matches PyTorch parameter counts identically and reproduces **Llama-3 8B** (`8,030.26M` params, `119.66 GB` static FP32+AdamW RAM, `SDPA` rising from `7.1%` @ `T=64` to `22.2%` @ `T=8192`).
- 80-step TinyShakespeare BPE training (`0.85M` params, gradient accumulation + cosine LR): validation perplexity dropped **`514.3 -> 159.9`** in `10.2s` (`8,047 tok/s` CPU), with verified checkpoint reload + KV-cached generation.

---

## Quickstart (`uv` + Python 3.13)

```bash
# Install locked environment
uv sync

# Run all 27 unit, causality, gradient, parity, and caching tests + linter
uv run pytest -v
uv run ruff check src tests scripts

# Run individual lesson benchmarks
uv run python scripts/lesson1_bpe_demo.py
uv run python scripts/lesson2_norm_ffn_benchmark.py
uv run python scripts/lesson3_rope_gqa_demo.py
uv run python scripts/lesson4_kv_cache_benchmark.py
uv run python scripts/lesson5_moe_mla_demo.py
uv run python scripts/lesson6_train_and_profile.py
cat << 'EOF' > README.md
# Modern LLM Lab — Frontier Transformer & DeepSeek Architecture from Scratch

A clean, modular, `pytest`-verified PyTorch implementation of modern 2025/2026 Large Language Model internals—built entirely from scratch (inspired by **Llama 3**, **DeepSeek-V2/V3**, and **Stanford CS336**).

---

## Architecture Stack Implemented From Scratch

| Module | File | Modern Frontier Upgrade (vs. 2019 GPT-2) |
| :--- | :--- | :--- |
| **Byte-Level BPE Tokenizer** | `src/modern_llm_lab/bpe.py` | GPT-4 (`cl100k_base`) Unicode regex pre-tokenization, zero-`<UNK>` UTF-8 byte base vocab, special tokens, JSON serialization |
| **Normalization & FFN** | `src/modern_llm_lab/layers.py` | Pre-Norm **RMSNorm** (float32 upcast for bf16 stability) + parameter-matched **SwiGLU** gated MLP ($\approx \frac{8}{3} d$, hardware-aligned) |
| **Rotary Position Embeddings** | `src/modern_llm_lab/rope.py` | **RoPE** precomputed $\cos/\sin$ buffers with rotate-half layout; proven norm-preserving & relative-distance invariant |
| **Grouped-Query Attention & KV-Cache** | `src/modern_llm_lab/attention.py` | **GQA** (`n_kv_heads < n_heads`) + pre-allocated zero-copy **`KVCache`** + fused SDPA with chunked-prefill causal masking |
| **Full Decoder Model** | `src/modern_llm_lab/model.py` | **`ModernLLM`** with depth-scaled residual init, optional weight tying, and exact bit-matched cached/uncached generation |
| **Sparse Mixture-of-Experts (MoE)** | `src/modern_llm_lab/moe.py` | Top-$K$ routed `SwiGLU` experts + DeepSeekMoE **shared expert** + Switch Transformer load-balancing auxiliary loss |
| **DeepSeek Multi-Head Latent Attention** | `src/modern_llm_lab/mla.py` | **MLA** low-rank KV compression (`c_kv`) + Decoupled RoPE + compressed **`MLACache`** |
| **Training & Resource Accounting** | `src/modern_llm_lab/train.py`<br>`src/modern_llm_lab/accounting.py` | Linear warmup + cosine LR, 2D-only AdamW weight decay, gradient accumulation, safe checkpointing, exact FLOPs & memory profiling |

---

## Measured Benchmarks (Local CPU — Intel i5-1335U, PyTorch CPU)

### 1. Byte-Level BPE Compression (TinyShakespeare, `vocab_size = 512`)
- **255 learned merges** in `11.6s` compressed `1,115,394` UTF-8 bytes to `547,756` tokens (**`2.04×` compression**).
- Lossless round-trip verified across English, code, Hindi (`नमस्ते`), emojis (`🚀🔥`), and special tokens (`<|endoftext|>`).

### 2. Autoregressive Decoding: Naive Uncached vs. Pre-Allocated `KVCache`
(`4.36M`-param `ModernLLM`: `6` layers, `d_model=256`, `8` Q heads / `2` KV heads, prompt=`32` tokens, bit-identical greedy outputs verified)

| New Tokens | Uncached Time (tok/s) | KV-Cache Time (tok/s) | Speedup |
| :---: | :---: | :---: | :---: |
| `+32` | `0.37s` (`87.1 tok/s`) | `0.10s` (`321.2 tok/s`) | **`3.69×`** |
| `+64` | `0.63s` (`101.6 tok/s`) | `0.18s` (`359.2 tok/s`) | **`3.54×`** |
| `+128` | `1.70s` (`75.2 tok/s`) | `0.37s` (`342.7 tok/s`) | **`4.55×`** |

### 3. Frontier Efficiency: KV-Cache Scaling & Sparse MoE
- **KV-Cache @ 32k context, 32 layers, 32 heads (`bf16`, 1 sequence):**
  - Standard **MHA** (`32` KV heads): `16,384 MB` (`1.0×`)
  - **GQA** (`8` KV heads, Llama-3 8B): `4,096 MB` (`4.0×` smaller)
  - **DeepSeek MLA** (`d_kv_latent=512`, `d_rope=64`): **`1,152 MB`** (**`14.2×` smaller — `93.0%` memory saved**)
- **8-Expert Top-2 Sparse MoE (+1 Shared Expert, `d_model=256`):**
  - `2,656,256` total params vs. **`886,784` active/token (`33.4%`)**; Switch load-balancing `aux_loss = 1.0073` (ideal `1.0`).

### 4. Exact Resource Accounting & CPU Pretraining Sanity Check
- Analytical accounting matches PyTorch parameter counts identically and reproduces **Llama-3 8B** (`8,030.26M` params, `119.66 GB` static FP32+AdamW RAM, `SDPA` rising from `7.1%` @ `T=64` to `22.2%` @ `T=8192`).
- 80-step TinyShakespeare BPE training (`0.85M` params, gradient accumulation + cosine LR): validation perplexity dropped **`514.3 -> 159.9`** in `10.2s` (`8,047 tok/s` CPU), with verified checkpoint reload + KV-cached generation.

---

## Quickstart (`uv` + Python 3.13)

```bash
# Install locked environment
uv sync

# Run all 27 unit, causality, gradient, parity, and caching tests + linter
uv run pytest -v
uv run ruff check src tests scripts

# Run individual lesson benchmarks
uv run python scripts/lesson1_bpe_demo.py
uv run python scripts/lesson2_norm_ffn_benchmark.py
uv run python scripts/lesson3_rope_gqa_demo.py
uv run python scripts/lesson4_kv_cache_benchmark.py
uv run python scripts/lesson5_moe_mla_demo.py
uv run python scripts/lesson6_train_and_profile.py
