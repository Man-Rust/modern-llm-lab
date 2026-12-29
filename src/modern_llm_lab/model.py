from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from modern_llm_lab.attention import GroupedQueryAttention, KVCache
from modern_llm_lab.layers import RMSNorm, SwiGLU, compute_swiglu_hidden_dim
from modern_llm_lab.rope import RotaryEmbedding


@dataclass
class ModelConfig:
    vocab_size: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int | None = None
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_ff is None:
            self.d_ff = compute_swiglu_hidden_dim(self.d_model, multiple_of=64)


class TransformerBlock(nn.Module):
    """Pre-Norm modern decoder block: RMSNorm + GQA(RoPE) + RMSNorm + SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
        )
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(d_model=config.d_model, d_ff=config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            cos,
            sin,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            start_pos=start_pos,
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x


class ModernLLM(nn.Module):
    """Llama-3 / Qwen-style Decoder-Only Transformer built from scratch."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.d_model // config.n_heads

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Standard GPT-2/Llama init with depth-scaled residual output projections."""
        residual_std = 0.02 * (2 * self.config.n_layers) ** -0.5
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)

    def count_parameters(self) -> int:
        """Count unique trainable parameters (handles weight tying accurately)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def allocate_kv_cache(self, batch_size: int) -> KVCache:
        param = self.tok_emb.weight
        return KVCache(
            n_layers=self.config.n_layers,
            batch_size=batch_size,
            n_kv_heads=self.config.n_kv_heads,
            max_seq_len=self.config.max_seq_len,
            head_dim=self.head_dim,
            dtype=param.dtype,
            device=param.device,
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        x = self.tok_emb(idx)
        cos, sin = self.rope(seq_len=T, start_pos=start_pos)

        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                cos,
                sin,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                start_pos=start_pos,
            )

        if kv_cache is not None:
            kv_cache.seq_len = start_pos + T

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive text generation with optional KV-Cache."""
        was_training = self.training
        self.eval()
        out = idx.clone()

        def _sample_next(last_logits: torch.Tensor) -> torch.Tensor:
            if temperature <= 0.0:
                return last_logits.argmax(dim=-1, keepdim=True)
            scaled = last_logits / temperature
            if top_k is not None:
                v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1)

        if use_cache:
            cache = self.allocate_kv_cache(batch_size=out.shape[0])
            # 1) Prefill the entire prompt once
            logits, _ = self(out, kv_cache=cache, start_pos=0)
            next_tok = _sample_next(logits[:, -1, :])
            out = torch.cat([out, next_tok], dim=1)

            # 2) Decode 1 token at a time using cached K/V
            for _ in range(max_new_tokens - 1):
                if cache.seq_len >= self.config.max_seq_len:
                    break
                logits, _ = self(next_tok, kv_cache=cache, start_pos=cache.seq_len)
                next_tok = _sample_next(logits[:, -1, :])
                out = torch.cat([out, next_tok], dim=1)
        else:
            # Naive uncached loop: recomputes entire context every single step
            for _ in range(max_new_tokens):
                ctx = out[:, -self.config.max_seq_len :]
                logits, _ = self(ctx)
                next_tok = _sample_next(logits[:, -1, :])
                out = torch.cat([out, next_tok], dim=1)

        if was_training:
            self.train()
        return out
