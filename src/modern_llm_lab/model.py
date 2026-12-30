from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from modern_llm_lab.attention import GroupedQueryAttention, KVCache
from modern_llm_lab.layers import RMSNorm, SwiGLU, compute_swiglu_hidden_dim
from modern_llm_lab.mla import MLACache, MultiHeadLatentAttention
from modern_llm_lab.moe import SparseMoE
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

    # Frontier architecture switches (False/False = Llama-3 mode, True/True = DeepSeek mode)
    use_mla: bool = False
    d_nope: int | None = None
    d_rope: int | None = None
    d_v: int | None = None
    d_kv_latent: int | None = None
    d_q_latent: int | None = None

    use_moe: bool = False
    n_experts: int = 8
    top_k: int = 2
    d_ff_expert: int | None = None
    use_shared_expert: bool = True
    aux_loss_coef: float = 0.01

    def __post_init__(self) -> None:
        head_dim = self.d_model // self.n_heads
        if self.d_ff is None:
            self.d_ff = compute_swiglu_hidden_dim(self.d_model, multiple_of=64)
        if self.use_mla:
            if self.d_nope is None:
                self.d_nope = head_dim
            if self.d_rope is None:
                self.d_rope = max(((head_dim // 2) // 2) * 2, 2)
            if self.d_v is None:
                self.d_v = head_dim
            if self.d_kv_latent is None:
                self.d_kv_latent = max(self.d_model // 4, 16)
            if self.d_q_latent is None:
                self.d_q_latent = max(self.d_model // 2, 16)


class TransformerBlock(nn.Module):
    """Pre-Norm decoder block supporting GQA/MLA attention and SwiGLU/MoE FFN."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.use_mla = config.use_mla
        self.use_moe = config.use_moe

        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        if config.use_mla:
            assert config.d_nope is not None
            assert config.d_rope is not None
            assert config.d_v is not None
            assert config.d_kv_latent is not None
            self.attn: nn.Module = MultiHeadLatentAttention(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_nope=config.d_nope,
                d_rope=config.d_rope,
                d_v=config.d_v,
                d_kv_latent=config.d_kv_latent,
                d_q_latent=config.d_q_latent,
            )
        else:
            self.attn = GroupedQueryAttention(
                d_model=config.d_model,
                n_heads=config.n_heads,
                n_kv_heads=config.n_kv_heads,
            )

        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        if config.use_moe:
            self.ffn: nn.Module = SparseMoE(
                d_model=config.d_model,
                n_experts=config.n_experts,
                top_k=config.top_k,
                d_ff_expert=config.d_ff_expert,
                use_shared_expert=config.use_shared_expert,
            )
        else:
            self.ffn = SwiGLU(d_model=config.d_model, d_ff=config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | MLACache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normed = self.attn_norm(x)
        if self.use_mla:
            attn_out = self.attn(
                normed,
                cos,
                sin,
                mla_cache=kv_cache,
                layer_idx=layer_idx,
                start_pos=start_pos,
            )
        else:
            attn_out = self.attn(
                normed,
                cos,
                sin,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                start_pos=start_pos,
            )
        x = x + attn_out

        ffn_in = self.ffn_norm(x)
        if self.use_moe:
            ffn_out, aux_loss = self.ffn(ffn_in)
        else:
            ffn_out = self.ffn(ffn_in)
            aux_loss = None
        x = x + ffn_out
        return x, aux_loss


class ModernLLM(nn.Module):
    """Unified Decoder-Only Transformer: Llama-3 (GQA+SwiGLU) or DeepSeek (MLA+MoE)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.d_model // config.n_heads
        rope_dim = config.d_rope if config.use_mla else self.head_dim
        assert rope_dim is not None

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(
            head_dim=rope_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.last_aux_loss: float | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        """Standard GPT-2/Llama init with depth-scaled residual output projections."""
        residual_std = 0.02 * (2 * self.config.n_layers) ** -0.5
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_std)
            if isinstance(block.ffn, SparseMoE):
                for expert in block.ffn.experts:
                    nn.init.normal_(expert.w_down.weight, mean=0.0, std=residual_std)
                if block.ffn.shared_expert is not None:
                    nn.init.normal_(
                        block.ffn.shared_expert.w_down.weight,
                        mean=0.0,
                        std=residual_std,
                    )
            else:
                nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)

    def count_parameters(self) -> int:
        """Count unique trainable parameters (handles weight tying accurately)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_active_parameters(self) -> int:
        """Count active parameters per token (accounts for sparse MoE routing)."""
        total = self.count_parameters()
        if not self.config.use_moe:
            return total
        inactive = 0
        for block in self.blocks:
            if isinstance(block.ffn, SparseMoE):
                moe_total, moe_active = block.ffn.count_parameters()
                inactive += moe_total - moe_active
        return total - inactive

    def architecture_summary(self) -> str:
        attn_name = "MLA" if self.config.use_mla else f"GQA({self.config.n_heads}/{self.config.n_kv_heads})"
        ffn_name = f"MoE(E={self.config.n_experts},K={self.config.top_k})" if self.config.use_moe else "SwiGLU"
        return f"{attn_name} + {ffn_name}"

    def allocate_kv_cache(self, batch_size: int) -> KVCache | MLACache:
        param = self.tok_emb.weight
        if self.config.use_mla:
            assert self.config.d_kv_latent is not None
            assert self.config.d_rope is not None
            return MLACache(
                n_layers=self.config.n_layers,
                batch_size=batch_size,
                max_seq_len=self.config.max_seq_len,
                d_kv_latent=self.config.d_kv_latent,
                d_rope=self.config.d_rope,
                dtype=param.dtype,
                device=param.device,
            )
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
        kv_cache: KVCache | MLACache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        x = self.tok_emb(idx)
        cos, sin = self.rope(seq_len=T, start_pos=start_pos)

        aux_losses: list[torch.Tensor] = []
        for layer_idx, block in enumerate(self.blocks):
            x, aux_loss = block(
                x,
                cos,
                sin,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                start_pos=start_pos,
            )
            if aux_loss is not None:
                aux_losses.append(aux_loss)

        if kv_cache is not None:
            kv_cache.seq_len = start_pos + T

        x = self.final_norm(x)
        logits = self.lm_head(x)

        mean_aux = sum(aux_losses) / len(aux_losses) if aux_losses else None
        self.last_aux_loss = float(mean_aux.detach().item()) if mean_aux is not None else None

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if mean_aux is not None:
                loss = loss + self.config.aux_loss_coef * mean_aux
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
        """Autoregressive generation with optional KVCache / MLACache."""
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
            logits, _ = self(out, kv_cache=cache, start_pos=0)
            next_tok = _sample_next(logits[:, -1, :])
            out = torch.cat([out, next_tok], dim=1)

            for _ in range(max_new_tokens - 1):
                if cache.seq_len >= self.config.max_seq_len:
                    break
                logits, _ = self(next_tok, kv_cache=cache, start_pos=cache.seq_len)
                next_tok = _sample_next(logits[:, -1, :])
                out = torch.cat([out, next_tok], dim=1)
        else:
            for _ in range(max_new_tokens):
                ctx = out[:, -self.config.max_seq_len :]
                logits, _ = self(ctx)
                next_tok = _sample_next(logits[:, -1, :])
                out = torch.cat([out, next_tok], dim=1)

        if was_training:
            self.train()
        return out
