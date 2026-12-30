from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from modern_llm_lab.layers import SwiGLU, compute_swiglu_hidden_dim


class SparseMoE(nn.Module):
    """DeepSeek-style Sparse Mixture-of-Experts FFN with Top-K routing.

    Combines:
    - `n_experts` routed SwiGLU experts (only `top_k` activate per token)
    - Optional always-on `shared_expert` for universal knowledge (DeepSeekMoE)
    - Switch Transformer auxiliary load-balancing loss to prevent router collapse
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        top_k: int = 2,
        d_ff_expert: int | None = None,
        use_shared_expert: bool = True,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, n_experts ({n_experts})]")

        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.use_shared_expert = use_shared_expert

        # Fine-grained experts: each specialist is half the width of a dense FFN
        self.d_ff_expert = (
            d_ff_expert
            if d_ff_expert is not None
            else compute_swiglu_hidden_dim(max(d_model // 2, 32), multiple_of=64)
        )

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(d_model=d_model, d_ff=self.d_ff_expert) for _ in range(n_experts)]
        )
        self.shared_expert = (
            SwiGLU(d_model=d_model, d_ff=self.d_ff_expert) if use_shared_expert else None
        )
        self.last_expert_counts: torch.Tensor | None = None

    def count_parameters(self) -> tuple[int, int]:
        """Return (total_params, active_params_per_token)."""
        router_params = sum(p.numel() for p in self.router.parameters())
        one_expert_params = sum(p.numel() for p in self.experts[0].parameters())
        shared_params = (
            sum(p.numel() for p in self.shared_expert.parameters())
            if self.shared_expert is not None
            else 0
        )
        total = router_params + self.n_experts * one_expert_params + shared_params
        active = router_params + self.top_k * one_expert_params + shared_params
        return total, active

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)  # (N, C) where N = B * T

        # 1. Router scores every expert and picks Top-K specialists per token
        router_logits = self.router(x_flat)                 # (N, E)
        router_probs = F.softmax(router_logits, dim=-1)     # (N, E)
        top_vals, top_idx = torch.topk(router_probs, self.top_k, dim=-1)  # (N, K)
        top_weights = top_vals / top_vals.sum(dim=-1, keepdim=True)       # Renormalize

        # 2. Switch load-balancing auxiliary loss: minimum = 1.0 (uniform), max = E (collapsed)
        assignments = F.one_hot(top_idx, num_classes=self.n_experts).to(router_probs.dtype)
        frac_tokens = assignments.mean(dim=(0, 1))   # f_i: fraction of assignments per expert
        mean_probs = router_probs.mean(dim=0)        # P_i: mean router probability per expert
        aux_loss = self.n_experts * torch.sum(frac_tokens * mean_probs)
        self.last_expert_counts = assignments.sum(dim=(0, 1)).detach().to(torch.int64)

        # 3. Dispatch each token only to its selected experts and combine outputs
        out_flat = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):
            token_pos, k_slot = torch.where(top_idx == expert_id)
            if token_pos.numel() == 0:
                continue
            expert_out = expert(x_flat[token_pos])
            weights = top_weights[token_pos, k_slot].unsqueeze(-1)
            out_flat.index_add_(0, token_pos, (expert_out * weights).to(out_flat.dtype))

        out = out_flat.view(B, T, C)
        if self.shared_expert is not None:
            out = out + self.shared_expert(x)

        return out, aux_loss
