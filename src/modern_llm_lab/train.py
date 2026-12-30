from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from modern_llm_lab.model import ModelConfig, ModernLLM


def get_cosine_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup followed by smooth cosine decay down to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine_coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_coeff * (max_lr - min_lr)


def configure_adamw(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    """Apply weight decay only to 2D+ weight matrices; skip 1D norm/bias params."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=1e-8)


def get_random_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random next-token prediction windows (x, y) from a 1D token tensor."""
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Dataset length ({len(data)}) too small for seq_len ({seq_len})")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + seq_len] for i in starts]).to(device)
    y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in starts]).to(device)
    return x, y


@torch.no_grad()
def evaluate_loss(
    model: ModernLLM,
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    eval_batches: int = 10,
    device: torch.device | str = "cpu",
) -> tuple[float, float]:
    """Estimate mean cross-entropy loss and perplexity = exp(loss)."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(1337)
    losses = []
    for _ in range(eval_batches):
        x, y = get_random_batch(data, batch_size, seq_len, device=device, generator=gen)
        _, loss = model(x, targets=y)
        assert loss is not None
        losses.append(loss.item())
    if was_training:
        model.train()
    mean_loss = sum(losses) / len(losses)
    return mean_loss, math.exp(min(mean_loss, 20.0))


def save_checkpoint(
    path: Path,
    model: ModernLLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    val_loss: float,
) -> None:
    """Save weights, optimizer state, and plain-dict config safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(model.config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "val_loss": val_loss,
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
) -> tuple[ModernLLM, dict]:
    """Reload ModernLLM + metadata with weights_only=True safety."""
    payload = torch.load(path, map_location=device, weights_only=True)
    cfg = ModelConfig(**payload["config"])
    model = ModernLLM(cfg).to(device)
    model.load_state_dict(payload["model_state"])
    return model, payload
