import copy
from pathlib import Path

import torch

from modern_llm_lab.accounting import (
    estimate_flops_per_step,
    estimate_memory_mb,
    estimate_model_params,
)
from modern_llm_lab.model import ModelConfig, ModernLLM
from modern_llm_lab.train import (
    configure_adamw,
    get_cosine_lr,
    load_checkpoint,
    save_checkpoint,
)


def _mini_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=64,
    )


def test_analytical_param_count_matches_actual_pytorch_model() -> None:
    for tie in (True, False):
        cfg = _mini_cfg()
        cfg.tie_embeddings = tie
        model = ModernLLM(cfg)
        est = estimate_model_params(cfg)["total_params"]
        assert est == model.count_parameters()


def test_flops_and_memory_accounting_sanity() -> None:
    cfg = _mini_cfg()
    flops = estimate_flops_per_step(cfg, batch_size=4, seq_len=32)
    # Exact 3*fwd FLOPs should be close to the classic 6ND rule at short seq_len
    ratio = flops["train_step_flops"] / flops["approx_6nd_flops"]
    assert 0.9 < ratio < 1.3

    mem = estimate_memory_mb(cfg, batch_size=4, seq_len=32)
    assert mem["total_static_train_mb"] == (
        mem["weights_fp32_mb"] + mem["grads_fp32_mb"] + mem["adamw_states_mb"]
    )
    assert mem["kv_cache_bf16_mb"] > 0.0


def test_cosine_lr_schedule_warmup_and_decay() -> None:
    lr_start = get_cosine_lr(step=0, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    lr_peak = get_cosine_lr(step=9, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    lr_mid = get_cosine_lr(step=55, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    lr_end = get_cosine_lr(step=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)

    assert abs(lr_start - 1e-4) < 1e-9
    assert abs(lr_peak - 1e-3) < 1e-9
    assert 1e-4 < lr_mid < 1e-3
    assert abs(lr_end - 1e-4) < 1e-9


def test_configure_adamw_decays_2d_only() -> None:
    model = ModernLLM(_mini_cfg())
    opt = configure_adamw(model, lr=1e-3, weight_decay=0.1)
    decay_group, no_decay_group = opt.param_groups

    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay_group["params"])
    assert all(p.dim() < 2 for p in no_decay_group["params"])
    assert len(no_decay_group["params"]) == 2 * model.config.n_layers + 1  # all RMSNorms


def test_gradient_accumulation_matches_full_batch_exactly() -> None:
    """Proves 4 micro-batches of 2 (loss/4) == 1 full batch of 8."""
    torch.manual_seed(42)
    cfg = _mini_cfg()
    model_full = ModernLLM(cfg)
    model_accum = copy.deepcopy(model_full)

    x = torch.randint(0, cfg.vocab_size, (8, 16))
    y = torch.randint(0, cfg.vocab_size, (8, 16))

    # Full batch forward/backward
    _, loss_full = model_full(x, targets=y)
    assert loss_full is not None
    loss_full.backward()

    # 4 micro-batches of 2
    accum_steps = 4
    for i in range(accum_steps):
        sl = slice(i * 2, (i + 1) * 2)
        _, micro_loss = model_accum(x[sl], targets=y[sl])
        assert micro_loss is not None
        (micro_loss / accum_steps).backward()

    for p_full, p_acc in zip(model_full.parameters(), model_accum.parameters(), strict=True):
        assert p_full.grad is not None and p_acc.grad is not None
        torch.testing.assert_close(p_full.grad, p_acc.grad, rtol=1e-4, atol=1e-5)


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _mini_cfg()
    model = ModernLLM(cfg)
    opt = configure_adamw(model, lr=1e-3, weight_decay=0.1)

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt_path, model, opt, step=42, val_loss=1.23)

    reloaded, meta = load_checkpoint(ckpt_path)
    assert meta["step"] == 42
    assert meta["val_loss"] == 1.23

    x = torch.randint(0, cfg.vocab_size, (1, 10))
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x)[0], reloaded(x)[0])
