import time
from pathlib import Path

import torch

from modern_llm_lab.accounting import (
    estimate_flops_per_step,
    estimate_memory_mb,
    estimate_model_params,
)
from modern_llm_lab.bpe import BytePairTokenizer
from modern_llm_lab.model import ModelConfig, ModernLLM
from modern_llm_lab.train import (
    configure_adamw,
    evaluate_loss,
    get_cosine_lr,
    get_random_batch,
    load_checkpoint,
    save_checkpoint,
)


def print_accounting(name: str, cfg: ModelConfig, batch_size: int, seq_len: int) -> None:
    p = estimate_model_params(cfg)
    f = estimate_flops_per_step(cfg, batch_size=batch_size, seq_len=seq_len)
    m = estimate_memory_mb(cfg, batch_size=batch_size, seq_len=seq_len)
    print(f"  [{name}]")
    print(
        f"    Params: {p['total_params'] / 1e6:8.2f}M | "
        f"Train FLOPs/step: {f['train_step_flops'] / 1e9:9.2f} GFLOPs "
        f"(6ND approx: {f['approx_6nd_flops'] / 1e9:9.2f} GFLOPs | SDPA share: {f['sdpa_share_pct']:.1f}%)"
    )
    print(
        f"    Static Train RAM (W+G+AdamW): {m['total_static_train_mb'] / 1024:6.2f} GB "
        f"| bf16 KV-Cache (B={batch_size}, T={seq_len}): {m['kv_cache_bf16_mb']:.1f} MB"
    )


def main() -> None:
    torch.manual_seed(42)

    # 1. Resource Accounting: Our Local CPU Model vs. Frontier Llama-3 8B Scale
    local_cfg = ModelConfig(
        vocab_size=512,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=128,
    )
    llama8b_cfg = ModelConfig(
        vocab_size=128256,
        d_model=4096,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,
        d_ff=14336,
        max_seq_len=8192,
        tie_embeddings=False,
    )
    print("=== 1. Resource Accounting (Exact FLOPs & Memory — CS336 Style) ===")
    print_accounting("Local Tiny ModernLLM (CPU)", local_cfg, batch_size=16, seq_len=64)
    print_accounting("Llama-3 8B Reference (8k ctx)", llama8b_cfg, batch_size=1, seq_len=8192)

    # 2. Load BPE tokenizer + TinyShakespeare tokens
    tok_path = Path("artifacts/bpe_shakespeare_512.json")
    shakespeare_path = Path.home() / "Deep_Learning_Projects" / "input.txt"
    if tok_path.exists() and shakespeare_path.exists():
        tok = BytePairTokenizer.load(tok_path)
        text = shakespeare_path.read_text(encoding="utf-8")
    else:
        text = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\n" * 400)
        tok = BytePairTokenizer()
        tok.train(text, vocab_size=512, special_tokens=["<|endoftext|>"])

    all_ids = torch.tensor(tok.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(all_ids))
    train_data, val_data = all_ids[:split_idx], all_ids[split_idx:]

    # 3. Real Training Loop: Warmup + Cosine LR + Grad Accumulation + Grad Clipping
    model = ModernLLM(local_cfg)
    optimizer = configure_adamw(model, lr=3e-3, weight_decay=0.1)

    max_steps = 80
    warmup_steps = 12
    micro_batch = 8
    grad_accum_steps = 2  # Effective batch = 16 sequences x 64 tokens = 1,024 tokens/step
    seq_len = 64
    max_lr, min_lr = 3e-3, 3e-4

    print(
        f"\n=== 2. Training ModernLLM ({model.count_parameters() / 1e6:.2f}M params) "
        f"on TinyShakespeare BPE ({len(train_data):,} train tokens) ==="
    )
    t_start = time.perf_counter()
    for step in range(max_steps):
        lr = get_cosine_lr(step, max_lr, min_lr, warmup_steps, max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum_steps):
            x, y = get_random_batch(train_data, micro_batch, seq_len)
            _, loss = model(x, targets=y)
            assert loss is not None
            (loss / grad_accum_steps).backward()
            step_loss += loss.item() / grad_accum_steps

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()

        if step in (0, 20, 40, 60, max_steps - 1):
            val_loss, val_ppl = evaluate_loss(model, val_data, micro_batch, seq_len, eval_batches=8)
            print(
                f"  step {step:3d} | lr {lr:.2e} | train_loss {step_loss:.3f} "
                f"| val_loss {val_loss:.3f} | val_ppl {val_ppl:6.1f} | grad_norm {grad_norm:.2f}"
            )

    dt = time.perf_counter() - t_start
    total_tokens = max_steps * micro_batch * grad_accum_steps * seq_len
    print(f"\nFinished {max_steps} steps ({total_tokens:,} tokens) in {dt:.1f}s ({total_tokens / dt:,.0f} tok/s on CPU)")

    # 4. Save checkpoint, reload from disk, and generate with KV-Cache
    ckpt_path = Path("artifacts/modern_llm_shakespeare.pt")
    final_val, _ = evaluate_loss(model, val_data, micro_batch, seq_len, eval_batches=8)
    save_checkpoint(ckpt_path, model, optimizer, step=max_steps, val_loss=final_val)

    reloaded, _ = load_checkpoint(ckpt_path)
    prompt = "First Citizen:\n"
    seed = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    out = reloaded.generate(seed, max_new_tokens=60, temperature=0.8, top_k=40, use_cache=True)
    print(f"Checkpoint saved & verified -> {ckpt_path}")
    print("\n=== 3. Sample Generation From Reloaded Checkpoint (KV-Cache) ===")
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
