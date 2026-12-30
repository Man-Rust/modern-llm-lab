from __future__ import annotations

import argparse
import math
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import torch

from modern_llm_lab.bpe import BytePairTokenizer
from modern_llm_lab.model import ModelConfig, ModernLLM
from modern_llm_lab.train import (
    configure_adamw,
    evaluate_loss,
    get_cosine_lr,
    get_random_batch,
    save_checkpoint,
)

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_corpus(text_file: Path | None, cache_dir: Path) -> str:
    """Load a custom text file or auto-download TinyShakespeare."""
    if text_file is not None:
        return text_file.read_text(encoding="utf-8")

    local_existing = Path.home() / "Deep_Learning_Projects" / "input.txt"
    if local_existing.exists():
        return local_existing.read_text(encoding="utf-8")

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / "tinyshakespeare.txt"
    if not cached.exists():
        print(f"Downloading TinyShakespeare -> {cached} ...")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, cached)
    return cached.read_text(encoding="utf-8")


def load_or_train_tokenizer(text: str, vocab_size: int, tok_path: Path) -> BytePairTokenizer:
    if tok_path.exists():
        tok = BytePairTokenizer.load(tok_path)
        if tok.vocab_size == vocab_size:
            print(f"Loaded cached BPE tokenizer -> {tok_path} (vocab={tok.vocab_size})")
            return tok

    print(f"Training Byte-Level BPE tokenizer (vocab_size={vocab_size})...")
    t0 = time.perf_counter()
    tok = BytePairTokenizer()
    tok.train(text, vocab_size=vocab_size, special_tokens=["<|endoftext|>"])
    tok.save(tok_path)
    print(f"Tokenizer ready in {time.perf_counter() - t0:.1f}s -> {tok_path}")
    return tok


def build_config(args: argparse.Namespace) -> ModelConfig:
    if args.arch == "deepseek":
        return ModelConfig(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            max_seq_len=args.seq_len,
            use_mla=True,
            use_moe=True,
            n_experts=8,
            top_k=2,
            use_shared_expert=True,
            aux_loss_coef=0.01,
        )
    return ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        max_seq_len=args.seq_len,
        use_mla=False,
        use_moe=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ModernLLM (Llama-3 or DeepSeek mode) on GPU/CPU.")
    parser.add_argument("--arch", choices=["llama", "deepseek"], default="llama")
    parser.add_argument("--text-file", type=Path, default=None, help="Optional custom UTF-8 .txt corpus")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--max-lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_scaler = amp_dtype == torch.float16
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Device: CUDA ({gpu_name}) | Mixed precision: {amp_dtype}")
    else:
        amp_dtype = torch.float32
        use_scaler = False
        print("Device: CPU | Precision: float32")

    text = load_corpus(args.text_file, args.out_dir)
    tok_path = args.out_dir / f"bpe_vocab{args.vocab_size}.json"
    tok = load_or_train_tokenizer(text, args.vocab_size, tok_path)

    all_ids = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(0.9 * len(all_ids))
    train_data, val_data = all_ids[:split], all_ids[split:]
    print(f"Tokens | train: {len(train_data):,} | val: {len(val_data):,}")

    cfg = build_config(args)
    model = ModernLLM(cfg).to(device)
    optimizer = configure_adamw(model, lr=args.max_lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    total_p = model.count_parameters() / 1e6
    active_p = model.count_active_parameters() / 1e6
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(
        f"Model  | {model.architecture_summary()} | Layers: {cfg.n_layers} | d_model: {cfg.d_model} "
        f"| Params: {total_p:.2f}M (Active: {active_p:.2f}M) | {tokens_per_step:,} tok/step\n"
    )

    ckpt_path = args.out_dir / f"modern_llm_{args.arch}_best.pt"
    best_val_loss = float("inf")
    min_lr = args.max_lr * 0.1
    t_start = time.perf_counter()

    for step in range(args.steps):
        lr = get_cosine_lr(step, args.max_lr, min_lr, args.warmup_steps, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = get_random_batch(train_data, args.batch_size, args.seq_len, device=device)
            ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if device == "cuda"
                else nullcontext()
            )
            with ctx:
                _, loss = model(x, targets=y)
                assert loss is not None
                scaled_loss = loss / args.grad_accum

            step_loss += loss.item() / args.grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        is_eval_step = (step % args.eval_every == 0) or (step == args.steps - 1)
        if is_eval_step:
            val_loss, val_ppl = evaluate_loss(
                model, val_data, args.batch_size, args.seq_len, eval_batches=12, device=device
            )
            tag = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(ckpt_path, model, optimizer, step=step + 1, val_loss=val_loss)
                tag = " *saved*"

            aux_str = f" | aux {model.last_aux_loss:.3f}" if model.last_aux_loss is not None else ""
            elapsed = time.perf_counter() - t_start
            tok_sec = ((step + 1) * tokens_per_step) / max(elapsed, 1e-6)
            print(
                f"step {step:4d}/{args.steps} | lr {lr:.2e} | train {step_loss:.3f} "
                f"| val {val_loss:.3f} (ppl {val_ppl:6.1f}) | grad {grad_norm:.2f}"
                f"{aux_str} | {tok_sec:,.0f} tok/s{tag}"
            )

    total_time = time.perf_counter() - t_start
    print(
        f"\nDone in {total_time:.1f}s | Best Val Loss: {best_val_loss:.3f} "
        f"(PPL: {math.exp(min(best_val_loss, 20.0)):.1f}) | Saved -> {ckpt_path}"
    )

    # Preview generation from the best saved checkpoint
    from modern_llm_lab.train import load_checkpoint

    best_model, _ = load_checkpoint(ckpt_path, device=device)
    seed = torch.tensor([tok.encode("First Citizen:\n")], dtype=torch.long, device=device)
    out = best_model.generate(seed, max_new_tokens=120, temperature=0.8, top_k=40, use_cache=True)
    print("\n=== Sample Generation (Best Checkpoint + Cache) ===")
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
