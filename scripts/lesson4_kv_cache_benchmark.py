import time
from pathlib import Path

import torch

from modern_llm_lab.bpe import BytePairTokenizer
from modern_llm_lab.model import ModelConfig, ModernLLM


def main() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=512,
        d_model=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        max_seq_len=512,
    )
    model = ModernLLM(cfg).eval()
    print(
        f"ModernLLM Ready | Layers: {cfg.n_layers} | d_model: {cfg.d_model} "
        f"| Q/KV heads: {cfg.n_heads}/{cfg.n_kv_heads} | d_ff: {cfg.d_ff} "
        f"| Params: {model.count_parameters() / 1e6:.2f}M\n"
    )

    # 1. Speed race: Uncached vs. KV-Cached generation on CPU
    print("=== 1. CPU Decoding Speed Race: Naive Uncached vs. KV-Cache (prompt=32 tokens) ===")
    prompt = torch.randint(0, cfg.vocab_size, (1, 32))
    for n_new in [32, 64, 128]:
        t0 = time.perf_counter()
        out_slow = model.generate(prompt, max_new_tokens=n_new, temperature=0.0, use_cache=False)
        dt_slow = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_fast = model.generate(prompt, max_new_tokens=n_new, temperature=0.0, use_cache=True)
        dt_fast = time.perf_counter() - t0

        assert torch.equal(out_slow, out_fast), "Mismatch between cached and uncached!"
        speedup = dt_slow / dt_fast
        print(
            f"  +{n_new:3d} tokens | Uncached: {dt_slow:5.2f}s ({n_new / dt_slow:5.1f} tok/s) "
            f"| KV-Cache: {dt_fast:5.2f}s ({n_new / dt_fast:5.1f} tok/s) | Speedup: {speedup:.2f}x"
        )

    # 2. Mini overfit sanity check using our Lesson 1 BPE tokenizer!
    print("\n=== 2. Overfit Sanity Check (Proves End-to-End Learning With Our BPE Tokenizer) ===")
    tok_path = Path("artifacts/bpe_shakespeare_512.json")
    if tok_path.exists():
        tok = BytePairTokenizer.load(tok_path)
    else:
        tok = BytePairTokenizer()
        tok.train("First Citizen: Before we proceed any further, hear me speak.\n" * 40, vocab_size=512)

    snippet = (
        "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
        "All:\nSpeak, speak.\n\n"
        "First Citizen:\nYou are all resolved rather to die than to famish?"
    )
    ids = tok.encode(snippet)
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    for step in range(41):
        _, loss = model(x, targets=y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (0, 10, 20, 40):
            print(f"  step {step:2d} | loss: {loss.item():.4f}")

    # Generate from just the first 6 tokens of the prompt using KV-Cache!
    seed = torch.tensor([ids[:6]], dtype=torch.long)
    generated = model.generate(seed, max_new_tokens=len(ids) - 6, temperature=0.0, use_cache=True)
    print("\nPrompt     :", repr(tok.decode(ids[:6])))
    print("Generated  :", repr(tok.decode(generated[0].tolist())))


if __name__ == "__main__":
    main()
