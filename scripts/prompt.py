from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from modern_llm_lab.bpe import BytePairTokenizer
from modern_llm_lab.train import load_checkpoint


def run_prompt(
    model,
    tokenizer: BytePairTokenizer,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    use_cache: bool,
    device: str,
) -> None:
    ids = tokenizer.encode(prompt_text)
    if not ids:
        print("[!] Prompt encoded to 0 tokens.")
        return

    max_prompt = model.config.max_seq_len - 1
    if len(ids) > max_prompt:
        ids = ids[-max_prompt:]

    seed = torch.tensor([ids], dtype=torch.long, device=device)
    t0 = time.perf_counter()
    out = model.generate(
        seed,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        use_cache=use_cache,
    )
    dt = time.perf_counter() - t0
    new_count = out.shape[1] - seed.shape[1]

    print("\n--- Generated Output ---")
    print(tokenizer.decode(out[0].tolist()))
    print("------------------------")
    print(
        f"[{new_count} new tokens in {dt:.2f}s | {new_count / max(dt, 1e-6):.1f} tok/s "
        f"| cache={'ON' if use_cache else 'OFF'} | temp={temperature} | top_k={top_k}]\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive prompt CLI for ModernLLM checkpoints.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("artifacts/modern_llm_shakespeare.pt"),
        help="Path to saved .pt checkpoint",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("artifacts/bpe_shakespeare_512.json"),
        help="Path to trained BPE tokenizer JSON",
    )
    parser.add_argument("--prompt", type=str, default=None, help="One-shot prompt (skips REPL)")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--no-cache", action="store_true", help="Disable KV/MLA cache")
    args = parser.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {args.ckpt}. Run lesson6_train_and_profile.py or train_gpu.py first."
        )
    if not args.tokenizer.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {args.tokenizer}. Run lesson1_bpe_demo.py first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    model, meta = load_checkpoint(args.ckpt, device=device)
    model.eval()

    total_p = model.count_parameters() / 1e6
    active_p = model.count_active_parameters() / 1e6
    print(f"Loaded {args.ckpt} on [{device}]")
    print(
        f"  Arch: {model.architecture_summary()} | Layers: {model.config.n_layers} "
        f"| d_model: {model.config.d_model} | Params: {total_p:.2f}M (Active: {active_p:.2f}M)"
    )
    print(f"  Step: {meta.get('step', '?')} | Val Loss: {meta.get('val_loss', float('nan')):.3f}")

    use_cache = not args.no_cache
    if args.prompt is not None:
        # Allow literal '\n' from shell arguments
        prompt_text = args.prompt.replace("\\n", "\n")
        run_prompt(
            model, tokenizer, prompt_text, args.max_new_tokens, args.temperature, args.top_k, use_cache, device
        )
        return

    print("\nInteractive mode — type a prompt and hit Enter.")
    print("Commands: :temp <val> | :tokens <n> | :quit\n")
    temp = args.temperature
    max_toks = args.max_new_tokens

    while True:
        try:
            raw = input("prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not raw:
            continue
        if raw in (":quit", ":q", "exit"):
            break
        if raw.startswith(":temp "):
            temp = float(raw.split()[1])
            print(f"  temperature -> {temp}")
            continue
        if raw.startswith(":tokens "):
            max_toks = int(raw.split()[1])
            print(f"  max_new_tokens -> {max_toks}")
            continue

        run_prompt(
            model, tokenizer, raw.replace("\\n", "\n"), max_toks, temp, args.top_k, use_cache, device
        )


if __name__ == "__main__":
    main()
