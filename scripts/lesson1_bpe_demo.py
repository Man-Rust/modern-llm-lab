import time
from pathlib import Path

from modern_llm_lab.bpe import BytePairTokenizer


def main() -> None:
    # Reuse your existing TinyShakespeare file if present
    shakespeare_path = Path.home() / "Deep_Learning_Projects" / "input.txt"
    if shakespeare_path.exists():
        text = shakespeare_path.read_text(encoding="utf-8")
        source = str(shakespeare_path)
    else:
        text = ("First Citizen: Before we proceed any further, hear me speak.\n" * 500)
        source = "built-in fallback corpus"

    vocab_size = 512
    print(f"Training Byte-Level BPE (vocab_size={vocab_size}) on {source} ({len(text):,} chars)...")

    t0 = time.perf_counter()
    tok = BytePairTokenizer()
    tok.train(text, vocab_size=vocab_size, special_tokens=["<|endoftext|>"])
    dt = time.perf_counter() - t0

    encoded = tok.encode(text)
    raw_bytes = len(text.encode("utf-8"))
    ratio = raw_bytes / len(encoded)

    print(f"Done in {dt:.2f}s | Learned merges: {len(tok.merges)} | Total vocab: {tok.vocab_size}")
    print(f"Raw UTF-8 bytes: {raw_bytes:,} -> BPE tokens: {len(encoded):,} (Compression: {ratio:.2f}x)")

    print("\nFirst 12 learned merges (most frequent patterns in Shakespeare):")
    for idx, ((a, b), new_id) in enumerate(list(tok.merges.items())[:12], start=1):
        print(f"  {idx:2d}. {tok.vocab[a]!r} + {tok.vocab[b]!r} -> {tok.vocab[new_id]!r} (id={new_id})")

    print("\nLive Tokenization Inspection (English, Spaces, Code, Hindi, Emojis):")
    probes = [
        "First Citizen: hear me speak!",
        "Paris vs Paris",
        "strawberry",
        "नमस्ते AI! 🚀",
        "<|endoftext|>KING RICHARD:",
    ]
    for s in probes:
        ids = tok.encode(s)
        pieces = [tok.vocab[i].decode("utf-8", errors="replace") for i in ids]
        print(f"  {s!r:<32} -> {len(ids):2d} tokens | {pieces}")
        assert tok.decode(ids) == s

    out_path = Path("artifacts/bpe_shakespeare_512.json")
    tok.save(out_path)
    print(f"\nSaved trained tokenizer -> {out_path}")


if __name__ == "__main__":
    main()
