from pathlib import Path

from modern_llm_lab.bpe import BytePairTokenizer


def test_bpe_roundtrip_english_hindi_code_and_emoji() -> None:
    corpus = (
        "First Citizen: Before we proceed any further, hear me speak.\n"
        "All: Speak, speak.\n"
    ) * 20
    tok = BytePairTokenizer()
    tok.train(corpus, vocab_size=300, special_tokens=["<|endoftext|>"])

    samples = [
        "First Citizen: Before we proceed!",
        "Paris vs Paris — leading spaces matter.",
        "def attention(q, k, v): return (q @ k.T) / 8",
        "नमस्ते AI! 🚀🔥",
        "<|endoftext|>Hello<|endoftext|>",
        "",
    ]
    for sample in samples:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample


def test_bpe_special_token_is_single_id() -> None:
    tok = BytePairTokenizer()
    tok.train("hello world hello world", vocab_size=265, special_tokens=["<|endoftext|>"])
    eot_id = tok.special_tokens["<|endoftext|>"]

    ids = tok.encode("<|endoftext|>hello<|endoftext|>")
    assert ids[0] == eot_id
    assert ids[-1] == eot_id
    assert ids.count(eot_id) == 2


def test_bpe_compresses_text_and_survives_save_load(tmp_path: Path) -> None:
    corpus = "banana bandana banana bandana " * 30
    tok = BytePairTokenizer()
    tok.train(corpus, vocab_size=280, special_tokens=["<|endoftext|>"])

    raw_bytes = len(corpus.encode("utf-8"))
    ids = tok.encode(corpus)
    assert len(ids) < raw_bytes * 0.5  # > 2x compression

    save_path = tmp_path / "bpe.json"
    tok.save(save_path)
    reloaded = BytePairTokenizer.load(save_path)

    assert reloaded.encode(corpus) == ids
    assert reloaded.decode(ids) == corpus


def test_bpe_decode_handles_invalid_utf8_gracefully() -> None:
    tok = BytePairTokenizer()
    # 0xFF is never valid UTF-8; decoder must replace instead of crashing
    assert tok.decode([255]) == "\ufffd"
