import math

import torch

from modern_llm_lab.model import ModelConfig, ModernLLM


def _tiny_config(tie_embeddings: bool = True) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=64,
        tie_embeddings=tie_embeddings,
    )


def test_kv_cache_matches_uncached_generation_exactly() -> None:
    """Gold-standard proof: KV-cached decoding must produce bit-identical tokens."""
    torch.manual_seed(42)
    model = ModernLLM(_tiny_config()).eval()
    prompt = torch.randint(0, 128, (2, 10))

    out_uncached = model.generate(prompt, max_new_tokens=15, temperature=0.0, use_cache=False)
    out_cached = model.generate(prompt, max_new_tokens=15, temperature=0.0, use_cache=True)

    assert torch.equal(out_uncached, out_cached)


def test_chunked_prefill_plus_decode_matches_full_forward() -> None:
    """Proves bottom-right causal masking works across multi-token chunks + decode."""
    torch.manual_seed(7)
    model = ModernLLM(_tiny_config()).eval()
    tokens = torch.randint(0, 128, (2, 12))

    # Full uncached reference pass
    logits_full, _ = model(tokens)

    # Incremental pass: chunk [0:5], chunk [5:11], then single token [11:12]
    cache = model.allocate_kv_cache(batch_size=2)
    l1, _ = model(tokens[:, 0:5], kv_cache=cache, start_pos=0)
    l2, _ = model(tokens[:, 5:11], kv_cache=cache, start_pos=5)
    l3, _ = model(tokens[:, 11:12], kv_cache=cache, start_pos=11)
    logits_cached = torch.cat([l1, l2, l3], dim=1)

    torch.testing.assert_close(logits_full, logits_cached, rtol=1e-4, atol=1e-4)


def test_training_loss_scale_and_gradients() -> None:
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = ModernLLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None

    # Random untrained model cross-entropy should start near ln(vocab_size)
    expected_init_loss = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected_init_loss) < 0.5

    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_weight_tying_shares_embedding_and_head() -> None:
    tied = ModernLLM(_tiny_config(tie_embeddings=True))
    untied = ModernLLM(_tiny_config(tie_embeddings=False))
    assert tied.lm_head.weight is tied.tok_emb.weight
    assert untied.count_parameters() - tied.count_parameters() == 128 * 64


def _deepseek_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_seq_len=64,
        use_mla=True,
        use_moe=True,
        n_experts=4,
        top_k=2,
        d_ff_expert=64,
        use_shared_expert=True,
    )


def test_deepseek_mode_mla_moe_cache_matches_uncached() -> None:
    """Flipping use_mla=True, use_moe=True must keep bit-exact cached generation."""
    torch.manual_seed(42)
    model = ModernLLM(_deepseek_config()).eval()
    prompt = torch.randint(0, 128, (2, 8))

    out_uncached = model.generate(prompt, max_new_tokens=12, temperature=0.0, use_cache=False)
    out_cached = model.generate(prompt, max_new_tokens=12, temperature=0.0, use_cache=True)

    assert torch.equal(out_uncached, out_cached)
    assert model.count_active_parameters() < model.count_parameters()


def test_deepseek_mode_training_aux_loss_and_checkpoint(tmp_path) -> None:
    from modern_llm_lab.train import configure_adamw, load_checkpoint, save_checkpoint

    torch.manual_seed(7)
    cfg = _deepseek_config()
    model = ModernLLM(cfg)
    opt = configure_adamw(model, lr=1e-3, weight_decay=0.1)

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(x, targets=y)

    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None
    assert model.last_aux_loss is not None and model.last_aux_loss >= 0.9

    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    ckpt = tmp_path / "deepseek_mode.pt"
    save_checkpoint(ckpt, model, opt, step=10, val_loss=loss.item())
    reloaded, _ = load_checkpoint(ckpt)
    assert reloaded.config.use_mla is True
    assert reloaded.config.use_moe is True
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x)[0], reloaded(x)[0])
