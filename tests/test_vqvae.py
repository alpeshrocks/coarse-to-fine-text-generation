"""The multiscale residual tokenizer: shapes, residual refinement and codebook upkeep."""

import pytest
import torch

from ncm.vqvae import VQVAE, Codebook, VQConfig, level_positions, pool, stretch


def tiny_config(**overrides: object) -> VQConfig:
    base: dict[str, object] = {"vocab_size": 50, "length": 16, "levels": (1, 2, 4, 8, 16),
                               "d_model": 32, "n_head": 2, "code_dim": 8, "codebook_size": 32}  # fmt: skip
    base.update(overrides)
    return VQConfig(**base)  # type: ignore[arg-type]


def test_levels_must_grow_to_the_chunk_length() -> None:
    with pytest.raises(ValueError, match="increasing"):
        tiny_config(levels=(1, 4, 2, 16))
    with pytest.raises(ValueError, match="chunk length"):
        tiny_config(levels=(1, 2, 8))


def test_pool_and_stretch_shapes_and_constants() -> None:
    x = torch.arange(16.0).view(1, 16, 1)
    assert torch.allclose(pool(x, 4).flatten(), torch.tensor([1.5, 5.5, 9.5, 13.5]))
    one = torch.ones(2, 1, 3)
    assert torch.equal(stretch(one, 16), torch.ones(2, 16, 3))
    assert stretch(torch.randn(2, 4, 3), 16).shape == (2, 16, 3)
    assert pool(torch.randn(2, 36, 3), 9).shape == (2, 9, 3)


def test_level_positions_are_code_centres() -> None:
    first, second = level_positions((1, 2), 16)
    assert first.tolist() == [7.5]
    assert second.tolist() == [3.5, 11.5]


def test_each_level_shrinks_the_residual() -> None:
    torch.manual_seed(0)
    vq = VQVAE(tiny_config(codebook_size=256))
    latent = vq.encode(torch.randint(0, 50, (4, 16)))
    # Initialise the codebook from live residuals, as the first training step does.
    vq.codebook.update(latent.detach().reshape(-1, 8), torch.zeros(64, dtype=torch.long),
                       torch.Generator().manual_seed(0))  # fmt: skip
    quantized = vq.quantize(latent)
    errors = [float((latent - c).pow(2).mean().detach()) for c in quantized.cumulative]
    assert errors[-1] < errors[0]
    assert [c.shape[1] for c in quantized.codes] == [1, 2, 4, 8, 16]
    rebuilt = vq.reconstruct_from_codes(quantized.codes)
    assert all(torch.allclose(a, b) for a, b in zip(rebuilt, quantized.cumulative, strict=True))


def test_loss_trains_encoder_and_updates_codebook() -> None:
    torch.manual_seed(0)
    vq = VQVAE(tiny_config()).train()
    tokens = torch.randint(0, 50, (8, 16))
    before = vq.codebook.embed.clone()
    loss, info = vq.loss(tokens, torch.Generator().manual_seed(1))
    loss.backward()  # type: ignore[no-untyped-call]
    assert vq.tok_emb.weight.grad is not None and vq.encoder[0].attn.qkv.weight.grad is not None
    assert not torch.equal(before, vq.codebook.embed)
    assert info["ce"] > 0 and info["commit"] >= 0
    assert vq.decode(torch.zeros(2, 16, 8)).shape == (2, 16, 50)


def test_dead_codes_are_restarted_from_live_vectors() -> None:
    book = Codebook(size=4, dim=2, decay=0.5, dead_count=0.3)
    gen = torch.Generator().manual_seed(0)
    vectors = torch.tensor([[1.0, 0.0], [1.0, 0.1], [0.9, 0.0]])
    book.update(vectors, torch.zeros(3, dtype=torch.long), gen)
    for _ in range(3):
        book.update(vectors, torch.zeros(3, dtype=torch.long), gen)
    assert int(book.restarts) > 0
    # Every restarted entry is one of the live vectors.
    for row in book.embed[1:]:
        assert any(torch.allclose(row, v) for v in vectors)


def test_decoder_parameters_exclude_the_encoder() -> None:
    vq = VQVAE(tiny_config())
    encoder_only = sum(p.numel() for p in vq.encoder.parameters()) + 32 + 32 * 8
    assert vq.decoder_parameters() + encoder_only == vq.num_parameters()
