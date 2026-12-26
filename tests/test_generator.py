"""The level-wise generator: attention pattern, independence of levels and pass counts."""

import itertools

import torch

from ncm.generator import GenConfig, LevelGenerator, attention_mask, ncm_generate
from ncm.vqvae import VQVAE, VQConfig

LEVELS = (1, 2, 4, 8)


def pair(prefix: int = 0) -> tuple[VQVAE, LevelGenerator]:
    torch.manual_seed(0)
    vq = VQVAE(VQConfig(vocab_size=30, length=8, levels=LEVELS, d_model=16, n_head=2,
                        code_dim=4, codebook_size=12))  # fmt: skip
    gen = LevelGenerator(GenConfig(levels=LEVELS, length=8, code_dim=4, codebook_size=12,
                                   d_model=16, n_layer=1, n_head=2,
                                   prefix_vocab=5 if prefix else 0, prefix_length=prefix))  # fmt: skip
    return vq.eval(), gen.eval()


def test_mask_is_block_diagonal_with_a_readable_prompt() -> None:
    mask = attention_mask([1, 2], prefix=2, device=torch.device("cpu"))
    expected = torch.tensor([
        [1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
    ], dtype=torch.bool)  # fmt: skip
    assert torch.equal(mask, expected)


def test_corruption_falls_linearly() -> None:
    rates = GenConfig(levels=LEVELS, length=8).corruption()
    assert rates[0] == 0.8 and abs(rates[-1] - 0.2) < 1e-9
    assert all(b < a for a, b in itertools.pairwise(rates))


def test_a_level_never_sees_another_level() -> None:
    _vq, gen = pair()
    previous = [None, torch.randn(1, 8, 4), torch.randn(1, 8, 4), torch.randn(1, 8, 4)]
    base = gen.forward_levels(previous, 1, None)
    changed = list(previous)
    changed[3] = torch.randn(1, 8, 4)
    after = gen.forward_levels(changed, 1, None)
    assert torch.allclose(base[:, :7], after[:, :7])  # levels 1 to 3 unchanged
    assert not torch.allclose(base[:, 7:], after[:, 7:])


def test_training_logits_match_one_level_sampling() -> None:
    """The level-at-a-time sampler sees exactly what training showed that level."""
    _vq, gen = pair()
    previous = [None, torch.randn(2, 8, 4), torch.randn(2, 8, 4), torch.randn(2, 8, 4)]
    full = gen.forward_levels(previous, 2, None)
    alone = gen.forward_levels([None, None, previous[2]], 2, None)
    # Level 3 (positions 3..6) depends only on its own input.
    assert torch.allclose(full[:, 3:7], alone[:, 3:7], atol=1e-5)


def test_generation_costs_one_pass_per_level_plus_the_decoder() -> None:
    vq, gen = pair()
    gen.passes = vq.passes = 0
    sample = ncm_generate(vq, gen, 3, 1.0, torch.Generator().manual_seed(0))
    assert sample.tokens.shape == (3, 8)
    assert sample.passes == 5 and gen.passes == 4 and vq.passes == 1
    short = ncm_generate(vq, gen, 3, 0.0, torch.Generator().manual_seed(0), levels=2)
    assert short.passes == 3 and len(short.codes) == 2


def test_prompt_changes_the_codes() -> None:
    vq, gen = pair(prefix=3)
    gen_a = ncm_generate(vq, gen, 1, 0.0, torch.Generator(), prefix=torch.tensor([[1, 2, 3]]))
    logits_a = gen.forward_levels([None], 1, torch.tensor([[1, 2, 3]]))
    logits_b = gen.forward_levels([None], 1, torch.tensor([[4, 4, 4]]))
    assert not torch.allclose(logits_a, logits_b)
    assert gen_a.tokens.shape == (1, 8)


def test_loss_is_finite_and_reaches_every_level() -> None:
    vq, gen = pair()
    gen.train()
    loss, info = gen.loss(vq, torch.randint(0, 30, (4, 8)), torch.Generator().manual_seed(0))
    loss.backward()  # type: ignore[no-untyped-call]
    assert torch.isfinite(loss) and info["ce"] > 0
    assert gen.level_emb.weight.grad is not None
    assert all(bool(row.abs().sum() > 0) for row in gen.level_emb.weight.grad)
