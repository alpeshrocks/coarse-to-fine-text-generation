"""What each run trains: network sizes, training batches and losses for both tasks.

Two tasks, four networks each:

- `text`: unconditional generation of 64-token TinyStories chunks.
- `sudoku`: completing 6x6 boards; the puzzle is a 36-token prompt.

`gpt` and `diffusion` are one `Transformer` class with the causal switch on or
off. `vqvae` is the next-concept tokenizer; `ncm` is the level-wise generator
trained on that tokenizer's codes (the tokenizer is frozen by then). `ncm-clean` is
a single-seed check: the same generator trained without code corruption.

Generation-time parameters are held close: the GPT's network on one side, the
generator plus the tokenizer's decoder on the other. The tokenizer's encoder is
only used in training and is reported separately.
"""

import os
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ncm import sudoku
from ncm.generator import GenConfig, LevelGenerator
from ncm.model import ModelConfig, Transformer
from ncm.objectives import MASK_FLOOR, ar_loss, diffusion_loss, mask_levels
from ncm.vqvae import VQVAE, VQConfig

Task = Literal["text", "sudoku"]
Kind = Literal["gpt", "diffusion", "vqvae", "ncm", "ncm-clean"]
TASKS: tuple[Task, ...] = ("text", "sudoku")
KINDS: tuple[Kind, ...] = ("gpt", "diffusion", "vqvae", "ncm")

TEXT_LENGTH = 64
TEXT_LEVELS = (1, 2, 4, 8, 16, 32, 64)
SUDOKU_LEVELS = (1, 2, 4, 9, 18, 36)
SUDOKU_INPUT = 2 * sudoku.CELLS + 1  # puzzle, separator, answer


def tiny() -> bool:
    """`NCM_PROFILE=tiny` shrinks every network so the whole pipeline runs in tests."""
    return os.environ.get("NCM_PROFILE") == "tiny"


def token_config(task: Task, kind: Kind, vocab: int) -> ModelConfig:
    causal = kind == "gpt"
    if task == "text":
        size = {"n_layer": 6, "d_model": 192, "n_head": 6}
        block = TEXT_LENGTH
    else:
        size = {"n_layer": 4, "d_model": 128, "n_head": 4}
        block = SUDOKU_INPUT
    if tiny():
        size = {"n_layer": 1, "d_model": 32, "n_head": 2}
    return ModelConfig(
        vocab_size=vocab, block_size=block, causal=causal, mask_token=not causal, **size
    )


def vq_config(task: Task, vocab: int) -> VQConfig:
    if task == "text":
        config = VQConfig(vocab_size=vocab, length=TEXT_LENGTH, levels=TEXT_LEVELS)
    else:
        config = VQConfig(
            vocab_size=sudoku.VOCAB,
            length=sudoku.CELLS,
            levels=SUDOKU_LEVELS,
            d_model=128,
            n_head=4,
            code_dim=32,
            codebook_size=64,
        )
    if tiny():
        config = VQConfig(
            vocab_size=config.vocab_size,
            length=config.length,
            levels=config.levels,
            d_model=32,
            n_head=2,
            code_dim=8,
            codebook_size=16,
        )
    return config


def gen_config(task: Task, vq: VQConfig) -> GenConfig:
    if tiny():
        layers, width, heads = 1, 32, 2
    elif task == "text":
        layers, width, heads = 4, 192, 6
    else:
        layers, width, heads = 3, 128, 4
    prompt = task == "sudoku"
    return GenConfig(
        levels=vq.levels,
        length=vq.length,
        code_dim=vq.code_dim,
        codebook_size=vq.codebook_size,
        d_model=width,
        n_layer=layers,
        n_head=heads,
        prefix_vocab=sudoku.VOCAB if prompt else 0,
        prefix_length=sudoku.CELLS if prompt else 0,
    )


def build(task: Task, kind: Kind, vocab: int) -> nn.Module:
    if kind in ("gpt", "diffusion"):
        return Transformer(token_config(task, kind, vocab))
    vq = vq_config(task, vocab)
    if kind == "vqvae":
        return VQVAE(vq)
    config = gen_config(task, vq)
    if kind == "ncm-clean":
        config = replace(config, corrupt_first=0.0, corrupt_last=0.0)
    return LevelGenerator(config)


@dataclass
class Batch:
    """Text: `windows [B, 65]`. Sudoku: `puzzles` and `grids`, both `[B, 36]`."""

    windows: Tensor | None = None
    puzzles: Tensor | None = None
    grids: Tensor | None = None

    def to(self, device: str) -> "Batch":
        return Batch(*(t.to(device) if t is not None else None for t in self._parts()))

    def _parts(self) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        return (self.windows, self.puzzles, self.grids)


def sudoku_sequence(puzzles: Tensor, answers: Tensor) -> Tensor:
    sep = torch.full((puzzles.shape[0], 1), sudoku.SEP, dtype=torch.long, device=puzzles.device)
    return torch.cat((puzzles, sep, answers), dim=1)


def sudoku_gpt_loss(model: Transformer, puzzles: Tensor, grids: Tensor) -> Tensor:
    """Next-token loss on the blank cells of the answer only; clues are given."""
    sequence = sudoku_sequence(puzzles, grids)
    logits = model(sequence[:, :-1])[:, sudoku.CELLS :]
    nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), grids.reshape(-1), reduction="none"
    ).view_as(grids)
    blank = (puzzles == sudoku.BLANK).float()
    return (nll * blank).sum() / blank.sum().clamp(min=1)


def sudoku_diffusion_loss(
    model: Transformer, puzzles: Tensor, grids: Tensor, generator: torch.Generator
) -> Tensor:
    """Masked diffusion loss over blank cells: mask each with probability t, weight 1/t."""
    batch = grids.shape[0]
    levels = mask_levels(batch, generator)
    draw = torch.rand(grids.shape, generator=generator).to(grids.device)
    blank = puzzles == sudoku.BLANK
    masked = blank & (draw < levels.to(grids.device)[:, None])
    noisy = torch.where(masked, model.config.mask_id, grids)
    logits = model(sudoku_sequence(puzzles, noisy))[:, sudoku.CELLS + 1 :]
    nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), grids.reshape(-1), reduction="none"
    ).view_as(grids)
    weight = masked.float() / levels.to(grids.device).clamp(min=MASK_FLOOR)[:, None]
    return (nll * weight).sum() / blank.float().sum().clamp(min=1)


def loss(
    task: Task,
    kind: Kind,
    network: nn.Module,
    batch: Batch,
    generator: torch.Generator,
    vq: VQVAE | None = None,
) -> Tensor:
    if task == "text":
        assert batch.windows is not None
        window = batch.windows
        if kind == "gpt":
            assert isinstance(network, Transformer)
            return ar_loss(network, window)
        if kind == "diffusion":
            assert isinstance(network, Transformer)
            return diffusion_loss(network, window, generator)
        if kind == "vqvae":
            assert isinstance(network, VQVAE)
            return network.loss(window[:, :TEXT_LENGTH], generator)[0]
        assert isinstance(network, LevelGenerator)
        assert vq is not None
        return network.loss(vq, window[:, :TEXT_LENGTH], generator)[0]
    assert batch.puzzles is not None
    assert batch.grids is not None
    if kind == "gpt":
        assert isinstance(network, Transformer)
        return sudoku_gpt_loss(network, batch.puzzles, batch.grids)
    if kind == "diffusion":
        assert isinstance(network, Transformer)
        return sudoku_diffusion_loss(network, batch.puzzles, batch.grids, generator)
    if kind == "vqvae":
        assert isinstance(network, VQVAE)
        return network.loss(batch.grids, generator)[0]
    assert isinstance(network, LevelGenerator)
    assert vq is not None
    return network.loss(vq, batch.grids, generator, prefix=batch.puzzles)[0]
