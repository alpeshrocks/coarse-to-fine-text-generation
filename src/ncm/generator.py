"""The level-wise generator of next-concept modeling, and its sampler.

For level `k` the generator sees the running reconstruction after levels
`1..k-1`, pooled to the `l_k` positions of level `k`, and predicts all `l_k`
codes of level `k` at once. Level 1 sees one learned start vector. The paper's
unconditional models use block-diagonal attention: each level attends only to
itself, which is enough because its input already carries everything decided
so far. Conditional models add a prompt that every level may read
(prefix-LM attention); the prompt reads only itself.

Training puts every level in one sequence and predicts all codes in one pass,
with each code weighted equally (the paper's alpha = 0). Inputs are built from
codes that are randomly replaced, more often at coarse levels, so the generator
learns to cope with its own sampling mistakes; targets stay clean.

Sampling runs one pass per level over just that level (plus the prompt), then
one decoder pass, so a hierarchy of K levels costs K + 1 network passes. Any
prefix of levels can be decoded, which gives a quality-for-passes curve.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ncm.model import (
    Block,
    RMSNorm,
    check_heads,
    count_parameters,
    init_weights,
    rope_angles,
    scale_residuals,
)
from ncm.vqvae import VQVAE, level_positions, pool, stretch


@dataclass(frozen=True)
class GenConfig:
    levels: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    length: int = 64
    code_dim: int = 64
    codebook_size: int = 1024
    d_model: int = 192
    n_layer: int = 4
    n_head: int = 6
    prefix_vocab: int = 0
    prefix_length: int = 0
    # Code corruption rate at the first and the last level, linear in between.
    corrupt_first: float = 0.8
    corrupt_last: float = 0.2
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        check_heads(self.d_model, self.n_head)
        if (self.prefix_vocab == 0) != (self.prefix_length == 0):
            raise ValueError("a prompt needs both a vocabulary and a length")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenConfig":
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        if "levels" in values:
            values["levels"] = tuple(values["levels"])
        return cls(**values)

    def corruption(self) -> list[float]:
        count = len(self.levels)
        if count == 1:
            return [self.corrupt_first]
        step = (self.corrupt_last - self.corrupt_first) / (count - 1)
        return [self.corrupt_first + step * k for k in range(count)]


def attention_mask(sizes: list[int], prefix: int, device: torch.device) -> Tensor:
    """True where a query may attend: within its own level, and to the prompt."""
    total = prefix + sum(sizes)
    group = torch.empty(total, dtype=torch.long, device=device)
    group[:prefix] = -1
    start = prefix
    for index, size in enumerate(sizes):
        group[start : start + size] = index
        start += size
    same = group[:, None] == group[None, :]
    to_prefix = (group[None, :] == -1).expand(total, total)
    return same | to_prefix


class LevelGenerator(nn.Module):
    def __init__(self, config: GenConfig) -> None:
        super().__init__()
        self.config = config
        c = config
        self.start = nn.Parameter(torch.zeros(c.d_model))
        self.proj_in = nn.Linear(c.code_dim, c.d_model, bias=False)
        self.level_emb = nn.Embedding(len(c.levels), c.d_model)
        self.prefix_emb = nn.Embedding(c.prefix_vocab, c.d_model) if c.prefix_vocab else None
        self.blocks = nn.ModuleList(Block(c.d_model, c.n_head) for _ in range(c.n_layer))
        self.norm_f = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.codebook_size, bias=False)
        self.apply(init_weights)
        nn.init.normal_(self.start, std=0.02)
        scale_residuals(self.blocks, c.n_layer)
        self.positions = level_positions(c.levels, c.length)
        self.passes = 0

    def num_parameters(self) -> int:
        return count_parameters(self)

    def _level_inputs(self, level: int, previous: Tensor | None, batch: int) -> Tensor:
        size = self.config.levels[level]
        if level == 0 or previous is None:
            x = self.start.expand(batch, size, -1)
        else:
            x = self.proj_in(pool(previous, size))
        level_vec: Tensor = self.level_emb.weight[level]
        return x + level_vec

    def _run(self, x: Tensor, positions: Tensor, mask: Tensor) -> Tensor:
        self.passes += 1
        head_dim = self.config.d_model // self.config.n_head
        cos, sin = rope_angles(positions.to(x.device), head_dim, self.config.rope_base)
        for block in self.blocks:
            x = block(x, cos, sin, mask=mask)
        logits: Tensor = self.head(self.norm_f(x))
        return logits

    def _with_prefix(
        self, parts: list[Tensor], positions: list[Tensor], prefix: Tensor | None
    ) -> tuple[Tensor, Tensor, int]:
        p = self.config.prefix_length
        if p:
            if prefix is None or self.prefix_emb is None:
                raise ValueError("this generator needs a prompt")
            parts = [self.prefix_emb(prefix), *parts]
            positions = [torch.arange(p, dtype=torch.float32)] + [q + p for q in positions]
        return torch.cat(parts, dim=1), torch.cat(positions), p

    def forward_levels(
        self, previous: list[Tensor | None], batch: int, prefix: Tensor | None
    ) -> Tensor:
        """Logits for every level at once; `previous[k]` is the reconstruction before level k."""
        parts = [self._level_inputs(k, previous[k], batch) for k in range(len(previous))]
        positions = [self.positions[k] for k in range(len(previous))]
        x, pos, p = self._with_prefix(parts, positions, prefix)
        sizes = [self.config.levels[k] for k in range(len(previous))]
        mask = attention_mask(sizes, p, x.device)
        return self._run(x, pos, mask)[:, p:]

    def loss(
        self, vq: VQVAE, tokens: Tensor, generator: torch.Generator, prefix: Tensor | None = None
    ) -> tuple[Tensor, dict[str, float]]:
        """Cross-entropy over every code of every level, inputs built from corrupted codes."""
        with torch.no_grad():
            clean = vq.tokenize(tokens).codes
            corrupted = []
            for index, rate in zip(clean, self.config.corruption(), strict=True):
                flip = torch.rand(index.shape, generator=generator) < rate
                noise = torch.randint(
                    0, self.config.codebook_size, index.shape, generator=generator
                )
                corrupted.append(torch.where(flip.to(index.device), noise.to(index.device), index))
            cumulative = vq.reconstruct_from_codes(corrupted[:-1])
        previous: list[Tensor | None] = [None, *cumulative]
        logits = self.forward_levels(previous, tokens.shape[0], prefix)
        targets = torch.cat(clean, dim=1)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))
        return ce, {"ce": float(ce.detach())}

    @torch.no_grad()
    def sample_level(
        self,
        level: int,
        previous: Tensor | None,
        batch: int,
        temperature: float,
        generator: torch.Generator,
        prefix: Tensor | None = None,
    ) -> Tensor:
        """Codes `[B, l_k]` for one level, all positions in one pass."""
        x = self._level_inputs(level, previous, batch)
        x, pos, p = self._with_prefix([x], [self.positions[level]], prefix)
        mask = attention_mask([self.config.levels[level]], p, x.device)
        logits = self._run(x, pos, mask)[:, p:]
        if temperature <= 0:
            return logits.argmax(dim=-1)
        probs = torch.softmax(logits.float().cpu() / temperature, dim=-1)
        flat = probs.reshape(-1, probs.shape[-1])
        picks = torch.multinomial(flat, 1, generator=generator).view(probs.shape[:-1])
        return picks.to(logits.device)


@dataclass
class NCMSample:
    tokens: Tensor  # `[B, L]`, decoded after the last level used
    codes: list[Tensor]
    passes: int  # generator passes plus one decoder pass


@torch.no_grad()
def ncm_generate(
    vq: VQVAE,
    gen: LevelGenerator,
    batch: int,
    temperature: float,
    generator: torch.Generator,
    levels: int | None = None,
    prefix: Tensor | None = None,
) -> NCMSample:
    """Generate coarse to fine for `levels` levels (all by default), then decode once."""
    count = len(gen.config.levels) if levels is None else levels
    if not 1 <= count <= len(gen.config.levels):
        raise ValueError(f"levels must be between 1 and {len(gen.config.levels)}")
    codes: list[Tensor] = []
    total: Tensor | None = None
    passes = 0
    for level in range(count):
        index = gen.sample_level(level, total, batch, temperature, generator, prefix)
        passes += 1
        codes.append(index)
        piece = stretch(vq.codebook.lookup(index), vq.config.length)
        total = piece if total is None else total + piece
    assert total is not None
    tokens = vq.decode(total).argmax(dim=-1)
    return NCMSample(tokens=tokens, codes=codes, passes=passes + 1)
