"""The multiscale residual VQ-VAE: text chunk in, a hierarchy of discrete codes out.

This follows the description in Kumbong et al. 2026 (Next-Concept Modeling),
whose quantiser in turn follows the next-scale residual quantiser of VAR
(Tian et al. 2024):

1. An encoder maps the `L` tokens of a chunk to `L` latent vectors.
2. Level `k` pools the current residual down to `l_k` vectors, replaces each by
   its nearest codebook entry, stretches the chosen entries back to length `L`,
   adds them to the running reconstruction and subtracts them from the residual.
   Levels grow from one vector to `L`, so the first code summarises the whole
   chunk and the last ones fix individual tokens.
3. A decoder maps a reconstruction (after any number of levels) back to token
   logits. Nested dropout trains it on truncated hierarchies too, so every
   prefix of levels decodes to text.

Choices made here that the paper does not pin down: mean pooling down
(`area`), linear interpolation up, one codebook shared by all levels, an EMA
codebook update with dead-code restarts, and one encoder block. Codebook use
is counted so that collapse is visible, not hidden.
"""

from dataclasses import asdict, dataclass, fields
from itertools import pairwise
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ncm.model import Block as _Block
from ncm.model import RMSNorm, check_heads, count_parameters, init_weights, rope_angles


@dataclass(frozen=True)
class VQConfig:
    vocab_size: int = 4096
    length: int = 64
    levels: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    d_model: int = 192
    n_head: int = 6
    encoder_layers: int = 1
    decoder_layers: int = 1
    code_dim: int = 64
    codebook_size: int = 1024
    commitment: float = 0.25
    ema_decay: float = 0.99
    # A code whose EMA count falls below this is restarted from a live residual.
    dead_count: float = 0.03
    nested_dropout: float = 0.5
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        check_heads(self.d_model, self.n_head)
        levels = tuple(self.levels)
        if not levels or any(b <= a for a, b in pairwise(levels)):
            raise ValueError("levels must be strictly increasing")
        if levels[-1] != self.length or levels[0] < 1:
            raise ValueError("levels must run from at least 1 up to the chunk length")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VQConfig":
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        if "levels" in values:
            values["levels"] = tuple(values["levels"])
        return cls(**values)


def unit_rms(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Scale every vector to a root mean square of one."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def pool(x: Tensor, size: int) -> Tensor:
    """Mean-pool `[B, L, C]` down to `[B, size, C]` (adaptive when L is not a multiple)."""
    return F.interpolate(x.transpose(1, 2), size=size, mode="area").transpose(1, 2)


def stretch(x: Tensor, size: int) -> Tensor:
    """Linearly interpolate `[B, l, C]` up to `[B, size, C]`; one vector becomes a constant."""
    if x.shape[1] == size:
        return x
    if x.shape[1] == 1:
        return x.expand(-1, size, -1)
    return F.interpolate(
        x.transpose(1, 2), size=size, mode="linear", align_corners=False
    ).transpose(1, 2)


def level_positions(levels: tuple[int, ...], length: int) -> list[Tensor]:
    """Text-space centre of each code: code i of l sits at (i + 0.5) * L / l - 0.5."""
    return [(torch.arange(n, dtype=torch.float32) + 0.5) * length / n - 0.5 for n in levels]


@dataclass
class Quantized:
    codes: list[Tensor]  # one `[B, l_k]` tensor per level
    cumulative: list[Tensor]  # reconstruction after levels 1..k, each `[B, L, code_dim]`
    commit: Tensor  # mean squared distance between pooled residuals and their codes


class Codebook(nn.Module):
    """One codebook shared by all levels, updated by exponential moving averages."""

    def __init__(self, size: int, dim: int, decay: float, dead_count: float) -> None:
        super().__init__()
        self.decay = decay
        self.dead_count = dead_count
        self.register_buffer("embed", torch.randn(size, dim) * 0.02)
        self.register_buffer("ema_count", torch.ones(size))
        self.register_buffer("ema_sum", self.embed.clone())
        self.register_buffer("initialised", torch.zeros((), dtype=torch.bool))
        self.register_buffer("restarts", torch.zeros((), dtype=torch.long))
        self.embed: Tensor
        self.ema_count: Tensor
        self.ema_sum: Tensor
        self.initialised: Tensor
        self.restarts: Tensor

    def nearest(self, x: Tensor) -> Tensor:
        """Index of the closest entry for every vector in `[..., dim]`."""
        flat = x.reshape(-1, x.shape[-1]).float()
        distance = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.embed.t()
            + self.embed.pow(2).sum(1)[None, :]
        )
        return distance.argmin(dim=1).view(x.shape[:-1])

    def lookup(self, codes: Tensor) -> Tensor:
        return F.embedding(codes, self.embed)

    @torch.no_grad()
    def update(self, vectors: Tensor, codes: Tensor, generator: torch.Generator) -> None:
        """EMA step from assigned vectors `[N, dim]`, then restart entries nobody uses."""
        size = self.embed.shape[0]
        if not bool(self.initialised):
            pick = torch.randint(0, vectors.shape[0], (size,), generator=generator)
            self.embed.copy_(vectors[pick.to(vectors.device)])
            self.ema_sum.copy_(self.embed)
            self.ema_count.fill_(1.0)
            self.initialised.fill_(True)
        onehot = F.one_hot(codes, size).type_as(vectors)
        self.ema_count.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(onehot.t() @ vectors, alpha=1 - self.decay)
        total = self.ema_count.sum()
        smoothed = (self.ema_count + 1e-5) / (total + size * 1e-5) * total
        self.embed.copy_(self.ema_sum / smoothed[:, None])
        dead = self.ema_count < self.dead_count
        count = int(dead.sum())
        if count:
            pick = torch.randint(0, vectors.shape[0], (count,), generator=generator)
            fresh = vectors[pick.to(vectors.device)]
            self.embed[dead] = fresh
            self.ema_sum[dead] = fresh
            self.ema_count[dead] = 1.0
            self.restarts.add_(count)


class VQVAE(nn.Module):
    def __init__(self, config: VQConfig) -> None:
        super().__init__()
        self.config = config
        c = config
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.encoder = nn.ModuleList(_Block(c.d_model, c.n_head) for _ in range(c.encoder_layers))
        self.enc_norm = RMSNorm(c.d_model)
        self.down = nn.Linear(c.d_model, c.code_dim, bias=False)
        self.up = nn.Linear(c.code_dim, c.d_model, bias=False)
        self.decoder = nn.ModuleList(_Block(c.d_model, c.n_head) for _ in range(c.decoder_layers))
        self.dec_norm = RMSNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(init_weights)
        self.codebook = Codebook(c.codebook_size, c.code_dim, c.ema_decay, c.dead_count)
        cos, sin = rope_angles(torch.arange(c.length), c.d_model // c.n_head, c.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.rope_cos: Tensor
        self.rope_sin: Tensor
        self.passes = 0

    def num_parameters(self) -> int:
        return count_parameters(self)

    def decoder_parameters(self) -> int:
        """Parameters used at generation time: up-projection, decoder blocks, output matrix."""
        parts: list[nn.Module] = [self.up, self.decoder, self.dec_norm, self.lm_head]
        return sum(count_parameters(p) for p in parts)

    def encode(self, tokens: Tensor) -> Tensor:
        x = self.tok_emb(tokens)
        for block in self.encoder:
            x = block(x, self.rope_cos, self.rope_sin)
        # Unit RMS per vector: the codebook and the encoder cannot drift apart in scale.
        # The first seed-0 run without this diverged (development loss 5.1, then 7.2).
        latent: Tensor = unit_rms(self.down(self.enc_norm(x)))
        return latent

    def quantize(self, latent: Tensor) -> Quantized:
        """Residual quantisation over every level, coarse to fine."""
        length = self.config.length
        residual = latent.detach()
        total = torch.zeros_like(residual)
        codes, cumulative = [], []
        commit = latent.new_zeros(())
        for size in self.config.levels:
            pooled = pool(residual, size)
            index = self.codebook.nearest(pooled)
            chosen = self.codebook.lookup(index)
            commit = commit + F.mse_loss(pool(latent, size) - pool(total, size), chosen)
            piece = stretch(chosen, length)
            total = total + piece
            residual = residual - piece
            codes.append(index)
            cumulative.append(total)
        return Quantized(codes, cumulative, commit / len(self.config.levels))

    def reconstruct_from_codes(self, codes: list[Tensor]) -> list[Tensor]:
        """Running reconstruction after each of the given levels."""
        total: Tensor | None = None
        out = []
        for index in codes:
            piece = stretch(self.codebook.lookup(index), self.config.length)
            total = piece if total is None else total + piece
            out.append(total)
        return out

    def decode(self, latent: Tensor) -> Tensor:
        """Token logits `[B, L, V]` for a (partial) reconstruction; one network pass."""
        self.passes += 1
        x = self.up(latent)
        for block in self.decoder:
            x = block(x, self.rope_cos, self.rope_sin)
        logits: Tensor = self.lm_head(self.dec_norm(x))
        return logits

    def loss(self, tokens: Tensor, generator: torch.Generator) -> tuple[Tensor, dict[str, float]]:
        """Token cross-entropy at a nested-dropout cut-off plus the commitment term.

        Each chunk keeps all levels with probability `1 - nested_dropout`, else a
        uniformly drawn prefix of them. The straight-through estimator sends the
        decoder's gradient to the encoder as if quantisation were the identity.
        """
        latent = self.encode(tokens)
        quantized = self.quantize(latent)
        batch, levels = tokens.shape[0], len(self.config.levels)
        truncate = torch.rand(batch, generator=generator) < self.config.nested_dropout
        cut = torch.where(
            truncate, torch.randint(0, levels, (batch,), generator=generator), levels - 1
        ).to(tokens.device)
        stacked = torch.stack(quantized.cumulative)  # [K, B, L, C]
        chosen = stacked[cut, torch.arange(batch, device=tokens.device)]
        # Straight-through only where all levels are kept: for a truncated hierarchy the
        # identity gradient would tell the encoder about a reconstruction it did not make,
        # so those chunks train the decoder alone.
        full = (cut == levels - 1)[:, None, None]
        straight = torch.where(full, latent + (chosen - latent).detach(), chosen)
        logits = self.decode(straight)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tokens.reshape(-1))
        if self.training:
            residuals, assigned = self._assignments(latent.detach(), quantized.codes)
            self.codebook.update(residuals, assigned, generator)
        total = ce + self.config.commitment * quantized.commit
        return total, {"ce": float(ce.detach()), "commit": float(quantized.commit.detach())}

    def _assignments(self, latent: Tensor, codes: list[Tensor]) -> tuple[Tensor, Tensor]:
        """The pooled residual each code was chosen for, for the EMA update."""
        residual = latent
        vectors, indices = [], []
        for size, index in zip(self.config.levels, codes, strict=True):
            pooled = pool(residual, size)
            vectors.append(pooled.reshape(-1, pooled.shape[-1]))
            indices.append(index.reshape(-1))
            residual = residual - stretch(self.codebook.lookup(index), self.config.length)
        return torch.cat(vectors), torch.cat(indices)

    @torch.no_grad()
    def tokenize(self, tokens: Tensor) -> Quantized:
        return self.quantize(self.encode(tokens))
