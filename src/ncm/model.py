"""Transformer pieces shared by every network in this repository.

The block structure, RMSNorm, rotary embeddings, weight tying and initialisation
are copied from the owner's `masked-diffusion-vs-gpt` repository, which copied
them from `pytorch-gpt-tool-calling`. The parameter names match that GPT's
checkpoint, so the frozen judge loads into `Transformer` unchanged.

Two additions serve the next-concept networks:

- rotary angles come from an explicit position tensor, so a coarse level of
  four codes over 64 tokens can sit at text positions 7.5, 23.5, 39.5, 55.5;
- attention takes an optional boolean mask (True means "may attend"), for the
  block-diagonal and prefix-LM patterns of the level-wise generator.
"""

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    """A token-level transformer: the GPT, the masked diffusion model and the judge."""

    vocab_size: int = 4096
    block_size: int = 64
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192
    mlp_ratio: int = 4
    rope_base: float = 10_000.0
    causal: bool = True
    mask_token: bool = False

    def __post_init__(self) -> None:
        check_heads(self.d_model, self.n_head)

    @property
    def rows(self) -> int:
        """Embedding rows: the vocabulary plus the mask, if any."""
        return self.vocab_size + int(self.mask_token)

    @property
    def mask_id(self) -> int:
        if not self.mask_token:
            raise ValueError("this model has no mask token")
        return self.vocab_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def check_heads(d_model: int, n_head: int) -> None:
    if d_model % n_head != 0:
        raise ValueError("d_model must be divisible by n_head")
    if (d_model // n_head) % 2 != 0:
        raise ValueError("rotary embeddings need an even head dimension")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).type_as(x) * self.weight


def rope_angles(positions: Tensor, head_dim: int, base: float) -> tuple[Tensor, Tensor]:
    """Cosine and sine tables `[T, head_dim // 2]` for (possibly fractional) positions."""
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
    inverse_frequency = 1.0 / (base ** (exponents / head_dim))
    angles = torch.outer(positions.float(), inverse_frequency)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2)


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, causal: bool, mask: Tensor | None
    ) -> Tensor:
        batch, steps, channels = x.shape
        q, k, v = (
            part.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal and mask is None
        )
        projected: Tensor = self.proj(out.transpose(1, 2).reshape(batch, steps, channels))
        return projected


class MLP(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: int) -> None:
        super().__init__()
        hidden = mlp_ratio * d_model
        self.fc = nn.Linear(d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.proj(F.gelu(self.fc(x)))
        return out


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = SelfAttention(d_model, n_head)
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLP(d_model, mlp_ratio)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, causal: bool = False, mask: Tensor | None = None
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, causal, mask)
        out: Tensor = x + self.mlp(self.norm2(x))
        return out


def init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


def scale_residuals(blocks: nn.ModuleList, n_layer: int) -> None:
    """GPT-2 style: shrink the residual projections by depth."""
    residual_std = 0.02 / math.sqrt(2 * max(1, n_layer))
    for block in blocks:
        assert isinstance(block, Block)
        nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
        nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)


def count_parameters(module: nn.Module) -> int:
    """Unique parameters; tied matrices are counted once."""
    return sum(p.numel() for p in module.parameters())


class Transformer(nn.Module):
    """GPT (causal) or masked diffusion model (full attention plus a `[MASK]` row)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.rows, config.d_model)
        self.blocks = nn.ModuleList(
            Block(config.d_model, config.n_head, config.mlp_ratio) for _ in range(config.n_layer)
        )
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.rows, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(init_weights)
        scale_residuals(self.blocks, config.n_layer)
        cos, sin = rope_angles(
            torch.arange(config.block_size), config.d_model // config.n_head, config.rope_base
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.rope_cos: Tensor
        self.rope_sin: Tensor
        self.passes = 0

    def num_parameters(self) -> int:
        return count_parameters(self)

    def forward(self, idx: Tensor, last_only: bool = False) -> Tensor:
        """Logits `[B, T, rows]` for ids `[B, T]`; every call counts as one network pass."""
        steps = idx.shape[1]
        if steps > self.config.block_size:
            raise ValueError(f"sequence of {steps} exceeds {self.config.block_size}")
        self.passes += 1
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos[:steps], self.rope_sin[:steps]
        for block in self.blocks:
            x = block(x, cos, sin, causal=self.config.causal)
        if last_only:
            x = x[:, -1:, :]
        logits: Tensor = self.lm_head(self.norm_f(x))
        if self.config.mask_token:
            logits[..., self.config.mask_id] = float("-inf")
        return logits
