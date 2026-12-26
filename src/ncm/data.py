"""Token streams, training windows and the frozen evaluation windows.

The tokens are the ones the sibling repository `pytorch-gpt-tool-calling`
already encoded: a TinyStories slice under its 4,096-token BPE tokenizer. They
are read in place and never copied here. Tests use a synthetic stream instead.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

SIBLING = Path(__file__).resolve().parents[3] / "pytorch-gpt-tool-calling"

# The first 20,000 validation tokens are the development region: validation
# losses during training and every setting checked before the frozen run use
# it. Every reported text number uses windows after it.
DEV_TOKENS = 20_000


def sibling_dir() -> Path:
    return Path(os.environ.get("NCM_SIBLING", str(SIBLING)))


def tokens_path() -> Path:
    return sibling_dir() / "runs" / "tokens.pt"


def tokenizer_path() -> Path:
    return sibling_dir() / "runs" / "tokenizer.json"


def judge_path() -> Path:
    """The sibling's GPT after 2,500 steps: the frozen judge, never trained here."""
    return sibling_dir() / "runs" / "pretrain" / "model.pt"


def text_vocab() -> int:
    """Vocabulary size of the sibling's tokenizer (4,096 for the real one)."""
    from ncm.tokenizer import BPETokenizer

    return len(BPETokenizer.load(tokenizer_path()))


@dataclass(frozen=True)
class Streams:
    train: Tensor
    val: Tensor


def load_streams(path: Path | None = None) -> Streams:
    payload = torch.load(path or tokens_path(), weights_only=True)
    return Streams(train=payload["train"].long(), val=payload["val"].long())


def sample_windows(stream: Tensor, batch: int, length: int, generator: torch.Generator) -> Tensor:
    """Random windows `[batch, length]` from one long stream."""
    high = stream.numel() - length
    starts = torch.randint(0, high + 1, (batch,), generator=generator)
    return stream[starts[:, None] + torch.arange(length)[None, :]]


def frozen_starts(stream: Tensor, count: int, length: int, seed: int) -> list[int]:
    """Non-overlapping test windows after the development region, in a seeded order."""
    slots = list(range(DEV_TOKENS, stream.numel() - length + 1, length))
    if len(slots) < count:
        raise ValueError(f"only {len(slots)} test windows fit, {count} requested")
    order = torch.randperm(len(slots), generator=torch.Generator().manual_seed(seed)).tolist()
    return sorted(slots[i] for i in order[:count])


def windows_at(stream: Tensor, starts: list[int], length: int) -> Tensor:
    index = torch.tensor(starts)[:, None] + torch.arange(length)[None, :]
    return stream[index]


def write_eval_set(path: Path, starts: list[int], length: int, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "window": length, "dev_tokens": DEV_TOKENS, "starts": starts}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def read_eval_set(path: Path) -> list[int]:
    starts: list[int] = json.loads(path.read_text(encoding="utf-8"))["starts"]
    return starts
