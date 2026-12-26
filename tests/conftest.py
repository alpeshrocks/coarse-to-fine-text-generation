"""A tiny stand-in for the sibling repository: tokenizer, synthetic stories and a judge.

Nothing here touches the real data, so the suite runs in CI without the sibling.
"""

import random
from pathlib import Path

import pytest
import torch

from ncm.model import ModelConfig, Transformer
from ncm.tokenizer import BPETokenizer

NAMES = ("Lily", "Tom", "Mia", "Ben", "Sue", "Max", "Anna", "Sam")
ANIMALS = ("dog", "cat", "bird", "fish", "frog", "bear")
PLACES = ("park", "garden", "house", "forest", "lake", "school")
THINGS = ("ball", "box", "hat", "kite", "cake", "shell")


def story(rng: random.Random) -> str:
    name, animal = rng.choice(NAMES), rng.choice(ANIMALS)
    place, thing = rng.choice(PLACES), rng.choice(THINGS)
    return (
        f"Once upon a time, there was a {animal} named {name}. {name} liked to play in the "
        f"{place}. One day, {name} found a {thing}. The end."
    )


def encode(tokenizer: BPETokenizer, stories: list[str]) -> torch.Tensor:
    end = tokenizer.special_id("<|endoftext|>")
    ids: list[int] = []
    for text in stories:
        ids.extend(tokenizer.encode(text))
        ids.append(end)
    return torch.tensor(ids)


@pytest.fixture(scope="session")
def sibling(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sibling")
    runs = root / "runs"
    (runs / "pretrain").mkdir(parents=True)
    rng = random.Random(0)
    tokenizer = BPETokenizer.train([story(rng) for _ in range(300)], 400)
    tokenizer.save(runs / "tokenizer.json")
    train = encode(tokenizer, [story(rng) for _ in range(800)])
    val = encode(tokenizer, [story(rng) for _ in range(1200)])
    assert val.numel() > 20_000 + 50 * 64
    torch.save({"key": "synthetic", "train": train, "val": val}, runs / "tokens.pt")
    config = ModelConfig(vocab_size=len(tokenizer), block_size=256, n_layer=1, d_model=32,
                         n_head=2)  # fmt: skip
    judge = Transformer(config)
    torch.save(
        {"format_version": 1, "step": 0, "model_state": judge.state_dict(),
         "model_config": {**config.to_dict(), "dropout": 0.0}},
        runs / "pretrain" / "model.pt",
    )  # fmt: skip
    return root


@pytest.fixture
def use_sibling(sibling: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("NCM_SIBLING", str(sibling))
    return sibling
