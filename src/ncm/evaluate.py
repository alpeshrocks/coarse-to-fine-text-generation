"""Frozen evaluation: every configuration writes its own file of raw rows.

Text, per seed:
- `recon`: the tokenizer's token accuracy on 512 held-out windows after each
  prefix of levels, plus how much of the codebook each level uses;
- samples: 256 unconditional chunks per configuration, each scored by the
  frozen judge (the sibling's GPT trained for 2,500 steps), by a Kneser-Ney
  trigram model, and for repetition and token entropy.

Sudoku, per seed: 900 frozen boards (300 per difficulty) per configuration.

A configuration whose file exists is skipped, so a stopped job resumes at the
next configuration. The test windows and boards are frozen before training.
"""

import json
import logging
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ncm import sudoku
from ncm.data import (
    frozen_starts,
    judge_path,
    load_streams,
    read_eval_set,
    sample_windows,
    text_vocab,
    tokenizer_path,
    windows_at,
    write_eval_set,
)
from ncm.generator import LevelGenerator, ncm_generate
from ncm.metrics import repetition
from ncm.model import ModelConfig, Transformer
from ncm.ngram import Trigram
from ncm.sampling import Order, diffusion_fill, gpt_generate
from ncm.tasks import TEXT_LENGTH, Kind, Task, sudoku_sequence, tiny
from ncm.tokenizer import BPETokenizer
from ncm.train import (
    SUDOKU_BASE_SEED,
    SUDOKU_BASES,
    SUDOKU_PER_DIFFICULTY,
    SUDOKU_TEST_SEED,
    load_network,
    run_paths,
    sudoku_test_path,
)
from ncm.vqvae import VQVAE

logger = logging.getLogger(__name__)

EVAL_SEED = 4_242
EVAL_WINDOWS = 512
SHOWN_TEXTS = 8  # decoded samples kept per configuration for the demo


@dataclass(frozen=True)
class Sizes:
    windows: int
    samples: int
    boards: int


def sizes() -> Sizes:
    if tiny():
        return Sizes(windows=8, samples=4, boards=3)
    return Sizes(windows=EVAL_WINDOWS, samples=256, boards=SUDOKU_PER_DIFFICULTY)


def eval_set_path(results: Path) -> Path:
    return results / "eval_set.json"


def freeze(results: Path, text_tokens: Path | None = None) -> list[Path]:
    """Write the text test windows and the Sudoku test boards, once, before training."""
    written = []
    path = eval_set_path(results)
    if not path.exists():
        streams = load_streams(text_tokens)
        starts = frozen_starts(streams.val, sizes().windows, TEXT_LENGTH, EVAL_SEED)
        write_eval_set(path, starts, TEXT_LENGTH, EVAL_SEED)
        written.append(path)
    board_path = sudoku_test_path(results)
    if not board_path.exists():
        bases = sudoku.base_grids(SUDOKU_BASES, SUDOKU_BASE_SEED)
        items = sudoku.build_test_set(sizes().boards, SUDOKU_TEST_SEED, bases)
        sudoku.write_test_set(board_path, items, SUDOKU_TEST_SEED)
        written.append(board_path)
    return written


# Configurations: (model, setting). The setting string is the file name suffix.
TEXT_CONFIGS: list[tuple[str, str]] = [
    ("vqvae", "recon"),
    ("gpt", "t1.0"),
    ("gpt", "t0.8"),
    ("diffusion", "random-8"),
    ("diffusion", "random-16"),
    ("diffusion", "random-32"),
    ("diffusion", "random-64"),
    ("diffusion", "confidence-16"),
    *[("ncm", f"levels-{k}") for k in range(1, 8)],
    ("ncm", "levels-7-t0.8"),
]
# A single-seed check after the main run: the generator without code corruption.
EXTRA_TEXT: list[tuple[str, str]] = [("ncm-clean", "levels-7")]
TEXT_SHARED: list[tuple[str, str]] = [("data", "held-out"), ("trigram", "t1.0")]
SUDOKU_CONFIGS: list[tuple[str, str]] = [
    ("gpt", "greedy"),
    ("diffusion", "confidence-1"),
    ("diffusion", "confidence-4"),
    ("diffusion", "confidence-8"),
    ("diffusion", "confidence-all"),
    ("diffusion", "random-all"),
    ("ncm", "greedy"),
    ("ncm", "t1.0"),
]
SUDOKU_SHARED: list[tuple[str, str]] = [("singles", "rules")]


def raw_path(results: Path, task: Task, model: str, seed: int | None, setting: str) -> Path:
    name = f"{model}-{setting}.jsonl" if seed is None else f"{model}-s{seed}-{setting}.jsonl"
    return results / "raw" / task / name


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    partial.replace(path)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def pending(results: Path, task: Task, seed: int, extra: bool = False) -> list[tuple[str, str]]:
    if extra:
        return [(m, s) for m, s in EXTRA_TEXT if not raw_path(results, task, m, seed, s).exists()]
    configs = TEXT_CONFIGS if task == "text" else SUDOKU_CONFIGS
    shared = TEXT_SHARED if task == "text" else SUDOKU_SHARED
    out = [(m, s) for m, s in configs if not raw_path(results, task, m, seed, s).exists()]
    if seed == 0:
        out += [(m, s) for m, s in shared if not raw_path(results, task, m, None, s).exists()]
    return out


def load_judge(device: str) -> Transformer:
    """The sibling's trained GPT, loaded into this repository's identical network."""
    payload = torch.load(judge_path(), map_location="cpu", weights_only=True)
    judge = Transformer(ModelConfig.from_dict({**payload["model_config"], "causal": True}))
    judge.load_state_dict(payload["model_state"])
    return judge.to(device).eval()


class Context:
    """Lazy access to models, judge, trigram model and test data for one seed."""

    def __init__(self, runs: Path, results: Path, task: Task, seed: int, device: str) -> None:
        self.runs, self.results, self.task, self.seed, self.device = (
            runs, results, task, seed, device
        )  # fmt: skip
        self._cache: dict[str, Any] = {}
        self.hardware = f"local-{device}"

    def _get(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def network(self, kind: Kind) -> torch.nn.Module:
        path = run_paths(self.runs, self.results, self.task, kind, self.seed).final
        return self._get(kind, lambda: load_network(path, self.device))  # type: ignore[no-any-return]

    def judge(self) -> Transformer:
        return self._get("judge", lambda: load_judge(self.device))  # type: ignore[no-any-return]

    def trigram(self) -> Trigram:
        def fit() -> Trigram:
            streams = load_streams()
            return Trigram.fit(streams.train.numpy(), text_vocab())

        return self._get("trigram", fit)  # type: ignore[no-any-return]

    def tokenizer(self) -> BPETokenizer | None:
        path = tokenizer_path()
        return self._get(  # type: ignore[no-any-return]
            "tokenizer", lambda: BPETokenizer.load(path) if path.exists() else None
        )

    def windows(self) -> Tensor:
        def make() -> Tensor:
            starts = read_eval_set(eval_set_path(self.results))
            return windows_at(load_streams().val, starts, TEXT_LENGTH)

        return self._get("windows", make)  # type: ignore[no-any-return]

    def generator(self, salt: int) -> torch.Generator:
        return torch.Generator().manual_seed(EVAL_SEED + 1_000 * self.seed + salt)


def run_eval(
    runs: Path,
    results: Path,
    task: Task,
    seed: int,
    device: str,
    seconds: float,
    extra: bool = False,
) -> bool:
    """Evaluate pending configurations until done or out of time; True when done."""
    started = time.time()
    ctx = Context(runs, results, task, seed, device)
    for salt, (model, setting) in enumerate(pending(results, task, seed, extra)):
        if time.time() - started > seconds:
            return False
        shared = (model, setting) in (TEXT_SHARED + SUDOKU_SHARED)
        logger.info("evaluating %s %s %s seed %d", task, model, setting, seed)
        rows = _text(ctx, model, setting, salt) if task == "text" else _sudoku(ctx, model, setting)
        for row in rows:
            row.update({"task": task, "model": model, "setting": setting,
                        "seed": None if shared else seed, "hardware": ctx.hardware})  # fmt: skip
        write_rows(raw_path(results, task, model, None if shared else seed, setting), rows)
    return not pending(results, task, seed, extra)


# ---------------------------------------------------------------- text


def entropy(tokens: list[int]) -> float:
    """Entropy in nats of the token frequencies inside one sample."""
    counts = Counter(tokens)
    total = len(tokens)
    return -sum(c / total * math.log(c / total) for c in counts.values())


@torch.no_grad()
def judge_nll(judge: Transformer, samples: Tensor) -> list[float]:
    """Judge NLL in nats per token of tokens 2..L of each sample, given the ones before."""
    out: list[float] = []
    for chunk in torch.split(samples, 128):
        chunk = chunk.to(next(judge.parameters()).device)
        logits = judge(chunk[:, :-1])
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), chunk[:, 1:].reshape(-1), reduction="none"
        ).view(chunk.shape[0], -1)
        out += nll.mean(dim=1).cpu().tolist()
    return out


def _text_samples(ctx: Context, model: str, setting: str, salt: int) -> tuple[Tensor, list[int]]:
    """Samples `[N, 64]` and the network passes each one cost."""
    count = sizes().samples
    gen = ctx.generator(salt)
    if model == "data":
        return ctx.windows()[:count], [0] * count
    if model == "trigram":
        trigram = ctx.trigram()
        rng = np.random.default_rng(EVAL_SEED)
        train = load_streams().train
        starts = sample_windows(train, count, 2, gen).tolist()
        rows = [s + trigram.generate(s, TEXT_LENGTH - 2, rng) for s in starts]
        return torch.tensor(rows), [0] * count
    if model == "gpt":
        net = ctx.network("gpt")
        assert isinstance(net, Transformer)
        temperature = float(setting[1:])
        # The GPT never predicts the first token of a window, so it is given one
        # random training token as context, writes 64 more, and the seed is dropped.
        first = _first_tokens(count, gen).to(ctx.device)
        out, trace = gpt_generate(net, first, TEXT_LENGTH, temperature, gen)
        return out.cpu(), [trace.passes] * count
    if model == "diffusion":
        net = ctx.network("diffusion")
        assert isinstance(net, Transformer)
        order_name, steps = setting.split("-")
        order: Order = "random" if order_name == "random" else "confidence"
        masks = torch.full((count, TEXT_LENGTH), net.config.mask_id, device=ctx.device)
        out, trace = diffusion_fill(net, masks, int(steps), order, 1.0, gen)
        return out.cpu(), [trace.passes] * count
    vq, gen_net = ctx.network("vqvae"), ctx.network(model)  # type: ignore[arg-type]
    assert isinstance(vq, VQVAE)
    assert isinstance(gen_net, LevelGenerator)
    parts = setting.split("-")
    levels = int(parts[1])
    temperature = float(parts[2][1:]) if len(parts) > 2 else 1.0
    sample = ncm_generate(vq, gen_net, count, temperature, gen, levels=levels)
    return sample.tokens.cpu(), [sample.passes] * count


def _first_tokens(count: int, generator: torch.Generator) -> Tensor:
    """A token that ends the preceding text: the GPT conditions on it, never outputs it.

    Using the end-of-text id would bias the GPT towards story openings, which the
    other models do not get; a random training token matches the training windows,
    which start anywhere.
    """
    train = load_streams().train
    return sample_windows(train, count, 1, generator)


def _text(ctx: Context, model: str, setting: str, salt: int) -> list[dict[str, Any]]:
    if model == "vqvae":
        return _recon(ctx)
    samples, passes = _text_samples(ctx, model, setting, salt)
    judged = judge_nll(ctx.judge(), samples)
    trigram = ctx.trigram()
    tokenizer = ctx.tokenizer()
    rows = []
    for index, (row, nll, nfe) in enumerate(zip(samples.tolist(), judged, passes, strict=True)):
        record: dict[str, Any] = {
            "index": index,
            "nfe": nfe,
            "tokens": row,
            "judge_nll": nll,
            "trigram_nll": float(trigram.token_nll(np.asarray(row)).mean()),
            "rep4": repetition(row, 4),
            "entropy": entropy(row),
            "judge": "sibling-gpt-3.4M-2500-steps",
        }
        if index < SHOWN_TEXTS and tokenizer is not None:
            record["text"] = tokenizer.decode(row, skip_special=False)
        rows.append(record)
    if model == "ncm" and setting == "levels-7":
        _ladder(ctx, salt)
    return rows


@torch.no_grad()
def _ladder(ctx: Context, salt: int) -> None:
    """For the demo: decode the same sampled hierarchy after each level."""
    vq, gen_net = ctx.network("vqvae"), ctx.network("ncm")
    assert isinstance(vq, VQVAE)
    assert isinstance(gen_net, LevelGenerator)
    sample = ncm_generate(vq, gen_net, SHOWN_TEXTS, 1.0, ctx.generator(salt + 500))
    tokenizer = ctx.tokenizer()
    rows = []
    cumulative = vq.reconstruct_from_codes(sample.codes)
    for level, latent in enumerate(cumulative, start=1):
        tokens = vq.decode(latent).argmax(dim=-1).cpu().tolist()
        for index, row in enumerate(tokens):
            text = tokenizer.decode(row) if tokenizer is not None else None
            rows.append({"index": index, "levels": level, "tokens": row, "text": text,
                         "seed": ctx.seed})  # fmt: skip
    write_rows(ctx.results / "raw" / "text" / f"ncm-s{ctx.seed}-ladder.jsonl", rows)


@torch.no_grad()
def _recon(ctx: Context) -> list[dict[str, Any]]:
    """Token accuracy after each prefix of levels, and codebook use per level."""
    vq = ctx.network("vqvae")
    assert isinstance(vq, VQVAE)
    windows = ctx.windows().to(ctx.device)
    quantized = vq.tokenize(windows)
    rows: list[dict[str, Any]] = []
    for level, latent in enumerate(quantized.cumulative, start=1):
        predicted = vq.decode(latent).argmax(dim=-1)
        accuracy = (predicted == windows).float().mean(dim=1).cpu().tolist()
        rows += [{"kind": "accuracy", "levels": level, "index": i, "accuracy": a}
                 for i, a in enumerate(accuracy)]  # fmt: skip
    size = vq.config.codebook_size
    used_any: set[int] = set()
    for level, codes in enumerate(quantized.codes, start=1):
        counts = torch.bincount(codes.flatten().cpu(), minlength=size).float()
        used = int((counts > 0).sum())
        probs = counts[counts > 0] / counts.sum()
        used_any |= set(torch.nonzero(counts).flatten().tolist())
        rows.append({"kind": "codes", "levels": level, "positions": codes.shape[1],
                     "used": used, "codebook": size,
                     "perplexity": float(torch.exp(-(probs * probs.log()).sum()))})  # fmt: skip
    summary = json.loads(
        run_paths(ctx.runs, ctx.results, "text", "vqvae", ctx.seed).summary.read_text()
    )
    rows.append({"kind": "dead", "never_used": size - len(used_any), "codebook": size,
                 "restarts_in_training": summary.get("codebook_restarts")})  # fmt: skip
    return rows


# ---------------------------------------------------------------- sudoku


def _boards(ctx: Context) -> list[sudoku.TestItem]:
    return ctx._get(  # type: ignore[no-any-return]
        "boards", lambda: sudoku.read_test_set(sudoku_test_path(ctx.results))
    )


@torch.no_grad()
def sudoku_gpt(net: Transformer, puzzles: Tensor) -> tuple[Tensor, Tensor]:
    """Write the answer left to right; clue cells are copied without a network pass."""
    batch = puzzles.shape[0]
    sep = torch.full((batch, 1), sudoku.SEP, dtype=torch.long, device=puzzles.device)
    sequence = torch.cat((puzzles, sep), dim=1)
    passes = torch.zeros(batch, dtype=torch.long)
    for cell in range(sudoku.CELLS):
        clue = puzzles[:, cell]
        blank = clue == sudoku.BLANK
        if bool(blank.any()):
            logits = net(sequence, last_only=True)[:, -1, : sudoku.N + 1]
            logits[:, sudoku.BLANK] = float("-inf")
            guess = logits.argmax(dim=-1)
            passes += blank.cpu().long()
            nxt = torch.where(blank, guess, clue)
        else:
            nxt = clue
        sequence = torch.cat((sequence, nxt[:, None]), dim=1)
    return sequence[:, sudoku.CELLS + 1 :], passes


@torch.no_grad()
def sudoku_diffusion(
    net: Transformer, puzzles: Tensor, steps: int, order: Order, gen: torch.Generator
) -> tuple[Tensor, Tensor]:
    answer = torch.where(puzzles == sudoku.BLANK, net.config.mask_id, puzzles)
    sequence = sudoku_sequence(puzzles, answer)
    # Digits only: blank and separator are never valid answers.
    filled, _ = diffusion_fill(_DigitsOnly(net), sequence, steps, order, 0.0, gen)
    blanks = (puzzles == sudoku.BLANK).sum(dim=1).cpu()
    passes = torch.clamp(blanks, max=steps)
    return filled[:, sudoku.CELLS + 1 :], passes


class _DigitsOnly(Transformer):
    """A view of a diffusion network whose logits allow only the digits 1..6."""

    def __init__(self, inner: Transformer) -> None:
        torch.nn.Module.__init__(self)
        self.config = inner.config
        self.inner = inner
        self.passes = 0

    def forward(self, idx: Tensor, last_only: bool = False) -> Tensor:
        logits: Tensor = self.inner(idx, last_only).clone()
        logits[..., sudoku.BLANK] = float("-inf")
        logits[..., sudoku.SEP :] = float("-inf")
        return logits


def _sudoku(ctx: Context, model: str, setting: str) -> list[dict[str, Any]]:
    items = _boards(ctx)
    puzzles = torch.tensor([i.puzzle for i in items])
    gen = ctx.generator(7)
    if model == "singles":
        answers = [sudoku.singles(i.puzzle) for i in items]
        passes = [0] * len(items)
    else:
        device_puzzles = puzzles.to(ctx.device)
        if model == "gpt":
            net = ctx.network("gpt")
            assert isinstance(net, Transformer)
            out, used = sudoku_gpt(net, device_puzzles)
        elif model == "diffusion":
            net = ctx.network("diffusion")
            assert isinstance(net, Transformer)
            order_name, steps_name = setting.split("-")
            steps = sudoku.CELLS if steps_name == "all" else int(steps_name)
            order: Order = "random" if order_name == "random" else "confidence"
            out, used = sudoku_diffusion(net, device_puzzles, steps, order, gen)
        else:
            vq, gen_net = ctx.network("vqvae"), ctx.network("ncm")
            assert isinstance(vq, VQVAE)
            assert isinstance(gen_net, LevelGenerator)
            temperature = 0.0 if setting == "greedy" else float(setting[1:])
            sample = ncm_generate(vq, gen_net, len(items), temperature, gen, prefix=device_puzzles)
            out = sample.tokens
            used = torch.full((len(items),), sample.passes)
        # Clue cells are given: every model's answer keeps them.
        out = torch.where(device_puzzles == sudoku.BLANK, out, device_puzzles)
        answers = out.cpu().tolist()
        passes = used.tolist()
    rows = []
    for index, (item, answer, nfe) in enumerate(zip(items, answers, passes, strict=True)):
        blanks = [c for c in range(sudoku.CELLS) if item.puzzle[c] == sudoku.BLANK]
        rows.append({
            "index": index,
            "difficulty": item.difficulty,
            "solved": sudoku.is_solution(item.puzzle, answer),
            "matches_reference": answer == item.grid,
            "blank_cells_like_reference": sum(answer[c] == item.grid[c] for c in blanks),
            "blank_cells": len(blanks),
            "nfe": int(nfe),
            "answer": answer,
        })  # fmt: skip
    return rows
