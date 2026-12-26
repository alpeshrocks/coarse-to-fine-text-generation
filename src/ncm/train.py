"""One resumable training loop for all eight networks.

Every run draws its batches from a generator seeded only by the run seed, so at
a given seed the GPT, the diffusion model, the tokenizer and the generator see
the same windows (or boards) in the same order. A second generator drives masks,
nested dropout and code corruption. A run stops cleanly at a wall-clock limit and
resumes from its last checkpoint, which keeps every queued job short.
"""

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ncm import sudoku
from ncm.data import DEV_TOKENS, load_streams, sample_windows
from ncm.generator import GenConfig, LevelGenerator
from ncm.model import ModelConfig, Transformer, count_parameters
from ncm.tasks import Batch, Kind, Task, build, loss, tiny
from ncm.vqvae import VQVAE, VQConfig

logger = logging.getLogger(__name__)

THREADS = 4
SUDOKU_BASES = 64
SUDOKU_BASE_SEED = 0
SUDOKU_TEST_SEED = 20_261_225
SUDOKU_PER_DIFFICULTY = 300


@dataclass(frozen=True)
class RunSettings:
    task: Task
    kind: Kind
    seed: int
    steps: int = 600
    batch_size: int = 64
    learning_rate: float = 2e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_interval: int = 20
    eval_interval: int = 250
    eval_batches: int = 4
    checkpoint_interval: int = 100
    device: str = "cpu"


def default_settings(task: Task, kind: Kind, seed: int, device: str) -> RunSettings:
    """The one recipe every network uses; only the task changes steps and batch."""
    if tiny():
        return RunSettings(task, kind, seed, steps=4, batch_size=4, eval_interval=2,
                           eval_batches=1, checkpoint_interval=2, log_interval=1,
                           warmup_steps=1, device=device)  # fmt: skip
    if task == "text":
        return RunSettings(task, kind, seed, steps=600, batch_size=64, device=device)
    return RunSettings(task, kind, seed, steps=800, batch_size=64, device=device)


def lr_at(step: int, settings: RunSettings) -> float:
    """Linear warm-up, then cosine decay to `min_lr_ratio` of the peak."""
    peak = settings.learning_rate
    if step < settings.warmup_steps:
        return peak * (step + 1) / settings.warmup_steps
    span = max(1, settings.steps - settings.warmup_steps)
    progress = min(1.0, (step - settings.warmup_steps) / span)
    floor = peak * settings.min_lr_ratio
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model: nn.Module, settings: RunSettings) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": settings.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=settings.learning_rate, betas=(0.9, 0.95))


class Source:
    """Training and validation batches for one task."""

    def __init__(self, task: Task, results: Path, text_tokens: Path | None = None) -> None:
        self.task = task
        if task == "text":
            streams = load_streams(text_tokens)
            self.train_stream = streams.train
            self.val_stream = streams.val[:DEV_TOKENS]
        else:
            bases = sudoku.base_grids(SUDOKU_BASES, SUDOKU_BASE_SEED)
            test = sudoku.read_test_set(sudoku_test_path(results))
            excluded = frozenset(sudoku.grid_key(item.grid) for item in test)
            self.boards = sudoku.SudokuSource(bases, excluded)

    def batch(self, size: int, generator: torch.Generator, val: bool = False) -> Batch:
        if self.task == "text":
            stream = self.val_stream if val else self.train_stream
            return Batch(windows=sample_windows(stream, size, 65, generator))
        puzzles, grids = self.boards.batch(size, generator)
        return Batch(puzzles=puzzles, grids=grids)


def sudoku_test_path(results: Path) -> Path:
    return results / "sudoku_test_set.json"


@dataclass(frozen=True)
class RunPaths:
    checkpoint: Path
    final: Path
    metrics: Path
    summary: Path


def run_paths(runs: Path, results: Path, task: Task, kind: Kind, seed: int) -> RunPaths:
    name = f"{kind}-s{seed}"
    return RunPaths(
        checkpoint=runs / task / name / "checkpoint.pt",
        final=runs / task / name / "model.pt",
        metrics=results / "train" / task / name / "metrics.jsonl",
        summary=results / "train" / task / name / "summary.json",
    )


def save_network(path: Path, network: nn.Module, extra: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(network, Transformer | VQVAE | LevelGenerator):
        raise TypeError(f"cannot save {type(network).__name__}")
    payload = {
        "class": type(network).__name__,
        "config": network.config.to_dict(),
        "state": {k: v.cpu() for k, v in network.state_dict().items()},
        **extra,
    }
    partial = path.with_suffix(".partial")
    torch.save(payload, partial)
    partial.replace(path)


def load_network(path: Path, device: str = "cpu") -> nn.Module:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    name = payload["class"]
    network: nn.Module
    if name == "Transformer":
        network = Transformer(ModelConfig.from_dict(payload["config"]))
    elif name == "VQVAE":
        network = VQVAE(VQConfig.from_dict(payload["config"]))
    elif name == "LevelGenerator":
        network = LevelGenerator(GenConfig.from_dict(payload["config"]))
    else:
        raise ValueError(f"unknown network class {name!r}")
    network.load_state_dict(payload["state"])
    return network.to(device).eval()


def _trim_metrics(path: Path, step: int) -> None:
    """Drop rows logged after the checkpoint we resume from, so rows never repeat."""
    if not path.exists():
        return
    kept = [line for line in path.read_text().splitlines() if json.loads(line)["step"] <= step]
    path.write_text("".join(line + "\n" for line in kept))


@torch.no_grad()
def eval_loss(network: nn.Module, settings: RunSettings, source: Source, vq: VQVAE | None) -> float:
    """Loss on fixed development batches (for diffusion, a one-sample bound estimate)."""
    network.eval()
    batches = torch.Generator().manual_seed(1_000_003)
    noise = torch.Generator().manual_seed(2_000_003)
    losses = []
    for _ in range(settings.eval_batches):
        batch = source.batch(settings.batch_size, batches, val=True).to(settings.device)
        losses.append(float(loss(settings.task, settings.kind, network, batch, noise, vq)))
    network.train()
    return sum(losses) / len(losses)


def train(
    settings: RunSettings,
    source: Source,
    paths: RunPaths,
    vocab: int,
    vq_path: Path | None = None,
    max_seconds: float | None = None,
) -> bool:
    """Train or resume; return True when the run reached its last step."""
    torch.set_num_threads(THREADS)
    if paths.final.exists():
        return True
    torch.manual_seed(settings.seed)
    network = build(settings.task, settings.kind, vocab)
    vq: VQVAE | None = None
    if settings.kind in ("ncm", "ncm-clean"):
        if vq_path is None:
            raise ValueError("the generator needs a trained tokenizer")
        loaded = load_network(vq_path, settings.device)
        assert isinstance(loaded, VQVAE)
        vq = loaded
    network.to(settings.device).train()
    optimizer = make_optimizer(network, settings)
    batches = torch.Generator().manual_seed(settings.seed)
    noise = torch.Generator().manual_seed(settings.seed + 7_919)
    step, elapsed = 0, 0.0
    if paths.checkpoint.exists():
        state = torch.load(paths.checkpoint, map_location="cpu", weights_only=False)
        network.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
        batches.set_state(state["batches"])
        noise.set_state(state["noise"])
        step, elapsed = state["step"], state["elapsed"]
        logger.info("resumed %s %s at step %d", settings.task, settings.kind, step)
    _trim_metrics(paths.metrics, step)
    paths.metrics.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def checkpoint() -> None:
        paths.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        partial = paths.checkpoint.with_suffix(".partial")
        torch.save(
            {
                "network": network.state_dict(),
                "optimizer": optimizer.state_dict(),
                "batches": batches.get_state(),
                "noise": noise.get_state(),
                "step": step,
                "elapsed": elapsed + time.time() - started,
            },
            partial,
        )
        # A job stopped by the queue mid-write must never leave a broken checkpoint.
        partial.replace(paths.checkpoint)

    with paths.metrics.open("a") as log:
        while step < settings.steps:
            lr = lr_at(step, settings)
            for group in optimizer.param_groups:
                group["lr"] = lr
            batch = source.batch(settings.batch_size, batches).to(settings.device)
            value = loss(settings.task, settings.kind, network, batch, noise, vq)
            optimizer.zero_grad(set_to_none=True)
            value.backward()  # type: ignore[no-untyped-call]
            norm = torch.nn.utils.clip_grad_norm_(network.parameters(), settings.grad_clip)
            optimizer.step()
            step += 1
            row: dict[str, Any] = {}
            if step % settings.log_interval == 0:
                row = {"step": step, "loss": float(value.detach()), "lr": lr,
                       "grad_norm": float(norm)}  # fmt: skip
            if step % settings.eval_interval == 0 or step == settings.steps:
                row = {**row, "step": step, "val_loss": eval_loss(network, settings, source, vq)}
            if row:
                row["examples"] = step * settings.batch_size
                log.write(json.dumps(row) + "\n")
                log.flush()
            if step % settings.checkpoint_interval == 0 or step == settings.steps:
                checkpoint()
                if max_seconds is not None and time.time() - started > max_seconds:
                    logger.info("time limit reached at step %d; run again to resume", step)
                    return step >= settings.steps and _finish(network, settings, paths, step)
    return _finish(network, settings, paths, step)


def _finish(network: nn.Module, settings: RunSettings, paths: RunPaths, step: int) -> bool:
    state = torch.load(paths.checkpoint, map_location="cpu", weights_only=False)
    rows = [json.loads(line) for line in paths.metrics.read_text().splitlines()]
    val_rows = [r for r in rows if "val_loss" in r]
    summary: dict[str, Any] = {
        "settings": asdict(settings),
        "parameters": count_parameters(network),
        "steps": step,
        "examples_seen": step * settings.batch_size,
        "final_val_loss": val_rows[-1]["val_loss"] if val_rows else None,
        "train_seconds_on_shared_machine": round(state["elapsed"], 1),
        "load_average_1m_at_end": round(os.getloadavg()[0], 1),
    }
    if isinstance(network, VQVAE):
        summary["decoder_parameters"] = network.decoder_parameters()
        summary["codebook_restarts"] = int(network.codebook.restarts)
    paths.summary.parent.mkdir(parents=True, exist_ok=True)
    paths.summary.write_text(json.dumps(summary, indent=2) + "\n")
    # The final network is written last: its existence marks the run as finished.
    save_network(paths.final, network, {"settings": asdict(settings)})
    paths.checkpoint.unlink(missing_ok=True)
    return True
