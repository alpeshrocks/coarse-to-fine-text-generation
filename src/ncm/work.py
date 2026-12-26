"""The whole experiment as an ordered list of resumable items inside a time budget.

The machine's job queue serves one heavy job at a time for every build, so one
queued job does as many items as fit in its budget and the next job picks up
where it stopped. Seed 0 of both tasks comes first, so that a run cut short by
the budget still has one complete comparison; seeds 1 and 2 follow.
"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from ncm.tasks import KINDS, Kind, Task

logger = logging.getLogger(__name__)

TEXT_SEEDS = (0, 1, 2)
# The heavy budget of 60 minutes fits one Sudoku seed after three text seeds.
SUDOKU_SEEDS = (0,)
# Estimated seconds an item needs before it is worth starting in a job.
MIN_START = {"train": 45.0, "eval": 60.0, "extra": 30.0}


@dataclass(frozen=True)
class Item:
    stage: str  # "train" or "eval"
    task: Task
    seed: int
    kind: Kind | None = None


def plan(
    text_seeds: tuple[int, ...] = TEXT_SEEDS, sudoku_seeds: tuple[int, ...] = SUDOKU_SEEDS
) -> list[Item]:
    """Seed 0 of both tasks first, then the remaining seeds, text before Sudoku."""
    items: list[Item] = []
    order: list[tuple[Task, int]] = [("text", text_seeds[0]), ("sudoku", sudoku_seeds[0])]
    order += [("text", seed) for seed in text_seeds[1:]]
    order += [("sudoku", seed) for seed in sudoku_seeds[1:]]
    for task, seed in order:
        items += [Item("train", task, seed, kind) for kind in KINDS]
        items.append(Item("eval", task, seed))
    # The single-seed check comes last, after every main item.
    first = text_seeds[0]
    items += [Item("train", "text", first, "ncm-clean"), Item("extra", "text", first)]
    return items


def is_done(item: Item, runs: Path, results: Path) -> bool:
    if item.stage in ("eval", "extra"):
        from ncm.evaluate import pending

        return not pending(results, item.task, item.seed, extra=item.stage == "extra")
    from ncm.train import run_paths

    assert item.kind is not None
    return run_paths(runs, results, item.task, item.kind, item.seed).final.exists()


def run_item(item: Item, runs: Path, results: Path, device: str, seconds: float) -> bool:
    if item.stage in ("eval", "extra"):
        from ncm.evaluate import run_eval

        extra = item.stage == "extra"
        return run_eval(runs, results, item.task, item.seed, device, seconds, extra)
    from ncm import sudoku
    from ncm.data import text_vocab
    from ncm.train import Source, default_settings, run_paths, train

    assert item.kind is not None
    vocab = text_vocab() if item.task == "text" else sudoku.VOCAB
    settings = default_settings(item.task, item.kind, item.seed, device)
    paths = run_paths(runs, results, item.task, item.kind, item.seed)
    vq_path = run_paths(runs, results, item.task, "vqvae", item.seed).final
    return train(settings, Source(item.task, results), paths, vocab, vq_path, seconds)


def work(runs: Path, results: Path, device: str, budget: float) -> bool:
    """Do pending items until the budget is spent; return True when nothing is left."""
    from ncm.evaluate import freeze

    started = time.time()
    for path in freeze(results):
        logger.info("froze %s", path)
    for item in plan():
        if is_done(item, runs, results):
            continue
        left = budget - (time.time() - started)
        if left < MIN_START[item.stage]:
            return False
        logger.info("working on %s with %.0f s left", item, left)
        if not run_item(item, runs, results, device, left):
            return False
    return True
