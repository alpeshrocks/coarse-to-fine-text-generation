"""Synthetic 6x6 Sudoku: grids, puzzles, a frozen test set and a rule-based baseline.

The paper tests on 9x9 Sudoku with 25M-parameter models. A board that size is
out of reach for a few minutes of training on a laptop, so this uses 6x6 boards
(boxes of 2 rows by 3 columns, digits 1 to 6). Difficulty is the number of
clues: 24 (easy), 20 (medium) and 16 (hard) of 36.

Grids come from a pool of base grids found by randomised backtracking, each
transformed by symmetries that keep a grid valid: relabelling digits, swapping
rows inside a band, swapping bands, swapping columns inside a stack and
swapping stacks. All of this runs on seeded torch generators, so a training
run replays exactly after a restart.

Puzzles may have more than one solution, so a board counts as solved when the
answer is a valid grid that keeps every clue, not when it equals the grid the
puzzle came from.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

N = 6
BOX_ROWS, BOX_COLS = 2, 3
CELLS = N * N
BLANK = 0
SEP = N + 1  # separates the puzzle from the answer in the token models
VOCAB = N + 2  # blank, digits 1..6, separator
DIFFICULTIES: dict[str, int] = {"easy": 24, "medium": 20, "hard": 16}
TRAIN_CLUES = (14, 26)


def _units() -> list[list[int]]:
    rows = [[r * N + c for c in range(N)] for r in range(N)]
    cols = [[r * N + c for r in range(N)] for c in range(N)]
    boxes = [
        [(br + r) * N + bc + c for r in range(BOX_ROWS) for c in range(BOX_COLS)]
        for br in range(0, N, BOX_ROWS)
        for bc in range(0, N, BOX_COLS)
    ]
    return rows + cols + boxes


UNITS = _units()
PEERS: list[set[int]] = [
    {p for unit in UNITS if cell in unit for p in unit} - {cell} for cell in range(CELLS)
]


def is_valid_grid(grid: list[int]) -> bool:
    """Every row, column and box holds each digit 1..6 exactly once."""
    if len(grid) != CELLS:
        return False
    return all(sorted(grid[i] for i in unit) == list(range(1, N + 1)) for unit in UNITS)


def keeps_clues(puzzle: list[int], grid: list[int]) -> bool:
    return all(p in (BLANK, g) for p, g in zip(puzzle, grid, strict=True))


def is_solution(puzzle: list[int], grid: list[int]) -> bool:
    return is_valid_grid(grid) and keeps_clues(puzzle, grid)


def backtrack_grid(rng: random.Random) -> list[int]:
    """One random valid grid by depth-first search with shuffled digit order."""
    grid = [BLANK] * CELLS

    def fill(cell: int) -> bool:
        if cell == CELLS:
            return True
        digits = list(range(1, N + 1))
        rng.shuffle(digits)
        for digit in digits:
            if all(grid[p] != digit for p in PEERS[cell]):
                grid[cell] = digit
                if fill(cell + 1):
                    return True
        grid[cell] = BLANK
        return False

    fill(0)
    return grid


def base_grids(count: int, seed: int) -> Tensor:
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    out: list[list[int]] = []
    while len(out) < count:
        grid = backtrack_grid(rng)
        if tuple(grid) not in seen:
            seen.add(tuple(grid))
            out.append(grid)
    return torch.tensor(out, dtype=torch.long)


def _orders(batch: int, groups: int, size: int, generator: torch.Generator) -> Tensor:
    """Line orders `[B, groups * size]`: groups shuffled, lines shuffled inside each group."""
    group_order = torch.rand(batch, groups, generator=generator).argsort(dim=1)
    inside = torch.rand(batch, groups, size, generator=generator).argsort(dim=2)
    picked = inside.gather(1, group_order[:, :, None].expand(-1, -1, size))
    return (group_order[:, :, None] * size + picked).reshape(batch, groups * size)


def transform(grids: Tensor, generator: torch.Generator) -> Tensor:
    """Apply random validity-preserving symmetries to grids `[B, 36]`."""
    batch = grids.shape[0]
    boards = grids.view(batch, N, N)
    relabel = torch.rand(batch, N, generator=generator).argsort(dim=1) + 1
    table = torch.cat((torch.zeros(batch, 1, dtype=torch.long), relabel), dim=1)
    boards = table.gather(1, boards.reshape(batch, -1)).view(batch, N, N)
    rows = _orders(batch, N // BOX_ROWS, BOX_ROWS, generator)
    boards = boards.gather(1, rows[:, :, None].expand(-1, -1, N))
    cols = _orders(batch, N // BOX_COLS, BOX_COLS, generator)
    boards = boards.gather(2, cols[:, None, :].expand(-1, N, -1))
    return boards.reshape(batch, CELLS)


def make_puzzles(grids: Tensor, clues: Tensor, generator: torch.Generator) -> Tensor:
    """Blank all but `clues[i]` randomly chosen cells of each grid."""
    rank = torch.rand(grids.shape, generator=generator).argsort(dim=1).argsort(dim=1)
    keep = rank < clues[:, None]
    return torch.where(keep, grids, torch.full_like(grids, BLANK))


def grid_key(grid: list[int]) -> str:
    return "".join(map(str, grid))


@dataclass
class SudokuSource:
    """Training boards on demand, never one of the frozen test grids."""

    bases: Tensor
    excluded: frozenset[str]

    def batch(self, size: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        pick = torch.randint(0, self.bases.shape[0], (size,), generator=generator)
        grids = transform(self.bases[pick], generator)
        keys = [grid_key(g) for g in grids.tolist()]
        keep = torch.tensor([k not in self.excluded for k in keys])
        if not bool(keep.all()):
            # Rare: redraw the rows that hit a test grid.
            _, extra = self.batch(int((~keep).sum()), generator)
            grids = grids.clone()
            grids[~keep] = extra
        low, high = TRAIN_CLUES
        clues = torch.randint(low, high + 1, (size,), generator=generator)
        return make_puzzles(grids, clues, generator), grids


@dataclass(frozen=True)
class TestItem:
    difficulty: str
    puzzle: list[int]
    grid: list[int]


def build_test_set(per_difficulty: int, seed: int, bases: Tensor) -> list[TestItem]:
    """Test boards from their own seed, all grids distinct."""
    generator = torch.Generator().manual_seed(seed)
    items: list[TestItem] = []
    seen: set[str] = set()
    for name, clues in DIFFICULTIES.items():
        made = 0
        while made < per_difficulty:
            pick = torch.randint(0, bases.shape[0], (1,), generator=generator)
            grid = transform(bases[pick], generator)
            key = grid_key(grid[0].tolist())
            if key in seen:
                continue
            seen.add(key)
            puzzle = make_puzzles(grid, torch.tensor([clues]), generator)
            items.append(TestItem(name, puzzle[0].tolist(), grid[0].tolist()))
            made += 1
    return items


def write_test_set(path: Path, items: list[TestItem], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "board": f"{N}x{N}, boxes {BOX_ROWS}x{BOX_COLS}",
        "items": [{"difficulty": i.difficulty, "puzzle": i.puzzle, "grid": i.grid} for i in items],
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def read_test_set(path: Path) -> list[TestItem]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [TestItem(r["difficulty"], r["puzzle"], r["grid"]) for r in payload["items"]]


def singles(puzzle: list[int]) -> list[int]:
    """Fill cells by naked and hidden singles until nothing changes; no guessing.

    This is the rule-based baseline: a board it finishes needs no search at all.
    """
    grid = list(puzzle)
    changed = True
    while changed:
        changed = False
        for cell in range(CELLS):
            if grid[cell] != BLANK:
                continue
            options = set(range(1, N + 1)) - {grid[p] for p in PEERS[cell]}
            if len(options) == 1:
                grid[cell] = options.pop()
                changed = True
        for unit in UNITS:
            for digit in range(1, N + 1):
                if any(grid[c] == digit for c in unit):
                    continue
                spots = [
                    c for c in unit if grid[c] == BLANK and all(grid[p] != digit for p in PEERS[c])
                ]
                if len(spots) == 1:
                    grid[spots[0]] = digit
                    changed = True
    return grid
