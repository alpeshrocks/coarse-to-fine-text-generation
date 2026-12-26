"""Synthetic 6x6 Sudoku: valid grids, symmetric transforms, puzzles and the rule baseline."""

import random
from pathlib import Path

import torch

from ncm import sudoku


def test_backtracking_and_transforms_keep_grids_valid() -> None:
    bases = sudoku.base_grids(8, seed=0)
    assert all(sudoku.is_valid_grid(g) for g in bases.tolist())
    grids = sudoku.transform(bases.repeat(8, 1), torch.Generator().manual_seed(1))
    assert all(sudoku.is_valid_grid(g) for g in grids.tolist())
    assert len({sudoku.grid_key(g) for g in grids.tolist()}) > 40


def test_validity_checks_catch_errors() -> None:
    grid = sudoku.backtrack_grid(random.Random(3))
    broken = list(grid)
    broken[0], broken[1] = broken[1], broken[0]
    assert sudoku.is_valid_grid(grid) and not sudoku.is_valid_grid(broken)
    puzzle = [grid[0]] + [sudoku.BLANK] * 35
    assert sudoku.is_solution(puzzle, grid)
    other = list(puzzle)
    other[0] = grid[0] % 6 + 1
    assert not sudoku.keeps_clues(other, grid)


def test_puzzles_keep_exactly_the_requested_clues() -> None:
    grids = sudoku.base_grids(4, seed=1)
    clues = torch.tensor([16, 20, 24, 36])
    puzzles = sudoku.make_puzzles(grids, clues, torch.Generator().manual_seed(0))
    assert (puzzles != sudoku.BLANK).sum(dim=1).tolist() == [16, 20, 24, 36]
    assert all(
        sudoku.keeps_clues(p, g) for p, g in zip(puzzles.tolist(), grids.tolist(), strict=True)
    )


def test_training_boards_never_repeat_a_test_grid(tmp_path: Path) -> None:
    bases = sudoku.base_grids(2, seed=0)
    items = sudoku.build_test_set(5, seed=9, bases=bases)
    assert len(items) == 15
    assert len({sudoku.grid_key(i.grid) for i in items}) == 15
    path = tmp_path / "test.json"
    sudoku.write_test_set(path, items, 9)
    assert sudoku.read_test_set(path) == items
    excluded = frozenset(sudoku.grid_key(i.grid) for i in items)
    source = sudoku.SudokuSource(bases, excluded)
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        puzzles, grids = source.batch(32, gen)
        assert not {sudoku.grid_key(g) for g in grids.tolist()} & excluded
        blanks = (puzzles == sudoku.BLANK).sum(dim=1)
        assert int(blanks.min()) >= 36 - sudoku.TRAIN_CLUES[1]


def test_singles_solves_easy_boards_and_never_breaks_rules() -> None:
    grid = sudoku.backtrack_grid(random.Random(0))
    puzzle = list(grid)
    for cell in (0, 7, 14, 21):
        puzzle[cell] = sudoku.BLANK
    assert sudoku.singles(puzzle) == grid
    empty = [sudoku.BLANK] * 36
    assert sudoku.singles(empty) == empty
