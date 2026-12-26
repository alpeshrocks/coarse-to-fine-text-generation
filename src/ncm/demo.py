"""Replay saved samples offline: coarse-to-fine decoding, one sample per model, one board.

Nothing is loaded but JSON rows under `results/raw/`, so the demo needs no
network, no weights and no sibling repository.
"""

from pathlib import Path
from typing import Any

from ncm.evaluate import read_rows
from ncm.sudoku import BLANK, N

WIDTH = 100


def _clip(text: str | None) -> str:
    if text is None:
        return "(no decoded text saved)"
    flat = " ".join(text.replace("<|endoftext|>", " | ").split())
    return flat if len(flat) <= WIDTH else flat[: WIDTH - 3] + "..."


def _first(path: Path) -> list[dict[str, Any]]:
    return read_rows(path) if path.exists() else []


def _board(cells: list[int]) -> list[str]:
    lines = []
    for r in range(N):
        row = cells[r * N : (r + 1) * N]
        text = " ".join("." if c == BLANK else str(c) for c in row)
        lines.append(text[:5] + " | " + text[6:])
        if r % 2 == 1 and r < N - 1:
            lines.append("------+------")
    return lines


def render_text(results: Path) -> str:
    raw = results / "raw"
    out = ["Next-concept modeling at tiny scale: saved samples", "=" * 50, ""]
    ladder = _first(raw / "text" / "ncm-s0-ladder.jsonl")
    if ladder:
        out += ["One sampled hierarchy, decoded after each level (seed 0, sample 0).",
                "Level k costs k generator passes plus one decoder pass.", ""]  # fmt: skip
        for row in [r for r in ladder if r["index"] == 0]:
            out.append(f"  level {row['levels']}: {_clip(row.get('text'))}")
        out.append("")
    shown = [
        ("Held-out text", raw / "text" / "data-held-out.jsonl"),
        ("GPT, 64 passes", raw / "text" / "gpt-s0-t1.0.jsonl"),
        ("Masked diffusion, 16 passes", raw / "text" / "diffusion-s0-random-16.jsonl"),
        ("Masked diffusion, 64 passes", raw / "text" / "diffusion-s0-random-64.jsonl"),
        ("Next-concept, 8 passes", raw / "text" / "ncm-s0-levels-7.jsonl"),
    ]
    rows_found = False
    for title, path in shown:
        rows = [r for r in _first(path) if "text" in r]
        if not rows:
            continue
        rows_found = True
        out.append(f"{title} (judge NLL {rows[0]['judge_nll']:.2f}):")
        out += [f"  {_clip(r['text'])}" for r in rows[:2]]
        out.append("")
    if not ladder and not rows_found:
        out += ["No saved samples yet: run `make results` first.", ""]
    boards = {
        "GPT": raw / "sudoku" / "gpt-s0-greedy.jsonl",
        "Masked diffusion (confidence, all steps)": raw
        / "sudoku"
        / "diffusion-s0-confidence-all.jsonl",
        "Next-concept (greedy)": raw / "sudoku" / "ncm-s0-greedy.jsonl",
    }  # fmt: skip
    loaded = {name: _first(path) for name, path in boards.items()}
    if all(loaded.values()):
        from ncm.sudoku import read_test_set

        items = read_test_set(results / "sudoku_test_set.json")
        index = next((i for i, it in enumerate(items) if it.difficulty == "hard"), 0)
        out += [f"A hard 6x6 board ({sum(c != BLANK for c in items[index].puzzle)} clues):", ""]
        out += [f"  {line}" for line in _board(items[index].puzzle)]
        out.append("")
        for name, rows in loaded.items():
            row = rows[index]
            verdict = "solved" if row["solved"] else "not solved"
            out.append(f"{name}: {verdict}, {row['nfe']} network passes")
            out += [f"  {line}" for line in _board(row["answer"])]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def run_demo(results: Path, docs: Path, write: bool = True) -> str:
    text = render_text(results)
    if write:
        docs.mkdir(parents=True, exist_ok=True)
        (docs / "demo.txt").write_text(text, encoding="utf-8")
    return text
