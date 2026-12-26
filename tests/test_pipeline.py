"""The whole experiment end to end on tiny networks and synthetic data, on the CPU."""

import json
import shutil
from pathlib import Path

import pytest

from ncm.cli import main
from ncm.evaluate import pending, read_rows
from ncm.report import BEGIN, END, NOT_RUN
from ncm.work import plan, work


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory, sibling: Path) -> Path:
    root = tmp_path_factory.mktemp("experiment")
    patch = pytest.MonkeyPatch()
    patch.setenv("NCM_SIBLING", str(sibling))
    patch.setenv("NCM_PROFILE", "tiny")
    results, runs = root / "results", root / "runs"
    # A zero budget only freezes the test data, then stops before any training.
    assert not work(runs, results, "cpu", budget=0)
    assert (results / "eval_set.json").exists() and (results / "sudoku_test_set.json").exists()
    assert not (results / "train").exists()
    assert work(runs, results, "cpu", budget=1e9)
    readme = root / "README.md"
    readme.write_text(f"intro\n{BEGIN}\nold\n{END}\nrest\n")
    assert main(["--results", str(results), "report", "--readme", str(readme)]) == 0
    patch.undo()
    return root


def test_every_item_finished(finished: Path) -> None:
    results = finished / "results"
    for seed in (0, 1, 2):
        assert pending(results, "text", seed) == []
    assert pending(results, "sudoku", 0) == []
    assert pending(results, "text", 0, extra=True) == []
    assert len(plan()) == 4 * 5 + 2
    assert [(i.task, i.seed) for i in plan((0, 1), (0, 1))][:20:5] == [
        ("text", 0),
        ("sudoku", 0),
        ("text", 1),
        ("sudoku", 1),
    ]


def test_text_rows_carry_every_field(finished: Path) -> None:
    rows = read_rows(finished / "results" / "raw" / "text" / "ncm-s1-levels-3.jsonl")
    assert len(rows) == 4
    assert all(r["nfe"] == 4 for r in rows)  # three generator passes and one decoder pass
    keys = {"tokens", "judge_nll", "trigram_nll", "rep4", "entropy", "hardware", "model",
            "setting", "seed", "nfe", "judge", "task"}  # fmt: skip
    assert keys <= set(rows[0])
    assert rows[0]["hardware"] == "local-cpu"
    gpt = read_rows(finished / "results" / "raw" / "text" / "gpt-s0-t1.0.jsonl")
    assert all(r["nfe"] == 64 and len(r["tokens"]) == 64 for r in gpt)
    assert "text" in gpt[0]


def test_report_complete_run(finished: Path) -> None:
    summary = json.loads((finished / "results" / "summary.json").read_text())
    assert summary["text"]["ncm/levels-7"]["nfe"] == 8
    assert summary["text"]["diffusion/random-16"]["nfe"] == 16
    assert summary["text"]["gpt/t1.0"]["judge_nll"]["seeds"] == 3
    assert summary["text"]["data/held-out"]["nfe"] == 0
    assert summary["sudoku"]["ncm/greedy"]["easy"]["nfe"] == 7
    assert summary["sudoku"]["singles/rules"]["hard"]["solved"]["seeds"] == 1
    assert summary["recon"]["seeds"] == 3
    assert summary["text"]["ncm-clean/levels-7"]["judge_nll"]["seeds"] == 1
    assert summary["colab"] == {}
    readme = (finished / "README.md").read_text()
    assert "\nold\n" not in readme and readme.endswith("rest\n")
    block = readme.split(BEGIN)[1].split(END)[0]
    assert NOT_RUN not in block
    results_md = (finished / "results" / "RESULTS.md").read_text()
    assert "Colab comparison" in results_md
    assert NOT_RUN in results_md.split("## Colab comparison")[1].split("## Training runs")[0]


def test_report_partial_run(finished: Path, tmp_path: Path) -> None:
    """With only seed 0 of the text task, missing configurations say so."""
    partial = tmp_path / "results"
    (partial / "raw" / "text").mkdir(parents=True)
    for path in (finished / "results" / "raw" / "text").glob("*-s0-*.jsonl"):
        if "levels-7" in path.name:
            continue
        shutil.copy(path, partial / "raw" / "text" / path.name)
    readme = tmp_path / "README.md"
    readme.write_text(f"{BEGIN}\n{END}\n")
    assert main(["--results", str(partial), "report", "--readme", str(readme)]) == 0
    summary = json.loads((partial / "summary.json").read_text())
    assert summary["text"]["gpt/t1.0"]["judge_nll"]["seeds"] == 1
    assert "ncm/levels-7" not in summary["text"]
    assert summary["sudoku"] == {}
    block = readme.read_text()
    assert "| Next-concept, 7 of 7 levels | not yet run |" in block
    assert "| Rules only (singles) | not yet run |" in block


def test_colab_rows_are_read_when_present(finished: Path, tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(finished / "results", results)
    rows = read_rows(results / "raw" / "text" / "gpt-s0-t1.0.jsonl")
    colab = results / "colab"
    colab.mkdir()
    with (colab / "rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps({**row, "hardware": "colab-a100"}) + "\n")
    assert main(["--results", str(results), "report", "--readme", str(tmp_path / "none.md")]) == 0
    summary = json.loads((results / "summary.json").read_text())
    assert summary["colab"]["gpt/t1.0"]["hardware"] == "colab-a100"
    assert "colab-a100" in (results / "RESULTS.md").read_text()


def test_demo_replays_saved_samples(finished: Path) -> None:
    docs = finished / "docs"
    assert main(["--results", str(finished / "results"), "demo", "--docs", str(docs)]) == 0
    text = (docs / "demo.txt").read_text()
    assert "level 1:" in text and "level 7:" in text
    assert "A hard 6x6 board" in text


def test_demo_without_results(tmp_path: Path) -> None:
    assert main(["--results", str(tmp_path), "demo", "--no-write"]) == 0
    assert not (tmp_path / "docs").exists()
