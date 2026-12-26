"""Write `notebooks/colab_ncm100m.ipynb` from the sources in `src/ncm/`.

The repository is not public, so the notebook carries its own code: one
`%%writefile` cell per module that `ncm.colab` imports, directly or through
another module, copied verbatim. The output is plain nbformat 4 JSON with no
outputs, and the same sources always give the same bytes.

    uv run python scripts/build_colab_notebook.py          # write the notebook
    uv run python scripts/build_colab_notebook.py --check  # fail if it is stale
"""

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "ncm"
NOTEBOOK = ROOT / "notebooks" / "colab_ncm100m.ipynb"
ENTRY = "colab"
ROWS = "/content/ncm_colab_rows.jsonl"
META = "/content/ncm_colab_meta.json"
# Modules that read the sibling repository's files must never reach the notebook.
FORBIDDEN = frozenset({"data", "train", "evaluate", "tasks", "work", "report", "cli"})

INTRO = """# Next-concept modeling at about 100M parameters (Colab)

This notebook trains four networks on TinyStories under the GPT-2 tokenizer and
compares unconditional 128-token samples, as the local study does at tiny scale:

- a GPT (12 layers, width 768),
- a masked diffusion model of the same size,
- next-concept modeling: a multiscale residual VQ-VAE (8 levels, 4,096 codes) and a
  level-wise generator sized so generator plus decoder match the GPT within 10%.

Every sample is scored by `gpt2-large`. Raw rows go to one JSONL file, named in the
last cell. Choose a GPU runtime first (A100 recommended; T4 works with `SCALE = "t4"`).
Re-running after a disconnect resumes: finished networks and finished
configurations are skipped, and training restarts from the last checkpoint.

The cells that start with `%%writefile` are generated from the repository's
`src/ncm/` by `scripts/build_colab_notebook.py`; do not edit them here."""

INSTALL = "!pip install -q tiktoken transformers datasets"

SETTINGS = f"""# "a100" (default): batch 128, 5,000 steps per network.
# "t4": batch 32, 3,000 steps, for a 16 GB T4.
SCALE = "a100"
STEPS = None  # None keeps the scale's step count; an integer overrides it.
# Checkpoints and the token cache. /content survives a browser disconnect but not a
# recycled runtime; a folder on a mounted Google Drive survives both.
RUNS = "/content/ncm_runs"
OUT = "{ROWS}"
META = "{META}\""""

RUN = """import sys

sys.path.insert(0, "/content")
from ncm.colab import colab_main

summary = colab_main(SCALE, RUNS, OUT, META, steps=STEPS)
print("generation-time parameters:", summary["parameters"])"""

FINISH = f"""# Copy the rows into the repository at results/colab/ncm_colab_rows.jsonl, then run
# `make results` there. The parameter counts and training losses are in {META}
# (optional: copy it to results/colab/ncm_colab_meta.json).
import pathlib

rows = pathlib.Path("{ROWS}")
print(f"{{rows}}: {{len(rows.read_text().splitlines())}} rows")
print("Copy {ROWS} to results/colab/ncm_colab_rows.jsonl in the repository.")
try:
    from google.colab import files

    files.download(str(rows))
except ImportError:
    pass"""


def local_imports(path: Path) -> set[str]:
    """Names of `ncm` modules that a source file imports."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "ncm":
                found.update(alias.name for alias in node.names)
            elif node.module.startswith("ncm."):
                found.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            found.update(a.name.split(".")[1] for a in node.names if a.name.startswith("ncm."))
    return found


def needed_modules(source: Path = SOURCE, entry: str = ENTRY) -> list[str]:
    """The entry module and everything it imports transitively, in a stable order."""
    seen: set[str] = set()
    todo = [entry]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        if name in FORBIDDEN:
            raise ValueError(f"ncm.{name} must not be shipped to Colab")
        seen.add(name)
        todo.extend(local_imports(source / f"{name}.py"))
    return ["__init__", *sorted(seen)]


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _cell(kind: str, text: str, index: int) -> dict[str, Any]:
    cell: dict[str, Any] = {"cell_type": kind, "id": f"cell-{index:02d}", "metadata": {},
                            "source": _lines(text)}  # fmt: skip
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(source: Path = SOURCE) -> dict[str, Any]:
    texts: list[tuple[str, str]] = [("markdown", INTRO), ("code", INSTALL)]
    texts.append(("code", "import os\n\nos.makedirs('ncm', exist_ok=True)"))
    for name in needed_modules(source):
        body = (source / f"{name}.py").read_text(encoding="utf-8")
        texts.append(("code", f"%%writefile ncm/{name}.py\n{body}"))
    texts += [("code", SETTINGS), ("code", RUN), ("code", FINISH)]
    return {
        "cells": [_cell(kind, text, i) for i, (kind, text) in enumerate(texts)],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(notebook: dict[str, Any]) -> str:
    return json.dumps(notebook, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="exit 1 if the notebook is stale")
    parser.add_argument("--output", type=Path, default=NOTEBOOK)
    args = parser.parse_args(argv)
    text = render(build_notebook())
    if args.check:
        current = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if current != text:
            print(f"{args.output} is stale; run scripts/build_colab_notebook.py")
            return 1
        print(f"{args.output} is up to date")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
