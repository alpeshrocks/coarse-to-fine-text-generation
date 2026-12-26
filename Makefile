.PHONY: setup lint typecheck test check results report demo notebook

setup:  ## install the locked dependencies
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run python scripts/build_colab_notebook.py --check

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

results:  ## freeze test data, train and evaluate in resumable queued jobs, then rebuild the tables
	scripts/run_all.sh
	uv run ncm report

report:  ## rebuild summary.json, RESULTS.md and the README table from results/
	uv run ncm report

demo:  ## replay saved samples offline into docs/demo.txt
	uv run ncm demo

notebook:  ## regenerate the Colab notebook from src/
	uv run python scripts/build_colab_notebook.py
