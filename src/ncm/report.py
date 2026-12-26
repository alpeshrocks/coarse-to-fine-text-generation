"""Aggregate raw rows into `results/summary.json`, `results/RESULTS.md` and the README table.

Every number printed here is computed from files under `results/`. A
configuration with no rows yet prints "not yet run", so the tables are valid
after a partial run as well as a complete one. Intervals are 95% bootstrap
intervals that resample seeds and then items within each seed.
"""

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ncm.evaluate import (
    EXTRA_TEXT,
    SUDOKU_CONFIGS,
    SUDOKU_SHARED,
    TEXT_CONFIGS,
    TEXT_SHARED,
    read_rows,
)
from ncm.metrics import bootstrap_mean, mean
from ncm.sudoku import DIFFICULTIES

NOT_RUN = "not yet run"
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
LABELS = {
    "data": "Held-out text",
    "trigram": "Trigram sampler",
    "gpt": "GPT",
    "diffusion": "Masked diffusion",
    "ncm": "Next-concept",
    "ncm-clean": "Next-concept without code corruption (seed 0)",
    "singles": "Rules only (singles)",
}


def _groups(rows: list[dict[str, Any]], field: str) -> list[list[float]]:
    by_seed: dict[Any, list[float]] = defaultdict(list)
    for row in rows:
        by_seed[row.get("seed")].append(float(row[field]))
    return [by_seed[k] for k in sorted(by_seed, key=str)]


def _stat(groups: Sequence[Sequence[float]]) -> dict[str, Any]:
    values = [v for g in groups for v in g]
    low, high = bootstrap_mean(groups)
    return {"mean": mean(values), "low": low, "high": high, "seeds": len(groups),
            "n_per_seed": [len(g) for g in groups]}  # fmt: skip


def _rows(results: Path, task: str, model: str, setting: str, shared: bool) -> list[dict[str, Any]]:
    folder = results / "raw" / task
    if shared:
        path = folder / f"{model}-{setting}.jsonl"
        return read_rows(path) if path.exists() else []
    rows: list[dict[str, Any]] = []
    for path in sorted(folder.glob(f"{model}-s*-{setting}.jsonl")):
        rows += read_rows(path)
    return rows


def text_summary(results: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    configs = [(m, s, True) for m, s in TEXT_SHARED]
    configs += [(m, s, False) for m, s in TEXT_CONFIGS + EXTRA_TEXT]
    for model, setting, shared in configs:
        if model == "vqvae":
            continue
        rows = _rows(results, "text", model, setting, shared)
        if not rows:
            continue
        judge = _stat(_groups(rows, "judge_nll"))
        out[f"{model}/{setting}"] = {
            "nfe": mean([float(r["nfe"]) for r in rows]),
            "judge_nll": judge,
            "gen_ppl": {k: math.exp(judge[k]) for k in ("mean", "low", "high")},
            "trigram_nll": _stat(_groups(rows, "trigram_nll")),
            "entropy": _stat(_groups(rows, "entropy")),
            "rep4": _stat(_groups(rows, "rep4")),
        }
    return out


def recon_summary(results: Path) -> dict[str, Any]:
    rows = _rows(results, "text", "vqvae", "recon", False)
    if not rows:
        return {}
    accuracy: dict[int, list[dict[str, Any]]] = defaultdict(list)
    codes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    dead = []
    for row in rows:
        if row["kind"] == "accuracy":
            accuracy[row["levels"]].append(row)
        elif row["kind"] == "codes":
            codes[row["levels"]].append(row)
        else:
            dead.append(row)
    return {
        "levels": {
            str(level): {
                "accuracy": _stat(_groups(accuracy[level], "accuracy")),
                "positions": codes[level][0]["positions"],
                "codes_used": mean([float(r["used"]) for r in codes[level]]),
                "code_perplexity": mean([float(r["perplexity"]) for r in codes[level]]),
                "codebook": codes[level][0]["codebook"],
            }
            for level in sorted(accuracy)
        },
        "never_used": [r["never_used"] for r in dead],
        "restarts_in_training": [r["restarts_in_training"] for r in dead],
        "seeds": len(dead),
    }


def sudoku_summary(results: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    configs = [(m, s, True) for m, s in SUDOKU_SHARED] + [(m, s, False) for m, s in SUDOKU_CONFIGS]
    for model, setting, shared in configs:
        rows = _rows(results, "sudoku", model, setting, shared)
        if not rows:
            continue
        entry: dict[str, Any] = {}
        for difficulty in DIFFICULTIES:
            subset = [dict(r, solved=float(r["solved"])) for r in rows
                      if r["difficulty"] == difficulty]  # fmt: skip
            entry[difficulty] = {
                "solved": _stat(_groups(subset, "solved")),
                "nfe": mean([float(r["nfe"]) for r in subset]),
            }
        out[f"{model}/{setting}"] = entry
    return out


def training_summary(results: Path) -> dict[str, Any]:
    out = {}
    for path in sorted((results / "train").glob("*/*/summary.json")):
        data = json.loads(path.read_text())
        out[f"{path.parent.parent.name}/{path.parent.name}"] = {
            k: data.get(k)
            for k in ("parameters", "decoder_parameters", "steps", "examples_seen",
                      "final_val_loss", "train_seconds_on_shared_machine",
                      "load_average_1m_at_end", "codebook_restarts")
        }  # fmt: skip
    return out


def colab_summary(results: Path) -> dict[str, Any]:
    """Rows from the Colab notebook, if the lead has run it and copied the file in."""
    files = sorted((results / "colab").glob("*.jsonl")) if (results / "colab").exists() else []
    rows = [r for path in files for r in read_rows(path)]
    if not rows:
        return {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[f"{row['model']}/{row['setting']}"].append(row)
    out: dict[str, Any] = {}
    for key, items in sorted(grouped.items()):
        judge = _stat(_groups(items, "judge_nll"))
        out[key] = {
            "hardware": items[0].get("hardware"),
            "judge": items[0].get("judge"),
            "nfe": mean([float(r["nfe"]) for r in items]),
            "judge_nll": judge,
            "gen_ppl": {k: math.exp(judge[k]) for k in ("mean", "low", "high")},
            "entropy": _stat(_groups(items, "entropy")),
            "rep4": _stat(_groups(items, "rep4")),
        }
    return out


def build_summary(results: Path) -> dict[str, Any]:
    return {
        "training": training_summary(results),
        "recon": recon_summary(results),
        "text": text_summary(results),
        "sudoku": sudoku_summary(results),
        "colab": colab_summary(results),
    }


# ---------------------------------------------------------------- rendering


def _num(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def _ci(stat: dict[str, Any], digits: int = 2, scale: float = 1.0) -> str:
    return (
        f"{_num(stat['mean'] * scale, digits)} "
        f"({_num(stat['low'] * scale, digits)} to {_num(stat['high'] * scale, digits)})"
    )


def _pct(stat: dict[str, Any]) -> str:
    return _ci(stat, 1, 100.0).replace(" (", "% (").replace(")", "%)").replace(" to ", "% to ")


def _row(*cells: object) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _header(*names: str) -> list[str]:
    return [_row(*names), _row(*(["---"] * len(names)))]


def _label(key: str) -> str:
    model, setting = key.split("/")
    name = LABELS.get(model, model)
    if model == "diffusion":
        order, steps = setting.split("-")
        return f"{name}, {order} order, {steps} steps"
    if model in ("ncm", "ncm-clean"):
        parts = setting.split("-")
        text = f"{name}, {parts[1]} of 7 levels"
        return text + (f", code temperature {parts[2][1:]}" if len(parts) > 2 else "")
    if model == "gpt":
        return f"{name}, temperature {setting[1:]}"
    if model == "trigram":
        return "Trigram sampler (not a network)"
    return name


def _seeds(stat: dict[str, Any]) -> str:
    return f"{stat['seeds']} x {stat['n_per_seed'][0]}"


def text_table(text: dict[str, Any], keys: Sequence[str]) -> list[str]:
    lines = _header("Model and setting", "Network passes", "Judge NLL (nats/token)",
                    "Judge perplexity", "Trigram NLL", "Token entropy (nats)",
                    "Repeated 4-grams", "Seeds x samples")  # fmt: skip
    for key in keys:
        if key not in text:
            lines.append(_row(_label(key), *([NOT_RUN] * 7)))
            continue
        e = text[key]
        passes = "none" if e["nfe"] == 0 else _num(e["nfe"], 0)
        lines.append(_row(_label(key), passes, _ci(e["judge_nll"]), _num(e["gen_ppl"]["mean"], 1),
                          _ci(e["trigram_nll"]), _ci(e["entropy"]),
                          f"{100 * e['rep4']['mean']:.1f}%", _seeds(e["judge_nll"])))  # fmt: skip
    return lines


MAIN_TEXT = [
    "data/held-out", "trigram/t1.0", "gpt/t1.0", "diffusion/random-8", "diffusion/random-16",
    "diffusion/random-32", "diffusion/random-64", "diffusion/confidence-16", "ncm/levels-7",
]  # fmt: skip
TEMPERATURE_TEXT = ["gpt/t0.8", "ncm/levels-7-t0.8"]
CHECK_TEXT = ["ncm/levels-7", "ncm-clean/levels-7"]
LADDER_TEXT = [f"ncm/levels-{k}" for k in range(1, 8)]


def recon_table(recon: dict[str, Any], text: dict[str, Any]) -> list[str]:
    lines = _header("Levels used", "Codes so far", "Network passes", "Token accuracy",
                    "Codes used at this level", "Judge NLL of generated text")  # fmt: skip
    if not recon:
        return [*lines, _row(NOT_RUN, "", "", "", "", "")]
    total = 0
    for level, entry in recon["levels"].items():
        total += entry["positions"]
        generated = text.get(f"ncm/levels-{level}")
        judge = _ci(generated["judge_nll"]) if generated else NOT_RUN
        lines.append(_row(level, total, int(level) + 1, _pct(entry["accuracy"]),
                          f"{entry['codes_used']:.0f} of {entry['codebook']}", judge))  # fmt: skip
    return lines


def sudoku_table(board: dict[str, Any]) -> list[str]:
    lines = _header("Model and setting", "Network passes (easy / medium / hard)",
                    *(f"Solved, {d} ({c} clues)" for d, c in DIFFICULTIES.items()))  # fmt: skip
    keys = [f"{m}/{s}" for m, s in SUDOKU_SHARED + SUDOKU_CONFIGS]
    for key in keys:
        model, setting = key.split("/")
        label = {"greedy": "greedy", "t1.0": "codes sampled at temperature 1",
                 "rules": ""}.get(setting, setting.replace("-", " order, ") + " steps")  # fmt: skip
        label = f"{LABELS[model]}, {label}".rstrip(", ")
        if key not in board:
            lines.append(_row(label, NOT_RUN, NOT_RUN, NOT_RUN, NOT_RUN))
            continue
        e = board[key]
        passes = " / ".join(_num(e[d]["nfe"], 1) for d in DIFFICULTIES)
        lines.append(_row(label, passes, *(_pct(e[d]["solved"]) for d in DIFFICULTIES)))
    return lines


def colab_table(colab: dict[str, Any]) -> list[str]:
    lines = _header("Model and setting (Colab, about 100M parameters)", "Network passes",
                    "Judge NLL", "Judge perplexity", "Token entropy", "Hardware")  # fmt: skip
    if not colab:
        return [*lines, _row(NOT_RUN, "", "", "", "", "")]
    for key, e in colab.items():
        lines.append(_row(_label(key), _num(e["nfe"], 0), _ci(e["judge_nll"]),
                          _num(e["gen_ppl"]["mean"], 1), _ci(e["entropy"]),
                          e["hardware"]))  # fmt: skip
    return lines


def params_lines(training: dict[str, Any]) -> list[str]:
    def get(name: str, field: str = "parameters") -> int | None:
        entry = training.get(name)
        return entry.get(field) if entry else None

    lines = []
    for task in ("text", "sudoku"):
        gpt, gen = get(f"{task}/gpt-s0"), get(f"{task}/ncm-s0")
        vq, dec = get(f"{task}/vqvae-s0"), get(f"{task}/vqvae-s0", "decoder_parameters")
        if None in (gpt, gen, vq, dec):
            lines.append(f"- {task}: {NOT_RUN}")
            continue
        assert gpt is not None
        assert gen is not None
        assert vq is not None
        assert dec is not None
        lines.append(
            f"- {task}: GPT {gpt:,}; diffusion {get(f'{task}/diffusion-s0'):,}; next-concept "
            f"{gen + dec:,} at generation time (generator {gen:,} plus decoder {dec:,}), "
            f"{gen + vq:,} with the training-only encoder"
        )
    return lines


def render(summary: dict[str, Any]) -> tuple[str, str]:
    text, recon = summary["text"], summary["recon"]
    lines = ["# Results", "", "Generated by `ncm report` from the raw rows in `results/raw/`.",
             "Intervals are 95% bootstrap intervals over seeds and samples.", "",
             "## Parameters", "", *params_lines(summary["training"]), "",
             "## Unconditional 64-token chunks", "", *text_table(text, MAIN_TEXT), "",
             "## Lower temperature", "", *text_table(text, TEMPERATURE_TEXT), "",
             "## Single-seed check: code corruption", "", *text_table(text, CHECK_TEXT), "",
             "## Coarse to fine: the same tokenizer cut after each level", "",
             *recon_table(recon, text), ""]  # fmt: skip
    if recon:
        lines += [f"Codebook entries never used on the test windows, per seed: "
                  f"{recon['never_used']}; dead-code restarts during training: "
                  f"{recon['restarts_in_training']}.", ""]  # fmt: skip
    lines += ["## 6x6 Sudoku, 300 boards per difficulty", "", *sudoku_table(summary["sudoku"]),
              "", "## Colab comparison at about 100M parameters", "",
              *colab_table(summary["colab"]), "", "## Training runs", "",
              *_header("Run", "Parameters", "Steps", "Final dev loss", "Seconds (shared Mac)",
                       "Load average")]  # fmt: skip
    for name, e in summary["training"].items():
        loss = _num(e["final_val_loss"], 3) if e["final_val_loss"] is not None else ""
        seconds, load = e["train_seconds_on_shared_machine"], e["load_average_1m_at_end"]
        lines.append(_row(name, f"{e['parameters']:,}", e["steps"], loss, seconds, load))
    results_md = "\n".join(lines) + "\n"
    block = [*text_table(text, [k for k in MAIN_TEXT if k != "diffusion/confidence-16"]), "",
             *recon_table(recon, text), "", *sudoku_table(summary["sudoku"])]  # fmt: skip
    return results_md, "\n".join(block)


def build_report(results: Path, readme: Path) -> list[Path]:
    summary = build_summary(results)
    (results / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    results_md, block = render(summary)
    (results / "RESULTS.md").write_text(results_md)
    written = [results / "summary.json", results / "RESULTS.md"]
    if readme.exists():
        content = readme.read_text()
        if BEGIN in content and END in content:
            head, rest = content.split(BEGIN, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(f"{head}{BEGIN}\n{block}\n{END}{tail}")
            written.append(readme)
    return written
