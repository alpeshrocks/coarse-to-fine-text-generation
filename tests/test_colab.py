"""The Colab notebook generator, and the Colab driver run end to end on the CPU.

The driver gets a synthetic token stream, tiny networks and a tiny untrained judge,
so nothing here downloads anything or needs tiktoken, transformers or datasets.
"""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest
import torch

from ncm.colab import (
    Corpus,
    JudgeFn,
    Plan,
    configurations,
    diffusion_sample,
    hardware_name,
    network_loss,
    parameter_counts,
    run,
    train_network,
)
from ncm.model import ModelConfig, Transformer

ROOT = Path(__file__).resolve().parents[1]
ROW_KEYS = {"task", "model", "setting", "seed", "hardware", "index", "nfe", "tokens",
            "judge_nll", "trigram_nll", "rep4", "entropy", "judge"}  # fmt: skip
TINY = Plan(scale="tiny", vocab_size=48, length=8, levels=(1, 2, 4, 8), n_layer=1, d_model=16,
            n_head=2, vq_decoder_layers=1, code_dim=4, codebook_size=8, gen_layers=1, steps=3,
            batch_size=4, warmup_steps=1, checkpoint_interval=2, log_interval=2, samples=3,
            shown=2, sample_batch=2, judge_batch=2, diffusion_steps=(2, 8))  # fmt: skip


def load_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_colab_notebook",
                                                  ROOT / "scripts" / "build_colab_notebook.py")  # fmt: skip
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- notebook


def test_committed_notebook_is_current() -> None:
    builder = load_builder()
    assert builder.main(["--check"]) == 0
    committed = (ROOT / "notebooks" / "colab_ncm100m.ipynb").read_text(encoding="utf-8")
    assert builder.render(builder.build_notebook()) == committed


def test_notebook_carries_every_needed_module_verbatim() -> None:
    builder = load_builder()
    notebook = json.loads((ROOT / "notebooks" / "colab_ncm100m.ipynb").read_text())
    assert notebook["nbformat"] == 4
    written = {}
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
        if source.startswith("%%writefile ncm/"):
            header, body = source.split("\n", 1)
            written[header.removeprefix("%%writefile ncm/").removesuffix(".py")] = body
    needed = builder.needed_modules()
    assert set(needed) == {"__init__", "colab", "generator", "metrics", "model", "objectives",
                           "sampling", "vqvae"}  # fmt: skip
    assert set(written) == set(needed)
    for name, body in written.items():
        assert body == (ROOT / "src" / "ncm" / f"{name}.py").read_text(encoding="utf-8")
    last = "".join(notebook["cells"][-1]["source"])
    assert "/content/ncm_colab_rows.jsonl" in last
    assert "results/colab/ncm_colab_rows.jsonl" in last
    assert "/Users/" not in json.dumps(notebook)


def test_check_flags_a_stale_notebook(tmp_path: Path) -> None:
    builder = load_builder()
    stale = tmp_path / "stale.ipynb"
    stale.write_text("{}\n")
    assert builder.main(["--check", "--output", str(stale)]) == 1
    assert builder.main(["--output", str(stale)]) == 0
    assert builder.main(["--check", "--output", str(stale)]) == 0


def test_builder_refuses_modules_that_read_the_sibling(tmp_path: Path) -> None:
    builder = load_builder()
    (tmp_path / "colab.py").write_text("from ncm.data import load_streams\n")
    with pytest.raises(ValueError, match=r"ncm\.data"):
        builder.needed_modules(tmp_path)


# ---------------------------------------------------------------- driver


def test_full_size_networks_are_matched() -> None:
    counts = parameter_counts(Plan())
    assert abs(counts["ncm_generation_time"] / counts["gpt"] - 1) < 0.10
    assert 100e6 < counts["gpt"] < 130e6


def test_hardware_names() -> None:
    assert hardware_name("NVIDIA A100-SXM4-40GB") == "colab-a100"
    assert hardware_name("Tesla T4") == "colab-t4"
    assert hardware_name("NVIDIA L4") == "colab-l4"


def test_diffusion_sample_fills_every_mask() -> None:
    torch.manual_seed(0)
    model = Transformer(ModelConfig(vocab_size=20, block_size=8, n_layer=1, d_model=16,
                                    n_head=2, causal=False, mask_token=True))  # fmt: skip
    tokens, passes = diffusion_sample(model, 3, 8, 3, 1.0, torch.Generator().manual_seed(0))
    assert passes == 3
    assert tokens.shape == (3, 8)
    assert int(tokens.max()) < 20


def corpus() -> Corpus:
    generator = torch.Generator().manual_seed(0)
    stream = torch.randint(0, TINY.vocab_size, (600,), generator=generator, dtype=torch.int32)
    return Corpus(stream[:400], stream[400:], lambda ids: " ".join(map(str, ids)))


@pytest.mark.parametrize("kind", ["diffusion", "vqvae"])
def test_training_resumes_exactly_after_a_crash(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, _ = train_network(kind, TINY, corpus(), tmp_path / "a", "cpu")
    calls: list[int] = []

    def crash_on_third(*args: object) -> torch.Tensor:
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return network_loss(*args)  # type: ignore[arg-type]

    monkeypatch.setattr("ncm.colab.network_loss", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        train_network(kind, TINY, corpus(), tmp_path / "b", "cpu")
    assert (tmp_path / "b" / kind / "checkpoint.pt").exists()
    monkeypatch.undo()
    resumed, summary = train_network(kind, TINY, corpus(), tmp_path / "b", "cpu")
    assert summary["steps"] == TINY.steps
    for key, value in reference.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key]), key


def test_driver_writes_local_rows_and_resumes(tmp_path: Path) -> None:
    torch.manual_seed(0)
    judge = Transformer(ModelConfig(vocab_size=TINY.vocab_size, block_size=16, n_layer=1,
                                    d_model=16, n_head=2)).eval()  # fmt: skip
    loads: list[int] = []

    def load_judge() -> JudgeFn:
        loads.append(1)
        return judge

    runs, out, meta = tmp_path / "runs", tmp_path / "rows.jsonl", tmp_path / "meta.json"
    payload = run(TINY, corpus(), load_judge, runs, out, meta, "cpu", "colab-test", "tiny-judge")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    configs = configurations(TINY)
    assert len(configs) == 3 + 2 + 4 + 1
    assert Counter((r["model"], r["setting"]) for r in rows) == dict.fromkeys(configs, TINY.samples)
    for row in rows:
        assert set(row) - {"text"} == ROW_KEYS
        assert ("text" in row) == (row["index"] < TINY.shown)
        assert row["task"] == "text" and row["seed"] == 0 and row["trigram_nll"] is None
        assert row["hardware"] == "colab-test" and row["judge"] == "tiny-judge"
        assert len(row["tokens"]) == TINY.length and row["judge_nll"] > 0
    nfe = {(r["model"], r["setting"]): r["nfe"] for r in rows}
    assert nfe[("gpt", "t1.0")] == TINY.length and nfe[("data", "held-out")] == 0
    assert nfe[("diffusion", "random-2")] == 2 and nfe[("ncm", "levels-4-t0.8")] == 5
    assert set(payload["training"]) == {"gpt", "diffusion", "vqvae", "ncm"}
    assert json.loads(meta.read_text())["parameters"]["gpt"] > 0
    assert all((runs / k / "model.pt").exists() for k in payload["training"])
    assert not any((runs / k / "checkpoint.pt").exists() for k in payload["training"])
    assert loads == [1]

    # A second run with everything done trains nothing and never loads the judge.
    stamps = {k: (runs / k / "model.pt").stat().st_mtime_ns for k in payload["training"]}
    run(TINY, corpus(), load_judge, runs, out, meta, "cpu", "colab-test", "tiny-judge")
    assert loads == [1]
    assert stamps == {k: (runs / k / "model.pt").stat().st_mtime_ns for k in stamps}

    # Drop one configuration and leave a torn line: only that configuration is redone.
    kept = [r for r in rows if r["setting"] != "random-8"]
    out.write_text("".join(json.dumps(r) + "\n" for r in kept) + '{"model": "ncm", "sett')
    run(TINY, corpus(), load_judge, runs, out, meta, "cpu", "colab-test", "tiny-judge")
    again = [json.loads(line) for line in out.read_text().splitlines()]
    assert loads == [1, 1]
    assert again[: len(kept)] == kept
    assert [r["setting"] for r in again[len(kept) :]] == ["random-8"] * TINY.samples
    redone = [r["tokens"] for r in again if r["setting"] == "random-8"]
    assert redone == [r["tokens"] for r in rows if r["setting"] == "random-8"]
    assert not {"tiktoken", "transformers", "datasets"} & set(sys.modules)
