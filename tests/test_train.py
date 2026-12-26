"""Training: a paused and resumed run equals an uninterrupted one; the judge loads as is."""

from pathlib import Path

import pytest
import torch

from ncm import sudoku
from ncm.data import judge_path, text_vocab
from ncm.evaluate import freeze, load_judge
from ncm.model import ModelConfig, Transformer
from ncm.tasks import Kind, Task
from ncm.train import Source, default_settings, load_network, run_paths, train


def _run(root: Path, task: Task, kind: Kind, pause: bool) -> dict[str, torch.Tensor]:
    results, runs = root / "results", root / "runs"
    freeze(results)
    vocab = text_vocab() if task == "text" else sudoku.VOCAB
    settings = default_settings(task, kind, 0, "cpu")
    paths = run_paths(runs, results, task, kind, 0)
    vq = run_paths(runs, results, task, "vqvae", 0).final
    source = Source(task, results)
    if pause:
        assert not train(settings, source, paths, vocab, vq, max_seconds=0.0)
        assert paths.checkpoint.exists() and not paths.final.exists()
    assert train(settings, source, paths, vocab, vq)
    return load_network(paths.final).state_dict()


@pytest.mark.parametrize("task", ["text", "sudoku"])
def test_resume_is_exact(
    task: Task, use_sibling: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NCM_PROFILE", "tiny")
    for kind in ("vqvae", "ncm", "diffusion"):
        straight = _run(tmp_path / "a", task, kind, pause=False)  # type: ignore[arg-type]
        paused = _run(tmp_path / "b", task, kind, pause=True)  # type: ignore[arg-type]
        assert straight.keys() == paused.keys()
        for key in straight:
            assert torch.equal(straight[key], paused[key]), (kind, key)


def test_judge_loads_into_the_same_network(use_sibling: Path) -> None:
    judge = load_judge("cpu")
    payload = torch.load(judge_path(), weights_only=True)
    assert judge.config.causal and judge.config.block_size == 256
    for key, value in payload["model_state"].items():
        assert torch.equal(judge.state_dict()[key], value)


def test_gpt_cannot_see_the_future_and_diffusion_can() -> None:
    torch.manual_seed(0)
    for causal in (True, False):
        net = Transformer(ModelConfig(vocab_size=20, block_size=8, n_layer=1, d_model=16,
                                      n_head=2, causal=causal, mask_token=not causal))  # fmt: skip
        x = torch.randint(0, 20, (1, 8))
        y = x.clone()
        y[0, -1] = (x[0, -1] + 1) % 20
        same = torch.allclose(net(x)[:, :-1], net(y)[:, :-1])
        assert same == causal
