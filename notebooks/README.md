# Colab notebook: the text comparison at about 100M parameters

`colab_ncm100m.ipynb` repeats the local text comparison with networks about 36 times larger.
It is self-contained: `scripts/build_colab_notebook.py` writes the needed modules from `src/ncm/`
into `%%writefile` cells, and `make check` fails if the notebook is out of date
(`uv run python scripts/build_colab_notebook.py --check`).

It has not been run yet. The README's Colab table says "not yet run" until its output file is
copied into `results/colab/`.

## What changes from the local run

| | Local (this Mac) | Colab |
| --- | --- | --- |
| Tokenizer | sibling's 4,096-token BPE | GPT-2 BPE via `tiktoken` (50,257 tokens) |
| Chunk length and levels | 64 tokens, 7 levels | 128 tokens, 8 levels |
| GPT and diffusion | 3,443,136 parameters | 123,551,232 (diffusion 123,552,000) |
| Next-concept at generation time | generator plus decoder, about 6% fewer than the GPT | 126,802,944 (generator 73,996,800 plus decoder 52,806,144) |
| Training | 600 steps of 64 windows | 5,000 steps of 128 windows (A100) |
| Judge | sibling's 3.4M GPT | `gpt2-large` |
| Samples per configuration | 256 per seed, 3 seeds | 512, one seed |

The parameter counts above come from `ncm.colab.parameter_counts` and are checked by
`tests/test_colab.py`.

## How to run

1. Open the notebook in Colab and choose Runtime > Change runtime type > GPU.
2. In the settings cell, keep `SCALE = "a100"` on an A100, or set `SCALE = "t4"` on a T4.
3. Run all cells. Checkpoints go to `/content/ncm_runs/`; after a disconnect, run all cells again
   and finished networks and configurations are skipped.
4. The last cell names the output file, `/content/ncm_colab_rows.jsonl`. Download it and copy it
   into this repository as `results/colab/ncm_colab_rows.jsonl`, then run `make report`.

## GPU and expected minutes

These are estimates from parameter counts and typical throughput, not measurements.

| GPU | Setting | Expected minutes |
| --- | --- | --- |
| A100 (recommended) | `SCALE = "a100"`: 5,000 steps of 128 windows per network | 50 to 70 |
| T4 | `SCALE = "t4"`: 3,000 steps of 32 windows per network, fp16 | 60 to 90 |

## What it downloads (on Colab only)

- TinyStories (Eldan and Li 2023) from Hugging Face `roneneldan/TinyStories`, streamed; the first
  100M training tokens on an A100 (30M on a T4) and the validation split.
- `gpt2-large` from Hugging Face (about 3 GB), the judge.
- The GPT-2 BPE file used by `tiktoken`.

Nothing is downloaded on the Mac.
