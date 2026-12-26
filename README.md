# coarse-to-fine-text-generation

This repository tests whether generating text coarse to fine gives better text per network pass than a GPT or a masked diffusion model when all three are matched for size, tokenizer, data and training steps. The method under test comes from [Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation](https://arxiv.org/abs/2610.14162) (Kumbong et al., 2026). At 3.4M parameters and 600 training steps the answer is no. Next-concept modeling wrote the worst text of the three models by every measure, even though it used only 8 network passes per 64-token chunk against the GPT's 64. The GPT was best by a wide margin, and on 6x6 Sudoku a rule-only solver beat every network.

Next-concept modeling here is a multiscale residual VQ-VAE (the tokenizer) plus a level-wise generator. The repository trains it, a GPT and a masked diffusion model from scratch, then compares text quality per network pass and 6x6 Sudoku solving.

## What I found

This is a null result for a 3.4M-parameter setting trained for 600 steps. The paper reports the opposite at about 100M parameters with far longer training, and this study does not test that claim.

- The frozen judge scored GPT samples at 4.12 nats per token (3 seeds, 95% interval 4.04 to 4.19), masked diffusion at 8.80 to 8.94 for 8 to 64 passes, and next-concept samples at 9.22 (9.17 to 9.26). For reference, real held-out text scores 2.37 and a trigram sampler with no network scores 4.50. A judge NLL above 8.3 is worse than guessing uniformly over the 4,096 tokens, so the diffusion and next-concept samples are word salad (see `docs/demo.txt`). The trigram scorer gives the same order.
- Random-order diffusion did not improve with more passes: it stayed flat from 8 to 64 passes (8.94 to 8.81). Revealing the most confident tokens first did better (7.00 at 16 passes) at the cost of lower token entropy (2.92 against 3.64 for real text).
- Decoding coarse to fine did not help either. The same next-concept sample, decoded after 1 to 7 levels (2 to 8 passes), scored judge NLL 10.35 down to 9.22. The tokenizer reconstructs 89.8% of test tokens from all 7 levels but only 7.1% to 10.2% from the first four. The coarse codes carry little more than word frequencies, which leaves the generator little to build on.
- Lower temperature helps the GPT far more. At temperature 0.8 the GPT reached 2.82, while next-concept, with code temperature 0.8, reached 8.49.
- The paper's code corruption hurt here. A single-seed check without it improved next-concept from 9.20 (seed 0) to 8.73, still worse than diffusion. Next-concept with corruption scored 9.20 to 9.23 across three seeds, so the gap is far larger than the seed spread, but the check without corruption rests on one seed.
- On Sudoku (6x6, 300 boards per difficulty, one seed), naked and hidden singles alone, with no search and no network, solved 93.0%, 80.3% and 44.0% of easy, medium and hard boards. The best network, diffusion revealing the most confident cell first, solved 47.0%, 13.7% and 2.0%; with 8 passes it matched its all-cells result on easy boards (47.0%). The GPT solved 26.7%, 9.7% and 1.3%. Next-concept, in 7 passes, solved 4.0%, 0.3% and 0.0%.

<!-- results:begin -->
| Model and setting | Network passes | Judge NLL (nats/token) | Judge perplexity | Trigram NLL | Token entropy (nats) | Repeated 4-grams | Seeds x samples |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Held-out text | none | 2.37 (2.30 to 2.44) | 10.7 | 3.06 (3.00 to 3.13) | 3.64 (3.62 to 3.66) | 1.0% | 1 x 256 |
| Trigram sampler (not a network) | none | 4.50 (4.44 to 4.56) | 90.1 | 3.04 (2.99 to 3.09) | 3.81 (3.80 to 3.82) | 0.1% | 1 x 256 |
| GPT, temperature 1.0 | 64 | 4.12 (4.04 to 4.19) | 61.5 | 4.34 (4.28 to 4.40) | 3.78 (3.77 to 3.79) | 0.1% | 3 x 256 |
| Masked diffusion, random order, 8 steps | 8 | 8.94 (8.33 to 9.85) | 7,654.3 | 7.52 (7.14 to 8.12) | 3.81 (3.80 to 3.83) | 0.0% | 3 x 256 |
| Masked diffusion, random order, 16 steps | 16 | 8.90 (8.29 to 9.80) | 7,342.6 | 7.48 (7.09 to 8.05) | 3.81 (3.79 to 3.83) | 0.0% | 3 x 256 |
| Masked diffusion, random order, 32 steps | 32 | 8.80 (8.15 to 9.76) | 6,646.6 | 7.42 (6.99 to 8.07) | 3.81 (3.80 to 3.82) | 0.0% | 3 x 256 |
| Masked diffusion, random order, 64 steps | 64 | 8.81 (8.11 to 9.78) | 6,691.3 | 7.41 (6.96 to 8.04) | 3.81 (3.80 to 3.83) | 0.0% | 3 x 256 |
| Next-concept, 7 of 7 levels | 8 | 9.22 (9.17 to 9.26) | 10,050.4 | 7.70 (7.66 to 7.74) | 3.72 (3.69 to 3.75) | 0.0% | 3 x 256 |

| Levels used | Codes so far | Network passes | Token accuracy | Codes used at this level | Judge NLL of generated text |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 2 | 7.1% (7.0% to 7.3%) | 13 of 1024 | 10.35 (10.17 to 10.55) |
| 2 | 3 | 3 | 7.2% (7.1% to 7.4%) | 32 of 1024 | 10.09 (9.88 to 10.26) |
| 3 | 7 | 4 | 7.8% (7.7% to 8.0%) | 71 of 1024 | 9.72 (9.60 to 9.83) |
| 4 | 15 | 5 | 10.2% (10.0% to 10.4%) | 143 of 1024 | 9.68 (9.61 to 9.76) |
| 5 | 31 | 6 | 18.2% (18.0% to 18.4%) | 433 of 1024 | 9.73 (9.66 to 9.79) |
| 6 | 63 | 7 | 40.8% (40.4% to 41.4%) | 968 of 1024 | 9.71 (9.67 to 9.74) |
| 7 | 127 | 8 | 89.8% (89.6% to 90.1%) | 1013 of 1024 | 9.22 (9.17 to 9.26) |

| Model and setting | Network passes (easy / medium / hard) | Solved, easy (24 clues) | Solved, medium (20 clues) | Solved, hard (16 clues) |
| --- | --- | --- | --- | --- |
| Rules only (singles) | 0.0 / 0.0 / 0.0 | 93.0% (90.0% to 95.7%) | 80.3% (76.0% to 84.7%) | 44.0% (38.3% to 49.7%) |
| GPT, greedy | 12.0 / 16.0 / 20.0 | 26.7% (22.0% to 32.0%) | 9.7% (6.3% to 13.0%) | 1.3% (0.3% to 2.7%) |
| Masked diffusion, confidence order, 1 steps | 1.0 / 1.0 / 1.0 | 2.7% (1.0% to 4.7%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
| Masked diffusion, confidence order, 4 steps | 4.0 / 4.0 / 4.0 | 34.0% (28.7% to 39.3%) | 5.0% (2.7% to 7.7%) | 0.7% (0.0% to 1.7%) |
| Masked diffusion, confidence order, 8 steps | 8.0 / 8.0 / 8.0 | 47.0% (41.3% to 53.0%) | 11.3% (8.0% to 15.0%) | 1.0% (0.0% to 2.3%) |
| Masked diffusion, confidence order, all steps | 12.0 / 16.0 / 20.0 | 47.0% (41.3% to 52.7%) | 13.7% (10.0% to 17.7%) | 2.0% (0.7% to 3.7%) |
| Masked diffusion, random order, all steps | 12.0 / 16.0 / 20.0 | 24.3% (19.7% to 29.0%) | 3.0% (1.3% to 5.0%) | 0.0% (0.0% to 0.0%) |
| Next-concept, greedy | 7.0 / 7.0 / 7.0 | 4.0% (2.0% to 6.3%) | 0.3% (0.0% to 1.0%) | 0.0% (0.0% to 0.0%) |
| Next-concept, codes sampled at temperature 1 | 7.0 / 7.0 / 7.0 | 1.7% (0.3% to 3.3%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
<!-- results:end -->

Every network was trained from scratch here on the sibling repository's TinyStories slice and tokenizer, 600 steps of 64 windows of 64 tokens (2.46 million tokens) per network at seeds 0, 1 and 2, with one recipe for all (AdamW, peak 2e-3, cosine). Next-concept trains two networks, the tokenizer and then the generator, each for those 600 steps, so it used about twice the GPT's training time. Generation-time parameters: GPT 3,443,136, diffusion 3,443,328, next-concept 3,223,296 (generator plus decoder; the encoder, used only in training, adds 455,232). The judge is the sibling's 3.4M GPT trained for 2,500 steps on the same data, never trained here. Each configuration drew 256 unconditional samples per seed at temperature 1 unless stated; Sudoku used greedy decoding. The tables count network passes and nothing was timed; the GPT has no key-value cache. Training ran on an Apple M3 GPU shared with other builds. Every number above is in [results/RESULTS.md](results/RESULTS.md), built by `ncm report` from the raw rows in `results/raw/`.

## Quick start

You need [uv](https://docs.astral.sh/uv/). The demo and the tests need nothing else.

```bash
make setup
make check          # ruff, format, notebook freshness, mypy strict, pytest (CPU, about a minute)
make demo           # replays saved samples offline into docs/demo.txt
```

`make results` freezes the test data, trains all eight networks and evaluates them. It reads
the tokens, tokenizer and judge checkpoint of the sibling repository `../pytorch-gpt-tool-calling`
(set `NCM_SIBLING` to move it), works in resumable jobs of about seven minutes through the shared
job queue `../build-queue/heavy.py` when it exists (set `NCM_QUEUE`), and skips finished work.
`make report` rebuilds the tables from `results/`. The Colab notebook for the same comparison at
about 100M parameters is described in [notebooks/README.md](notebooks/README.md).

## How it works

```mermaid
flowchart LR
    W[64-token windows] --> E[Encoder]
    E --> Q[Residual quantiser<br/>levels of 1, 2, 4 ... 64 codes]
    Q --> D[Decoder]
    Q -- codes --> G[Level-wise generator<br/>one pass per level]
    G -- sampled codes --> D
    D --> T[Text]
    W --> B[GPT and masked diffusion<br/>same windows, same recipe]
    T --> J[Frozen judge GPT<br/>trigram, entropy, repetition]
    B --> J
```

The tokenizer (`src/ncm/vqvae.py`) maps 64 tokens to 64 latent vectors. Level k pools the
current residual to `l_k` vectors, swaps each for its nearest code, stretches the codes back to
64 positions, adds them to the reconstruction and subtracts them from the residual. Levels run
1, 2, 4, 8, 16, 32, 64, so the first code sums up the chunk and the last ones fix single tokens.
Nested dropout trains the decoder on every prefix of levels, so any prefix decodes to text.

The generator (`src/ncm/generator.py`) predicts all codes of level k at once from the
reconstruction after levels 1 to k-1, pooled to level k's length. Each level attends only to
itself (the paper's block-diagonal attention); a Sudoku puzzle is a prompt every level can read.
Training puts all levels in one pass, with input codes randomly replaced more often at coarse
levels and clean targets. Sampling takes one pass per level and one decoder pass: 8 passes for a
64-token chunk, against 64 for the GPT. Decoding after fewer levels gives a quality-for-passes
curve from the same model.

The GPT and the diffusion model are one `Transformer` class (`src/ncm/model.py`) with causal or
full attention, copied from the sibling `masked-diffusion-vs-gpt`. At each seed all networks see
the same windows in the same order with the same optimiser and schedule. `DESIGN.md` lists what
is held equal and every choice the paper leaves open.

## How it was tested

- `make check` runs ruff, ruff format, the notebook freshness check, mypy strict over `src/` and
  `scripts/`, and pytest.
- Unit tests check that each tokenizer level shrinks the residual, that code reconstruction
  matches the quantiser, that dead codes restart from live vectors, that a generator level never
  sees another level and that training logits equal one-level sampling, the pass counts, that the
  GPT cannot see the future, that the judge checkpoint loads unchanged, that Sudoku transforms
  keep grids valid and training boards never repeat a test grid, and that a paused and resumed
  run is bit-identical to an uninterrupted one for every network kind.
- An end-to-end test trains tiny versions of all networks on synthetic stories with a fresh
  tokenizer and a random judge, evaluates every configuration, builds the report for a complete
  run, a partial run and a run with Colab rows, and replays the demo, all on the CPU.
- `tests/test_colab.py` runs the Colab driver on the CPU with a tiny configuration and a fake
  judge, checks its row schema and resume, and checks that the notebook carries the current
  source.
- The text test windows (512 non-overlapping windows after the first 20,000 validation tokens)
  and the 900 Sudoku boards were written to `results/` before any training. The first 20,000
  validation tokens were the development region for validation losses.

## Limits and failures seen

- The models are tiny and the runs short: 3.4M parameters and 600 steps per network, against the paper's 100M parameters and 10,000 to 350,000 steps. The tokenizer's coarse levels never learned to summarise a chunk (7.1% token accuracy from one code), and the generator's development loss stayed near 5 nats over 1,024 codes. A longer run might change the order, and this one cannot tell.
- All networks shared one recipe with no sweeps. Every network used the GPT's learning rate. The code-corruption rate came from the paper and hurt in the one check made; other rates were not tried.
- Steps were equal but compute was not. Next-concept trained two networks and used about twice the GPT's training seconds. This favours next-concept, and it still lost.
- Counting passes flatters the parallel models. The GPT here reprocesses its whole prefix at every pass; with a key-value cache each GPT pass would cover one new position, while each diffusion pass covers all 64 and each next-concept pass covers one level. No timing comparison was made, because the Mac was shared.
- The judge shares the GPT's architecture and data, so it may favour GPT-like text. The trigram scorer and the entropy and repetition columns agree with it on the order, but the trigram model rewards local phrases and scores its own samples best.
- The GPT gets one random training token as context, because it never predicts the first token of a window; the other models start from nothing.
- Sudoku is 6x6, not the paper's 9x9, with one seed and boards drawn from symmetries of 64 base grids. A board counts as solved if the answer is any valid grid that keeps the clues. The networks are small (about 0.8M parameters) and trained for 800 steps; the rule-only solver shows how far they are from even shallow reasoning.
- The Colab comparison at about 100M parameters has not been run; its table says "not yet run". Its expected minutes in `notebooks/README.md` are estimates.
- The coding assistant that built this repository wrote the Sudoku generator, the rule-based baseline, the scripted parts of the tests and the evaluation settings. No person has checked them.
- The training text is not synthetic. It is a TinyStories slice already on disk in the sibling repository, read in place and not copied; saved rows contain held-out windows and decoded samples.
- Failures seen during the build:
  - The first seed-0 tokenizer was unstable: its training loss fell to 5.1 by step 60 and climbed back to 7.2. Its full-level reconstruction was 81.9% on the test windows. I scaled the latent vectors to unit RMS and sent the encoder gradient only from chunks that keep all levels, then retrained the tokenizer and generator for every seed. The first run's files are kept in `results/discarded/first-tokenizer-s0/` and no reported number uses them. I saw its test-window reconstruction before making the change.
  - A speed test at the start showed the planned 1,000 text steps and 1,500 Sudoku steps for three seeds would need about two hours of heavy time against a budget of 60 minutes, so steps were cut to 600 and 800 and Sudoku to one seed.
  - Ruff's unsafe fixes rewrote the generated notebook once; the notebook is now excluded from ruff and checked against its generator instead.

## Credits

- Kumbong, Khare, Mlauzi, Woen, Ding, Buchanan, Arora, Mirhoseini and Ré,
  [Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation](https://arxiv.org/abs/2610.14162),
  2026, and its code at [HazyResearch/ncm](https://github.com/HazyResearch/ncm): the method,
  block-diagonal and prefix-LM attention, nested dropout, code corruption and the level weighting.
  I read the paper's HTML; I did not read or copy its code.
- Tian et al., [Visual Autoregressive Modeling](https://arxiv.org/abs/2404.02905) (VAR), 2024:
  next-scale residual quantisation with a shared codebook, which the paper builds on.
- van den Oord et al., [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)
  (VQ-VAE), 2017, including the EMA codebook update; Zeghidour et al.
  [SoundStream](https://arxiv.org/abs/2107.03312), 2021, for residual quantisation and
  restarting unused codes.
- Masked diffusion: Nie et al. [LLaDA](https://arxiv.org/abs/2502.09992), 2025; Sahoo et al.
  [MDLM](https://arxiv.org/abs/2406.07524), 2024; Shi et al. [MD4](https://arxiv.org/abs/2406.04329),
  2024; Ou et al. [RADD](https://arxiv.org/abs/2406.03736), 2024.
- The transformer, both baseline losses, the samplers, the trigram model, the metrics and the
  tokenizer are copied from my own `masked-diffusion-vs-gpt` and
  [pytorch-gpt-tool-calling](https://github.com/alpeshrocks/pytorch-gpt-tool-calling) repositories
  (MIT); the GPT follows the nanoGPT lineage by Andrej Karpathy. The frozen judge is that
  repository's trained GPT, loaded in place.
- Training text: a slice of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  (Eldan and Li, 2023, CDLA-Sharing-1.0), already tokenized by the sibling repository and read in
  place. It is not copied here; saved samples in `results/raw/` include held-out windows.
- Repetition and diversity measures: Welleck et al., 2019, and Li et al., 2016. Smoothing: Kneser
  and Ney, 1995.
