# Design

## The question

At tiny scale, does coarse-to-fine generation (next-concept modeling, NCM) give better text
per network pass than a GPT and a masked diffusion model with the same parameters, data and
training budget? And on a structured task, Sudoku, where filling cells in parallel should help?

## What is held equal

| | GPT | Masked diffusion | Next-concept |
| --- | --- | --- | --- |
| Text network | `Transformer`, 6 layers, width 192, causal | the same class, full attention, one `[MASK]` row | tokenizer: 1 encoder block, 1 decoder block, width 192, codes of 64 dimensions, one codebook of 1,024 shared by 7 levels (1, 2, 4, ..., 64); generator: 4 blocks, width 192 |
| Text parameters at generation time | 3,443,136 | 3,443,328 | about 3.2M (generator plus decoder); the encoder adds about 0.46M used only in training |
| Text data | sibling's 4,096-token BPE, TinyStories slice, random 64-token windows | same windows in the same order | same windows, once for the tokenizer and once for the generator |
| Sudoku network | 4 layers, width 128, puzzle as a 36-token prompt | same, full attention | tokenizer of width 128 with 6 levels (1, 2, 4, 9, 18, 36) and 64 codes; generator of 3 blocks with prefix-LM attention over the puzzle |
| Recipe | AdamW (0.9, 0.95), peak 2e-3, 50 warm-up steps, cosine to 10%, weight decay 0.1, clip 1.0 | the same | the same, for both stages |
| Steps | text 600 x 64 windows; Sudoku 800 x 64 boards | the same | the same per stage |

Parameter counts in the README come from `results/train/*/summary.json`.

## Choices and the alternatives considered

**Training budget: equal steps per network, not equal compute.** NCM trains two networks
(the tokenizer, then the generator), each for the same steps on the same windows as the GPT.
Its generator also processes about twice as many positions per chunk as there are tokens
(127 codes for 64 tokens). So NCM spends more training compute than the GPT, about twice
as much by the seconds per step of the speed test. The paper also trains its tokenizer separately. A
compute-matched split (fewer steps per NCM stage) was the alternative; with one budget for
everything, equal steps per network is the simplest rule that a reader can check, and the
extra compute favours NCM, not the baselines.

**Quantiser details the paper leaves open.** Kumbong et al. describe pooling the residual to
each level, nearest-code lookup, reconstruction back to full length, nested dropout and a
commitment term. They do not fix the pooling, the codebook update or dead-code handling in
the text I could read. I used mean pooling down, linear interpolation up (as in VAR), one
codebook shared by all levels (as in VAR), EMA updates with decay 0.99, and restarts of codes
whose EMA count drops below 0.03. Per-level codebooks were the alternative; one shared book
keeps the generator's output layer small at this size.

**Tokenizer stability (changed after the first run).** The first seed-0 tokenizer's training
loss fell to 5.1 and then climbed to 7.2. Two changes fixed it: the latent vectors are scaled
to unit RMS, so the encoder and the EMA codebook cannot drift apart in scale, and the
straight-through gradient reaches the encoder only from chunks that keep all levels, because
for a truncated hierarchy the identity gradient describes a reconstruction the decoder never
saw. Every seed's tokenizer and generator were then trained with the fixed code. The first
run is kept in `results/discarded/` and used nowhere.

**One encoder block.** The paper's tokenizers have no encoder blocks, only the embedding. With
no block, the coarse codes are averages of word embeddings. One block lets the first code
summarise the chunk; it costs 0.44M parameters used only in training.

**Generator inputs and attention, from the paper.** Level k reads the running reconstruction
pooled to its own length; the paper found block-diagonal attention (each level reads only
itself) best, and that is what is used, with prefix-LM attention for the Sudoku prompt.
Rotary positions are the text positions of each code's centre, so a coarse code at position
23.5 lines up with the tokens it covers. Every code is weighted equally (alpha = 0).

**Code corruption.** The paper replaces input codes with random ones at a rate that falls
linearly across levels, mean 0.5, with clean targets. I used 0.8 at the first level down to
0.2 at the last. There was no budget to tune it. After the main run, one extra generator
(`ncm-clean`, seed 0) was trained without corruption on the same tokenizer as a single-seed
check; its development loss is not comparable with the main generator's, because the main
one is measured on corrupted inputs, so only its samples are compared.

**Passes are counted, not seconds.** The machine was shared with other builds at load
averages of 20 to 100, so timings are not comparable. A GPT pass here has no key-value cache
and processes the whole prefix; a diffusion pass processes all 64 positions; an NCM pass
processes one level (1 to 64 positions) and the decoder pass all 64. Passes therefore flatter
NCM's coarse levels and diffusion relative to a cached GPT. This is stated beside the tables.

**The judge.** The brief asked for a judge trained once. The sibling repository
`pytorch-gpt-tool-calling` already trained a 3.4M GPT for 2,500 steps on the same TinyStories
slice with the same tokenizer; it is loaded unchanged and never trained here, which saved
heavy time for seeds. It shares the GPT baseline's architecture and data, so it may favour
GPT-like text. A Kneser-Ney trigram model fitted on the training tokens is a second, unrelated
scorer, and token entropy and repetition sit beside both, because a low judge NLL can also
come from dull, repetitive text.

**The GPT gets one token of context.** A GPT trained on random windows never predicts the
first token of a window, so it is given one random training token, writes 64, and the seed
token is dropped. The judge scores tokens 2 to 64 of every sample, the same for every model.

**Sudoku at 6x6, not 9x9.** The paper's 9x9 boards need a 25M-parameter model trained much
longer than this budget allows. 6x6 boards (boxes of 2 x 3) with 24, 20 and 16 clues keep the
same structure. A board counts as solved when the answer is a valid grid that keeps every
clue, since puzzles with few clues can have several solutions. Every model's answer keeps the
clue cells; the GPT copies clues without a network pass and spends one pass per blank cell.
A rule-only solver (naked and hidden singles, no search) is the baseline that could embarrass
all three networks.

**Seeds.** Three seeds for the text task; one for Sudoku. A speed test at the start showed
that three seeds of both tasks at the planned 1,000 and 1,500 steps would take about two hours
of heavy time against a 60-minute budget, so steps were cut to 600 and 800 and Sudoku to one
seed. The Sudoku interval is over boards only.

## Run cost

The heavy lane used about 28 minutes against a budget of 60 (from `build-queue/state/log.tsv`):
a 77-second speed test; one job of about 390 seconds that trained text seed 0 with the first
tokenizer and was stopped during evaluation (it is not in the log because it was stopped);
then jobs of 360, 404, 385, 84 and 2 seconds for everything reported. Training seconds per
run are in `results/train/*/summary.json`, at load averages of 1.6 to 6.1. Medium-lane work
(installs and `make check`) is not counted.

## What would change with more time

- Train longer and sweep the learning rate and code-corruption rate per model.
- Match training compute rather than steps, and add a GPT with a key-value cache so passes
  measure work fairly.
- Run the Colab notebook (about 100M parameters) and compare the direction of the result.
- Per-level codebooks and the paper's 12-level schedule for 128-token chunks.
