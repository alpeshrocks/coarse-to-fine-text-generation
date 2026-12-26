"""The text comparison at about 100M parameters, for one Colab GPU.

The notebook `notebooks/colab_ncm100m.ipynb` writes this file and the modules it
imports, then calls `colab_main`. Everything that needs the network (TinyStories
from Hugging Face, the GPT-2 BPE from `tiktoken`, the `gpt2-large` judge from
`transformers`) is imported inside the two loader functions, so the tests run the
whole driver on the CPU with a synthetic token stream and a tiny judge.

What changes from the local run: the GPT-2 tokenizer (50,257 tokens) instead of
the sibling's 4,096-token BPE, 128-token chunks with eight levels, networks of
about 124M generation-time parameters, `gpt2-large` as the judge, and bf16
autocast (fp16 with loss scaling on GPUs older than Ampere). The training recipe
is the local one: AdamW (0.9, 0.95), warm-up then cosine to 10%, weight decay
0.1, clipping at 1.0; only the peak learning rate is lower for the larger nets.
"""

import importlib
import json
import logging
import math
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ncm.generator import GenConfig, LevelGenerator, ncm_generate
from ncm.metrics import repetition
from ncm.model import ModelConfig, Transformer, count_parameters
from ncm.objectives import ar_loss, diffusion_loss
from ncm.sampling import gpt_generate, reveal_counts
from ncm.vqvae import VQVAE, Codebook, VQConfig

logger = logging.getLogger(__name__)

JudgeFn = Callable[[Tensor], Tensor]  # token ids `[B, T]` to logits `[B, T, V]`
JUDGE = "gpt2-large"
EVAL_SEED = 4_242
KINDS = ("gpt", "diffusion", "vqvae", "ncm")


@dataclass(frozen=True)
class Plan:
    """Network sizes, training recipe and evaluation sizes for one Colab run."""

    scale: str = "a100"
    vocab_size: int = 50_257
    length: int = 128
    levels: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    n_layer: int = 12
    d_model: int = 768
    n_head: int = 12
    vq_encoder_layers: int = 1
    vq_decoder_layers: int = 2
    code_dim: int = 64
    codebook_size: int = 4096
    gen_layers: int = 10
    steps: int = 5000
    batch_size: int = 128
    learning_rate: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 250
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    checkpoint_interval: int = 250
    log_interval: int = 100
    train_tokens: int = 100_000_000
    samples: int = 512
    shown: int = 8
    sample_batch: int = 128
    judge_batch: int = 64
    diffusion_steps: tuple[int, ...] = (16, 32, 64, 128)
    seed: int = 0


T4 = Plan(scale="t4", steps=3000, batch_size=32, learning_rate=4e-4, warmup_steps=150,
          train_tokens=30_000_000, sample_batch=64, judge_batch=32)  # fmt: skip
SCALES: dict[str, Plan] = {"a100": Plan(), "t4": T4}


@dataclass
class Corpus:
    train: Tensor  # one long int32 stream, stories separated by end-of-text
    val: Tensor
    decode: Callable[[list[int]], str]


class ExactCodebook(Codebook):
    """The shared codebook with distances and EMA sums kept in float32 under autocast."""

    def nearest(self, x: Tensor) -> Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return super().nearest(x.float())

    def update(self, vectors: Tensor, codes: Tensor, generator: torch.Generator) -> None:
        with torch.autocast(vectors.device.type, enabled=False):
            super().update(vectors.float(), codes, generator)


def model_config(plan: Plan, kind: str) -> ModelConfig:
    return ModelConfig(vocab_size=plan.vocab_size, block_size=plan.length, n_layer=plan.n_layer,
                       n_head=plan.n_head, d_model=plan.d_model, causal=kind == "gpt",
                       mask_token=kind != "gpt")  # fmt: skip


def vq_config(plan: Plan) -> VQConfig:
    return VQConfig(vocab_size=plan.vocab_size, length=plan.length, levels=plan.levels,
                    d_model=plan.d_model, n_head=plan.n_head,
                    encoder_layers=plan.vq_encoder_layers, decoder_layers=plan.vq_decoder_layers,
                    code_dim=plan.code_dim, codebook_size=plan.codebook_size)  # fmt: skip


def gen_config(plan: Plan) -> GenConfig:
    return GenConfig(levels=plan.levels, length=plan.length, code_dim=plan.code_dim,
                     codebook_size=plan.codebook_size, d_model=plan.d_model,
                     n_layer=plan.gen_layers, n_head=plan.n_head)  # fmt: skip


def build_network(plan: Plan, kind: str) -> nn.Module:
    if kind in ("gpt", "diffusion"):
        return Transformer(model_config(plan, kind))
    if kind == "vqvae":
        c = vq_config(plan)
        vq = VQVAE(c)
        vq.codebook = ExactCodebook(c.codebook_size, c.code_dim, c.ema_decay, c.dead_count)
        return vq
    return LevelGenerator(gen_config(plan))


def parameter_counts(plan: Plan) -> dict[str, int]:
    """Counted on the meta device, so nothing is allocated."""
    with torch.device("meta"):
        gpt, diffusion, vq, gen = (build_network(plan, k) for k in KINDS)
    assert isinstance(vq, VQVAE)
    decoder = vq.decoder_parameters()
    return {"gpt": count_parameters(gpt), "diffusion": count_parameters(diffusion),
            "vqvae_total": count_parameters(vq), "vqvae_decoder": decoder,
            "ncm_generator": count_parameters(gen),
            "ncm_generation_time": count_parameters(gen) + decoder}  # fmt: skip


def hardware_name(device_name: str) -> str:
    """`NVIDIA A100-SXM4-40GB` becomes `colab-a100`, `Tesla T4` becomes `colab-t4`."""
    words = [w for w in re.split(r"[^a-z0-9]+", device_name.lower()) if w]
    words = [w for w in words if w not in ("nvidia", "tesla", "geforce", "rtx")]
    return "colab-" + (words[0] if words else "gpu")


def amp_dtype() -> torch.dtype:
    """bf16 on Ampere and newer; fp16 (with a loss scaler) on a T4."""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def autocast(device: str) -> torch.autocast:
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype())
    return torch.autocast("cpu", enabled=False)


def lr_at(step: int, plan: Plan) -> float:
    """Linear warm-up, then cosine decay to `min_lr_ratio` of the peak (as locally)."""
    peak = plan.learning_rate
    if step < plan.warmup_steps:
        return peak * (step + 1) / plan.warmup_steps
    progress = min(1.0, (step - plan.warmup_steps) / max(1, plan.steps - plan.warmup_steps))
    floor = peak * plan.min_lr_ratio
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(network: nn.Module, plan: Plan) -> torch.optim.AdamW:
    decay = [p for p in network.parameters() if p.dim() >= 2]
    rest = [p for p in network.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": plan.weight_decay},
              {"params": rest, "weight_decay": 0.0}]  # fmt: skip
    return torch.optim.AdamW(groups, lr=plan.learning_rate, betas=(0.9, 0.95))


def sample_windows(stream: Tensor, batch: int, length: int, generator: torch.Generator) -> Tensor:
    starts = torch.randint(0, stream.numel() - length + 1, (batch,), generator=generator)
    return stream[starts[:, None] + torch.arange(length)[None, :]].long()


def held_out(stream: Tensor, count: int, length: int, seed: int) -> Tensor:
    """Non-overlapping validation windows in a seeded order: the data reference row."""
    slots = torch.arange(0, stream.numel() - length + 1, length)
    if slots.numel() < count:
        raise ValueError(f"only {slots.numel()} held-out windows fit, {count} requested")
    order = torch.randperm(slots.numel(), generator=torch.Generator().manual_seed(seed))
    starts = slots[order[:count]].sort().values
    return stream[starts[:, None] + torch.arange(length)[None, :]].long()


def network_loss(kind: str, network: nn.Module, window: Tensor, noise: torch.Generator,
                 vq: VQVAE | None) -> Tensor:  # fmt: skip
    """The local training loss of each network on windows `[B, L + 1]`."""
    if kind in ("gpt", "diffusion"):
        assert isinstance(network, Transformer)
        return ar_loss(network, window) if kind == "gpt" else diffusion_loss(network, window, noise)
    if kind == "vqvae":
        assert isinstance(network, VQVAE)
        return network.loss(window[:, :-1], noise)[0]
    assert isinstance(network, LevelGenerator)
    assert vq is not None
    return network.loss(vq, window[:, :-1], noise)[0]


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(payload, partial)
    partial.replace(path)


def train_network(kind: str, plan: Plan, corpus: Corpus, runs: Path, device: str,
                  vq: VQVAE | None = None) -> tuple[nn.Module, dict[str, Any]]:  # fmt: skip
    """Train or resume one network from its last checkpoint; a finished one is only loaded."""
    final, checkpoint = runs / kind / "model.pt", runs / kind / "checkpoint.pt"
    torch.manual_seed(plan.seed)
    network = build_network(plan, kind).to(device)
    if final.exists():
        payload = torch.load(final, map_location=device, weights_only=True)
        network.load_state_dict(payload["state"])
        logger.info("%s already trained; loaded", kind)
        return network.eval(), payload["summary"]
    network.train()
    optimizer = make_optimizer(network, plan)
    fp16 = device.startswith("cuda") and amp_dtype() == torch.float16
    scaler = torch.amp.GradScaler("cuda" if fp16 else "cpu", enabled=fp16)
    # The same seeds for every network, so all four see the same windows in order.
    batches = torch.Generator().manual_seed(plan.seed)
    noise = torch.Generator().manual_seed(plan.seed + 7_919)
    step, seconds, history = 0, 0.0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        network.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        batches.set_state(state["batches"].cpu())
        noise.set_state(state["noise"].cpu())
        step, seconds, history = state["step"], state["seconds"], state["history"]
        logger.info("%s resumed at step %d", kind, step)
    started, recent = time.time(), []
    while step < plan.steps:
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, plan)
        window = sample_windows(corpus.train, plan.batch_size, plan.length + 1, batches)
        with autocast(device):
            value = network_loss(kind, network, window.to(device), noise, vq)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(value).backward()  # type: ignore[no-untyped-call]
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(network.parameters(), plan.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        recent.append(float(value.detach()))
        if step % plan.log_interval == 0 or step == plan.steps:
            history.append({"step": step, "loss": sum(recent) / len(recent)})
            recent = []
            logger.info("%s step %d/%d loss %.4f", kind, step, plan.steps, history[-1]["loss"])
        if step % plan.checkpoint_interval == 0 or step == plan.steps:
            _save(checkpoint, {"network": network.state_dict(), "step": step,
                               "optimizer": optimizer.state_dict(), "history": history,
                               "scaler": scaler.state_dict(), "batches": batches.get_state(),
                               "noise": noise.get_state(),
                               "seconds": seconds + time.time() - started})  # fmt: skip
    summary = {"steps": step, "batch_size": plan.batch_size, "loss_log": history,
               "parameters": count_parameters(network),
               "seconds": round(seconds + time.time() - started, 1)}  # fmt: skip
    _save(final, {"state": network.state_dict(), "summary": summary})
    checkpoint.unlink(missing_ok=True)
    return network.eval(), summary


def configurations(plan: Plan) -> list[tuple[str, str]]:
    top = len(plan.levels)
    return [("data", "held-out"), ("gpt", "t1.0"), ("gpt", "t0.8"),
            *[("diffusion", f"random-{s}") for s in plan.diffusion_steps],
            *[("ncm", f"levels-{k}") for k in range(1, top + 1)],
            ("ncm", f"levels-{top}-t0.8")]  # fmt: skip


@torch.no_grad()
def diffusion_sample(model: Transformer, count: int, length: int, steps: int, temperature: float,
                     generator: torch.Generator) -> tuple[Tensor, int]:  # fmt: skip
    """`ncm.sampling.diffusion_fill` with random order, drawing only the revealed tokens.

    Every row starts fully masked, so all rows reveal the same number of tokens
    per pass. `diffusion_fill` throws away its draws at positions that stay
    masked; skipping them gives the same distribution and keeps a 50,257-way
    softmax over every position off the CPU.
    """
    device = model.tok_emb.weight.device
    mask_id = model.config.mask_id
    tokens = torch.full((count, length), mask_id, dtype=torch.long, device=device)
    passes = 0
    for quota in reveal_counts(length, steps):
        logits = model(tokens)
        passes += 1
        score = torch.rand(count, length, generator=generator, device=device)
        chosen = score.masked_fill(tokens != mask_id, -1.0).topk(quota, dim=1).indices
        picked = logits.gather(1, chosen[..., None].expand(-1, -1, logits.shape[-1]))
        probs = torch.softmax(picked.float() / temperature, dim=-1)
        draws = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=generator)
        tokens.scatter_(1, chosen, draws.view(count, quota))
    return tokens, passes


@torch.no_grad()
def generate(model: str, setting: str, nets: dict[str, nn.Module], corpus: Corpus, plan: Plan,
             device: str, salt: int) -> tuple[Tensor, list[int]]:  # fmt: skip
    """Samples `[N, L]` for one configuration and the network passes each cost."""
    if model == "data":
        return held_out(corpus.val, plan.samples, plan.length, EVAL_SEED), [0] * plan.samples
    cpu = torch.Generator().manual_seed(EVAL_SEED + salt)
    on_device = torch.Generator(device=device).manual_seed(EVAL_SEED + salt)
    chunks: list[Tensor] = []
    passes: list[int] = []
    for start in range(0, plan.samples, plan.sample_batch):
        n = min(plan.sample_batch, plan.samples - start)
        with autocast(device):
            if model == "gpt":
                gpt = nets["gpt"]
                assert isinstance(gpt, Transformer)
                # One random training token as context, dropped afterwards (as locally).
                first = sample_windows(corpus.train, n, 1, cpu).to(device)
                out, trace = gpt_generate(gpt, first, plan.length, float(setting[1:]), cpu)
                cost = trace.passes
            elif model == "diffusion":
                diff = nets["diffusion"]
                assert isinstance(diff, Transformer)
                steps = int(setting.split("-")[1])
                out, cost = diffusion_sample(diff, n, plan.length, steps, 1.0, on_device)
            else:
                vq, gen = nets["vqvae"], nets["ncm"]
                assert isinstance(vq, VQVAE)
                assert isinstance(gen, LevelGenerator)
                parts = setting.split("-")
                temperature = float(parts[2][1:]) if len(parts) > 2 else 1.0
                sample = ncm_generate(vq, gen, n, temperature, cpu, levels=int(parts[1]))
                out, cost = sample.tokens, sample.passes
        chunks.append(out.cpu())
        passes += [cost] * n
    return torch.cat(chunks), passes


@torch.no_grad()
def judge_nll(judge: JudgeFn, samples: Tensor, batch: int, device: str) -> list[float]:
    """Mean NLL in nats of tokens 2..L of each sample given the ones before it."""
    out: list[float] = []
    for chunk in torch.split(samples, batch):
        chunk = chunk.to(device)
        with autocast(device):
            logits = judge(chunk[:, :-1])
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                              chunk[:, 1:].reshape(-1), reduction="none")  # fmt: skip
        out += nll.view(chunk.shape[0], -1).mean(dim=1).cpu().tolist()
    return out


def entropy(tokens: list[int]) -> float:
    """Entropy in nats of the token frequencies inside one sample (as `ncm.evaluate`)."""
    counts = Counter(tokens)
    total = len(tokens)
    return -sum(c / total * math.log(c / total) for c in counts.values())


def finished_configs(path: Path, samples: int) -> set[tuple[str, str]]:
    """Configurations with all their rows on disk; partial ones are dropped from the file."""
    if not path.exists():
        return set()
    rows, broken = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            broken = True
    counts = Counter((r["model"], r["setting"]) for r in rows)
    done = {key for key, n in counts.items() if n == samples}
    kept = [r for r in rows if (r["model"], r["setting"]) in done]
    if broken or len(kept) != len(rows):
        partial = path.with_suffix(".partial")
        partial.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        partial.replace(path)
    return done


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in rows))
        handle.flush()
        os.fsync(handle.fileno())


def text_rows(model: str, setting: str, samples: Tensor, passes: list[int],
              judged: list[float], plan: Plan, corpus: Corpus, hardware: str,
              judge: str) -> list[dict[str, Any]]:  # fmt: skip
    """One row per sample, with the keys of the local text rows."""
    rows = []
    for index, (tokens, nll, nfe) in enumerate(zip(samples.tolist(), judged, passes, strict=True)):
        row: dict[str, Any] = {"task": "text", "model": model, "setting": setting,
                               "seed": plan.seed, "hardware": hardware, "index": index,
                               "nfe": nfe, "tokens": tokens, "judge_nll": nll,
                               "trigram_nll": None, "rep4": repetition(tokens, 4),
                               "entropy": entropy(tokens), "judge": judge}  # fmt: skip
        if index < plan.shown:
            row["text"] = corpus.decode(tokens)
        rows.append(row)
    return rows


def run(plan: Plan, corpus: Corpus, load_judge: Callable[[], JudgeFn], runs: Path, out: Path,
        meta: Path, device: str, hardware: str,
        judge_name: str = JUDGE) -> dict[str, Any]:  # fmt: skip
    """Train the four networks (or load them), then evaluate every pending configuration."""
    params = parameter_counts(plan)
    logger.info("parameters: %s", json.dumps(params))
    nets: dict[str, nn.Module] = {}
    summaries: dict[str, Any] = {}
    for kind in KINDS:
        vq = nets.get("vqvae")
        assert vq is None or isinstance(vq, VQVAE)
        nets[kind], summaries[kind] = train_network(kind, plan, corpus, runs, device, vq)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    done = finished_configs(out, plan.samples)
    judge: JudgeFn | None = None
    for salt, (model, setting) in enumerate(configurations(plan)):
        if (model, setting) in done:
            continue
        judge = judge or load_judge()
        samples, passes = generate(model, setting, nets, corpus, plan, device, salt)
        judged = judge_nll(judge, samples, plan.judge_batch, device)
        rows = text_rows(model, setting, samples, passes, judged, plan, corpus, hardware,
                         judge_name)  # fmt: skip
        append_rows(out, rows)
        logger.info("%s/%s: judge NLL %.3f over %d samples, %d passes each", model, setting,
                    sum(judged) / len(judged), len(judged), passes[0])  # fmt: skip
    payload = {"plan": asdict(plan), "parameters": params, "training": summaries,
               "hardware": hardware, "judge": judge_name, "rows": out.name,
               "torch": torch.__version__}  # fmt: skip
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------- Colab only


def load_tinystories(plan: Plan, runs: Path) -> Corpus:
    """TinyStories (Eldan and Li 2023) under the GPT-2 BPE, cached as int32 streams."""
    # Imported by name so that type checks and tests work where these are not installed.
    tiktoken = importlib.import_module("tiktoken")
    load_dataset = importlib.import_module("datasets").load_dataset
    encoding = tiktoken.get_encoding("gpt2")
    cache = runs / "tokens.pt"

    def encode(split: str, limit: int | None) -> Tensor:
        parts: list[Tensor] = []
        total = 0
        stream = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
        for batch in stream.iter(batch_size=10_000):
            rows = encoding.encode_ordinary_batch(batch["text"])
            ids = [t for row in rows for t in (*row, encoding.eot_token)]
            parts.append(torch.tensor(ids, dtype=torch.int32))
            total += len(ids)
            logger.info("tokenized %s: %d tokens", split, total)
            if limit is not None and total >= limit:
                break
        return torch.cat(parts)

    payload = torch.load(cache, weights_only=True) if cache.exists() else None
    if payload is None or payload["train_tokens"] != plan.train_tokens:
        payload = {"train": encode("train", plan.train_tokens), "val": encode("validation", None),
                   "train_tokens": plan.train_tokens}  # fmt: skip
        _save(cache, payload)
    return Corpus(payload["train"], payload["val"], lambda ids: str(encoding.decode(ids)))


def load_hf_judge(name: str, device: str) -> JudgeFn:
    """A Hugging Face causal LM that shares the GPT-2 tokenizer, scoring ids directly."""
    causal_lm = importlib.import_module("transformers").AutoModelForCausalLM
    model = causal_lm.from_pretrained(name, torch_dtype=amp_dtype()).to(device).eval()

    def score(ids: Tensor) -> Tensor:
        logits: Tensor = model(input_ids=ids).logits
        return logits

    return score


def colab_main(scale: str = "a100", runs: str = "/content/ncm_runs",
               out: str = "/content/ncm_colab_rows.jsonl",
               meta: str = "/content/ncm_colab_meta.json",
               steps: int | None = None) -> dict[str, Any]:  # fmt: skip
    """The notebook's entry point; needs a CUDA runtime."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU: choose Runtime > Change runtime type > GPU")
    plan = SCALES[scale] if steps is None else replace(SCALES[scale], steps=steps)
    runs_path = Path(runs)
    corpus = load_tinystories(plan, runs_path)
    hardware = hardware_name(torch.cuda.get_device_name(0))
    logger.info("plan %s on %s", json.dumps(asdict(plan)), hardware)
    return run(plan, corpus, lambda: load_hf_judge(JUDGE, "cuda"), runs_path, Path(out),
               Path(meta), "cuda", hardware)  # fmt: skip
