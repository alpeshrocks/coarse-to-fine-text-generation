"""Command line: freeze the test data, train, evaluate, report and replay the demo.

Exit code 3 from `work` or `train` means "stopped at the time limit; run the same
command again to resume". Every long job is split this way so that it fits the
machine's shared job queue.
"""

import argparse
import logging
import sys
from pathlib import Path

INCOMPLETE = 3


def _freeze(args: argparse.Namespace) -> int:
    from ncm.evaluate import freeze

    for path in freeze(Path(args.results)):
        print(f"wrote {path}")
    return 0


def _train(args: argparse.Namespace) -> int:
    from ncm.work import Item, run_item

    item = Item("train", args.task, args.seed, args.kind)
    seconds = args.max_seconds if args.max_seconds is not None else float("inf")
    done = run_item(item, Path(args.runs), Path(args.results), args.device, seconds)
    print(f"{args.task} {args.kind} seed {args.seed}: {'finished' if done else 'paused'}")
    return 0 if done else INCOMPLETE


def _work(args: argparse.Namespace) -> int:
    from ncm.work import work

    done = work(Path(args.runs), Path(args.results), args.device, args.budget)
    print("all work finished" if done else "paused; run again to continue")
    return 0 if done else INCOMPLETE


def _report(args: argparse.Namespace) -> int:
    from ncm.report import build_report

    for path in build_report(Path(args.results), Path(args.readme)):
        print(f"wrote {path}")
    return 0


def _demo(args: argparse.Namespace) -> int:
    from ncm.demo import run_demo

    print(run_demo(Path(args.results), Path(args.docs), write=not args.no_write), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ncm", description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--results", default="results")
    sub = parser.add_subparsers(dest="command", required=True)

    freeze = sub.add_parser("freeze", help="write the frozen test windows and boards")
    freeze.set_defaults(func=_freeze)

    train = sub.add_parser("train", help="train or resume one network")
    train.add_argument("--task", choices=("text", "sudoku"), required=True)
    train.add_argument(
        "--kind", choices=("gpt", "diffusion", "vqvae", "ncm", "ncm-clean"), required=True
    )
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--device", default="mps")
    train.add_argument("--max-seconds", type=float, default=None)
    train.set_defaults(func=_train)

    work = sub.add_parser("work", help="do pending training and evaluation within a budget")
    work.add_argument("--device", default="mps")
    work.add_argument("--budget", type=float, default=390.0, help="seconds")
    work.set_defaults(func=_work)

    report = sub.add_parser("report", help="aggregate raw rows into tables")
    report.add_argument("--readme", default="README.md")
    report.set_defaults(func=_report)

    demo = sub.add_parser("demo", help="replay saved samples as text")
    demo.add_argument("--docs", default="docs")
    demo.add_argument("--no-write", action="store_true")
    demo.set_defaults(func=_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
