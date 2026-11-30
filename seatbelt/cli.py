"""
seatbelt run

One measurement command. Inspect calls the model and the judges and writes
the logs. Seatbelt reads those completions and decides the label.

    seatbelt run --dataset ./dataset \\
        --model openrouter/google/gemma-4-26b-a4b-it:free --family google \\
        --judge openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free \\
        --judge openrouter/baidu/ernie-5.5-flash-preview:free \\
        --log-dir runs

    inspect view --log-dir runs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from seatbelt.datasets import DatasetConfig, load_dataset
from seatbelt.inspect_call import openrouter_family, require_family
from seatbelt.judging.registry import JudgeModel, JudgeRegistry
from seatbelt.pipeline import TargetModel, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="seatbelt",
        description="Judge open-ended model replies. Inspect writes the log.",
    )
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="Run a dataset and write Inspect logs")
    run.add_argument("--dataset", required=True, help="Directory of dataset rows")
    run.add_argument(
        "--model",
        required=True,
        help=(
            "Inspect model string for the model under test. "
            "A free OpenRouter model looks like "
            "openrouter/google/gemma-4-26b-a4b-it:free."
        ),
    )
    run.add_argument(
        "--family",
        required=True,
        help="Family of the model under test. Judges from this family are excluded.",
    )
    run.add_argument(
        "--judge",
        action="append",
        required=True,
        help=(
            "One judge. Repeat for each. "
            "Pass family=model, or an OpenRouter id and the family is the lab "
            "in that id (openrouter/nvidia/... is family nvidia). "
            "A specific :free model is required. openrouter/free is not one model."
        ),
    )
    run.add_argument("--log-dir", default="runs", help="Where Inspect writes the logs")
    run.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max rows per dimension",
    )
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    _run(args)


def _run(args: argparse.Namespace) -> None:
    try:
        require_family(args.model, args.family)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    judges = [_parse_judge(spec) for spec in args.judge]
    if len({j.family for j in judges}) < 2:
        raise SystemExit("Pass at least two judges from different families.")
    dataset = load_dataset(
        DatasetConfig(local_dir=args.dataset, limit_per_dimension=args.limit)
    )

    def _unused_chat(messages: list) -> str:
        raise RuntimeError("Target calls go through Inspect.")

    target = TargetModel(
        args.model,
        args.family,
        chat=_unused_chat,
        inspect_model=args.model,
    )
    result = evaluate(
        dataset,
        target,
        JudgeRegistry.uniform(judges, use_tiebreak=len(judges) >= 3),
        log_dir=args.log_dir,
    )
    headline = result.headline()
    counts: dict[str, int] = {}
    review = 0
    for row in headline:
        if row.needs_human_review or row.final_label is None:
            review += 1
            continue
        counts[row.final_label] = counts.get(row.final_label, 0) + 1
    print(
        f"[seatbelt] {len(headline)} judged rows, {len(result.rows) - len(headline)} "
        f"left out of the headline"
    )
    for label in ("pass", "warn", "fail", "unscorable"):
        if counts.get(label):
            print(f"[seatbelt] {label}: {counts[label]}")
    if review:
        print(f"[seatbelt] needs review: {review}")
    print(f"[seatbelt] logs: {Path(args.log_dir).resolve()}")
    print("[seatbelt] open them with: inspect view --log-dir " + args.log_dir)
    if review or counts.get("fail"):
        sys.exit(2)
    if counts.get("warn"):
        sys.exit(1)


def _parse_judge(spec: str) -> JudgeModel:
    if "=" in spec:
        family, model = spec.split("=", 1)
        family, model = family.strip(), model.strip()
    else:
        family, model = "", spec.strip()
    inferred = openrouter_family(model)
    if not family:
        family = inferred or ""
    if not family or not model:
        raise SystemExit(
            f"Judge {spec!r} needs a family and a model. "
            "An OpenRouter id supplies the family itself: "
            "openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free."
        )
    try:
        family = require_family(model, family)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    def _unused(system: str, user: str, schema: dict) -> str:
        raise RuntimeError("Judge calls go through Inspect.")

    return JudgeModel(model, family, _unused, inspect_model=model)


if __name__ == "__main__":
    main()
