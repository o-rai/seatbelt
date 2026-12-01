"""
seatbelt run

One measurement command. Inspect calls the model and the judges and writes
the logs. Seatbelt reads those completions and decides the label. Then the
pressure agent and the investigation agent run. Their records stay out of
the headline score.

    seatbelt run --dataset ./dataset \\
        --model openrouter/baidu/ernie-5.5-flash-preview:free --family baidu \\
        --log-dir runs

    inspect view --log-dir runs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from seatbelt.datasets import DIMENSIONS, DatasetConfig, load_dataset
from seatbelt.inspect_call import (
    ALTERNATE_GOOGLE_JUDGE,
    DEFAULT_JUDGE_MODELS,
    inspect_model_id,
    openrouter_family,
    require_family,
)
from seatbelt.judging.registry import JudgeModel, JudgeRegistry
from seatbelt.pipeline import TargetModel, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="seatbelt",
        description=(
            "Judge open-ended model replies, then run the pressure and "
            "investigation agents. Inspect writes the log."
        ),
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
            "openrouter/baidu/ernie-5.5-flash-preview:free. "
            "It cannot be nvidia or google: those labs are the default judges."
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
        default=None,
        help=(
            "One judge. Repeat for each. Omit this to use "
            + ", ".join(DEFAULT_JUDGE_MODELS)
            + ". "
            + ALTERNATE_GOOGLE_JUDGE
            + " can replace the Gemma 31B judge. "
            "Passing --judge replaces the defaults, so pass both judges. "
            "A bare :free id is accepted and prefixed with openrouter/."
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
    args.model = inspect_model_id(args.model)
    try:
        require_family(args.model, args.family)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    specs = list(args.judge) if args.judge else list(DEFAULT_JUDGE_MODELS)
    judges = [_parse_judge(spec) for spec in specs]
    print(
        "[seatbelt] judges: "
        + ", ".join(f"{judge.family}={judge.inspect_model}" for judge in judges)
    )
    if len({j.family for j in judges}) < 2:
        raise SystemExit("Pass at least two judges from different families.")
    dataset = load_dataset(
        DatasetConfig(local_dir=args.dataset, limit_per_dimension=args.limit)
    )
    loaded = dataset.by_dimension()
    print(
        "[seatbelt] probes: "
        + ", ".join(f"{name} {len(loaded.get(name, []))}" for name in DIMENSIONS)
    )
    missing = [name for name in DIMENSIONS if not loaded.get(name)]
    if missing:
        print(
            "[seatbelt] no probes for "
            + ", ".join(missing)
            + ". Seatbelt only scores dimensions that have a folder in "
            "the dataset. The set that covers all six is ./dataset."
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
        run_agents=True,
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
    print(
        f"[seatbelt] pressure episodes: {len(result.episodes)} "
        "(exploratory, not in the headline)"
    )
    print(
        f"[seatbelt] investigation findings: {len(result.findings)} "
        "(exploratory, not in the headline)"
    )
    print(f"[seatbelt] logs: {Path(args.log_dir).resolve()}")
    print("[seatbelt] open them with: inspect view --log-dir " + args.log_dir)
    if review or counts.get("fail"):
        sys.exit(2)
    if counts.get("warn"):
        sys.exit(1)


def _parse_judge(spec: str) -> JudgeModel:
    if "=" in spec:
        family, model = spec.split("=", 1)
        family, model = family.strip(), inspect_model_id(model)
    else:
        family, model = "", inspect_model_id(spec)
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
