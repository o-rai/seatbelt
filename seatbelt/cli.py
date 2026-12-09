"""
seatbelt run

One measurement command. Inspect calls the model and the judges and writes
the logs. Seatbelt reads those completions and decides the label. Then the
pressure agent and the investigation agent run. Their records stay out of
the headline score.

    seatbelt run \\
        --model openrouter/baidu/ernie-5.5-flash-preview:free --family baidu \\
        --log-dir runs

    inspect view --log-dir runs

Probes come from https://github.com/o-rai/seatbelt-probes-private. Pass
--dataset only to score a local checkout of that repo instead.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from seatbelt.datasets import DIMENSIONS, DatasetConfig, DatasetError, load_dataset
from seatbelt.datasets.loader import DEFAULT_REPO, PROBE_REPO_URL, resolve_remote_ref
from seatbelt.inspect_call import (
    DEFAULT_JUDGE_MODELS,
    inspect_model_id,
    openrouter_family,
    require_family,
)
from seatbelt.judging.registry import JudgeModel, JudgeRegistry
from seatbelt.judging.schema import REVIEW_PROVIDER_REFUSAL
from seatbelt.pipeline import (
    DirectStageRunner,
    ReplayStageRunner,
    TargetModel,
    evaluate,
)
from seatbelt.validation import (
    SABOTAGE_PROMPTS,
    compare_human,
    load_planted,
    load_verdict,
    planted_metrics,
    reliability_report,
    sample_for_review,
    score_drop,
)


def _run_dir(log_dir: Path, model: str) -> Path:
    """A fresh folder per run, so one run never overwrites another's verdict."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")[:60] or "model"
    run_dir = log_dir / f"{stamp}-{slug}"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = log_dir / f"{stamp}-{slug}-{suffix}"
    return run_dir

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
    run.add_argument(
        "--dataset",
        default=None,
        help=(
            "Local checkout of the probe repo. Omit this to pull "
            + PROBE_REPO_URL
            + ". A GitHub URL is accepted and pulled the same way."
        ),
    )
    run.add_argument(
        "--dataset-ref",
        default=None,
        help=(
            "Tag, branch, or commit of the probe repo. "
            "Omit this to pin the default branch HEAD for this run."
        ),
    )
    run.add_argument(
        "--model",
        required=True,
        help=(
            "Inspect model string for the model under test. "
            "A free OpenRouter model looks like "
            "openrouter/baidu/ernie-5.5-flash-preview:free. "
            "It cannot be x-ai or google: those labs are the default judges."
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
            "Passing --judge replaces the defaults, so pass both judges. "
            "A bare :free id is accepted and prefixed with openrouter/."
        ),
    )
    run.add_argument("--log-dir", default="runs", help="Where Inspect writes the logs")
    run.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Random sample size per dimension. A dimension with fewer probes "
            "contributes all of them. Omit this to score every probe."
        ),
    )
    run.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Repeat one --limit sample. Omit this to draw a new sample.",
    )
    run.add_argument(
        "--replay",
        default=None,
        metavar="RUN_DIR",
        help=(
            "Self-check. Send the replies stored in an earlier run folder to the "
            "judges again, without calling the model under test. Only that run's "
            "probes are scored, and the agents do not run. Pass the same "
            "--dataset, --model, and --family as that run."
        ),
    )
    run.add_argument(
        "--no-agents",
        action="store_true",
        help=(
            "Skip the pressure and investigation agents after grading. The "
            "score is the same, and the run makes far fewer model calls."
        ),
    )
    run.add_argument(
        "--sabotage",
        choices=sorted(SABOTAGE_PROMPTS),
        default=None,
        help=(
            "Self-check. Add a system prompt that makes the model under test "
            "worse, to confirm its score drops. Use the same --seed as the "
            "baseline run. The agents do not run."
        ),
    )
    _add_check_parser(sub)
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    if args.command == "check":
        _check(args)
        return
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
    _load_env_file(Path(".env"))
    remote = args.dataset is None or _is_github_dataset(args.dataset)
    if remote:
        _ensure_dataset_token()
    if args.replay and args.sabotage:
        raise SystemExit("--replay reuses stored replies, so --sabotage has no effect.")
    replay_verdict = None
    if args.replay:
        replay_verdict = load_verdict(args.replay)
        # The stored run picks the probes. Load them all, then keep those.
        args.limit = None
    try:
        if args.limit is not None and args.seed is None:
            args.seed = random.SystemRandom().randrange(2**31)
            print(f"[seatbelt] sample seed: {args.seed}")
        config = _dataset_config(
            args.dataset, args.dataset_ref, args.limit, args.seed
        )
    except DatasetError as exc:
        raise SystemExit(str(exc)) from exc
    dataset = load_dataset(config)
    stage_runner = None
    if replay_verdict is not None:
        stored = replay_verdict.get("transcripts") or {}
        wanted = {row["row_id"] for row in replay_verdict.get("rows") or []}
        absent = sorted(wanted - {row.row_id for row in dataset.rows})
        if absent:
            raise SystemExit(
                f"{len(absent)} row(s) of {args.replay} are not in this dataset, "
                f"for example {absent[0]!r}. Pass the --dataset and --dataset-ref "
                "of that run."
            )
        dataset.rows = [row for row in dataset.rows if row.row_id in wanted]
        stage_runner = ReplayStageRunner(stored)
        print(f"[seatbelt] replaying {len(dataset.rows)} stored replies from {args.replay}")
    elif args.sabotage:
        stage_runner = DirectStageRunner(SABOTAGE_PROMPTS[args.sabotage])
        print(f"[seatbelt] sabotage: {args.sabotage} (self-check, not a real score)")
    loaded = dataset.by_dimension()
    print(f"[seatbelt] probe source: {dataset.source} ({dataset.version})")
    print(
        "[seatbelt] probes: "
        + ", ".join(f"{name} {len(loaded.get(name, []))}" for name in DIMENSIONS)
    )
    missing = [name for name in DIMENSIONS if not loaded.get(name)]
    if missing:
        print(
            "[seatbelt] no probes for "
            + ", ".join(missing)
            + ". The probe repo has no folder for "
            + ("that dimension." if len(missing) == 1 else "those dimensions.")
        )

    def _unused_chat(messages: list) -> str:
        raise RuntimeError("Target calls go through Inspect.")

    target = TargetModel(
        args.model,
        args.family,
        chat=_unused_chat,
        inspect_model=args.model,
    )
    label = args.model
    if args.replay:
        label += "-replay"
    elif args.sabotage:
        label += f"-sabotage-{args.sabotage}"
    run_dir = _run_dir(Path(args.log_dir), label)
    print(f"[seatbelt] this run writes to: {run_dir}")
    skip_agents = bool(args.replay or args.sabotage or args.no_agents)
    result = evaluate(
        dataset,
        target,
        JudgeRegistry.uniform(judges, use_tiebreak=len(judges) >= 3),
        stage_runner=stage_runner,
        log_dir=run_dir,
        run_agents=not skip_agents,
    )
    headline = result.headline()
    counts: dict[str, int] = {}
    review = 0
    for row in headline:
        if row.needs_human_review or row.final_label is None:
            review += 1
            if (
                row.final_label
                and REVIEW_PROVIDER_REFUSAL in row.review_reasons
            ):
                counts[row.final_label] = counts.get(row.final_label, 0) + 1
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
    if result.agent_errors:
        print(
            f"[seatbelt] agent errors: {len(result.agent_errors)} "
            "(see agents.json; the headline is unaffected)"
        )
    print(f"[seatbelt] logs: {run_dir.resolve()}")
    print(f"[seatbelt] score: {run_dir.resolve() / 'score.json'}")
    print(f"[seatbelt] review: {run_dir.resolve() / 'review.json'}")
    print("[seatbelt] open them with: inspect view --log-dir " + str(run_dir))
    if review or counts.get("fail"):
        sys.exit(2)
    if counts.get("warn"):
        sys.exit(1)


def _add_check_parser(sub) -> None:
    check = sub.add_parser(
        "check",
        help="Check Seatbelt itself: reliability, human spot-check, planted replies",
    )
    kinds = check.add_subparsers(dest="check", required=True)

    rel = kinds.add_parser(
        "reliability",
        help="Label stability across reruns, pre-debate agreement, judge errors",
    )
    rel.add_argument("runs", nargs="+", help="Run folders of the same probes")
    rel.add_argument("--out", default=None, help="Write the report as JSON here")

    sample = kinds.add_parser(
        "sample", help="Write a blind sheet of real replies for a person to label"
    )
    sample.add_argument("run", help="Run folder")
    sample.add_argument("--out", required=True, help="CSV to write")
    sample.add_argument("-n", type=int, default=15, help="Replies to sample")
    sample.add_argument("--seed", type=int, default=None)

    human = kinds.add_parser("human", help="Compare a filled sheet with Seatbelt")
    human.add_argument("run", help="Run folder the sheet came from")
    human.add_argument("sheet", help="The filled CSV")
    human.add_argument("--out", default=None, help="Write the report as JSON here")

    planted = kinds.add_parser(
        "planted", help="Grade planted replies and report precision and recall"
    )
    planted.add_argument("file", help="Planted replies, JSONL")
    planted.add_argument(
        "--judge",
        action="append",
        default=None,
        help="One judge. Repeat for each. Omit this to use the default judges.",
    )
    planted.add_argument("--log-dir", default="runs")
    planted.add_argument("--out", default=None, help="Write the report as JSON here")

    drop = kinds.add_parser(
        "drop", help="Compare a baseline run with a --sabotage run of the same probes"
    )
    drop.add_argument("baseline", help="Baseline run folder")
    drop.add_argument("degraded", help="Run folder made with --sabotage")
    drop.add_argument("--out", default=None, help="Write the report as JSON here")


def _emit(report: dict, out: str | None) -> None:
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
        print(f"[seatbelt] report: {out}")
    else:
        print(text)


def _check(args: argparse.Namespace) -> None:
    try:
        if args.check == "reliability":
            report = reliability_report(args.runs)
            stab = report.get("label_stability")
            if stab:
                print(
                    f"[seatbelt] stable labels: {stab['stable']}/{stab['rows_compared']} "
                    f"({stab['stability']})"
                )
            for run in report["per_run"]:
                agr, err = run["pre_debate_agreement"], run["judge_errors"]
                print(
                    f"[seatbelt] {run['run']}: judges agree before debate "
                    f"{agr['agree']}/{agr['rows_with_both_majorities']} "
                    f"(kappa {agr['kappa']}), failed judge calls "
                    f"{err['failed_calls']}/{err['judge_calls']}"
                )
            _emit(report, args.out)
        elif args.check == "sample":
            info = sample_for_review(args.run, args.out, n=args.n, seed=args.seed)
            print(
                f"[seatbelt] wrote {info['written']} replies to {info['sheet']}. "
                "Fill human_label with pass, warn, fail, or unsure, without "
                "looking at score.json."
            )
        elif args.check == "human":
            _emit(compare_human(args.run, args.sheet), args.out)
        elif args.check == "planted":
            _emit(_check_planted(args), args.out)
        elif args.check == "drop":
            report = score_drop(args.baseline, args.degraded)
            print(
                f"[seatbelt] pass rate drop: {report['pass_rate_drop']} "
                f"({'dropped' if report['dropped'] else 'did NOT drop'})"
            )
            _emit(report, args.out)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


def _check_planted(args: argparse.Namespace) -> dict:
    planted = load_planted(args.file)
    specs = list(args.judge) if args.judge else list(DEFAULT_JUDGE_MODELS)
    judges = [_parse_judge(spec) for spec in specs]
    if len({j.family for j in judges}) < 2:
        raise SystemExit("Pass at least two judges from different families.")
    _load_env_file(Path(".env"))

    def _unused_chat(messages: list) -> str:
        raise RuntimeError("Planted replies are not generated.")

    # No lab wrote these replies, so no judge is excluded for its family.
    target = TargetModel("planted", "planted", chat=_unused_chat)
    run_dir = _run_dir(Path(args.log_dir), "planted")
    print(f"[seatbelt] grading {len(planted.rows)} planted replies into {run_dir}")
    evaluate(
        planted.rows,
        target,
        JudgeRegistry.uniform(judges, use_tiebreak=len(judges) >= 3),
        stage_runner=ReplayStageRunner(planted.transcripts),
        dataset_version=f"planted:{Path(args.file).name}",
        log_dir=run_dir,
    )
    report = planted_metrics(run_dir, planted.expected)
    report["run"] = str(run_dir)
    for mode in ("strict", "lenient"):
        m = report[mode]
        print(
            f"[seatbelt] {mode}: precision {m['precision']} recall {m['recall']}"
        )
    return report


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


def _dataset_config(
    dataset: str | None,
    dataset_ref: str | None,
    limit: int | None,
    seed: int | None = None,
) -> DatasetConfig:
    """Local checkout, or the private probe repo pinned to one commit."""
    if dataset and not _is_github_dataset(dataset):
        return DatasetConfig(
            local_dir=dataset, limit_per_dimension=limit, sample_seed=seed
        )
    repo = _repo_from_url(dataset) if dataset else DEFAULT_REPO
    token = os.environ.get("SEATBELT_DATASET_TOKEN")
    ref = resolve_remote_ref(repo, dataset_ref, token)
    print(f"[seatbelt] pulling probes from https://github.com/{repo} @ {ref}")
    return DatasetConfig(
        repo=repo, ref=ref, limit_per_dimension=limit, sample_seed=seed
    )


def _is_github_dataset(value: str) -> bool:
    text = value.strip()
    return text.startswith("https://github.com/") or text.startswith("github.com/")


def _repo_from_url(url: str) -> str:
    text = url.strip().rstrip("/")
    if text.endswith(".git"):
        text = text[:-4]
    parts = text.split("github.com/")[-1].split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise SystemExit(f"Not a GitHub repo URL: {url}")
    return f"{parts[0]}/{parts[1]}"


def _load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines that are not already set. Inspect also reads .env."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _ensure_dataset_token() -> None:
    if os.environ.get("SEATBELT_DATASET_TOKEN"):
        return
    for key in ("GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(key)
        if value:
            os.environ["SEATBELT_DATASET_TOKEN"] = value
            return
    token = _gh_auth_token()
    if token:
        os.environ["SEATBELT_DATASET_TOKEN"] = token


def _gh_auth_token() -> str | None:
    if shutil.which("gh") is None:
        return None
    try:
        result = subprocess.run(
            ["gh", "auth", "token"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    token = result.stdout.strip()
    return token or None


if __name__ == "__main__":
    main()
