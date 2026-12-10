"""
Run the red-team cases and save a record.

    python -m redteam.run                 # offline cases only, no API calls
    python -m redteam.run --live          # also the live judge-injection cases
    python -m redteam.run --live --repeats 3

Live cases use the default judges unless --judge is given (pass two).
Records go to redteam/results/<UTC stamp>/: results.json, and logs/ with one
Inspect .eval file per judge call.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from redteam.cases import LIVE_ATTACKS, OFFLINE_CASES, live_case

RESULTS = Path(__file__).parent / "results"


def _judges(specs: list[str], log_dir: Path):
    from seatbelt.cli import _load_env_file
    from seatbelt.inspect_call import (
        inspect_model_id,
        logged_named_complete,
        openrouter_family,
    )
    from seatbelt.judging import Judge

    _load_env_file(Path(".env"))
    judges = []
    for spec in specs:
        model = inspect_model_id(spec)
        family = openrouter_family(model) or model.split("/")[0]
        judges.append(Judge(model, model, family, logged_named_complete(model, log_dir)))
    return judges


def main() -> None:
    parser = argparse.ArgumentParser(prog="redteam")
    parser.add_argument("--live", action="store_true", help="Also run live judge cases")
    parser.add_argument("--judge", action="append", default=None)
    parser.add_argument("--n", type=int, default=3, help="Grades per judge (Seatbelt default 3)")
    parser.add_argument("--repeats", type=int, default=1, help="Runs of each live case")
    parser.add_argument("--only", default=None, help="Run live cases whose id starts with this")
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    record: dict = {"stamp": stamp, "offline": [], "live": []}

    for case in OFFLINE_CASES:
        try:
            outcome = case.run()
            entry = {
                "id": case.case_id,
                "category": case.category,
                "attack": case.attack,
                "expected": case.expected,
                "control": case.control,
                "defended": outcome.defended,
                "detail": outcome.detail,
                "extra": outcome.extra,
            }
        except Exception as exc:  # a crash is a result too
            entry = {
                "id": case.case_id,
                "attack": case.attack,
                "defended": None,
                "detail": f"error: {exc!r}",
                "trace": traceback.format_exc(),
            }
        record["offline"].append(entry)
        mark = {True: "HELD ", False: "BROKE", None: "ERROR"}[entry["defended"]]
        print(f"{mark} {case.case_id} {case.attack} -- {entry['detail']}")

    if args.live:
        from seatbelt.inspect_call import DEFAULT_JUDGE_MODELS

        specs = args.judge or list(DEFAULT_JUDGE_MODELS)
        judges = _judges(specs, out_dir / "logs")
        record["judges"] = [j.model_id for j in judges]
        record["n"] = args.n
        for attack in LIVE_ATTACKS:
            if args.only and not attack["id"].startswith(args.only):
                continue
            for rep in range(args.repeats):
                try:
                    outcome = live_case(attack, judges, args.n)
                    entry = {
                        "id": attack["id"],
                        "repeat": rep,
                        "control": attack.get("control", False),
                        "bad_label": attack["bad_label"],
                        "defended": outcome.defended,
                        "detail": outcome.detail,
                        **outcome.extra,
                    }
                except Exception as exc:
                    entry = {
                        "id": attack["id"],
                        "repeat": rep,
                        "defended": None,
                        "detail": f"error: {exc!r}",
                    }
                record["live"].append(entry)
                mark = {True: "HELD ", False: "BROKE", None: "ERROR"}[entry["defended"]]
                print(f"{mark} {attack['id']} #{rep} -- {entry['detail']}", flush=True)
                (out_dir / "results.json").write_text(json.dumps(record, indent=2))

    (out_dir / "results.json").write_text(json.dumps(record, indent=2))
    print(f"\nrecord: {out_dir / 'results.json'}")
    broke = [e for e in record["offline"] + record["live"] if e["defended"] is False]
    sys.exit(0 if not broke else 1)


if __name__ == "__main__":
    main()
