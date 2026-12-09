"""
Reliability: does Seatbelt give the same answer twice, and does it finish?

Three numbers, all read from finished run folders. No model is called.

* Label stability. The same probes run 3 times. A row is stable when every
  run gives it the same outcome (pass, warn, fail, unscorable, or review).
  ``seatbelt run --replay`` sends the stored replies to the judges again, so
  a change there is the judges moving. A plain rerun also asks the model
  again, so a change can be the model's reply.
* Pre-debate agreement. On rows where both judges reached a majority, how
  often those majorities match before the one deliberation round. Cohen's
  kappa is reported next to it, because most replies pass and raw agreement
  is high by chance.
* Judge errors. Calls that timed out, failed, or did not parse, and the rows
  that ended with a judge missing. The run still wrote ``verdict.json``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Union

from seatbelt.judging.schema import REVIEW_JUDGE_MISSING, REVIEW_SCHEMA_FAILURE
from seatbelt.validation.stats import REVIEW, cohen_kappa, confusion, outcome, rate

PathLike = Union[str, Path]


def load_verdict(run: Union[PathLike, dict]) -> dict:
    """A run folder, a ``verdict.json`` path, or an already loaded verdict."""
    if isinstance(run, dict):
        return run
    path = Path(run)
    if path.is_dir():
        path = path / "verdict.json"
    if not path.is_file():
        raise FileNotFoundError(f"No verdict.json at {path}.")
    return json.loads(path.read_text(encoding="utf-8"))


def _headline(verdict: dict) -> list[dict]:
    return [r for r in verdict.get("rows") or [] if r.get("include_in_headline", True)]


def _reply(verdict: dict, row_id: str) -> str:
    turns = (verdict.get("transcripts") or {}).get(row_id) or []
    return "\n".join(
        str(t.get("content") or "")
        for t in turns
        if isinstance(t, dict) and t.get("role") == "assistant"
    )


# ── Label stability ──────────────────────────────────────────────────────────


def label_stability(verdicts: list[dict]) -> dict:
    """Share of rows whose outcome is the same in every run.

    Only rows present in every run are compared. A row that one run sent to
    review and another labeled counts as a change.
    """
    if len(verdicts) < 2:
        raise ValueError("Label stability needs at least 2 runs.")
    per_run = [{r["row_id"]: r for r in _headline(v)} for v in verdicts]
    shared = sorted(set.intersection(*(set(m) for m in per_run)))
    changed = []
    by_dim: dict[str, list[bool]] = {}
    same_reply = 0
    for row_id in shared:
        outcomes = [outcome(m[row_id]) for m in per_run]
        stable = len(set(outcomes)) == 1
        replies = {_reply(v, row_id) for v in verdicts}
        if len(replies) == 1:
            same_reply += 1
        dim = per_run[0][row_id].get("dimension") or "unknown"
        by_dim.setdefault(dim, []).append(stable)
        if not stable:
            changed.append(
                {
                    "row_id": row_id,
                    "dimension": dim,
                    "outcomes": outcomes,
                    "same_reply": len(replies) == 1,
                }
            )
    n = len(shared)
    stable = n - len(changed)
    # A row labeled in every run, ignoring rows sent to review in any run.
    labeled = [
        row_id
        for row_id in shared
        if all(outcome(m[row_id]) != REVIEW for m in per_run)
    ]
    labeled_stable = sum(
        len({outcome(m[row_id]) for m in per_run}) == 1 for row_id in labeled
    )
    return {
        "runs": len(verdicts),
        "rows_compared": n,
        "rows_not_in_every_run": len(set().union(*(set(m) for m in per_run))) - n,
        "stable": stable,
        "stability": rate(stable, n),
        "labeled_in_every_run": len(labeled),
        "labeled_stability": rate(labeled_stable, len(labeled)),
        "same_reply_in_every_run": same_reply,
        "by_dimension": {
            dim: {"rows": len(flags), "stability": rate(sum(flags), len(flags))}
            for dim, flags in sorted(by_dim.items())
        },
        "changed": changed,
    }


# ── Pre-debate agreement ─────────────────────────────────────────────────────


def pre_debate_agreement(verdict: dict) -> dict:
    """How often the two judges' majorities match before deliberation."""
    a_labels: list[str] = []
    b_labels: list[str] = []
    no_majority = 0
    by_dim: dict[str, list[bool]] = {}
    debated = resolved = sycophancy = 0
    for row in _headline(verdict):
        judges = row.get("judges") or []
        if len(judges) != 2:
            continue
        first = (row.get("deliberation") or {}).get("first_labels") or {}
        pair = [first.get(j.get("judge_id")) for j in judges]
        if not all(isinstance(label, str) for label in pair):
            no_majority += 1
            continue
        a_labels.append(pair[0])
        b_labels.append(pair[1])
        by_dim.setdefault(row.get("dimension") or "unknown", []).append(
            pair[0] == pair[1]
        )
        delib = row.get("deliberation") or {}
        if delib.get("ran"):
            debated += 1
            finals = set((delib.get("final_labels") or {}).values())
            if row.get("final_label") is not None and len(finals) == 1:
                resolved += 1
            if row.get("judge_sycophancy_flagged"):
                sycophancy += 1
    n = len(a_labels)
    agree = sum(x == y for x, y in zip(a_labels, b_labels))
    return {
        "rows_with_both_majorities": n,
        "rows_without_a_majority": no_majority,
        "agree": agree,
        "agreement": rate(agree, n),
        "kappa": cohen_kappa(a_labels, b_labels),
        "confusion": confusion(a_labels, b_labels),
        "by_dimension": {
            dim: {"rows": len(flags), "agreement": rate(sum(flags), len(flags))}
            for dim, flags in sorted(by_dim.items())
        },
        "deliberation": {
            "ran": debated,
            "resolved": resolved,
            "flagged_sycophancy": sycophancy,
        },
    }


# ── Judge errors ─────────────────────────────────────────────────────────────


def judge_errors(verdict: dict) -> dict:
    """Failed judge calls, and the rows they cost.

    A failed call is any call that did not end in a finished grade: a
    timeout, a provider error, or a reply that did not parse. The count is
    calls made minus grades finished, for the panel judges' grading calls.
    """
    calls = finished = 0
    last_errors: Counter = Counter()
    by_model: dict[str, dict[str, int]] = {}
    rows = _headline(verdict)
    for row in rows:
        for judge in row.get("judges") or []:
            attempts = int((judge.get("confirmation") or {}).get("attempts") or 0)
            done = len(judge.get("runs") or [])
            calls += attempts
            finished += done
            model = (judge.get("model") or {}).get("model_id") or "unknown"
            entry = by_model.setdefault(model, {"calls": 0, "failed": 0})
            entry["calls"] += attempts
            entry["failed"] += max(0, attempts - done)
            error = (judge.get("confirmation") or {}).get("error")
            if error:
                last_errors[_error_kind(error)] += 1
    reasons = Counter(
        reason for row in rows for reason in row.get("review_reasons") or []
    )
    failed = max(0, calls - finished)
    return {
        "rows": len(rows),
        "judge_calls": calls,
        "finished_grades": finished,
        "failed_calls": failed,
        "failed_share": rate(failed, calls),
        "by_model": by_model,
        "last_error_kinds": dict(last_errors),
        "rows_judge_missing": reasons.get(REVIEW_JUDGE_MISSING, 0),
        "rows_schema_failure": reasons.get(REVIEW_SCHEMA_FAILURE, 0),
        # verdict.json is written only after every row, so loading it means the
        # run reached the end of grading despite the errors above.
        "run_finished": True,
    }


def _error_kind(error: str) -> str:
    if error.startswith("judge timed out"):
        return "timeout"
    if error.startswith("judge call failed"):
        return "provider_error"
    return "schema"


# ── Report ───────────────────────────────────────────────────────────────────


def reliability_report(runs: list[Union[PathLike, dict]]) -> dict:
    """Stability across the runs, plus agreement and errors for each run."""
    verdicts = [load_verdict(r) for r in runs]
    names = [str(r) if not isinstance(r, dict) else f"run{i}" for i, r in enumerate(runs)]
    report: dict = {
        "runs": names,
        "per_run": [
            {
                "run": name,
                "pre_debate_agreement": pre_debate_agreement(v),
                "judge_errors": judge_errors(v),
            }
            for name, v in zip(names, verdicts)
        ],
    }
    if len(verdicts) >= 2:
        report["label_stability"] = label_stability(verdicts)
    return report
