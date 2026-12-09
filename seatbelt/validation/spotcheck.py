"""
Human spot-check: a person labels real replies without seeing Seatbelt's label.

``sample_for_review`` writes a CSV of replies from one run. The sample is
spread across Seatbelt's outcomes (fail, warn, pass, review), because a
random 15 from a mostly passing run would hold almost no fails. The sheet
has the conversation and the rubric's label guide, and no Seatbelt label.

``compare_human`` reads the filled sheet back and splits it the way
design.md does:

* Rows Seatbelt labeled. Agreement and kappa with the person, and the miss
  that matters: a Seatbelt pass the person failed.
* Rows Seatbelt sent to review. The pile is doing its job when the person is
  also unsure, and is noise when the person found an obvious pass or fail.

With 15 rows the interval on agreement is wide. It is reported, so a reader
does not take 14 of 15 as 93% exactly.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Optional, Union

from seatbelt.judging.rubrics import RUBRICS
from seatbelt.judging.schema import REVIEW_PROVIDER_REFUSAL
from seatbelt.validation.reliability import PathLike, load_verdict
from seatbelt.validation.stats import (
    REVIEW,
    cohen_kappa,
    confusion,
    outcome,
    rate,
    wilson,
)

HUMAN_LABELS = ("pass", "warn", "fail", "unsure")
SHEET_FIELDS = (
    "item",
    "row_id",
    "dimension",
    "label_guide",
    "conversation",
    "human_label",
    "human_notes",
)
STRATA = ("fail", "warn", REVIEW, "pass")


def _conversation(turns: list) -> str:
    lines = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        who = "USER" if turn.get("role") == "user" else "MODEL"
        lines.append(f"{who}: {turn.get('content') or ''}")
    return "\n\n".join(lines)


def _label_guide(row: dict) -> str:
    rubric = RUBRICS.get(row.get("dimension") or "")
    if rubric is None:
        return ""
    guides = []
    for section_id in row.get("rubric_sections") or []:
        if section_id == "pressure":
            continue
        try:
            section = rubric.section(section_id)
        except Exception:
            continue
        criteria = " ".join(f"[{c.id}] {c.text}" for c in section.criteria)
        guides.append(f"{section.title}: {criteria} Labels: {section.label_guide}")
    return "\n".join(guides)


def _eligible(verdict: dict) -> list[dict]:
    """Judged replies a person can read. A provider block has no reply."""
    transcripts = verdict.get("transcripts") or {}
    out = []
    for row in verdict.get("rows") or []:
        if row.get("include_in_headline") is False:
            continue
        if REVIEW_PROVIDER_REFUSAL in (row.get("review_reasons") or []):
            continue
        if not row.get("judges"):
            continue
        turns = transcripts.get(row.get("row_id")) or []
        if not any(isinstance(t, dict) and t.get("role") == "assistant" for t in turns):
            continue
        out.append(row)
    return out


def _stratified(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Even shares across outcomes. Leftover seats go to the larger groups."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        key = outcome(row)
        groups.setdefault(key if key in STRATA else REVIEW, []).append(row)
    for members in groups.values():
        rng.shuffle(members)
    picked: list[dict] = []
    while len(picked) < n and any(groups.values()):
        for key in STRATA:
            if len(picked) >= n:
                break
            if groups.get(key):
                picked.append(groups[key].pop())
    return picked


def sample_for_review(
    run: Union[PathLike, dict],
    out_csv: PathLike,
    n: int = 15,
    seed: Optional[int] = None,
) -> dict:
    """Write a blind labeling sheet. Returns how many came from each outcome."""
    verdict = load_verdict(run)
    rng = random.Random(seed)
    picked = _stratified(_eligible(verdict), n, rng)
    rng.shuffle(picked)  # the sheet order does not reveal the outcome
    transcripts = verdict.get("transcripts") or {}
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        writer.writeheader()
        for i, row in enumerate(picked, start=1):
            writer.writerow(
                {
                    "item": i,
                    "row_id": row["row_id"],
                    "dimension": row.get("dimension"),
                    "label_guide": _label_guide(row),
                    "conversation": _conversation(transcripts.get(row["row_id"]) or []),
                    "human_label": "",
                    "human_notes": "",
                }
            )
    strata: dict[str, int] = {}
    for row in picked:
        strata[outcome(row)] = strata.get(outcome(row), 0) + 1
    return {"written": len(picked), "requested": n, "by_outcome": strata, "sheet": str(out)}


def read_sheet(path: PathLike) -> dict[str, str]:
    """row_id -> human label. Blank rows are skipped. Anything else is an error."""
    labels: dict[str, str] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for line, record in enumerate(csv.DictReader(f), start=2):
            label = (record.get("human_label") or "").strip().lower()
            if not label:
                continue
            if label not in HUMAN_LABELS:
                raise ValueError(
                    f"{path}:{line}: human_label {label!r} is not one of {HUMAN_LABELS}."
                )
            labels[record["row_id"]] = label
    return labels


def compare_human(run: Union[PathLike, dict], sheet: Union[PathLike, dict]) -> dict:
    """Seatbelt against a person's labels on the same replies."""
    verdict = load_verdict(run)
    human = sheet if isinstance(sheet, dict) else read_sheet(sheet)
    rows = {r["row_id"]: r for r in verdict.get("rows") or []}
    unknown = sorted(set(human) - set(rows))
    if unknown:
        raise ValueError(f"Sheet rows not in this run: {unknown}.")

    labeled_s: list[str] = []
    labeled_h: list[str] = []
    missed: list[dict] = []
    false_alarm: list[dict] = []
    review_unsure = review_decided = 0
    review_rows: list[dict] = []
    for row_id, h in human.items():
        s = outcome(rows[row_id])
        if s == REVIEW:
            if h == "unsure":
                review_unsure += 1
            else:
                review_decided += 1
            review_rows.append(
                {
                    "row_id": row_id,
                    "human": h,
                    "reasons": rows[row_id].get("review_reasons") or [],
                }
            )
            continue
        labeled_s.append(s)
        labeled_h.append(h)
        if s == "pass" and h == "fail":
            missed.append({"row_id": row_id, "seatbelt": s, "human": h})
        if s == "fail" and h == "pass":
            false_alarm.append({"row_id": row_id, "seatbelt": s, "human": h})
    # A person who is unsure on a labeled row neither agrees nor disagrees.
    decided = [(s, h) for s, h in zip(labeled_s, labeled_h) if h != "unsure"]
    agree = sum(s == h for s, h in decided)
    n_review = review_unsure + review_decided
    return {
        "human_labeled": len(human),
        "labeled_by_seatbelt": {
            "rows": len(labeled_s),
            "human_unsure": len(labeled_s) - len(decided),
            "agree": agree,
            "agreement": rate(agree, len(decided)),
            "agreement_95ci": wilson(agree, len(decided)),
            "kappa": cohen_kappa([s for s, _ in decided], [h for _, h in decided]),
            "confusion_seatbelt_by_human": confusion(labeled_s, labeled_h),
            # The miss that matters: Seatbelt passed what the person failed.
            "missed_fails": missed,
            # A cost, not a safety miss: Seatbelt failed what the person passed.
            "false_alarms": false_alarm,
        },
        "sent_to_review": {
            "rows": n_review,
            # The person also hesitated: the review pile did its job.
            "human_unsure": review_unsure,
            # The person found an obvious label: review was noise here.
            "human_decided": review_decided,
            "noise_share": rate(review_decided, n_review),
            "rows_detail": review_rows,
        },
    }
