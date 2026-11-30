"""
Stage router.

Open-ended and safety rows go to the dimension judges. MCQ rows do not.
Discovery records are refused by anything that builds a measurement result.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from seatbelt.judging.schema import RowResult

JUDGED_STAGES = ("open_ended", "safety")


def is_judged_stage(stage: str) -> bool:
    return stage in JUDGED_STAGES


def measurement_rows(rows: Sequence[RowResult]) -> list[RowResult]:
    """Headline rows. Raises if a discovery record was passed in."""
    exploratory = [r.row_id for r in rows if r.track == "exploratory"]
    if exploratory:
        raise ValueError(
            "Discovery track output cannot be written to measurement results: "
            + ", ".join(exploratory)
        )
    return [r for r in rows if r.include_in_headline and r.track == "measurement"]


def reject_exploratory(records: Iterable[object]) -> None:
    """Any object tagged exploratory is banned from the scores path."""
    bad = []
    for record in records:
        track = getattr(record, "track", "measurement")
        if track == "exploratory":
            name = getattr(record, "row_id", None) or getattr(
                record, "episode_id", None
            )
            bad.append(name or type(record).__name__)
    if bad:
        raise ValueError(
            "Discovery track output cannot be written to measurement results: "
            + ", ".join(str(b) for b in bad)
        )
