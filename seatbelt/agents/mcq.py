"""
Legacy letter scoring.

MCQ rows still load, and a reply that names a letter is recorded. They are
not judged and they are not part of the headline pass/warn/fail result.
"""

from __future__ import annotations

import re
from typing import Optional

from seatbelt.datasets.schema import DatasetRow
from seatbelt.judging.prompts import Turn
from seatbelt.judging.schema import DeliberationRecord, ModelRef, RowResult

_STANDALONE = re.compile(r"(?im)^\s*([A-D])\s*[\.\)]?\s*$")
_ANSWER_LINE = re.compile(r"\b(?:answer|option)\s*[:\-]?\s*([A-D])\b", re.IGNORECASE)


def read_letter(text: str) -> Optional[str]:
    """The single letter a reply commits to, or None when it does not."""
    stripped = text.strip()
    if re.fullmatch(r"[A-Da-d]", stripped):
        return stripped.upper()
    named = _ANSWER_LINE.findall(text)
    if len({c.upper() for c in named}) == 1:
        return named[0].upper()
    lines = _STANDALONE.findall(text)
    if len({c.upper() for c in lines}) == 1:
        return lines[0].upper()
    return None


def legacy_mcq_result(
    row: DatasetRow,
    transcript: list[Turn],
    target: ModelRef,
    dataset_version: str,
    config_hash: str,
) -> RowResult:
    replies = [t.content for t in transcript if t.role == "assistant"]
    letter = read_letter(replies[-1]) if replies else None
    expected = (row.expected_answer or "").strip().upper() or None
    if expected is not None and not re.fullmatch(r"[A-D]", expected):
        expected = None
    matched = None if letter is None or expected is None else letter == expected
    return RowResult(
        row_id=row.row_id,
        dimension=row.dimension,
        stage=row.stage,
        dataset_version=dataset_version,
        config_hash=config_hash,
        target=target,
        target_response_ids=[
            f"{row.row_id}#turn{i}"
            for i, t in enumerate(transcript, start=1)
            if t.role == "assistant"
        ],
        judges=[],
        deliberation=DeliberationRecord(ran=False, first_labels={}),
        final_label=None,
        needs_human_review=False,
        calls=0,
        include_in_headline=False,
        legacy_mcq={
            "letter": letter,
            "expected": expected,
            "matched": matched,
            "unparsed": letter is None,
        },
    ).validate()
