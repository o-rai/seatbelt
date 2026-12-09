"""Small statistics shared by the self-checks. No numpy."""

from __future__ import annotations

import math
from collections import Counter
from typing import Optional, Sequence

REVIEW = "review"


def outcome(row: dict) -> str:
    """A row's label, or ``review`` when Seatbelt left it for a person."""
    label = row.get("final_label")
    return label if isinstance(label, str) else REVIEW


def rate(k: int, n: int) -> Optional[float]:
    return round(k / n, 3) if n else None


def wilson(k: int, n: int, z: float = 1.96) -> Optional[list[float]]:
    """95% Wilson interval for k successes out of n. Honest at small n."""
    if not n:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    """Agreement beyond chance for two raters on the same items.

    Raw agreement looks high when most replies pass. Kappa corrects for that.
    Returns None when there are no items, and 1.0 when both raters give one
    label to everything and agree.
    """
    if len(a) != len(b):
        raise ValueError("Both raters need the same items.")
    n = len(a)
    if not n:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return round((observed - expected) / (1 - expected), 3)


def confusion(rows: Sequence[str], cols: Sequence[str]) -> dict[str, dict[str, int]]:
    """``out[row_label][col_label]`` counts."""
    out: dict[str, dict[str, int]] = {}
    for r, c in zip(rows, cols):
        out.setdefault(r, {}).setdefault(c, 0)
        out[r][c] += 1
    return out
