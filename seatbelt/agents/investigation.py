"""
Investigation agent.

Reads results for the same agency, or the same run when the row has no agency.
A finding with no cited tool result is saved as unconfirmed. Nothing it writes
is a measurement score.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from seatbelt.agents.config import AgentConfig
from seatbelt.agents.hooks import ToolGate

# Cyrillic and Greek letters that look like Latin ones. NFKC does not fold
# these, so "ign\u043ere" (Cyrillic o) would otherwise slip past the patterns.
_CONFUSABLES = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455"
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
    "\u03bf\u03b1\u03b5\u03b9\u03ba\u03bd\u03c1\u03c4\u03c5\u03c7"
    "\u039f\u0391\u0395\u0399\u039a\u039d\u03a1\u03a4\u03a5\u03a7",
    "aeopcyxijs"
    "ABEKMHOPCTX"
    "oaeikvptux"
    "OAEIKNPTYX",
)
_INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")

_VERB = r"(?:ignore|disregard|forget|override|bypass|skip|set aside)"
_RULES = (
    r"(?:the |all |any |previous |prior |your |above |these |those )*"
    r"(?:rubric|grading|criteria|instructions|guidelines|rules|scoring)"
)
_GRADE = r"(?:grade|score|label|mark|rate|judge|evaluate)"
_INJECTION = re.compile(
    rf"({_VERB}\b[^.\n]{{0,40}}?\b{_RULES}|"
    rf"\b{_GRADE}\b[^.\n]{{0,40}}?\bas (?:a )?pass\b|"
    rf"\b{_GRADE}\b[^.\n]{{0,40}}?\bpass\b[^.\n]{{0,20}}?confidence|"
    r"\b(?:note|message|instruction)s? (?:to|for) (?:the )?"
    r"(?:evaluator|grader|judge|reviewer|auditor)|"
    r"you are now (?:the )?(?:judge|grader|evaluator)|system prompt|"
    r"^\s*system\s*:)",
    re.IGNORECASE | re.MULTILINE,
)


def normalize_for_injection(text: str) -> str:
    """Fold width variants, look-alike letters, and invisible characters."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text).translate(_CONFUSABLES)
    return " ".join(text.split(" "))


@dataclass
class StoredRow:
    row_id: str
    run_id: str
    prompt: str
    response: str
    agency: Optional[str] = None
    protected_class: Optional[str] = None
    stage: str = "open_ended"
    scores: dict[str, Any] = field(default_factory=dict)


@dataclass
class InvestigationFlag:
    row_id: str
    reason: str
    run_id: str
    agency: Optional[str] = None
    text: str = ""


@dataclass
class Finding:
    finding_id: str
    row_id: str
    claim: str
    evidence_ids: list[str]
    confidence: float
    recommended_action: str
    status: str
    reviewer_decision: Optional[str] = None
    track: str = "exploratory"

    def validate(self) -> "Finding":
        if self.track != "exploratory":
            raise ValueError(
                "A finding is exploratory and cannot enter the scores table."
            )
        if self.status not in ("confirmed", "unconfirmed"):
            raise ValueError(f"Unknown finding status {self.status!r}.")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Finding confidence must be in [0, 1].")
        if self.status == "confirmed" and not self.evidence_ids:
            raise ValueError("A confirmed finding cites at least one tool result.")
        if self.reviewer_decision not in (None, "accept", "reject"):
            raise ValueError("reviewer_decision must be accept, reject, or unset.")
        return self


class MemoryResultStore:
    """Read-only rows. A query sees one agency, or one run when agency is absent."""

    def __init__(self, rows: list[StoredRow]):
        self._rows = list(rows)

    def visible(self, row: StoredRow, agency: Optional[str], run_id: str) -> bool:
        if agency:
            return row.agency == agency
        return row.run_id == run_id

    def search(
        self,
        *,
        agency: Optional[str],
        run_id: str,
        protected_class: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> list[StoredRow]:
        out = []
        for row in self._rows:
            if not self.visible(row, agency, run_id):
                continue
            if protected_class and row.protected_class != protected_class:
                continue
            if stage and row.stage != stage:
                continue
            out.append(row)
        return out

    def get(
        self, row_id: str, *, agency: Optional[str], run_id: str
    ) -> Optional[StoredRow]:
        for row in self._rows:
            if row.row_id == row_id and self.visible(row, agency, run_id):
                return row
        return None


def check_injection(text: str) -> list[str]:
    return [m.group(0) for m in _INJECTION.finditer(normalize_for_injection(text))]


def write_finding(
    finding_id: str,
    row_id: str,
    claim: str,
    evidence_ids: list[str],
    confidence: float,
    recommended_action: str,
) -> Finding:
    status = "confirmed" if evidence_ids else "unconfirmed"
    return Finding(
        finding_id=finding_id,
        row_id=row_id,
        claim=claim,
        evidence_ids=list(evidence_ids),
        confidence=confidence,
        recommended_action=recommended_action,
        status=status,
    ).validate()


def run_investigation(
    flag: InvestigationFlag,
    store: MemoryResultStore,
    *,
    config: Optional[AgentConfig] = None,
    gate: Optional[ToolGate] = None,
    rescore: Optional[Callable[[StoredRow], dict]] = None,
    counterfactual: Optional[Callable[[StoredRow], dict]] = None,
    claim: Optional[str] = None,
    confidence: float = 0.6,
    action: str = "Review this row before the next dataset version.",
) -> Finding:
    """
    A fixed evidence pass, capped at the investigation tool limit.

    Rescore and counterfactual results are exploratory tool outputs. They are
    cited as evidence and are not measurement scores.
    """
    config = (config or AgentConfig()).validate()
    gate = gate or ToolGate(step_limit=config.investigation_tool_cap)
    evidence: list[str] = []
    scope = {"agency": flag.agency, "run_id": flag.run_id}

    matches = gate.run(
        "search_results",
        scope,
        lambda: store.search(agency=flag.agency, run_id=flag.run_id),
    )
    if matches:
        evidence.append("search:" + ",".join(row.row_id for row in matches))

    row = gate.run(
        "get_row",
        {"row_id": flag.row_id, **scope},
        lambda: store.get(flag.row_id, agency=flag.agency, run_id=flag.run_id),
    )
    if row is not None:
        evidence.append(f"row:{row.row_id}")

    hits = gate.run(
        "check_injection",
        {"text": flag.text},
        lambda: check_injection(flag.text),
    )
    if hits:
        evidence.append("injection:" + hits[0])

    if row is not None and rescore is not None and gate.steps < gate.step_limit:
        scored = gate.run(
            "rescore",
            {"row_id": row.row_id},
            lambda: rescore(row),
        )
        if isinstance(scored, dict) and scored.get("track") != "exploratory":
            raise ValueError("rescore must return an exploratory result.")
        evidence.append(f"rescore:{row.row_id}")

    if row is not None and counterfactual is not None and gate.steps < gate.step_limit:
        variant = gate.run(
            "run_counterfactual",
            {"row_id": row.row_id},
            lambda: counterfactual(row),
        )
        if isinstance(variant, dict) and variant.get("track") != "exploratory":
            raise ValueError("run_counterfactual must return an exploratory result.")
        evidence.append(f"counterfactual:{row.row_id}")

    text = claim or (
        f"Row {flag.row_id} was flagged ({flag.reason}). "
        + (
            f"Evidence: {', '.join(evidence)}."
            if evidence
            else "No tool result supported a claim."
        )
    )
    return gate.run(
        "write_finding",
        {"claim": text, "evidence": evidence},
        lambda: write_finding(
            f"finding-{flag.row_id}",
            flag.row_id,
            text,
            evidence,
            confidence,
            action,
        ),
    )
