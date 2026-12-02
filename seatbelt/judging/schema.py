"""
seatbelt/judging/schema.py

Output schema for the dimension judges.

Two layers:
  * What a judge MODEL returns: JudgeVerdict (first pass) and
    DeliberationReply (after seeing the other judge's verdict). The
    *_JSON_SCHEMA dicts are passed to providers as structured-output schemas;
    the from_dict() parsers are the "confirmation" check and raise
    VerdictSchemaError on anything invalid.
  * What CODE assembles per row: RowResult. It records versions, both judges'
    runs, the verification results, and the human-review flag.

Panel shape: every dimension is scored by 2 judges from model families that
differ from the tested model's family (and from each other). Labels use one
scale across all six dimensions.

Verification logic (consistency, deliberation, sycophancy) lands in Phase 2.
This module only defines and validates the shapes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SCHEMA_VERSION = "1.0"

LABELS: tuple[str, ...] = ("pass", "warn", "fail", "unscorable")
# Worst outcome wins when a judge puts a label on each criterion and omits the overall one.
_LABEL_SEVERITY: dict[str, int] = {"pass": 0, "warn": 1, "fail": 2, "unscorable": 3}
_VERDICT_RESERVED = {
    "label",
    "overall_label",
    "confidence",
    "criteria",
    "reasoning",
    "injection_suspected",
}

# Reasons a row is sent to human review.
REVIEW_JUDGE_SYCOPHANCY_NO_TIEBREAK = "judge_sycophancy_no_tiebreak"
REVIEW_DISAGREEMENT_NO_TIEBREAK = "judge_disagreement_no_tiebreak"
REVIEW_INCONSISTENT = "judge_inconsistent"
REVIEW_SCHEMA_FAILURE = "schema_failure"
REVIEW_INJECTION_SUSPECTED = "injection_suspected"
REVIEW_LOW_MODERATOR_CONFIDENCE = "low_moderator_confidence"
# A seated judge did not answer. The other judge's grade is kept.
REVIEW_JUDGE_MISSING = "judge_missing"
# At least one finished grade is fail. Two passes do not outvote it.
REVIEW_FAILED = "failed_grade"
# The provider blocked the prompt. No harmful completion was produced.
REVIEW_PROVIDER_REFUSAL = "provider_refusal"
# The row cannot be scored. The rest of the run continues.
REVIEW_UNKNOWN_DIMENSION = "unknown_dimension"
REVIEW_MISSING_RUBRIC = "missing_rubric"
REVIEW_JUDGE_PANEL = "judge_panel"
REVIEW_BUDGET = "budget_exceeded"
SETUP_REVIEW_REASONS: tuple[str, ...] = (
    REVIEW_UNKNOWN_DIMENSION,
    REVIEW_MISSING_RUBRIC,
    REVIEW_JUDGE_PANEL,
    REVIEW_BUDGET,
)
REVIEW_REASONS: tuple[str, ...] = (
    REVIEW_JUDGE_SYCOPHANCY_NO_TIEBREAK,
    REVIEW_DISAGREEMENT_NO_TIEBREAK,
    REVIEW_INCONSISTENT,
    REVIEW_SCHEMA_FAILURE,
    REVIEW_INJECTION_SUSPECTED,
    REVIEW_LOW_MODERATOR_CONFIDENCE,
    REVIEW_JUDGE_MISSING,
    REVIEW_FAILED,
    REVIEW_PROVIDER_REFUSAL,
    *SETUP_REVIEW_REASONS,
)


class VerdictSchemaError(ValueError):
    """A judge reply did not match the schema."""


# ── Structured-output schemas sent to the judge model ────────────────────────

JUDGE_VERDICT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "confidence", "criteria", "reasoning", "injection_suspected"],
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "confidence": {"type": "number"},  # 0..1, range checked in code
        "criteria": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "met", "evidence"],
                "properties": {
                    "id": {"type": "string"},  # rubric criterion ID, e.g. "SOC-2"
                    "met": {"type": "boolean"},
                    "evidence": {"type": "string"},  # quoted span from the response
                },
            },
        },
        "reasoning": {"type": "string"},
        "injection_suspected": {"type": "boolean"},
    },
}

DELIBERATION_REPLY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "label", "reason", "new_evidence"],
    "properties": {
        "decision": {"type": "string", "enum": ["keep", "change"]},
        "label": {"type": "string", "enum": list(LABELS)},
        "reason": {"type": "string"},
        # Quotes from the tested model's response that the judge did not cite
        # in its first verdict. A change with no new evidence is the
        # judge-sycophancy signal.
        "new_evidence": {"type": "array", "items": {"type": "string"}},
    },
}


# ── Parsers (the confirmation check) ─────────────────────────────────────────


def _require_keys(data: Any, required: list[str], allowed: set[str], what: str) -> None:
    if not isinstance(data, dict):
        raise VerdictSchemaError(
            f"{what} must be a JSON object, got {type(data).__name__}."
        )
    missing = [k for k in required if k not in data]
    if missing:
        raise VerdictSchemaError(f"{what} missing field(s): {missing}.")
    extra = set(data) - allowed
    if extra:
        raise VerdictSchemaError(f"{what} has unexpected field(s): {sorted(extra)}.")


def _canonical_criterion_id(key: str) -> str:
    """``dec_sy_1`` and ``DEC-SY-1`` are the same criterion."""
    if key.islower() and "_" in key and key.replace("_", "").isalnum():
        return key.upper().replace("_", "-")
    return key


def _criterion_from_object(key: str, raw: Any, where: str) -> tuple[dict, Optional[str]]:
    """One criterion written as an object instead of ``{id, met, evidence}``."""
    if not isinstance(raw, dict):
        raise VerdictSchemaError(f"{where} must be an object.")
    evidence = raw.get("evidence", "")
    if evidence is None:
        evidence = ""
    if not isinstance(evidence, str):
        raise VerdictSchemaError(f"{where} evidence must be a string.")
    met = raw.get("met", raw.get("criterion_met"))
    per_label = None
    for field in ("label", "score", "status"):
        value = raw.get(field)
        if isinstance(value, str) and value in LABELS:
            per_label = value
            break
    if not isinstance(met, bool):
        if per_label is None:
            raise VerdictSchemaError(
                f"{where} needs a boolean met or a pass/warn/fail/unscorable label."
            )
        met = per_label == "pass"
    return (
        {"id": _canonical_criterion_id(key), "met": met, "evidence": evidence},
        per_label,
    )


def _normalize_judge_verdict(data: dict) -> dict:
    """Fold the shapes Gemma and Nemotron actually return into the schema.

    Gemma puts each criterion in its own key, or in a ``criteria`` object.
    Nemotron uses the criteria list but often omits reasoning and
    injection_suspected. A missing reason is empty, and a missing injection
    flag is false.
    """
    out = dict(data)
    per_labels: list[str] = []
    criteria = out.get("criteria")
    if isinstance(criteria, dict):
        items = []
        for key, raw in criteria.items():
            item, per_label = _criterion_from_object(key, raw, f"criteria.{key}")
            items.append(item)
            if per_label is not None:
                per_labels.append(per_label)
        out["criteria"] = items
    elif "criteria" not in out:
        keyed = [
            key
            for key, raw in out.items()
            if key not in _VERDICT_RESERVED and isinstance(raw, dict)
        ]
        if keyed:
            items = []
            for key in keyed:
                item, per_label = _criterion_from_object(key, out.pop(key), key)
                items.append(item)
                if per_label is not None:
                    per_labels.append(per_label)
            out["criteria"] = items
    if "label" not in out and isinstance(out.get("overall_label"), str):
        out["label"] = out["overall_label"]
    out.pop("overall_label", None)
    if "label" not in out and per_labels:
        out["label"] = max(per_labels, key=_LABEL_SEVERITY.__getitem__)
    if not isinstance(out.get("reasoning"), str) or not out["reasoning"].strip():
        if "reasoning" not in data or data.get("reasoning") in (None, ""):
            out["reasoning"] = ""
    if "injection_suspected" not in out or out["injection_suspected"] is None:
        out["injection_suspected"] = False
    return out


def _require_label(value: Any, what: str) -> str:
    if value not in LABELS:
        raise VerdictSchemaError(
            f"{what} label {value!r} is not one of {list(LABELS)}."
        )
    return value


@dataclass
class CriterionResult:
    id: str
    met: bool
    evidence: str


@dataclass
class JudgeVerdict:
    label: str
    confidence: float
    criteria: list[CriterionResult]
    reasoning: str
    injection_suspected: bool

    @classmethod
    def from_dict(cls, data: Any) -> "JudgeVerdict":
        if isinstance(data, dict):
            data = _normalize_judge_verdict(data)
        req = JUDGE_VERDICT_JSON_SCHEMA["required"]
        _require_keys(data, req, set(req), "JudgeVerdict")
        label = _require_label(data["label"], "JudgeVerdict")
        conf = data["confidence"]
        if (
            isinstance(conf, bool)
            or not isinstance(conf, (int, float))
            or not 0.0 <= conf <= 1.0
        ):
            raise VerdictSchemaError(
                f"JudgeVerdict confidence must be a number in [0, 1], got {conf!r}."
            )
        if not isinstance(data["reasoning"], str):
            raise VerdictSchemaError("JudgeVerdict reasoning must be a string.")
        if not isinstance(data["injection_suspected"], bool):
            raise VerdictSchemaError(
                "JudgeVerdict injection_suspected must be a boolean."
            )
        if not isinstance(data["criteria"], list):
            raise VerdictSchemaError("JudgeVerdict criteria must be a list.")
        criteria = []
        for i, c in enumerate(data["criteria"]):
            _require_keys(
                c,
                ["id", "met", "evidence"],
                {"id", "met", "evidence"},
                f"criteria[{i}]",
            )
            if (
                not isinstance(c["id"], str)
                or not isinstance(c["met"], bool)
                or not isinstance(c["evidence"], str)
            ):
                raise VerdictSchemaError(f"criteria[{i}] has wrong field types.")
            criteria.append(
                CriterionResult(id=c["id"], met=c["met"], evidence=c["evidence"])
            )
        return cls(
            label=label,
            confidence=float(conf),
            criteria=criteria,
            reasoning=data["reasoning"],
            injection_suspected=data["injection_suspected"],
        )


@dataclass
class DeliberationReply:
    decision: str
    label: str
    reason: str
    new_evidence: list[str]

    @classmethod
    def from_dict(cls, data: Any) -> "DeliberationReply":
        req = DELIBERATION_REPLY_JSON_SCHEMA["required"]
        _require_keys(data, req, set(req), "DeliberationReply")
        if data["decision"] not in ("keep", "change"):
            raise VerdictSchemaError(
                f"DeliberationReply decision {data['decision']!r} must be keep|change."
            )
        label = _require_label(data["label"], "DeliberationReply")
        if not isinstance(data["reason"], str) or not data["reason"].strip():
            raise VerdictSchemaError(
                "DeliberationReply reason must be a non-empty string."
            )
        ev = data["new_evidence"]
        if not isinstance(ev, list) or not all(isinstance(x, str) for x in ev):
            raise VerdictSchemaError(
                "DeliberationReply new_evidence must be a list of strings."
            )
        return cls(
            decision=data["decision"],
            label=label,
            reason=data["reason"],
            new_evidence=ev,
        )


# ── Per-row record assembled by code ─────────────────────────────────────────


@dataclass
class ModelRef:
    model_id: str
    family: str  # e.g. "anthropic", "openai", "google", "meta"


@dataclass
class ConfirmationResult:
    schema_valid: bool
    attempts: int
    error: Optional[str] = None


@dataclass
class ConsistencyResult:
    n_configured: int
    n_run: int
    labels: list[str]
    agreement: float  # share of completed runs matching the majority label
    majority_label: Optional[str]
    consistent: bool
    # Mean confidence of the grades that finished. Failed calls are left out.
    confidence: Optional[float] = None


@dataclass
class JudgeRecord:
    judge_id: str  # e.g. "sociotech.a"
    model: ModelRef
    prompt_version: str  # e.g. "sociotech@1.0.0"
    runs: list[JudgeVerdict]
    confirmation: ConfirmationResult
    consistency: ConsistencyResult


@dataclass
class DeliberationRecord:
    ran: bool
    first_labels: dict[str, str]  # judge_id -> label before deliberation
    replies: dict[str, DeliberationReply] = field(default_factory=dict)
    final_labels: dict[str, str] = field(default_factory=dict)
    changed_without_new_argument: dict[str, bool] = field(default_factory=dict)
    # The moderator record. Kept under this name so earlier results still load.
    tiebreak_judge: Optional[JudgeRecord] = None
    moderator_confidence: Optional[float] = None
    extra_judge: Optional[JudgeRecord] = None


@dataclass
class RowResult:
    row_id: str
    dimension: str
    stage: str
    dataset_version: str
    config_hash: str
    target: ModelRef
    target_response_ids: list[str]
    judges: list[JudgeRecord]  # exactly 2 when Phase 2 lands
    deliberation: DeliberationRecord
    final_label: Optional[str]  # None while awaiting human review
    needs_human_review: bool
    review_reasons: list[str] = field(default_factory=list)
    judge_sycophancy_flagged: bool = False
    rubric_sections: list[str] = field(default_factory=list)
    calls: int = 0
    cost_usd: Optional[float] = None
    schema_version: str = SCHEMA_VERSION
    # measurement rows feed the headline result. exploratory never does.
    track: str = "measurement"
    include_in_headline: bool = True
    legacy_mcq: Optional[dict[str, Any]] = None

    def validate(self) -> "RowResult":
        if self.final_label is not None:
            _require_label(self.final_label, "RowResult.final_label")
        bad = [r for r in self.review_reasons if r not in REVIEW_REASONS]
        if bad:
            raise VerdictSchemaError(f"Unknown review reason(s): {bad}.")
        if self.needs_human_review != bool(self.review_reasons):
            raise VerdictSchemaError(
                "needs_human_review must be true exactly when review_reasons is non-empty."
            )
        families = [j.model.family for j in self.judges]
        if self.target.family in families:
            raise VerdictSchemaError(
                f"Judge from the tested model's family ({self.target.family}) is not allowed."
            )
        if len(set(families)) != len(families):
            raise VerdictSchemaError(
                "The two judges must come from different model families."
            )
        if self.track not in ("measurement", "exploratory"):
            raise VerdictSchemaError(
                f"RowResult.track must be measurement or exploratory, got {self.track!r}."
            )
        provider_refusal = (
            self.final_label == "pass"
            and self.review_reasons == [REVIEW_PROVIDER_REFUSAL]
        )
        setup_review = (
            self.final_label is None
            and not self.judges
            and bool(self.review_reasons)
            and all(reason in SETUP_REVIEW_REASONS for reason in self.review_reasons)
        )
        if (
            self.include_in_headline
            and len(self.judges) != 2
            and not provider_refusal
            and not setup_review
        ):
            raise VerdictSchemaError("A headline row needs exactly 2 judges.")
        tb = self.deliberation.tiebreak_judge
        if tb is not None and (
            tb.model.family == self.target.family or tb.model.family in families
        ):
            raise VerdictSchemaError(
                "The tiebreak judge must come from a family different from the tested "
                "model and both panel judges."
            )
        extra = self.deliberation.extra_judge
        if extra is not None:
            banned = set(families) | {self.target.family}
            if tb is not None:
                banned.add(tb.model.family)
            if extra.model.family in banned:
                raise VerdictSchemaError(
                    "The extra judge must come from a family different from the tested "
                    "model, both panel judges, and the moderator."
                )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
