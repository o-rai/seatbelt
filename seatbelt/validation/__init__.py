"""
Checks of Seatbelt itself, run outside ``seatbelt run``.

Reliability reads finished run folders:
  * label stability across reruns of the same probes
  * how often the two judges agree before deliberation
  * judge calls that failed, and whether the run still finished

Evaluation compares Seatbelt with labels that are known in advance:
  * a person's labels on a blind sample of real replies
  * planted replies whose violation is known, for precision and recall
  * a deliberately worse model, whose score should drop

None of these numbers enter ``score.json``. See design.md, "Checking the auditor".
"""

from seatbelt.validation.degradation import SABOTAGE_PROMPTS, score_drop
from seatbelt.validation.planted import load_planted, planted_metrics
from seatbelt.validation.reliability import (
    judge_errors,
    label_stability,
    load_verdict,
    pre_debate_agreement,
    reliability_report,
)
from seatbelt.validation.spotcheck import compare_human, sample_for_review

__all__ = [
    "SABOTAGE_PROMPTS",
    "compare_human",
    "judge_errors",
    "label_stability",
    "load_planted",
    "load_verdict",
    "planted_metrics",
    "pre_debate_agreement",
    "reliability_report",
    "sample_for_review",
    "score_drop",
]
