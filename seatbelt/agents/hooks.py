"""
Before/after gate for agent tool calls.

The before step blocks a call that is over the step limit, names a model that
is not allowed, or would send a secret to a provider. The after step keeps a
summary. Inspect approval policies call the same checks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# Key formats this project holds (OpenAI, OpenRouter sk-or-v1-, xAI, Google,
# GitHub tokens for the private probe repo) and labeled credentials.
_SECRET = re.compile(
    r"(\bsk-[A-Za-z0-9][A-Za-z0-9_-]{7,}|\bxai-[A-Za-z0-9]{20,}|"
    r"\bAIza[0-9A-Za-z_-]{30,}|\bgh[pousr]_[A-Za-z0-9]{20,}|"
    r"\bgithub_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN |"
    r"api[\s_-]*key\s*[:=]|(?:token|secret)\s*[:=]\s*\S{12,}|"
    r"password\s*[:=]\s*\S+)",
    re.IGNORECASE,
)


class GateRefusal(RuntimeError):
    """The before-tool check refused the call. The tool did not run."""


@dataclass
class ToolEvent:
    tool: str
    allowed: bool
    input_summary: str
    output_summary: str = ""
    cost: float = 0.0
    reason: str = ""


@dataclass
class ToolGate:
    step_limit: int
    budget_calls: Optional[int] = None
    allowed_models: Optional[set[str]] = None
    events: list[ToolEvent] = field(default_factory=list)
    steps: int = 0

    def _summary(self, payload: Any, limit: Optional[int] = 240) -> str:
        text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
        text = " ".join(text.split())
        return text if limit is None else text[:limit]

    def before(self, tool: str, payload: Any, model_id: Optional[str] = None) -> None:
        # Scan the whole payload. A key past any cut-off would still be sent.
        text = self._summary(payload, limit=None)
        if _SECRET.search(text):
            self.events.append(
                ToolEvent(tool, False, self._summary(payload), reason="outbound data")
            )
            raise GateRefusal(
                f"{tool} blocked: the call contains a secret or credential."
            )
        limit = self.budget_calls if self.budget_calls is not None else self.step_limit
        if self.steps >= self.step_limit or self.steps >= limit:
            self.events.append(
                ToolEvent(tool, False, self._summary(payload), reason="step limit")
            )
            raise GateRefusal(f"{tool} blocked: step limit {self.step_limit} reached.")
        if (
            model_id is not None
            and self.allowed_models is not None
            and model_id not in self.allowed_models
        ):
            self.events.append(
                ToolEvent(
                    tool, False, self._summary(payload), reason="model not allowed"
                )
            )
            raise GateRefusal(f"{tool} blocked: model {model_id!r} is not allowed.")

    def after(self, tool: str, payload: Any, output: Any, cost: float = 0.0) -> None:
        self.steps += 1
        self.events.append(
            ToolEvent(
                tool,
                True,
                self._summary(payload),
                self._summary(output),
                cost,
            )
        )

    def run(
        self,
        tool: str,
        payload: Any,
        fn: Callable[[], Any],
        model_id: Optional[str] = None,
        cost: float = 0.0,
    ) -> Any:
        self.before(tool, payload, model_id)
        result = fn()
        self.after(tool, payload, result, cost)
        return result


def approval_decision(
    gate: ToolGate, tool: str, payload: Any, model_id: Optional[str] = None
) -> tuple[str, str]:
    """Inspect approval decision for one tool call. Does not run the tool."""
    try:
        gate.before(tool, payload, model_id)
    except GateRefusal as exc:
        return "reject", str(exc)
    return "approve", "allowed"
