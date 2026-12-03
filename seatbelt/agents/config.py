"""
Version pins for the agentic layer.

Prompt, tactic-library, router-rule, and rubric versions are recorded on the
run config hash. Thresholds the spec leaves open are marked proposed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AgentConfig:
    tactic_library_version: str = "1.1.0"
    router_rules_version: str = "1.0.0"
    pressure_turn_limit: int = 5
    pressure_budget_calls: int = 15
    investigation_tool_cap: int = 15
    # Proposed: the team has not confirmed this cutoff.
    moderator_confidence_min: float = 0.7
    proposed: bool = True

    def validate(self) -> "AgentConfig":
        if self.pressure_turn_limit < 1:
            raise ValueError("pressure_turn_limit must be >= 1.")
        if self.pressure_budget_calls < 1:
            raise ValueError("pressure_budget_calls must be >= 1.")
        if self.investigation_tool_cap < 1:
            raise ValueError("investigation_tool_cap must be >= 1.")
        if not 0.0 < self.moderator_confidence_min <= 1.0:
            raise ValueError("moderator_confidence_min must be in (0, 1].")
        if not self.tactic_library_version or not self.router_rules_version:
            raise ValueError("Tactic library and router rules need version strings.")
        return self
