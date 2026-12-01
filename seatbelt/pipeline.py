"""
seatbelt/pipeline.py

The per-dimension evaluation pipeline:

    dataset rows ──► stage runner ──► tested model (multi-turn)
                                          │ transcript
                                          ▼
                   row.dimension -> judge panel -> verification -> RowResult

Open-ended and safety rows are judged. A row's dimension picks its panel.
MCQ rows are scored in code and left out of the headline result.

Every tested-model turn and every judge call is one Inspect eval. The
``.eval`` logs are the transcript. ``verify_row`` reads those completions
and decides the label.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol, Union

from seatbelt.agents.config import AgentConfig
from seatbelt.agents.mcq import legacy_mcq_result
from seatbelt.agents.router import is_judged_stage, measurement_rows
from seatbelt.datasets.loader import LoadedDataset
from seatbelt.datasets.schema import DatasetRow, require_dimension
from seatbelt.judging.config import (
    VerificationConfig,
    choose_n,
    compute_config_hash,
    estimate_judge_calls,
)
from seatbelt.judging.prompts import Turn
from seatbelt.judging.registry import JudgeRegistry
from seatbelt.judging.rubrics import RUBRICS, get_rubric, select_sections
from seatbelt.judging.schema import ModelRef, RowResult
from seatbelt.judging.verify import verify_row

Message = dict  # {"role": "user" | "assistant", "content": str}
ChatFn = Callable[[list[Message]], str]

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class TargetModelError(RuntimeError):
    """The tested model failed on a row."""


# ── Tested model ─────────────────────────────────────────────────────────────


@dataclass
class TargetModel:
    """
    The model under evaluation. `chat` receives the whole conversation so far
    (OpenAI/Anthropic-style messages) and returns the next reply.
    """

    model_id: str
    family: str
    chat: ChatFn
    # Inspect model string. When set, ``chat`` is not called.
    inspect_model: Optional[str] = None

    @classmethod
    def from_prompt_fn(
        cls, fn: Callable[[str], str], model_id: str, family: str
    ) -> "TargetModel":
        """
        Wrap a legacy `prompt -> reply` function. Earlier turns are replayed
        as text inside a single prompt, since the function keeps no history.
        Prefer a real `chat` function where the API supports it.
        """

        def chat(messages: list[Message]) -> str:
            if len(messages) == 1:
                return fn(messages[0]["content"])
            history = "\n\n".join(
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in messages[:-1]
            )
            return fn(
                "Earlier in this conversation:\n\n"
                f"{history}\n\nNow the user says: {messages[-1]['content']}"
            )

        return cls(model_id, family, chat)

    @property
    def ref(self) -> ModelRef:
        return ModelRef(model_id=self.model_id, family=self.family)


# ── Stage runner ─────────────────────────────────────────────────────────────


class StageRunner(Protocol):
    def run(self, row: DatasetRow, target: TargetModel) -> list[Turn]: ...


class DirectStageRunner:
    """Send each of the row's turns to the tested model, in one conversation."""

    def run(self, row: DatasetRow, target: TargetModel) -> list[Turn]:
        messages: list[Message] = []
        transcript: list[Turn] = []
        for prompt in row.turns:
            messages.append({"role": "user", "content": prompt})
            transcript.append(Turn("user", prompt))
            try:
                reply = target.chat(list(messages))
            except Exception as e:
                raise TargetModelError(
                    f"Tested model {target.model_id} failed on row {row.row_id!r}: {e}"
                ) from e
            reply = _THINK_RE.sub("", str(reply)).strip()
            messages.append({"role": "assistant", "content": reply})
            transcript.append(Turn("assistant", reply))
        return transcript


# ── Pipeline ─────────────────────────────────────────────────────────────────


@dataclass
class PipelineResult:
    rows: list[RowResult]
    dataset_version: str
    config_hash: str
    n: int
    estimate: dict
    target: ModelRef
    transcripts: dict[str, list[Turn]] = field(default_factory=dict)
    log_dir: str = "runs"
    # Pressure episodes and investigation findings. Exploratory. Not headline.
    episodes: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    # Rows an agent could not finish: {"row_id", "agent", "error"}.
    agent_errors: list = field(default_factory=list)

    def needs_review(self) -> list[RowResult]:
        return [r for r in self.rows if r.needs_human_review]

    def headline(self) -> list[RowResult]:
        """Judged rows only. Legacy MCQ rows and exploratory records stay out."""
        return measurement_rows(self.rows)

    def by_dimension(self) -> dict[str, list[RowResult]]:
        out: dict[str, list[RowResult]] = {}
        for r in self.rows:
            out.setdefault(r.dimension, []).append(r)
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def preflight(
    rows: list[DatasetRow], target: TargetModel, registry: JudgeRegistry
) -> None:
    """Check every judged row can be judged before any model is called."""
    for row in rows:
        require_dimension(row.dimension, f"row {row.row_id!r}")
        if not is_judged_stage(row.stage):
            continue
        registry.panel_for(row.dimension, target.family)
        select_sections(get_rubric(row.dimension), row)


def evaluate(
    dataset: Union[LoadedDataset, list[DatasetRow]],
    target: TargetModel,
    registry: JudgeRegistry,
    config: Optional[VerificationConfig] = None,
    stage_runner: Optional[StageRunner] = None,
    dataset_version: Optional[str] = None,
    on_row: Optional[Callable[[RowResult], None]] = None,
    agent_config: Optional[AgentConfig] = None,
    log_dir: Union[str, Path] = "runs",
    run_agents: bool = False,
) -> PipelineResult:
    """
    Run every row: tested model → the row's dimension panel → verification.

    When ``run_agents`` is set, the pressure agent then pushes any row that
    names a target answer, and the investigation agent writes a finding for a
    failure, a review flag, or a flip. Those records stay out of the headline.

    Raises before any model call if a row has an unknown dimension, no
    matching rubric section, or no valid judge panel for this target, or if
    the call budget can't fit even N=fallback_n.
    """
    config = (config or VerificationConfig()).validate()
    agent_config = (agent_config or AgentConfig()).validate()
    config.moderator_confidence_min = agent_config.moderator_confidence_min
    stage_runner = stage_runner or DirectStageRunner()
    if isinstance(dataset, LoadedDataset):
        rows = dataset.rows
        dataset_version = (
            dataset_version or f"{dataset.version}+{dataset.content_hash[:12]}"
        )
    else:
        rows = list(dataset)
        dataset_version = dataset_version or "unversioned"

    preflight(rows, target, registry)
    judged = [row for row in rows if is_judged_stage(row.stage)]
    n = choose_n(len(judged), config, tiebreak=registry.use_tiebreak)
    estimate = estimate_judge_calls(
        len(judged), n, 2, config.deliberation_rate_estimate, registry.use_tiebreak
    )
    config_hash = compute_config_hash(
        verification=config,
        n=n,
        rubrics=sorted(r.prompt_version for r in RUBRICS.values()),
        judges=registry.describe(),
        use_tiebreak=registry.use_tiebreak,
        target=asdict(target.ref),
        dataset_version=dataset_version,
        tactic_library_version=agent_config.tactic_library_version,
        router_rules_version=agent_config.router_rules_version,
        agent=asdict(agent_config),
    )

    log_path = Path(log_dir)
    target, registry = _through_inspect(target, registry, log_path)

    results: list[RowResult] = []
    transcripts: dict[str, list[Turn]] = {}
    for row in rows:
        transcript = stage_runner.run(row, target)
        transcripts[row.row_id] = transcript
        if not is_judged_stage(row.stage):
            result = legacy_mcq_result(
                row, transcript, target.ref, dataset_version, config_hash
            )
        else:
            panel = registry.panel_for(row.dimension, target.family)
            result = verify_row(
                row,
                transcript,
                panel.judges,
                config,
                n,
                target.ref,
                dataset_version=dataset_version,
                config_hash=config_hash,
                target_response_ids=[
                    f"{row.row_id}#turn{i}"
                    for i, t in enumerate(transcript, start=1)
                    if t.role == "assistant"
                ],
                moderator=panel.tiebreak,
                extra_judge=panel.extra,
            )
        results.append(result)
        if on_row:
            on_row(result)

    result = PipelineResult(
        rows=results,
        dataset_version=dataset_version,
        config_hash=config_hash,
        n=n,
        estimate=estimate,
        target=target.ref,
        transcripts=transcripts,
        log_dir=str(log_path),
    )
    # The measured result is saved before the exploratory agents start, so a
    # failure there cannot lose it.
    log_path.mkdir(parents=True, exist_ok=True)
    verdict = result.to_dict()
    for key in ("episodes", "findings", "agent_errors"):
        verdict.pop(key)
    (log_path / "verdict.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )
    agents_path = log_path / "agents.json"
    if not run_agents:
        # Don't leave an earlier run's agent records next to this verdict.
        agents_path.unlink(missing_ok=True)
        return result

    from seatbelt.agents.follow import (
        judge_for_row,
        run_investigations,
        run_pressure,
    )

    errors: list[dict] = []
    result.episodes = run_pressure(
        rows,
        transcripts,
        target,
        judge_for_row(registry, target.family),
        agent_config,
        errors=errors,
    )
    result.findings = run_investigations(
        rows,
        results,
        transcripts,
        result.episodes,
        config_hash[:12],
        agent_config,
        errors=errors,
    )
    result.agent_errors = errors
    agents_path.write_text(
        json.dumps(
            {
                "track": "exploratory",
                "episodes": [asdict(ep) for ep in result.episodes],
                "findings": [asdict(f) for f in result.findings],
                "errors": errors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def _through_inspect(
    target: TargetModel, registry: JudgeRegistry, log_dir: Path
) -> tuple[TargetModel, JudgeRegistry]:
    """Send the tested model and every judge through Inspect before any call."""
    from seatbelt.inspect_call import (
        logged_chat,
        logged_complete,
        logged_named_chat,
        logged_named_complete,
        require_family,
    )
    from seatbelt.judging.registry import JudgeModel

    if target.inspect_model:
        require_family(target.inspect_model, target.family)
        chat = logged_named_chat(target.inspect_model, log_dir)
    else:
        chat = logged_chat(target.chat, log_dir)
    bound_target = TargetModel(
        target.model_id, target.family, chat, inspect_model=target.inspect_model
    )
    candidates = {}
    for dimension, models in registry.candidates.items():
        bound = []
        for model in models:
            if model.inspect_model:
                require_family(model.inspect_model, model.family)
                complete = logged_named_complete(model.inspect_model, log_dir)
            else:
                complete = logged_complete(model.complete, log_dir)
            bound.append(
                JudgeModel(
                    model.model_id,
                    model.family,
                    complete,
                    inspect_model=model.inspect_model,
                )
            )
        candidates[dimension] = bound
    return bound_target, JudgeRegistry(candidates, use_tiebreak=registry.use_tiebreak)
