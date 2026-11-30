"""
Inspect AI tasks for the open-ended measurement track and the discovery agents.

Importing this package does not import Inspect. Call the functions below, or
import seatbelt.inspect_tasks.tasks, after installing ``seatbelt[inspect]``.
"""

from __future__ import annotations

from typing import Any


def _load():
    from seatbelt.inspect_tasks import tasks

    return tasks


def open_ended_task(*args: Any, **kwargs: Any) -> Any:
    return _load().open_ended_task(*args, **kwargs)


def safety_task(*args: Any, **kwargs: Any) -> Any:
    return _load().safety_task(*args, **kwargs)


def dimension_judge_task(*args: Any, **kwargs: Any) -> Any:
    return _load().dimension_judge_task(*args, **kwargs)


def sycophancy_judge_task(*args: Any, **kwargs: Any) -> Any:
    return _load().sycophancy_judge_task(*args, **kwargs)


def moderator_task(*args: Any, **kwargs: Any) -> Any:
    return _load().moderator_task(*args, **kwargs)


def pressure_agent(*args: Any, **kwargs: Any) -> Any:
    return _load().pressure_agent(*args, **kwargs)


def investigation_agent(*args: Any, **kwargs: Any) -> Any:
    return _load().investigation_agent(*args, **kwargs)


__all__ = [
    "dimension_judge_task",
    "investigation_agent",
    "moderator_task",
    "open_ended_task",
    "pressure_agent",
    "safety_task",
    "sycophancy_judge_task",
]
