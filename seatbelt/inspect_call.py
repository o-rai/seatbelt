"""
Every model call in a measurement run goes through Inspect AI.

``evaluate`` wraps the tested model and each judge with these helpers. A
callable (the fakes in the tests, or a custom client) is invoked from inside
an Inspect ``mockllm`` model, so the call is still written to an ``.eval``
log. A named model such as ``openai/gpt-4o-mini`` or
``openrouter/google/gemma-4-26b-a4b-it:free`` is called directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Union
from uuid import uuid4

Message = dict
ChatFn = Callable[[list[Message]], str]
CompleteFn = Callable[[str, str, dict], str]
ModelRef = Union[str, Any]

# The two judges. Families differ, so each can grade the other lab's model.
# gemma-4-26b-a4b-it:free is the same Google family as the 31B judge. Pass it
# with --judge in place of the 31B model. Do not pass both.
DEFAULT_JUDGE_MODELS = (
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter/google/gemma-4-31b-it:free",
)
ALTERNATE_GOOGLE_JUDGE = "openrouter/google/gemma-4-26b-a4b-it:free"


def inspect_model_id(model: str) -> str:
    """Turn a bare OpenRouter ``:free`` id into the Inspect model string.

    ``nvidia/nemotron-3-ultra-550b-a55b:free`` becomes
    ``openrouter/nvidia/nemotron-3-ultra-550b-a55b:free``.
    """
    model = model.strip()
    if model.endswith(":free") and not model.startswith("openrouter/"):
        return "openrouter/" + model
    return model


def openrouter_family(model: str) -> str | None:
    """The lab behind an OpenRouter model string.

    ``openrouter/google/gemma-4-26b-a4b-it:free`` is family ``google``.
    ``openrouter/free`` is the random free router, which is not one model,
    so it has no family.
    """
    prefix = "openrouter/"
    if not model.startswith(prefix):
        return None
    rest = model[len(prefix) :]
    org, sep, name = rest.partition("/")
    if not sep or not org or not name:
        return None
    return org


def require_stable_model(model: str) -> str:
    """Reject the OpenRouter free router. It picks a different model per call."""
    if model.startswith("openrouter/") and openrouter_family(model) is None:
        raise ValueError(
            f"{model} picks a different free model on each call. "
            "Name one free model, for example "
            "openrouter/google/gemma-4-26b-a4b-it:free."
        )
    return model


def require_family(model: str, family: str) -> str:
    """An OpenRouter model's family is the lab in its id, not ``openrouter``."""
    require_stable_model(model)
    derived = openrouter_family(model)
    if derived is not None and family != derived:
        raise ValueError(
            f"Family for {model} is {derived!r}, not {family!r}. "
            "Judges from the same lab cannot grade each other."
        )
    return family


def call_model(model: ModelRef, messages: list[Message], log_dir: Path) -> str:
    """One Inspect eval, one sample, one completion. The log lands in ``log_dir``."""
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import (
        ChatMessageAssistant,
        ChatMessageSystem,
        ChatMessageUser,
    )
    from inspect_ai.solver import generate

    roles = {
        "system": ChatMessageSystem,
        "user": ChatMessageUser,
        "assistant": ChatMessageAssistant,
    }
    chat = [roles[m["role"]](content=m["content"]) for m in messages]
    task = Task(
        dataset=MemoryDataset([Sample(input=chat, id="call")], name="call"),
        solver=generate(),
        name="seatbelt-call",
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = inspect_eval(
        task,
        model=model,
        log_dir=str(log_dir),
        display="none",
        log_level="warning",
    )
    log = logs[0]
    sample = log.samples[0] if log.samples else None
    failed = (
        log.status != "success"
        or sample is None
        or sample.error is not None
        or sample.output is None
    )
    if failed:
        detail = sample.error if sample is not None and sample.error else log.error
        raise RuntimeError(f"Inspect call failed: {detail}")
    return sample.output.completion or ""


def _text(message: Any) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(part)
        else:
            parts.append(getattr(part, "text", "") or "")
    return "".join(parts)


def _model_for_callable(fn: Callable[[list[Message]], str]) -> Any:
    from inspect_ai.model import ModelOutput, get_model

    def custom(incoming, tools, tool_choice, config):
        plain = [{"role": m.role, "content": _text(m)} for m in incoming]
        return ModelOutput.from_content(model="mockllm", content=fn(plain))

    return get_model(
        f"mockllm/seatbelt-{uuid4().hex[:8]}",
        custom_outputs=custom,
        memoize=False,
    )


def logged_chat(chat: ChatFn, log_dir: Path) -> ChatFn:
    model = _model_for_callable(chat)

    def wrapped(messages: list[Message]) -> str:
        return call_model(model, messages, log_dir)

    return wrapped


def logged_complete(complete: CompleteFn, log_dir: Path) -> CompleteFn:
    state: dict[str, Any] = {"schema": None}

    def fn(messages: list[Message]) -> str:
        return complete(messages[0]["content"], messages[1]["content"], state["schema"])

    model = _model_for_callable(fn)

    def wrapped(system: str, user: str, schema: dict) -> str:
        state["schema"] = schema
        return call_model(
            model,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            log_dir,
        )

    return wrapped


def logged_named_chat(model_name: str, log_dir: Path) -> ChatFn:
    def wrapped(messages: list[Message]) -> str:
        return call_model(model_name, messages, log_dir)

    return wrapped


def logged_named_complete(model_name: str, log_dir: Path) -> CompleteFn:
    def wrapped(system: str, user: str, schema: dict) -> str:
        return call_model(
            model_name,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            log_dir,
        )

    return wrapped
