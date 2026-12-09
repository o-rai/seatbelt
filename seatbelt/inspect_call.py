"""
Every model call in a measurement run goes through Inspect AI.

``evaluate`` wraps the tested model and each judge with these helpers. A
callable (the fakes in the tests, or a custom client) is invoked from inside
an Inspect ``mockllm`` model, so the call is still written to an ``.eval``
log. A named model such as ``openai/gpt-4o-mini`` or
``openrouter/x-ai/grok-4.3`` is called directly.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Callable, Union
from uuid import uuid4

Message = dict
ChatFn = Callable[[list[Message]], str]
CompleteFn = Callable[[str, str, dict], str]
ModelRef = Union[str, Any]

# Grok is called through OpenRouter. The key lives on the OpenRouter account
# as a bring-your-own key, so this process never reads GROK_API_KEY.
GROK_JUDGE = "openrouter/x-ai/grok-4.3"
# Pin the xAI endpoint and refuse every other provider. Within xAI, the key
# saved on the OpenRouter account is tried before shared capacity.
GROK_PROVIDER = {"only": ["xai"], "allow_fallbacks": False}
# A paid Gemini model. A Google AI Studio key on the OpenRouter account covers
# closed-weight Gemini models. The :free Gemma ids stay on the free route.
GEMINI_JUDGE = "openrouter/google/gemini-3.1-flash-lite"
GEMINI_PROVIDER = {"only": ["google-ai-studio"], "allow_fallbacks": False}
# The two judges. Families differ, so each can grade the other lab's model.
DEFAULT_JUDGE_MODELS = (
    GROK_JUDGE,
    GEMINI_JUDGE,
)
# Free panel, kept and unused. Set DEFAULT_JUDGE_MODELS to FREE_JUDGE_MODELS
# to grade with these again.
NEMOTRON_FREE_JUDGE = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"
GEMMA_FREE_JUDGE = "openrouter/google/gemma-4-26b-a4b-it:free"
FREE_JUDGE_MODELS = (
    NEMOTRON_FREE_JUDGE,
    GEMMA_FREE_JUDGE,
)
ALTERNATE_GOOGLE_JUDGE = GEMMA_FREE_JUDGE
# A seated judge that has not answered by now is stopped. The other judge
# still grades, and the row is marked for review.
JUDGE_ATTEMPT_SECONDS = 60
# A local judge shares one machine with the other local models. Loading it
# back into memory takes most of a minute on a small laptop, so it gets longer.
LOCAL_JUDGE_ATTEMPT_SECONDS = 240


# A small local judge can loop, quoting the reply over and over until the time
# limit. A grade fits well inside this. A cut-off reply fails to parse and is
# asked again at once, instead of after minutes.
LOCAL_JUDGE_MAX_TOKENS = 1024


def judge_attempt_seconds(model: str) -> int:
    return LOCAL_JUDGE_ATTEMPT_SECONDS if model.startswith("ollama/") else JUDGE_ATTEMPT_SECONDS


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


def openrouter_model_args(model: ModelRef) -> dict:
    """Pin a bring-your-own-key provider. Other models are left to OpenRouter."""
    if isinstance(model, str) and model.startswith("openrouter/x-ai/"):
        return {"provider": dict(GROK_PROVIDER)}
    if (
        isinstance(model, str)
        and model.startswith("openrouter/google/")
        and not model.endswith(":free")
    ):
        return {"provider": dict(GEMINI_PROVIDER)}
    return {}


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


class ContentRefusal(RuntimeError):
    """The provider declined the prompt and returned no completion."""


def _call_timed_out(detail: object) -> bool:
    """The 60-second cap fired. A server error whose traceback mentions timeout is not this."""
    text = str(detail).lower()
    return "attempttimeouterror" in text or "attempt_timeout" in text


# OpenRouter's typed errors. The same two values cover every lab: a model
# refusal reported as an error, or a filter beside the model.
_CONTENT_DECLINE = re.compile(
    r"""["']?error_type["']?\s*[:=]\s*["']?(?:refusal|content_policy_violation)["']?""",
    re.IGNORECASE,
)


def _is_content_refusal(detail: object) -> bool:
    """True when the provider declined the content and returned no completion."""
    return _CONTENT_DECLINE.search(str(detail)) is not None


def call_model(
    model: ModelRef,
    messages: list[Message],
    log_dir: Path,
    attempt_timeout: int | None = None,
    json_schema: dict | None = None,
) -> str:
    """One Inspect eval, one sample, one completion. The log lands in ``log_dir``.

    ``json_schema`` is sent as a structured-output constraint to providers
    that enforce one (local Ollama and OpenAI). Small local judges drop
    required fields unless the format is enforced.

    ``attempt_timeout`` is the seated-judge limit, in seconds. The call is not
    retried: when it expires, the caller stops that judge and keeps going.
    """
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
    limits: dict[str, Any] = {}
    if attempt_timeout is not None:
        limits = {
            "timeout": attempt_timeout,
            "attempt_timeout": attempt_timeout,
            "max_retries": 0,
            "retry_on_error": 0,
        }
    if json_schema is not None and isinstance(model, str) and model.startswith("ollama/"):
        limits["max_tokens"] = LOCAL_JUDGE_MAX_TOKENS
    if json_schema is not None and _enforces_schema(model):
        from inspect_ai.model import ResponseSchema
        from inspect_ai.util import JSONSchema

        limits["response_schema"] = ResponseSchema(
            name="verdict",
            json_schema=JSONSchema.model_validate(json_schema),
            strict=False,
        )
    logs = inspect_eval(
        task,
        model=model,
        model_args=openrouter_model_args(model),
        log_dir=str(log_dir),
        display="none",
        log_level="warning",
        **limits,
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
        if attempt_timeout is not None and _call_timed_out(detail):
            from seatbelt.judging.verify import JudgeTimeout

            raise JudgeTimeout(
                f"seated judge did not answer within {attempt_timeout} seconds"
            )
        if _is_content_refusal(detail):
            raise ContentRefusal(
                "provider declined the content and returned no completion"
            )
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
    lock = threading.Lock()

    def wrapped(system: str, user: str, schema: dict) -> str:
        with lock:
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


def _enforces_schema(model: ModelRef) -> bool:
    """Providers whose structured output is sent. OpenRouter routes stay prompt-only."""
    return isinstance(model, str) and model.startswith(("ollama/", "openai/"))


def logged_named_complete(model_name: str, log_dir: Path) -> CompleteFn:
    def wrapped(system: str, user: str, schema: dict) -> str:
        return call_model(
            model_name,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            log_dir,
            attempt_timeout=judge_attempt_seconds(model_name),
            json_schema=schema,
        )

    return wrapped
