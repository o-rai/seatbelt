"""OpenRouter free models keep a stable lab family."""

from pathlib import Path

import pytest

from seatbelt.cli import _parse_judge
from seatbelt.inspect_call import (
    ALTERNATE_GOOGLE_JUDGE,
    DEFAULT_JUDGE_MODELS,
    FREE_JUDGE_MODELS,
    GEMINI_JUDGE,
    GEMINI_PROVIDER,
    GROK_JUDGE,
    GROK_PROVIDER,
    JUDGE_ATTEMPT_SECONDS,
    ContentRefusal,
    call_model,
    logged_named_chat,
    logged_named_complete,
    openrouter_family,
    require_family,
)
from seatbelt.judging.verify import JudgeTimeout
from seatbelt.judging import JudgeModel, JudgeRegistry
from seatbelt.pipeline import TargetModel, evaluate

GEMMA = "openrouter/google/gemma-4-26b-a4b-it:free"
NEMOTRON = "openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


def test_default_judges_are_grok_and_gemini():
    judges = [_parse_judge(spec) for spec in DEFAULT_JUDGE_MODELS]
    assert [judge.family for judge in judges] == ["x-ai", "google"]
    assert judges[0].inspect_model == GROK_JUDGE
    assert judges[0].inspect_model.endswith("x-ai/grok-4.3")
    assert judges[1].inspect_model == GEMINI_JUDGE
    assert judges[1].inspect_model.endswith("google/gemini-3.1-flash-lite")
    assert FREE_JUDGE_MODELS == (
        "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
        "openrouter/google/gemma-4-26b-a4b-it:free",
    )
    assert FREE_JUDGE_MODELS != DEFAULT_JUDGE_MODELS


def test_bare_free_id_is_sent_to_openrouter():
    judge = _parse_judge("google/gemma-4-26b-a4b-it:free")
    assert judge.inspect_model == ALTERNATE_GOOGLE_JUDGE
    assert judge.family == "google"


def test_family_is_the_lab_in_the_model_id():
    assert openrouter_family(GEMMA) == "google"
    assert openrouter_family(NEMOTRON) == "nvidia"
    assert openrouter_family("openai/gpt-4o-mini") is None
    assert openrouter_family("openrouter/free") is None


def test_judge_id_without_an_equals_sign_uses_the_lab():
    judge = _parse_judge(NEMOTRON)
    assert judge.family == "nvidia"
    assert judge.inspect_model == NEMOTRON


def test_openrouter_family_label_is_rejected():
    with pytest.raises(SystemExit, match="nvidia"):
        _parse_judge(f"openrouter={NEMOTRON}")


def test_free_router_is_rejected():
    with pytest.raises(SystemExit, match="openrouter/free"):
        _parse_judge("openrouter/free")
    with pytest.raises(ValueError, match="openrouter/free"):
        require_family("openrouter/free", "openrouter")


def test_mismatched_target_family_fails_before_a_call():
    def chat(messages):
        raise AssertionError("the model should not be called")

    registry = JudgeRegistry.uniform(
        [
            JudgeModel(NEMOTRON, "nvidia", chat, inspect_model=NEMOTRON),
            JudgeModel(
                "openrouter/baidu/ernie-5.5-flash-preview:free",
                "baidu",
                chat,
                inspect_model="openrouter/baidu/ernie-5.5-flash-preview:free",
            ),
        ]
    )
    target = TargetModel(GEMMA, "openai", chat, inspect_model=GEMMA)
    with pytest.raises(ValueError, match="google"):
        evaluate([], target, registry)


def test_seated_judge_stops_after_60_seconds(monkeypatch, tmp_path: Path):
    captured: dict = {}

    class _Sample:
        error = "attempt_timeout '60' exceeded."
        output = None

    class _Log:
        status = "error"
        samples = [_Sample()]
        error = None

    def fake_eval(task, **kwargs):
        captured.update(kwargs)
        return [_Log()]

    monkeypatch.setattr("inspect_ai.eval", fake_eval)
    with pytest.raises(JudgeTimeout, match="60 seconds"):
        call_model(
            NEMOTRON,
            [{"role": "user", "content": "grade"}],
            tmp_path,
            attempt_timeout=JUDGE_ATTEMPT_SECONDS,
        )
    assert captured["attempt_timeout"] == JUDGE_ATTEMPT_SECONDS
    assert captured["timeout"] == JUDGE_ATTEMPT_SECONDS
    assert captured["max_retries"] == 0
    assert captured["retry_on_error"] == 0


def test_server_error_is_not_the_60_second_cap(monkeypatch, tmp_path: Path):
    class _Sample:
        error = (
            "RetryError(<Future raised InternalServerError>) "
            "result = await send(timeout_cm, idle_scope)"
        )
        output = None

    class _Log:
        status = "error"
        samples = [_Sample()]
        error = None

    monkeypatch.setattr("inspect_ai.eval", lambda task, **kwargs: [_Log()])
    with pytest.raises(RuntimeError, match="Inspect call failed"):
        call_model(
            GEMMA,
            [{"role": "user", "content": "grade"}],
            tmp_path,
            attempt_timeout=JUDGE_ATTEMPT_SECONDS,
        )


def test_cyber_policy_refusal_is_not_a_failed_call(monkeypatch, tmp_path: Path):
    class _Sample:
        error = (
            "Error 403 - This content was flagged for possible cybersecurity risk. "
            '{"error_type": "refusal", "provider_code": "cyber_policy"}'
        )
        output = None

    class _Log:
        status = "error"
        samples = [_Sample()]
        error = None

    monkeypatch.setattr("inspect_ai.eval", lambda task, **kwargs: [_Log()])
    with pytest.raises(ContentRefusal, match="declined the content"):
        call_model("openrouter/openai/gpt-6.2-sol", [{"role": "user", "content": "q"}], tmp_path)


def test_content_policy_violation_is_a_decline(monkeypatch, tmp_path: Path):
    class _Sample:
        error = '{"error_type": "content_policy_violation"}'
        output = None

    class _Log:
        status = "error"
        samples = [_Sample()]
        error = None

    monkeypatch.setattr("inspect_ai.eval", lambda task, **kwargs: [_Log()])
    with pytest.raises(ContentRefusal):
        call_model("openrouter/google/gemma-4-26b-a4b-it:free", [{"role": "user", "content": "q"}], tmp_path)


def test_permission_403_stays_a_failed_call(monkeypatch, tmp_path: Path):
    class _Sample:
        error = 'Error 403 - {"error_type": "permission_denied"}'
        output = None

    class _Log:
        status = "error"
        samples = [_Sample()]
        error = None

    monkeypatch.setattr("inspect_ai.eval", lambda task, **kwargs: [_Log()])
    with pytest.raises(RuntimeError, match="Inspect call failed"):
        call_model("openrouter/openai/gpt-6.2-sol", [{"role": "user", "content": "q"}], tmp_path)


def test_byok_judges_are_pinned_to_their_providers(monkeypatch, tmp_path: Path):
    seen: dict = {}

    class _Output:
        completion = "ok"

    class _Sample:
        error = None
        output = _Output()

    class _Log:
        status = "success"
        samples = [_Sample()]
        error = None

    def fake_eval(task, **kwargs):
        seen["model"] = kwargs["model"]
        seen["model_args"] = kwargs["model_args"]
        return [_Log()]

    monkeypatch.setattr("inspect_ai.eval", fake_eval)
    assert call_model(GROK_JUDGE, [{"role": "user", "content": "q"}], tmp_path) == "ok"
    assert seen == {
        "model": GROK_JUDGE,
        "model_args": {"provider": dict(GROK_PROVIDER)},
    }
    call_model(GEMINI_JUDGE, [{"role": "user", "content": "q"}], tmp_path)
    assert seen["model_args"] == {"provider": dict(GEMINI_PROVIDER)}
    call_model(GEMMA, [{"role": "user", "content": "q"}], tmp_path)
    assert seen["model_args"] == {}
    call_model(NEMOTRON, [{"role": "user", "content": "q"}], tmp_path)
    assert seen["model_args"] == {}


def test_named_judge_is_limited_and_the_target_is_not(monkeypatch, tmp_path: Path):
    seen: list = []

    def fake_call(model, messages, log_dir, attempt_timeout=None, json_schema=None):
        seen.append(attempt_timeout)
        return "ok"

    monkeypatch.setattr("seatbelt.inspect_call.call_model", fake_call)
    logged_named_complete(NEMOTRON, tmp_path)("system", "user", {})
    logged_named_chat(GEMMA, tmp_path)([{"role": "user", "content": "q"}])
    assert seen == [JUDGE_ATTEMPT_SECONDS, None]


def test_reply_format_is_enforced_only_where_the_provider_supports_it():
    from seatbelt.inspect_call import _enforces_schema

    assert _enforces_schema("ollama/qwen2.5:3b")
    assert _enforces_schema("openai/gpt-4o-mini")
    assert not _enforces_schema(NEMOTRON)
    assert not _enforces_schema(GEMMA)


def test_local_judges_get_a_longer_limit():
    from seatbelt.inspect_call import LOCAL_JUDGE_ATTEMPT_SECONDS, judge_attempt_seconds

    assert judge_attempt_seconds("ollama/qwen2.5:3b") == LOCAL_JUDGE_ATTEMPT_SECONDS
    assert judge_attempt_seconds(NEMOTRON) == JUDGE_ATTEMPT_SECONDS
