"""OpenRouter free models keep a stable lab family."""

import pytest

from seatbelt.cli import _parse_judge
from seatbelt.inspect_call import (
    ALTERNATE_GOOGLE_JUDGE,
    DEFAULT_JUDGE_MODELS,
    openrouter_family,
    require_family,
)
from seatbelt.judging import JudgeModel, JudgeRegistry
from seatbelt.pipeline import TargetModel, evaluate

GEMMA = "openrouter/google/gemma-4-26b-a4b-it:free"
NEMOTRON = "openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


def test_default_judges_are_nemotron_ultra_and_gemma_31b():
    judges = [_parse_judge(spec) for spec in DEFAULT_JUDGE_MODELS]
    assert [judge.family for judge in judges] == ["nvidia", "google"]
    assert judges[0].inspect_model.endswith("nemotron-3-ultra-550b-a55b:free")
    assert judges[1].inspect_model.endswith("gemma-4-31b-it:free")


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
