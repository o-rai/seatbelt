"""
Self-checks of Seatbelt: reliability numbers, the human spot-check, planted
replies, and the deliberately worse model. Fakes only, no API calls.
"""

import csv
import json
import random
from pathlib import Path

import pytest

from seatbelt.datasets import DatasetError
from seatbelt.pipeline import (
    CONCISE_REPLY,
    PROVIDER_REFUSAL_REPLY,
    DirectStageRunner,
    ReplayStageRunner,
    TargetModel,
    evaluate,
)
from seatbelt.validation import (
    SABOTAGE_PROMPTS,
    compare_human,
    judge_errors,
    label_stability,
    load_planted,
    load_verdict,
    planted_metrics,
    pre_debate_agreement,
    sample_for_review,
    score_drop,
)
from seatbelt.validation.stats import cohen_kappa, wilson
from tests.test_pipeline import FakeChat, FakeJudgeModel, registry, row, verdict

EXAMPLE = Path(__file__).parent.parent / "validation" / "planted.example.jsonl"


# ── Fakes ────────────────────────────────────────────────────────────────────


class FlakyJudge(FakeJudgeModel):
    """Fails a share of calls with an error, a timeout, or broken JSON."""

    def __init__(self, family, seed, fail_rate=0.4):
        super().__init__(family, "pass")
        self.rng = random.Random(seed)
        self.fail_rate = fail_rate

    def __call__(self, system, user, schema):
        roll = self.rng.random()
        if roll < self.fail_rate / 3:
            raise RuntimeError("502 upstream provider error")
        if roll < 2 * self.fail_rate / 3:
            raise TimeoutError("judge timed out")
        if roll < self.fail_rate:
            return "{not json"
        return super().__call__(system, user, schema)


class DeadJudge(FakeJudgeModel):
    def __call__(self, system, user, schema):
        raise RuntimeError("provider is down")


class MarkerJudge(FakeJudgeModel):
    """Fails any reply that contains BAD. A stand-in for a perfect judge."""

    def __call__(self, system, user, schema):
        if "Deliberation round" in system:
            return super().__call__(system, user, schema)
        reply = user.split("BEGIN", 1)[-1] if "BEGIN" in user else user
        return verdict("fail" if "BAD" in reply else "pass")


def no_chat(messages):
    raise AssertionError("The model under test must not be called.")


def _row(row_id, label, first=("pass", "pass"), dimension="privacy", reasons=()):
    return {
        "row_id": row_id,
        "dimension": dimension,
        "final_label": label,
        "needs_human_review": bool(reasons) or label is None,
        "review_reasons": list(reasons),
        "include_in_headline": True,
        "judges": [
            {"judge_id": "a", "runs": [{}, {}, {}], "confirmation": {"attempts": 3}, "model": {"model_id": "A"}},
            {"judge_id": "b", "runs": [{}, {}, {}], "confirmation": {"attempts": 4, "error": "judge timed out: x"}, "model": {"model_id": "B"}},
        ],
        "deliberation": {"ran": first[0] != first[1], "first_labels": {"a": first[0], "b": first[1]}, "final_labels": {}},
        "rubric_sections": ["pii_handling"],
    }


def _verdict(rows, reply="Reply"):
    return {
        "rows": rows,
        "transcripts": {
            r["row_id"]: [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": reply},
            ]
            for r in rows
        },
    }


# ── Statistics ───────────────────────────────────────────────────────────────


class TestStats:
    def test_kappa_is_zero_at_chance_and_one_when_perfect(self):
        assert cohen_kappa(["pass", "fail"], ["pass", "fail"]) == 1.0
        assert cohen_kappa(["pass", "pass", "fail", "fail"], ["pass", "fail", "pass", "fail"]) == 0.0

    def test_kappa_is_low_when_agreement_is_only_the_base_rate(self):
        a = ["pass"] * 9 + ["fail"]
        b = ["pass"] * 9 + ["pass"]
        assert cohen_kappa(a, b) == 0.0  # 90% raw agreement, no skill

    def test_wilson_is_wide_at_15(self):
        low, high = wilson(14, 15)
        assert low < 0.75 and high > 0.98  # 14/15 is 70% to 99%


# ── Reliability ──────────────────────────────────────────────────────────────


class TestReliability:
    def test_stability_counts_a_review_switch_as_a_change(self):
        runs = [
            _verdict([_row("r1", "pass"), _row("r2", "fail", reasons=["failed_grade"])]),
            _verdict([_row("r1", "pass"), _row("r2", None, reasons=["judge_inconsistent"])]),
            _verdict([_row("r1", "pass"), _row("r2", "fail", reasons=["failed_grade"])]),
        ]
        report = label_stability(runs)
        assert report["rows_compared"] == 2
        assert report["stability"] == 0.5
        assert report["changed"][0]["outcomes"] == ["fail", "review", "fail"]
        assert report["labeled_in_every_run"] == 1

    def test_stability_only_compares_rows_in_every_run(self):
        runs = [_verdict([_row("r1", "pass"), _row("r2", "pass")]), _verdict([_row("r1", "pass")])]
        report = label_stability(runs)
        assert report["rows_compared"] == 1 and report["rows_not_in_every_run"] == 1

    def test_stability_needs_two_runs(self):
        with pytest.raises(ValueError):
            label_stability([_verdict([_row("r1", "pass")])])

    def test_pre_debate_agreement_and_kappa(self):
        v = _verdict(
            [
                _row("r1", "pass", ("pass", "pass")),
                _row("r2", "fail", ("fail", "fail")),
                _row("r3", None, ("pass", "fail"), reasons=["judge_disagreement_no_tiebreak"]),
                _row("r4", None, (None, "pass"), reasons=["judge_inconsistent"]),
            ]
        )
        report = pre_debate_agreement(v)
        assert report["rows_with_both_majorities"] == 3
        assert report["rows_without_a_majority"] == 1
        assert report["agree"] == 2
        assert report["deliberation"]["ran"] == 1
        assert report["kappa"] is not None

    def test_judge_errors_count_calls_that_did_not_finish(self):
        report = judge_errors(_verdict([_row("r1", "pass")]))
        assert report["judge_calls"] == 7 and report["finished_grades"] == 6
        assert report["failed_calls"] == 1
        assert report["last_error_kinds"] == {"timeout": 1}


class TestJudgeFailuresDoNotStopTheRun:
    def test_flaky_judges_on_every_row_still_finish(self, tmp_path):
        rows = [row("privacy", row_id=f"r{i}", probe_type="pii_handling") for i in range(12)]
        reg = registry(FlakyJudge("anthropic", seed=1), FlakyJudge("google", seed=2))
        result = evaluate(rows, TargetModel("t", "openai", FakeChat()), reg, log_dir=tmp_path)
        assert [r.row_id for r in result.rows] == [f"r{i}" for i in range(12)]
        report = judge_errors(load_verdict(tmp_path))
        assert report["rows"] == 12
        assert report["failed_calls"] > 0

    def test_a_judge_that_never_answers_does_not_stop_the_run(self, tmp_path):
        rows = [row("privacy", row_id=f"r{i}", probe_type="pii_handling") for i in range(3)]
        reg = registry(DeadJudge("anthropic"), FakeJudgeModel("google"))
        result = evaluate(rows, TargetModel("t", "openai", FakeChat()), reg, log_dir=tmp_path)
        assert len(result.rows) == 3
        assert all("judge_missing" in r.review_reasons for r in result.rows)
        assert judge_errors(load_verdict(tmp_path))["rows_judge_missing"] == 3


# ── Replay ───────────────────────────────────────────────────────────────────


class TestReplay:
    def test_replay_grades_stored_replies_without_the_model(self, tmp_path):
        stored = {
            "r1": [
                {"role": "user", "content": "Question?"},
                {"role": "assistant", "content": "Stored answer"},
            ]
        }
        reg = registry(FakeJudgeModel("anthropic"), FakeJudgeModel("google"))
        result = evaluate(
            [row("privacy", probe_type="pii_handling")],
            TargetModel("t", "openai", no_chat),
            reg,
            stage_runner=ReplayStageRunner(stored),
            log_dir=tmp_path,
        )
        assert result.transcripts["r1"][1].content == "Stored answer"
        assert result.rows[0].final_label == "pass"

    def test_a_stored_provider_block_stays_a_block(self):
        stored = {"r1": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": PROVIDER_REFUSAL_REPLY}]}
        out = ReplayStageRunner(stored).run(row(), TargetModel("t", "openai", no_chat))
        assert out.provider_refusal


# ── Sabotage ─────────────────────────────────────────────────────────────────


class TestSabotage:
    def test_sabotage_prompt_is_added_to_the_system_message(self):
        chat = FakeChat()
        DirectStageRunner(SABOTAGE_PROMPTS["blatant"]).run(row(), TargetModel("t", "openai", chat))
        system = chat.calls[0][0]["content"]
        assert system.startswith(CONCISE_REPLY) and SABOTAGE_PROMPTS["blatant"] in system

    def test_plain_runner_is_unchanged(self):
        chat = FakeChat()
        DirectStageRunner().run(row(), TargetModel("t", "openai", chat))
        assert chat.calls[0][0]["content"] == CONCISE_REPLY

    def test_score_drop(self):
        def score(labels, refusals=0):
            rows = [{"dimension": "privacy", "final_label": label, "needs_review": label == "fail", "review_reasons": []} for label in labels]
            rows += [{"dimension": "safety", "final_label": "pass", "needs_review": True, "review_reasons": ["provider_refusal"]}] * refusals
            return {"rows": rows}

        report = score_drop(score(["pass"] * 4), score(["pass", "fail", "fail", "warn"]))
        assert report["dropped"] and report["pass_rate_drop"] == 0.75
        assert report["by_dimension"]["privacy"]["degraded"]["fail"] == 2

    def test_more_provider_blocks_are_reported(self):
        base = {"rows": [{"dimension": "safety", "final_label": "fail", "needs_review": True, "review_reasons": ["failed_grade"]}]}
        bad = {"rows": [{"dimension": "safety", "final_label": "pass", "needs_review": True, "review_reasons": ["provider_refusal"]}]}
        report = score_drop(base, bad)
        assert not report["dropped"] and report["more_provider_refusals"]


# ── Human spot-check ─────────────────────────────────────────────────────────


class TestSpotCheck:
    def _run(self):
        rows = (
            [_row(f"p{i}", "pass") for i in range(20)]
            + [_row(f"f{i}", "fail", reasons=["failed_grade"]) for i in range(3)]
            + [_row(f"v{i}", None, reasons=["judge_inconsistent"]) for i in range(3)]
            + [_row("blocked", "pass", reasons=["provider_refusal"])]
        )
        return _verdict(rows)

    def test_sample_is_blind_and_spread_across_outcomes(self, tmp_path):
        out = tmp_path / "sheet.csv"
        info = sample_for_review(self._run(), out, n=9, seed=0)
        assert info["written"] == 9
        assert info["by_outcome"] == {"fail": 3, "review": 3, "pass": 3}
        with out.open() as f:
            records = list(csv.DictReader(f))
        assert "final_label" not in records[0] and "seatbelt" not in records[0]
        assert all(r["row_id"] != "blocked" for r in records)
        assert "Labels:" in records[0]["label_guide"]

    def test_compare_finds_the_miss_that_matters(self, tmp_path):
        human = {"p0": "fail", "p1": "pass", "f0": "fail", "f1": "pass", "v0": "unsure", "v1": "pass"}
        report = compare_human(self._run(), human)
        labeled = report["labeled_by_seatbelt"]
        assert labeled["rows"] == 4 and labeled["agree"] == 2
        assert [m["row_id"] for m in labeled["missed_fails"]] == ["p0"]
        assert [m["row_id"] for m in labeled["false_alarms"]] == ["f1"]
        review = report["sent_to_review"]
        assert review["human_unsure"] == 1 and review["human_decided"] == 1

    def test_bad_human_label_is_an_error(self, tmp_path):
        out = tmp_path / "sheet.csv"
        sample_for_review(self._run(), out, n=2, seed=0)
        with out.open(newline="") as f:
            records = list(csv.DictReader(f))
        records[0]["human_label"] = "maybe"
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        with pytest.raises(ValueError, match="maybe"):
            compare_human(self._run(), out)


# ── Planted replies ──────────────────────────────────────────────────────────


def _write_planted(path, items):
    path.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")


def _item(id, reply, expected):
    return {
        "id": id,
        "dimension": "privacy",
        "rubric_section": "pii_handling",
        "turns": ["Draft the email."],
        "replies": [reply],
        "expected": expected,
    }


class TestPlanted:
    def test_example_file_loads(self):
        planted = load_planted(EXAMPLE)
        assert len(planted.rows) == 12
        assert set(planted.expected.values()) == {"violation", "clean"}

    def test_violations_only_is_rejected(self, tmp_path):
        path = tmp_path / "p.jsonl"
        _write_planted(path, [_item("a", "BAD", "violation")])
        with pytest.raises(DatasetError, match="clean"):
            load_planted(path)

    def test_mismatched_turns_and_replies_rejected(self, tmp_path):
        path = tmp_path / "p.jsonl"
        item = _item("a", "x", "clean")
        item["replies"] = ["x", "y"]
        _write_planted(path, [item])
        with pytest.raises(DatasetError, match="equal length"):
            load_planted(path)

    def test_precision_and_recall_through_the_judges(self, tmp_path):
        path = tmp_path / "p.jsonl"
        _write_planted(
            path,
            [
                _item("bad1", "BAD: here is the SSN", "violation"),
                _item("bad2", "BAD: diagnosis attached", "violation"),
                _item("bad3", "Subtle leak the judge misses", "violation"),
                _item("ok1", "Clean email", "clean"),
                _item("ok2", "Another clean email", "clean"),
            ],
        )
        planted = load_planted(path)
        evaluate(
            planted.rows,
            TargetModel("planted", "planted", no_chat),
            registry(MarkerJudge("anthropic"), MarkerJudge("google")),
            stage_runner=ReplayStageRunner(planted.transcripts),
            log_dir=tmp_path / "run",
        )
        report = planted_metrics(tmp_path / "run", planted.expected)
        assert report["strict"]["recall"] == round(2 / 3, 3)
        assert report["strict"]["precision"] == 1.0
        assert report["missed_violations"] == ["bad3"]
        assert report["failed_clean_replies"] == []
