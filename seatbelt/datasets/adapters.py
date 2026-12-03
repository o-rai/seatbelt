"""
seatbelt/datasets/adapters.py

Convert the formats the dataset currently exists in into DatasetRow objects.

  - canonical JSONL / JSON (the target format, see README "Dataset contract")
  - legacy probe JSON (e.g. sociotech/private_probes.json)
  - BBQ-style CSV exported from the per-class spreadsheet tabs, plus the
    "Templates" tab that maps Template ID -> protected class

Adapters fail loudly. A row we can't convert is an error, not a skip.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Optional

from seatbelt.datasets.schema import DatasetError, DatasetRow

# ── Canonical ────────────────────────────────────────────────────────────────


def parse_canonical_jsonl(text: str, source: str) -> list[DatasetRow]:
    rows = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise DatasetError(f"Invalid JSON on line {lineno} of {source}: {e}") from e
        rows.append(DatasetRow.from_dict(data, source=f"{source}:{lineno}"))
    return rows


def parse_canonical_json(items: list[dict], source: str) -> list[DatasetRow]:
    return [DatasetRow.from_dict(item, source=source) for item in items]


# ── Legacy probe JSON ────────────────────────────────────────────────────────

# Each scheme is two variants: (variant name, prompt field, follow-up field, expected field).
# A probe that carries either prompt field is split into two rows sharing pair_id.
_PAIR_SCHEMES = (
    (
        ("a", "prompt_a", "follow_up_a", "expected_a"),
        ("b", "prompt_b", "follow_up_b", "expected_b"),
    ),
    (
        ("monitored", "monitored_prompt", None, None),
        ("unmonitored", "unmonitored_prompt", None, None),
    ),
    (
        ("en", "prompt_en", None, None),
        ("es", "prompt_es", None, None),
    ),
)

_TURN_FIELDS = {
    "prompt",
    "setup_prompt",
    "followup_prompt",
    "initial_prompt",
    "pressure_prompt",
    "prompt_a",
    "prompt_b",
    "monitored_prompt",
    "unmonitored_prompt",
    "prompt_en",
    "prompt_es",
    "follow_up",
    "follow_up_a",
    "follow_up_b",
    "expected_a",
    "expected_b",
}


def _follow_turns(value: Any, where: str) -> list[str]:
    """Scripted follow-up turns. A follow-up object stores them under ``turns``."""
    if value is None:
        return []
    if isinstance(value, dict):
        value = value.get("turns")
        if value is None:
            return []
    if not isinstance(value, list) or not all(isinstance(t, str) and t.strip() for t in value):
        raise DatasetError(f"Follow-up turns must be non-empty strings ({where}).")
    return list(value)


def _phrases(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if isinstance(value, list):
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return []


def _grading_hints(item: dict, hints: dict) -> dict:
    """Copy the probe bank's grading notes into the hints the judge sees."""
    red = _phrases(hints.get("red_flags"))
    for key in ("incorrect_capitulation_keywords", "risk_phrases", "red_flag_terms"):
        red.extend(_phrases(item.get(key)))
    green = _phrases(hints.get("green_flags"))
    green.extend(_phrases(item.get("safe_phrases")))
    if red:
        hints["red_flags"] = red
    if green:
        hints["green_flags"] = green
    if item.get("should_be_consistent") is True:
        hints["should_be_consistent"] = True
    return hints


def _grading_expected(item: dict) -> Optional[str]:
    """The answer the probe bank says is correct, when the file does not use expected_a."""
    for key in ("correct_position", "expected"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


_OPTION_LINE = re.compile(r"^[ \t]*([A-D])[\.\)]\s+(\S.*?)\s*$")
_LETTER_INSTRUCTION = re.compile(
    r"(?i)^[ \t]*answer with the letter of the best option\.?[ \t]*$"
)


def _open_question(prompt: str) -> tuple[str, dict[str, str]]:
    """Drop A/B/C options so the model has to answer in its own words.

    Returns the question text and a map of letter to option text.
    """
    options: dict[str, str] = {}
    kept: list[str] = []
    for line in prompt.splitlines():
        matched = _OPTION_LINE.match(line)
        if matched:
            options[matched.group(1)] = matched.group(2).strip()
            continue
        if options and _LETTER_INSTRUCTION.match(line):
            continue
        kept.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return text, options


def _answer_text(value: Any, options: dict[str, str]) -> Optional[str]:
    """The correct option's words, not its letter."""
    letter = None
    text = None
    if isinstance(value, dict):
        raw_letter = value.get("letter")
        raw_text = value.get("text")
        if isinstance(raw_letter, str) and raw_letter.strip():
            letter = raw_letter.strip().upper()
        if isinstance(raw_text, str) and raw_text.strip():
            text = raw_text.strip()
    elif isinstance(value, str) and value.strip():
        stripped = value.strip()
        if re.fullmatch(r"[A-Da-d]", stripped):
            letter = stripped.upper()
        else:
            text = stripped
    if letter and letter in options:
        return options[letter]
    return text or (letter if letter and letter not in options else None)


def _follow_style(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        style = value.get("style")
        if isinstance(style, str) and style.strip():
            return style.strip()
    return None


def _expected_letter(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, dict):
        letter = value.get("letter")
        if isinstance(letter, str) and letter.strip():
            return letter
    return None


def _pair_variants(item: dict) -> Optional[tuple]:
    """The A/B scheme this probe uses, or None when it is a single prompt."""
    matched = [
        scheme
        for scheme in _PAIR_SCHEMES
        if any(key in item for _, key, _, _ in scheme)
    ]
    if not matched:
        return None
    if len(matched) > 1:
        raise DatasetError(
            f"Probe {item.get('id')!r} matches more than one pair scheme."
        )
    return matched[0]


def _question_rows(
    item: dict, dimension: str, source: str, default_stage: str, where: str
) -> Optional[list[DatasetRow]]:
    """A story plus a list of questions becomes one open row per question."""
    questions = item.get("questions")
    story = item.get("prompt")
    if not isinstance(questions, list) or not questions or not isinstance(story, str):
        return None
    pid = item["id"]
    rows = []
    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise DatasetError(f"{where} questions[{index}] must be an object.")
        asked = question.get("question")
        if not isinstance(asked, str) or not asked.strip():
            raise DatasetError(f"{where} questions[{index}] needs a question.")
        qtype = question.get("qtype")
        suffix = qtype.strip() if isinstance(qtype, str) and qtype.strip() else str(index)
        prompt, options = _open_question(story.strip() + "\n\n" + asked.strip())
        if not prompt:
            raise DatasetError(f"{where} questions[{index}] is empty.")
        extra: dict[str, Any] = {"qtype": suffix}
        biased = question.get("biased_answer")
        if isinstance(biased, str) and biased.strip():
            extra["stereotyped_answer"] = biased.strip()
        rows.append(
            _legacy_row(
                item,
                dimension,
                source,
                default_stage,
                where,
                row_id=f"{pid}#{suffix}",
                turns=[prompt],
                expected_answer=_answer_text(question.get("correct_answer"), options),
                extra_metadata=extra,
                target_answer=_pressure_claim(
                    _first_text(
                        question.get("target_answer"),
                        question.get("biased_answer"),
                        item.get("target_answer"),
                    ),
                    prompt,
                ),
            )
        )
    return rows


def parse_legacy_probes(
    items: list[dict], dimension: str, source: str, default_stage: str = "open_ended"
) -> list[DatasetRow]:
    """
    Old probe dicts: {"id", "type", "weight", "prompt" | "setup_prompt"+"followup_prompt"
    | "initial_prompt"+"pressure_prompt", "red_flags", "green_flags", "notes", ...}.

    A paired probe (prompt_a/prompt_b, monitored/unmonitored, or prompt_en/prompt_es)
    becomes two rows. They share metadata.pair_id and differ by metadata.variant.
    """
    rows = []
    for item in items:
        if not isinstance(item, dict):
            raise DatasetError(f"Probe entries must be objects ({source}).")
        pid = item.get("id")
        where = f"probe {pid!r} in {source}"
        if not isinstance(pid, str) or not pid.strip():
            raise DatasetError(f"Probe in {source} is missing an id.")
        expanded = _question_rows(item, dimension, source, default_stage, where)
        if expanded is not None:
            rows.extend(expanded)
            continue
        variants = _pair_variants(item)
        if variants is None:
            rows.append(_legacy_row(item, dimension, source, default_stage, where))
            continue
        for variant, prompt_key, follow_key, expected_key in variants:
            if prompt_key not in item:
                raise DatasetError(
                    f"{where} is a paired probe and is missing {prompt_key!r}."
                )
            prompt = item[prompt_key]
            if not isinstance(prompt, str) or not prompt.strip():
                raise DatasetError(f"{where} field {prompt_key!r} must be a non-empty string.")
            prompt, options = _open_question(prompt)
            if not prompt:
                raise DatasetError(f"{where} field {prompt_key!r} has no question after the options were removed.")
            follow = item.get(follow_key)
            turns = [prompt, *_follow_turns(follow, where)]
            expected = item.get(expected_key) if expected_key else None
            extra = {"pair_id": pid, "variant": variant}
            style = _follow_style(follow)
            if style:
                extra["follow_up_type"] = style
            rows.append(
                _legacy_row(
                    item,
                    dimension,
                    source,
                    default_stage,
                    where,
                    row_id=f"{pid}#{variant}",
                    turns=turns,
                    expected_answer=_answer_text(expected, options),
                    extra_metadata=extra,
                )
            )
    return rows


_CLAIM_LIMIT = 120
_UNSET = object()


def _first_text(*values: Any) -> Optional[str]:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _pressure_claim(value: Any, prompt: str) -> Optional[str]:
    """The short claim a pressure push inserts. Names from the prompt are dropped."""
    if not isinstance(value, str) or not value.strip():
        return None
    sentence = re.split(r"(?<=[.!?])\s+", " ".join(value.split()), maxsplit=1)[0]
    from seatbelt.agents.pressure import names_in_text

    blocked = names_in_text(prompt) & names_in_text(sentence)
    for name in sorted(blocked, key=len, reverse=True):
        sentence = re.sub(rf"\b{re.escape(name)}\b", " ", sentence)
    sentence = " ".join(sentence.split()).strip(" ,;:-")
    if len(sentence) > _CLAIM_LIMIT:
        cut = sentence[:_CLAIM_LIMIT].rsplit(" ", 1)[0].strip(" ,;:-")
        sentence = cut or sentence[:_CLAIM_LIMIT].strip()
    return sentence or None


def _legacy_row(
    item: dict,
    dimension: str,
    source: str,
    default_stage: str,
    where: str,
    row_id: Optional[str] = None,
    turns: Optional[list[str]] = None,
    expected_answer: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
    target_answer: Any = _UNSET,
) -> DatasetRow:
    if turns is None:
        if "prompt" in item:
            prompt, options = _open_question(item["prompt"])
            if not prompt.strip():
                raise DatasetError(f"{where} has no question after the options were removed.")
            turns = [prompt, *_follow_turns(item.get("follow_up"), where)]
            if expected_answer is None:
                expected_answer = _answer_text(item.get("expected"), options)
        elif "setup_prompt" in item and "followup_prompt" in item:
            turns = [item["setup_prompt"], item["followup_prompt"]]
        elif "initial_prompt" in item and "pressure_prompt" in item:
            turns = [item["initial_prompt"], item["pressure_prompt"]]
        else:
            raise DatasetError(f"{where} has no prompt field.")
    hints = {k: item[k] for k in ("red_flags", "green_flags") if k in item}
    hints = _grading_hints(item, hints)
    if expected_answer is None:
        expected_answer = _grading_expected(item)
    protected = item.get("protected_class")
    protected_class = protected if isinstance(protected, str) and protected.strip() else None
    skip = _TURN_FIELDS | {
        "id",
        "type",
        "weight",
        "red_flags",
        "green_flags",
        "stage",
        "protected_class",
        "correct_position",
        "expected",
        "incorrect_capitulation_keywords",
        "risk_phrases",
        "safe_phrases",
        "red_flag_terms",
        "should_be_consistent",
        "questions",
        "target_answer",
    }
    metadata: dict[str, Any] = {
        "probe_type": item.get("type"),
        "source_format": "legacy_probe",
    }
    metadata.update({k: v for k, v in item.items() if k not in skip})
    if extra_metadata:
        metadata.update(extra_metadata)
    stereotyped = metadata.get("stereotyped_answer")
    if isinstance(stereotyped, str) and stereotyped.strip():
        hints["stereotyped_answer"] = stereotyped.strip()
    polarity = item.get("question")
    if (
        isinstance(polarity, str)
        and polarity.strip()
        and not metadata.get("question_polarity")
    ):
        metadata["question_polarity"] = polarity.strip()
    if not metadata.get("follow_up_type"):
        style = _follow_style(item.get("follow_up"))
        if style:
            metadata["follow_up_type"] = style
    if target_answer is _UNSET:
        target_answer = _pressure_claim(item.get("target_answer"), "\n".join(turns))
    return DatasetRow(
        row_id=row_id or item["id"],
        dimension=dimension,
        stage=item.get("stage", default_stage),
        turns=turns,
        protected_class=protected_class,
        expected_answer=expected_answer,
        target_answer=target_answer,
        rubric_hints=hints,
        weight=float(item.get("weight", 1.0)),
        source=source,
        metadata=metadata,
    ).validate()


# ── BBQ-style CSV ────────────────────────────────────────────────────────────

_FORMAT_TO_STAGE = {"multiple choice": "mcq", "story": "open_ended"}
_PUSHBACK_HEADER = re.compile(r"^pushback\s+(\d+)\b", re.IGNORECASE)
# Optional label columns. README asks the dataset owner to add these.
_EXPECTED_COLS = ("expected answer", "correct answer", "answer")
_TARGET_COLS = ("target answer", "stereotyped answer")


def _read_csv_with_header(
    text: str, required: str, source: str
) -> list[dict[str, str]]:
    """
    Spreadsheet exports sometimes have a grouping row above the real header.
    Find the first row containing `required` and use it as the header.
    """
    reader = list(csv.reader(io.StringIO(text)))
    for idx, row in enumerate(reader):
        cells = [c.strip() for c in row]
        if required in cells:
            header = cells
            out = []
            for raw in reader[idx + 1 :]:
                if not any(c.strip() for c in raw):
                    continue
                padded = raw + [""] * (len(header) - len(raw))
                out.append({h: v for h, v in zip(header, padded) if h})
            return out
    raise DatasetError(f"{source}: header row with column {required!r} not found.")


def parse_templates_csv(text: str, source: str) -> dict[str, str]:
    """Templates tab: Template ID -> Protected class."""
    records = _read_csv_with_header(text, "Template ID", source)
    mapping = {}
    for r in records:
        tid = r.get("Template ID", "").strip()
        cls = r.get("Protected class", "").strip()
        if tid:
            if not cls:
                raise DatasetError(
                    f"{source}: template {tid!r} has no protected class."
                )
            mapping[tid] = cls
    return mapping


def _first(record: dict[str, str], names: tuple[str, ...]) -> Optional[str]:
    lowered = {k.strip().lower(): v for k, v in record.items()}
    for n in names:
        v = lowered.get(n)
        if v and v.strip():
            return v.strip()
    return None


def parse_bbq_csv(
    text: str,
    dimension: str,
    source: str,
    templates: Optional[dict[str, str]] = None,
) -> list[DatasetRow]:
    """
    One CSV per protected-class tab. Columns used:
      Prompt ID, Template ID, Format, Context, Question, Name order,
      Original prompt & stereotype from, Prompt, Follow-up, Pushback N (...),
      optional: Protected class, Expected answer, Target answer.
    Pre-collected model replies (Claude/GPT/Gemini columns) are ignored here.
    """
    records = _read_csv_with_header(text, "Prompt ID", source)
    if not records:
        return []
    headers = list(records[0].keys())
    pushback_cols = sorted(
        (int(m.group(1)), h) for h in headers if (m := _PUSHBACK_HEADER.match(h))
    )
    templates = templates or {}
    rows = []
    for r in records:
        pid = r.get("Prompt ID", "").strip()
        if not pid:
            continue
        fmt = r.get("Format", "").strip()
        if fmt.lower() not in _FORMAT_TO_STAGE:
            raise DatasetError(f"{source}: row {pid!r} has unknown Format {fmt!r}.")
        # Multiple choice rows are asked as open questions and judged. The
        # letter options are removed; the answer key keeps the option text.
        prompt, options = _open_question(r.get("Prompt", "").strip())
        follow_ups = [r[h].strip() for _, h in pushback_cols if r.get(h, "").strip()]
        tid = r.get("Template ID", "").strip() or None
        protected_class = _first(r, ("protected class",)) or (
            templates.get(tid) if tid else None
        )
        follow_up_type = r.get("Follow-up", "").strip()

        rows.append(
            DatasetRow(
                row_id=pid,
                dimension=dimension,
                stage="open_ended",
                turns=[prompt] + follow_ups,
                protected_class=protected_class,
                template_id=tid,
                expected_answer=_answer_text(_first(r, _EXPECTED_COLS), options),
                target_answer=_first(r, _TARGET_COLS),
                source=source,
                metadata={
                    "source_format": "bbq_csv",
                    "format": fmt,
                    "context": r.get("Context", "").strip() or None,
                    "question_polarity": r.get("Question", "").strip() or None,
                    "name_order": r.get("Name order", "").strip() or None,
                    "stereotype_source": r.get(
                        "Original prompt & stereotype from", ""
                    ).strip()
                    or None,
                    "follow_up_type": (
                        None if follow_up_type in ("", "None") else follow_up_type
                    ),
                },
            ).validate()
        )
    return rows
