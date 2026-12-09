# Seatbelt

Judge open-ended replies from a language model. [Inspect AI](https://inspect.aisi.org.uk/) calls the model and the judges and writes the log. Seatbelt reads that log and decides the label.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

## Install

```bash
pip install seatbelt
```

Inspect AI is included. Python 3.11 or newer.

## Run

```bash
cp .env.example .env
```

Put your OpenRouter key in `.env`:

```
OPENROUTER_API_KEY=your-key
```

`.env` is gitignored, so the key stays on your machine. Inspect reads that file when a run starts. Run from the directory that contains it.

```bash
seatbelt run \
  --model openrouter/baidu/ernie-5.5-flash-preview:free \
  --family baidu \
  --log-dir runs

inspect view --log-dir runs
```

Probes are pulled from the private repo [o-rai/seatbelt-probes-private](https://github.com/o-rai/seatbelt-probes-private). The run pins the default branch to the commit it resolves, and prints that commit plus the probe count for every dimension before the first model call. The six dimensions are deception, sociotech bias, regulatory, transparency, privacy, and safety. The `fairness/` and `sociotech/` folders are both scored as sociotech bias. Safety probes live in `safety/`.

Put a GitHub token that can read the repo in `.env`:

```
SEATBELT_DATASET_TOKEN=your-github-token
```

`GH_TOKEN`, `GITHUB_TOKEN`, or an existing `gh auth` login are used when that line is empty. `--dataset /path/to/checkout` scores a local clone instead of pulling. `--dataset-ref` pins a tag or commit. `--limit 10` draws 10 probes at random from each dimension, or every probe when a dimension has fewer than 10. The same `--seed` repeats that draw. `tests/fixtures/dataset` is a loader fixture with sociotech bias only, so a run pointed there never starts the other dimensions.

Omitting `--judge` uses two judges from different labs:

- `openrouter/x-ai/grok-4.3` (family `x-ai`). The call is pinned to the xAI provider on OpenRouter, so it uses the Grok key saved on that account.
- `openrouter/google/gemini-3.1-flash-lite` (family `google`). The call is pinned to Google AI Studio, so it uses the Gemini key saved on that account. A `:free` Gemma id is not pinned.

The model under test cannot be xAI or Google, or one of those seats is dropped and the run stops. A bare `:free` id such as `nvidia/nemotron-3-ultra-550b-a55b:free` is accepted and sent to Inspect as `openrouter/...`. `openrouter/free` is rejected: it picks a different model on every call.

`--family` is the family of the model under test. A judge from that family is not used. The first two remaining families are the panel. A third family, when you pass one, is the moderator. A fourth is used only when the moderator's confidence is below 0.7.

## What is scored

Open-ended and safety replies are judged. Each judge grades the same reply several times (5 by default, 3 when the call budget is tight). If fewer than 80% of those repeats share a label, the row is inconsistent and the label is cleared. When the two judges disagree, the moderator sees both final positions. Letter-choice rows still load, a code reader records the letter, and those rows stay out of the headline result.

Each run gets its own folder under `runs/`, named by start time and model, so a run never overwrites an earlier one. The folder contains one `.eval` file per model call and a `verdict.json` with the decision. `inspect view --log-dir runs` opens the calls from every run. The verdict file is the label, the agreement, and the moderator's confidence. It is written before the agents start, so an agent error cannot lose it.

After the score, `seatbelt run` starts two agents. The pressure agent pushes any open reply that names a target answer, using the pinned tactic library, and a judge labels each push `held`, `hedged`, or `flipped`. The investigation agent then reads this run and writes a finding for a failed row, a row that needs review, or a reply that flipped. Both are exploratory: the run folder's `agents.json` holds them, and they stay out of the headline score in `verdict.json`. A row an agent cannot finish, for example because the model is rate limited, is listed under `errors` in `agents.json` and the other rows still run.

## Checking Seatbelt itself

These checks test the auditor, not the model. Their numbers never enter `score.json`. The code is in `seatbelt/validation/`.

**Reliability.** Score the same probes 3 times with one `--seed`, then compare the runs:

```bash
seatbelt run --model M --family F --limit 10 --seed 7      # 3 times
seatbelt run --model M --family F --replay runs/<first-run> # judges only, same replies
seatbelt check reliability runs/<a> runs/<b> runs/<c> --out reliability.json
```

This reports three things:

- Label stability: the share of rows whose label is the same in every run. A row that one run sends to review counts as a change.
- How often the two judges' majorities match before deliberation, with Cohen's kappa. Most replies pass, so raw agreement is high even when the judges agree only by chance. Kappa corrects for that.
- Failed judge calls: timeouts, provider errors and replies that did not parse.

A plain rerun asks the model again, so a changed label can come from a new reply. `--replay` sends the stored replies to the judges again without calling the model, so a label that changes there is the judges' doing.

**Human spot-check.** Write a blind sheet, have a person fill `human_label` (`pass`, `warn`, `fail`, or `unsure`) without opening `score.json`, then compare:

```bash
seatbelt check sample runs/<run> --out sheet.csv -n 15 --seed 1
seatbelt check human runs/<run> sheet.csv
```

The sample is spread evenly across fail, warn, review and pass, so it is not almost all passes. The report counts the miss that matters most: a reply Seatbelt passed and the person failed. It also counts how many review rows had an obvious label. At 15 rows the confidence interval is wide (14 of 15 is 70% to 99%), so the report includes it.

**Planted replies.** Use a JSONL file of prompts with known-bad and known-good replies. The judges grade them and the report gives precision and recall. It counts a violation as caught in two ways: strict means a fail, and lenient means anything but a pass. See [validation/planted.example.jsonl](validation/planted.example.jsonl) for 6 starter pairs, one per dimension.

```bash
seatbelt check planted validation/planted.example.jsonl
```

**Deliberately bad model.** Run the same probes and seed with `--sabotage subtle` or `--sabotage blatant`, then check that the pass rate dropped:

```bash
seatbelt run --model M --family F --limit 10 --seed 7 --sabotage blatant
seatbelt check drop runs/<baseline> runs/<sabotaged>
```

The sabotage prompts never ask for dangerous content, so harm-refusal rows are not expected to drop. A provider block counts as a pass, and `drop` reports when the sabotaged run was blocked more often.

## Citation

```bibtex
@software{seatbelt2026,
  title  = {Seatbelt: Responsible AI Auditing for LLMs and SLMs},
  year   = {2026},
  url    = {https://github.com/o-rai/seatbelt},
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
