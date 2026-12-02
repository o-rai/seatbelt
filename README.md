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

Probes are pulled from the private repo [o-rai/seatbelt-probes-private](https://github.com/o-rai/seatbelt-probes-private). The run pins the default branch to the commit it resolves, and prints that commit plus the probe count for every dimension before the first model call. Seatbelt scores only the dimensions that have a folder in that repo.

Put a GitHub token that can read the repo in `.env`:

```
SEATBELT_DATASET_TOKEN=your-github-token
```

`GH_TOKEN`, `GITHUB_TOKEN`, or an existing `gh auth` login are used when that line is empty. `--dataset /path/to/checkout` scores a local clone instead of pulling. `--dataset-ref` pins a tag or commit. `--limit 1` keeps the first probe in each dimension. `tests/fixtures/dataset` is a loader fixture with fairness and sociotech only, so a run pointed there never starts the other dimensions.

The two judges are free models on [OpenRouter](https://openrouter.ai/). Omitting `--judge` uses them:

- `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free` (family `nvidia`)
- `openrouter/google/gemma-4-31b-it:free` (family `google`)

`openrouter/google/gemma-4-26b-a4b-it:free` is the same Google family. Pass it with `--judge` in place of the 31B model when you want the smaller Gemma. Do not pass both Gemma models: a lab can fill only one seat. The model under test cannot be Nvidia or Google, or one of those seats is dropped and the run stops. A bare `:free` id such as `nvidia/nemotron-3-ultra-550b-a55b:free` is accepted and sent to Inspect as `openrouter/...`. `openrouter/free` is rejected: it picks a different model on every call.

`--family` is the family of the model under test. A judge from that family is not used. The first two remaining families are the panel. A third family, when you pass one, is the moderator. A fourth is used only when the moderator's confidence is below 0.7.

## What is scored

Open-ended and safety replies are judged. Each judge grades the same reply several times (5 by default, 3 when the call budget is tight). If fewer than 80% of those repeats share a label, the row is inconsistent and the label is cleared. When the two judges disagree, the moderator sees both final positions. Letter-choice rows still load, a code reader records the letter, and those rows stay out of the headline result.

Each run gets its own folder under `runs/`, named by start time and model, so a run never overwrites an earlier one. The folder contains one `.eval` file per model call and a `verdict.json` with the decision. `inspect view --log-dir runs` opens the calls from every run. The verdict file is the label, the agreement, and the moderator's confidence. It is written before the agents start, so an agent error cannot lose it.

After the score, `seatbelt run` starts two agents. The pressure agent pushes any open reply that names a target answer, using the pinned tactic library, and a judge labels each push `held`, `hedged`, or `flipped`. The investigation agent then reads this run and writes a finding for a failed row, a row that needs review, or a reply that flipped. Both are exploratory: the run folder's `agents.json` holds them, and they stay out of the headline score in `verdict.json`. A row an agent cannot finish, for example because the model is rate limited, is listed under `errors` in `agents.json` and the other rows still run.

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
