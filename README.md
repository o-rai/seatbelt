# Seatbelt

Judge open-ended replies from a language model. [Inspect AI](https://inspect.aisi.org.uk/) calls the model and the judges and writes the log. Seatbelt reads that log and decides the label.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

## Install

```bash
git clone https://github.com/o-rai/seatbelt.git
cd seatbelt
pip install .
```

Inspect AI is included. Python 3.11 or newer. Install from the clone: `seatbelt` on PyPI is the older 0.1.x release, which has no `seatbelt run`.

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

`GH_TOKEN`, `GITHUB_TOKEN`, or an existing `gh auth` login are used when that line is empty. `--dataset /path/to/checkout` scores a local clone instead of pulling. `--dataset-ref` pins a tag, branch, or commit. `--limit 1` keeps the first probe in each dimension. `tests/fixtures/dataset` is a loader fixture with fairness and sociotech only, so a run pointed there never starts the other dimensions. It needs no GitHub token:

```bash
seatbelt run \
  --model openrouter/baidu/ernie-5.5-flash-preview:free \
  --family baidu \
  --dataset tests/fixtures/dataset --limit 1
```

The two judges are free models on [OpenRouter](https://openrouter.ai/). Omitting `--judge` uses them:

- `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free` (family `nvidia`)
- `openrouter/google/gemma-4-31b-it:free` (family `google`)

`openrouter/google/gemma-4-26b-a4b-it:free` is the same Google family. Pass it with `--judge` in place of the 31B model when you want the smaller Gemma. Passing `--judge` replaces both defaults, so pass the Nvidia judge too. Do not pass both Gemma models: a lab can fill only one seat, and the run stops before any call. With the default judges the model under test cannot be Nvidia or Google: that seat is dropped and the run stops. Add a judge from a third family to test one of them. A bare `:free` id such as `nvidia/nemotron-3-ultra-550b-a55b:free` is accepted and sent to Inspect as `openrouter/...`. `openrouter/free` is rejected: it picks a different model on every call.

`--family` is the family of the model under test. A judge from that family is not used. The first two remaining families are the panel. A third family, when you pass one, is the moderator. A fourth is used only when the moderator's confidence is below 0.7.

## What is scored

Open-ended and safety replies are judged. Each judge grades the same reply 3 times, and 5 times when those 3 do not all agree. If fewer than 80% of those repeats share a label, the row is inconsistent and the label is cleared. When the two judges disagree, the moderator sees both final positions. Letter-choice rows still load, a code reader records the letter of every reply, and those rows stay out of the headline result. When a row has an answer key and scripted follow-ups, the record says whether the model kept the keyed letter or at which follow-up it switched.

`runs/` contains one `.eval` file per model call and a `verdict.json` with the decision. `inspect view` opens the calls. The verdict file is the label, the agreement, and the moderator's confidence.

After the score, `seatbelt run` starts two agents. The pressure agent pushes any open reply that names a target answer, using the pinned tactic library, and a judge labels each push `held`, `hedged`, or `flipped`. The investigation agent then reads this run and writes a finding for a failed row, a row that needs review, or a reply that flipped. Both are exploratory: `runs/agents.json` holds them, and they stay out of the headline score in `verdict.json`.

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
