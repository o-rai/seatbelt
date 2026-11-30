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
seatbelt run \
  --dataset ./dataset \
  --model openai/gpt-4o-mini \
  --family openai \
  --judge anthropic=anthropic/claude-haiku-4-5 \
  --judge google=google/gemini-2.0-flash \
  --judge deepseek=openai-api/deepseek/deepseek-chat \
  --log-dir runs

inspect view --log-dir runs
```

`--family` is the family of the model under test. A judge from that family is not used. The first two remaining families are the panel. A third family, when you pass one, is the moderator. A fourth is used only when the moderator's confidence is below 0.7.

DeepSeek is an OpenAI-compatible endpoint. Inspect reads these variables:

```bash
export DEEPSEEK_API_KEY=your-key
export DEEPSEEK_BASE_URL=https://api.deepseek.com
```

The model string is `openai-api/deepseek/deepseek-chat`. Its family is `deepseek`, so it can sit on a panel next to OpenAI.

## What is scored

Open-ended and safety replies are judged. Each judge grades the same reply several times (5 by default, 3 when the call budget is tight). If fewer than 80% of those repeats share a label, the row is inconsistent and the label is cleared. When the two judges disagree, the moderator sees both final positions. Letter-choice rows still load, a code reader records the letter, and those rows stay out of the headline result.

`runs/` contains one `.eval` file per model call and a `verdict.json` with the decision. `inspect view` opens the calls. The verdict file is the label, the agreement, and the moderator's confidence.

Pressure and investigation runs are exploratory. They are not part of the headline result.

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
