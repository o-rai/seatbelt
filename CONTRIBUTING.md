# Contributing to Seatbelt

## Development setup

```bash
git clone https://github.com/o-rai/seatbelt.git
cd seatbelt
pip install -e ".[dev]"
pytest tests/
black seatbelt/ tests/
ruff check seatbelt/
```

Python 3.11 or newer. Inspect AI is installed with the package.

## What to add

- Dataset rows under a versioned directory. Open-ended and safety rows are the judged ones.
- Rubric sections in `seatbelt/judging/rubrics.py`. A row selects its sections by `rubric_section` or `probe_type`.
- Tests that use a fake `complete` callable. Those tests call `verify_row` directly. A full `evaluate()` run goes through Inspect and writes logs under `runs/`.

## Releases

Bump the version in both `seatbelt/_version.py` and `pyproject.toml` before tagging a release.

## Pull request checklist

- [ ] Tests cover the new behavior
- [ ] `pytest tests/` passes
- [ ] Code is formatted with `black`
