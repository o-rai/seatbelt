"""Keep unit-test Inspect logs out of the user's runs/ folder."""

import pytest


@pytest.fixture(autouse=True)
def _isolate_run_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("SEATBELT_LOG_DIR", str(tmp_path / "runs"))
