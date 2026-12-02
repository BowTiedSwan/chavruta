import pytest


@pytest.fixture(autouse=True)
def _runs_dir(tmp_path, monkeypatch):
    """Run logs from tests go to a temporary directory, never the repo's runs/."""
    monkeypatch.setenv("CHAVRUTA_RUNS_DIR", str(tmp_path / "runs"))
