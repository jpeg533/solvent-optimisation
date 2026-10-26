from pathlib import Path

import pytest

DATA_DIR = Path(__file__).parent / "data"
HSP_SOLVENTS = DATA_DIR / "hsp_solvents.csv"
REFERENCE_RESULTS = DATA_DIR / "results_reference.csv"


@pytest.fixture
def write_csv(tmp_path):
    """Return a function that writes CSV text to a temporary file and returns its path."""
    def _write(text: str, name: str = "solvents.csv") -> str:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return str(path)
    return _write


@pytest.fixture
def basic_csv(write_csv):
    # A and B blend 50/50 to (15, 5, 0); C is far from everything.
    return write_csv("A,10,0,0\nB,20,10,0\nC,0,0,50\n")
