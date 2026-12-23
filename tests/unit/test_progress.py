"""
Unit tests for the progress bar used when tqdm is not installed.

Run: pytest tests/unit/test_progress.py -v
"""

import runpy
import sys
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "generative_ai_project" / "src" / "utils" / "progress.py"
)


@pytest.fixture
def silent_tqdm(monkeypatch):
    """The class defined by the module when tqdm cannot be imported."""
    monkeypatch.setitem(sys.modules, "tqdm", None)
    return runpy.run_path(str(MODULE_PATH))["tqdm"]


def test_tqdm_is_used_when_installed():
    from tqdm import tqdm
    assert runpy.run_path(str(MODULE_PATH))["tqdm"] is tqdm


def test_iteration(silent_tqdm):
    assert list(silent_tqdm([1, 2, 3], desc="Extracting", ncols=80)) == [1, 2, 3]


def test_manual_updates(silent_tqdm, capsys):
    with silent_tqdm(total=2, unit="op", colour="cyan") as progress_bar:
        progress_bar.set_description("Task 1")
        progress_bar.update(1)
        progress_bar.update()
        silent_tqdm.write("A message")
    assert capsys.readouterr().out == "A message\n"


def test_errors_are_not_hidden(silent_tqdm):
    with pytest.raises(ValueError):
        with silent_tqdm(total=1):
            raise ValueError
