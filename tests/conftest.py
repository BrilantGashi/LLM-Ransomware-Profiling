"""Fixtures shared by the tests. No test uses the internet or a real API key."""

import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

# Charts are drawn in memory, without opening windows
os.environ.setdefault("MPLBACKEND", "Agg")

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent / "generative_ai_project"


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch):
    """Hide the key and the server address that load_dotenv may have read from .env."""
    monkeypatch.delenv("GPUSTACK_API_KEY", raising=False)
    monkeypatch.delenv("GPUSTACK_BASE_URL", raising=False)


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Record the pauses requested with time.sleep instead of waiting."""
    pauses = []
    monkeypatch.setattr("time.sleep", pauses.append)
    return pauses


@pytest.fixture
def project_dir(tmp_path):
    """Temporary project folder with the real config/ and the dataset of tests/data."""
    shutil.copytree(PROJECT_DIR / "config", tmp_path / "config")
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    shutil.copy(TESTS_DIR / "data" / "messages.json", raw_dir)
    return tmp_path


@pytest.fixture
def edit_config(project_dir):
    """
    Context manager that gives the content of model_config.yaml and saves the changes.

    A test that depends on a value sets it here, so that the real configuration
    can change without breaking the tests.
    """
    config_path = project_dir / "config" / "model_config.yaml"

    @contextmanager
    def edit():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        yield config
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    return edit


@pytest.fixture
def fake_api(monkeypatch):
    """
    Replace the OpenAI SDK used by LLMClient.

    A test sets fake_api.answer to a function that receives the model name and
    the messages, and returns the text of the answer or raises an exception.
    The requests are collected in fake_api.requests.
    """
    api = SimpleNamespace(requests=[], answer=lambda model, messages: "[]")

    def create(**request):
        api.requests.append(request)
        message = SimpleNamespace(
            content=api.answer(request["model"], request["messages"]),
            reasoning_content=None
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setenv("GPUSTACK_API_KEY", "test-key")
    monkeypatch.setattr(
        "generative_ai_project.src.llm.unibs_client.OpenAI",
        lambda **kwargs: client
    )
    return api
