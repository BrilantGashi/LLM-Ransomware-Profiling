"""
Unit tests for the connection check with cURL. The program is never started.

Run: pytest tests/unit/test_debug_helper.py -v
"""

from subprocess import CompletedProcess, TimeoutExpired

import pytest

# The function is named test_cluster_connection: importing it by name would make
# pytest run it as a test
from generative_ai_project.src.utils import debug_helper


API_KEY = "secret-key-123"


@pytest.fixture
def curl(monkeypatch):
    """Record how cURL is called. The result of the call can be replaced."""
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if isinstance(run.result, Exception):
            raise run.result
        return run.result

    run.result = CompletedProcess([], returncode=0, stdout='{"answer": "OK"}', stderr="")
    run.calls = calls
    monkeypatch.setenv("GPUSTACK_API_KEY", API_KEY)
    monkeypatch.setattr(debug_helper, "load_dotenv", lambda: None)
    monkeypatch.setattr(debug_helper.subprocess, "run", run)
    return run


def test_connection_works(curl, capsys):
    assert debug_helper.test_cluster_connection() is True
    command, _ = curl.calls[0]
    assert command[1] == "https://gpustack.ing.unibs.it/v1/chat/completions"
    assert '{"answer": "OK"}' in capsys.readouterr().out


def test_key_is_never_shown(curl, capsys):
    """Test that the key is sent on stdin and is not in the command or in the output."""
    debug_helper.test_cluster_connection()
    command, kwargs = curl.calls[0]
    assert kwargs["input"] == f"Authorization: Bearer {API_KEY}"
    assert not any(API_KEY[:6] in argument for argument in command)
    assert API_KEY[:6] not in capsys.readouterr().out


def test_server_from_environment(curl, monkeypatch):
    monkeypatch.setenv("GPUSTACK_BASE_URL", "http://localhost:8000/v1")
    debug_helper.test_cluster_connection()
    assert curl.calls[0][0][1] == "http://localhost:8000/v1/chat/completions"


@pytest.mark.parametrize("result", [
    CompletedProcess([], returncode=7, stdout="", stderr="Failed to connect"),
    TimeoutExpired("curl", 30),
    FileNotFoundError("curl")
], ids=["error", "timeout", "cURL not installed"])
def test_connection_fails(curl, result):
    curl.result = result
    assert debug_helper.test_cluster_connection() is False


def test_missing_key(curl, monkeypatch, capsys):
    monkeypatch.delenv("GPUSTACK_API_KEY")
    assert debug_helper.test_cluster_connection() is False
    assert "GPUSTACK_API_KEY not found!" in capsys.readouterr().out
    assert curl.calls == []
