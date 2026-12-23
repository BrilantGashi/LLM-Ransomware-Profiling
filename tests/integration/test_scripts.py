"""
Integration tests for the scripts, started from the command line as in the README.

The scripts that call the models are connected to a small server on this computer.
Run: pytest tests/integration/test_scripts.py -v
"""

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from generative_ai_project.run_agentic_consensus import SOURCE_MODELS


PROJECT_DIR = Path(__file__).resolve().parents[2] / "generative_ai_project"


@pytest.fixture
def run_script(project_dir):
    """Function that runs a script in a copy of the project without results."""
    shutil.copytree(PROJECT_DIR / "src", project_dir / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for script in PROJECT_DIR.glob("*.py"):
        shutil.copy(script, project_dir)

    def run(script, *options, **variables):
        env = {
            **os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
            **variables
        }
        return subprocess.run(
            [sys.executable, script, *options], cwd=project_dir, env=env,
            capture_output=True, text=True, encoding="utf-8", timeout=120
        )

    return run


@pytest.fixture
def local_server():
    """
    Server with the chat completions API, which always gives the same answer.

    The requests are collected in local_server.requests. The variables that
    connect a script to it are in local_server.variables.
    """
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, self.headers["Authorization"], body))

            message = {"role": "assistant", "content": '{"price": 1000}'}
            answer = json.dumps({
                "id": "1", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            """Do not print the requests"""

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.requests = []
        server.variables = {
            "GPUSTACK_API_KEY": "test-key",
            "GPUSTACK_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            "NO_PROXY": "127.0.0.1"
        }
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


@pytest.mark.parametrize("script, option", [
    ("run_pipeline.py", "--use-sampling"),
    ("run_agentic_consensus.py", "--task")
])
def test_help(run_script, script, option):
    result = run_script(script, "--help")
    assert result.returncode == 0, result.stderr
    assert option in result.stdout


def test_scripts_that_call_the_models(project_dir, run_script, edit_config, local_server):
    """Test a run of the pipeline and then the adjudication of its outputs."""
    with edit_config() as config:
        config["ensemble_models"] = SOURCE_MODELS
        config["processing"]["max_workers"] = len(SOURCE_MODELS)
        config["processing"]["chunk_max_chars"] = 20000

    result = run_script("run_pipeline.py", "--max-chats", "1", **local_server.variables)

    assert result.returncode == 0, result.stderr
    assert "PIPELINE EXECUTION COMPLETE" in result.stdout
    assert len(local_server.requests) == 3 * len(SOURCE_MODELS)
    for path, authorization, body in local_server.requests:
        assert path == "/v1/chat/completions"
        assert authorization == "Bearer test-key"
        assert body["model"] in SOURCE_MODELS

    local_server.requests.clear()
    result = run_script(
        "run_agentic_consensus.py", "--task", "tactical_extraction", "--model", "judge",
        **local_server.variables
    )

    assert result.returncode == 0, result.stderr
    assert "1/1 chats processed successfully" in result.stdout
    assert [body["model"] for _, _, body in local_server.requests] == ["judge"]

    chat_file = Path("tactical_extraction", "GroupA", "chat_1.json")
    data_dir = project_dir / "data"
    vote = json.loads((data_dir / "consensus" / chat_file).read_text(encoding="utf-8"))
    merged = json.loads((data_dir / "consensus_agentic" / chat_file).read_text(encoding="utf-8"))
    assert vote == merged["consensus_result"] == {"price": 1000}
    assert merged["metadata"]["source_models"] == SOURCE_MODELS


def test_connection_check(run_script, local_server):
    result = run_script("src/llm/unibs_client.py", **local_server.variables)
    assert result.returncode == 0, result.stdout
    assert 'Response: {"price": 1000}' in result.stdout


def test_connection_check_without_api_key(run_script):
    result = run_script("src/llm/unibs_client.py")
    assert result.returncode == 1
    assert "GPUSTACK_API_KEY not found" in result.stdout


def test_pipeline_without_api_key(run_script, project_dir):
    """Test that a missing key is written in the log and that no output is saved."""
    result = run_script("run_pipeline.py")
    log_file, = (project_dir / "logs").iterdir()
    assert result.returncode == 0, result.stderr
    assert "GPUSTACK_API_KEY not found" in log_file.read_text(encoding="utf-8")
    assert not list((project_dir / "data" / "outputs").rglob("*.json"))


@pytest.mark.parametrize("script, exit_code, message", [
    ("src/analysis/consensus.py", 0, "No outputs directory"),
    ("src/analysis/aggregator.py", 1, "NO CONSENSUS DATA FOUND"),
    ("src/analysis/visualizer.py", 0, "VISUALIZATION COMPLETE")
])
def test_analysis_scripts_without_results(run_script, script, exit_code, message):
    result = run_script(script)
    assert result.returncode == exit_code, result.stderr
    assert message in result.stdout
