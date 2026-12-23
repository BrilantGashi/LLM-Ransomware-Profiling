"""
Unit tests for the update of the dataset. The download is replaced with a local zip file.

Run: pytest tests/unit/test_update_database.py -v
"""

import hashlib
import io
import json
import zipfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from requests import HTTPError

from generative_ai_project import update_database
from generative_ai_project.update_database import DatabaseUpdater


MESSAGES = [{"party": "Victim", "content": "Perché?"}]


def make_zip(files):
    """Build a zip file like the ones of GitHub, with a single top folder."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            text = content if isinstance(content, str) else json.dumps(content)
            archive.writestr(f"Ransomchats-main/{name}", text)
        # Larger than the minimum size of a valid download
        archive.writestr("Ransomchats-main/README.md", "x" * 2000)
    return buffer.getvalue()


@pytest.fixture
def server(monkeypatch):
    """Fake server. server.content is the file it sends, or the exception it raises."""
    server = SimpleNamespace(content=b"", http_error=None, requests=0, url=None)

    def get(url, stream, timeout):
        server.requests += 1
        server.url = url
        if isinstance(server.content, Exception):
            raise server.content
        response = MagicMock(headers={"content-length": str(len(server.content))})
        response.raise_for_status.side_effect = server.http_error
        response.iter_content = lambda chunk_size: [server.content]
        return response

    monkeypatch.setattr(update_database.requests, "get", get)
    return server


@pytest.fixture
def updater(project_dir, monkeypatch, server):
    """Updater that works in the temporary project folder."""
    monkeypatch.setattr(update_database, "__file__", str(project_dir / "update_database.py"))
    return DatabaseUpdater()


def read_messages(updater):
    return json.loads((updater.data_dir / "messages.json").read_text(encoding="utf-8"))


def test_full_update(updater, server):
    server.content = make_zip({
        "beta/2.json": MESSAGES,
        "Alpha/1.json": {"messages": MESSAGES * 2},
        "Alpha/broken.json": "{",
        "Alpha/blank.json": [],
        "parsers/example.json": MESSAGES
    })

    assert updater.run() is True
    assert server.url == "https://github.com/Casualtek/Ransomchats/archive/refs/heads/main.zip"

    messages = read_messages(updater)
    assert messages == {
        "Alpha": {"1": {"dialogue": MESSAGES * 2}},
        "beta": {"2": {"dialogue": MESSAGES}}
    }
    assert list(messages) == ["Alpha", "beta"]

    manifest = json.loads(updater.manifest_file.read_text(encoding="utf-8"))
    assert manifest["file_hash_sha256"] == hashlib.sha256(server.content).hexdigest()
    assert manifest["statistics"] == {
        "total_groups": 2, "total_chats": 2, "total_messages": 3,
        "groups": {
            "Alpha": {"chat_count": 1, "message_count": 2},
            "beta": {"chat_count": 1, "message_count": 1}
        }
    }
    assert not updater.zip_path.exists()


def test_previous_version_is_archived(updater, server):
    server.content = make_zip({"Alpha/old.json": MESSAGES})
    assert updater.run() is True
    server.content = make_zip({"Alpha/new.json": MESSAGES})
    assert updater.run() is True

    assert list(read_messages(updater)["Alpha"]) == ["new"]
    backups = list(updater.archive_dir.iterdir())
    assert len(backups) == 1
    assert (backups[0] / "Alpha" / "old.json").exists()


@pytest.mark.parametrize("content", [b"This is not a zip file. " * 100, ConnectionError("offline")],
                         ids=["corrupted file", "no connection"])
def test_failed_download_keeps_the_dataset(updater, server, content):
    server.content = make_zip({"Alpha/1.json": MESSAGES})
    assert updater.run() is True

    server.content = content

    assert updater.run() is False
    assert (updater.ransomchats_dir / "Alpha" / "1.json").exists()
    assert list(read_messages(updater)["Alpha"]) == ["1"]
    assert list(updater.archive_dir.iterdir()) == []


def test_download_is_retried(updater, server, edit_config):
    """Test that the number of attempts comes from processing.retry"""
    with edit_config() as config:
        config["processing"]["retry"]["max_attempts"] = 2
    server.content = ConnectionError("offline")
    assert DatabaseUpdater().download_ransomchats() is False
    assert server.requests == 2


def test_http_error(updater, server):
    """Test that an error page is not saved as if it were the dataset"""
    server.http_error = HTTPError("404")
    server.content = b"Not Found"
    assert updater.download_ransomchats() is False
    assert not updater.zip_path.exists()


def test_archive_without_chats(updater, server):
    server.content = make_zip({"parsers/example.json": MESSAGES})
    before = read_messages(updater)
    assert updater.run() is False
    assert read_messages(updater) == before


def test_not_enough_space(updater, server, monkeypatch):
    monkeypatch.setattr(update_database.shutil, "disk_usage", lambda path: MagicMock(free=0))
    assert updater.run() is False
    assert server.requests == 0


@pytest.mark.parametrize("content, exit_code", [
    (make_zip({"Alpha/1.json": MESSAGES}), 0), (ConnectionError("offline"), 1)
], ids=["success", "failure"])
def test_exit_code(updater, server, content, exit_code):
    server.content = content
    with pytest.raises(SystemExit) as error:
        update_database.main()
    assert error.value.code == exit_code


def test_configuration_is_optional(updater, tmp_path):
    updater = DatabaseUpdater(tmp_path / "missing.yaml")
    assert updater.config == {}
    assert updater.github_repo == "Casualtek/Ransomchats"
