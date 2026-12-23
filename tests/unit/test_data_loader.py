"""
Unit tests for the loading of the dataset.

Run: pytest tests/unit/test_data_loader.py -v
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from generative_ai_project.src.utils import data_loader
from generative_ai_project.src.utils.data_loader import (
    clean_message_list,
    download_and_load_messages_db,
    download_from_github,
    iter_chat_folders,
    read_dialogue,
)


RAW_DIR = Path(__file__).resolve().parents[2] / "generative_ai_project" / "data" / "raw"

MESSAGES = [{"party": "Victim", "content": "Hello"}]


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


@pytest.fixture
def source_folder(tmp_path):
    """Folder with the structure of the Ransomchats repository."""
    folder = tmp_path / "Ransomchats-main"
    write_json(folder / "beta" / "2.json", MESSAGES)
    write_json(folder / "beta" / "10.json", MESSAGES)
    write_json(folder / "Alpha" / "b.json", MESSAGES)
    write_json(folder / "Alpha" / "A.json", MESSAGES)
    write_json(folder / "parsers" / "example.json", MESSAGES)
    write_json(folder / ".hidden" / "chat.json", MESSAGES)
    write_json(folder / "chat_index.json", [])
    (folder / "empty").mkdir()
    return folder


class TestIterChatFolders:
    """Test iter_chat_folders"""

    def test_order_and_ignored_folders(self, source_folder):
        """Test that names are sorted ignoring case and that other folders are skipped"""
        found = [(group, [f.name for f in files])
                 for group, files in iter_chat_folders(source_folder)]
        assert found == [("Alpha", ["A.json", "b.json"]), ("beta", ["10.json", "2.json"])]

    def test_custom_ignored_folders(self, source_folder):
        groups = [group for group, _ in iter_chat_folders(source_folder, ignored=["Alpha"])]
        assert groups == ["beta", "parsers"]


@pytest.mark.parametrize("content, expected", [
    (MESSAGES, MESSAGES),
    ({"messages": MESSAGES}, MESSAGES),
    ({"dialogue": MESSAGES}, MESSAGES),
    ({"other": 1}, []),
    ("text", [])
], ids=["list", "messages", "dialogue", "object without messages", "text"])
def test_read_dialogue(tmp_path, content, expected):
    chat_file = tmp_path / "chat.json"
    write_json(chat_file, content)
    assert read_dialogue(chat_file) == expected


class TestLoadMessagesDb:
    """Test download_and_load_messages_db"""

    def test_existing_file(self, tmp_path):
        dataset = {"Group": {"chat": {"dialogue": MESSAGES}}}
        write_json(tmp_path / "messages.json", dataset)
        assert download_and_load_messages_db(str(tmp_path / "messages.json")) == dataset

    @pytest.mark.parametrize("content", [None, "", "{", "{}"],
                             ids=["missing", "blank", "corrupted", "empty"])
    def test_file_is_built_from_the_source_folder(self, tmp_path, source_folder, content):
        messages_path = tmp_path / "messages.json"
        if content is not None:
            messages_path.write_text(content, encoding="utf-8")

        dataset = download_and_load_messages_db(str(messages_path))

        assert list(dataset) == ["Alpha", "beta"]
        assert dataset["Alpha"]["A"] == {"dialogue": MESSAGES}
        assert json.loads(messages_path.read_text(encoding="utf-8")) == dataset

    def test_unreadable_chat_is_skipped(self, tmp_path, source_folder, capsys):
        (source_folder / "beta" / "2.json").write_text("{", encoding="utf-8")
        dataset = download_and_load_messages_db(str(tmp_path / "messages.json"))
        assert list(dataset["beta"]) == ["10"]
        assert "Skipping beta/2.json" in capsys.readouterr().out

    def test_no_data(self, tmp_path):
        assert download_and_load_messages_db(str(tmp_path / "messages.json")) == {}

    def test_committed_dataset_comes_from_the_source_folder(self):
        """Test that data/raw/messages.json has the chats of data/raw/Ransomchats-main."""
        expected = {
            group: {f.stem: {"dialogue": read_dialogue(f)} for f in files}
            for group, files in iter_chat_folders(RAW_DIR / "Ransomchats-main")
        }
        messages_db = json.loads((RAW_DIR / "messages.json").read_text(encoding="utf-8"))
        assert messages_db == expected
        assert list(messages_db) == list(expected)


class TestDownloadFromGithub:
    """Test download_from_github, with the answers of the server replaced"""

    @pytest.fixture
    def server(self, monkeypatch):
        """Files on the fake server, by URL. An unknown URL gives a 404."""
        files = {}

        def get(url, timeout):
            response = MagicMock(status_code=200 if url in files else 404)
            response.json.return_value = files.get(url)
            if url not in files:
                response.raise_for_status.side_effect = RuntimeError("404")
            return response

        monkeypatch.setattr(data_loader.requests, "get", get)
        return files

    def test_download(self, server, tmp_path):
        """Test both formats of the index, a missing file and the limit"""
        server[data_loader.CHAT_INDEX_URL] = [
            "Alpha/1.json",
            "Alpha/missing.json",
            {"file_path": "Beta/2.json", "group": "Beta", "chat_id": "two"},
            "Gamma/3.json"
        ]
        server[data_loader.BASE_RAW_URL + "Alpha/1.json"] = MESSAGES
        server[data_loader.BASE_RAW_URL + "Beta/2.json"] = {"messages": MESSAGES}
        server[data_loader.BASE_RAW_URL + "Gamma/3.json"] = MESSAGES

        messages_path = tmp_path / "raw" / "messages.json"
        dataset = download_from_github(str(messages_path), limit=2)

        assert dataset == {
            "Alpha": {"1": {"dialogue": MESSAGES}},
            "Beta": {"two": {"dialogue": MESSAGES}}
        }
        assert json.loads(messages_path.read_text(encoding="utf-8")) == dataset

    def test_index_not_available(self, server, tmp_path):
        messages_path = tmp_path / "messages.json"
        assert download_from_github(str(messages_path)) == {}
        assert not messages_path.exists()

    def test_existing_file_is_not_downloaded_again(self, server, tmp_path):
        write_json(tmp_path / "messages.json", {"Group": {}})
        assert download_from_github(str(tmp_path / "messages.json")) == {"Group": {}}


class TestCleanMessageList:
    """Test clean_message_list"""

    def test_escape_sequences_are_decoded(self):
        cleaned = clean_message_list([{"party": "Victim", "message": "a\\nb\\u00e9"}])
        assert cleaned == [{"party": "Victim", "message": "a\nbé"}]

    def test_invalid_escape_sequence_is_kept(self):
        assert clean_message_list([{"message": "C:\\x"}]) == [{"message": "C:\\x"}]

    def test_other_fields_are_copied(self):
        message = {"party": "Victim", "content": "a\\nb"}
        assert clean_message_list([message]) == [{**message, "message": ""}]

    def test_input_is_not_changed(self):
        dialogue = [{"message": "a\\nb"}]
        clean_message_list(dialogue)
        assert dialogue == [{"message": "a\\nb"}]
