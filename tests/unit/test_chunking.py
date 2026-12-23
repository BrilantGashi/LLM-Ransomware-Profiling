"""
Unit tests for the splitting of long chats.

Run: pytest tests/unit/test_chunking.py -v
"""

import json
import logging

import pytest

from generative_ai_project.src.pipeline.chunking import ChunkConfig, RecursiveChunker


TEMPLATE = "Chat JSON:\n{{chat_json}}"


def make_chat(num_messages):
    return [{"party": "Victim", "content": f"Message {i}"} for i in range(num_messages)]


def prompt_length(chunk, system_prompt=""):
    chat_json = json.dumps(chunk, indent=2, ensure_ascii=False)
    return len(system_prompt) + len(TEMPLATE.replace("{{chat_json}}", chat_json))


@pytest.fixture
def set_limit(monkeypatch):
    """Function that changes the maximum length of a prompt."""
    return lambda limit: monkeypatch.setattr(ChunkConfig, "MAX_PROMPT_CHARS", limit)


class TestChunkChat:
    """Test RecursiveChunker.chunk_chat"""

    def test_short_chat_is_not_split(self, set_limit):
        """Test that a chat stays whole up to the exact limit"""
        chat = make_chat(5)
        set_limit(prompt_length(chat))
        assert RecursiveChunker.chunk_chat(chat, "", TEMPLATE) == [chat]

    def test_system_prompt_counts(self, set_limit):
        """Test that the system prompt is part of the length"""
        chat = make_chat(5)
        set_limit(prompt_length(chat))
        assert len(RecursiveChunker.chunk_chat(chat, "x", TEMPLATE)) == 3

    def test_split_in_three(self, set_limit):
        """Test the size of the three parts"""
        chat = make_chat(10)
        set_limit(prompt_length(chat) - 1)
        chunks = RecursiveChunker.chunk_chat(chat, "", TEMPLATE)
        assert chunks == [chat[:3], chat[3:6], chat[6:]]

    @pytest.mark.parametrize("num_messages", [2, 3, 7, 30, 100])
    def test_every_message_is_kept_in_order(self, set_limit, num_messages):
        """Test that the chunks put together give the chat, and that each one fits"""
        chat = make_chat(num_messages)
        set_limit(300)
        chunks = RecursiveChunker.chunk_chat(chat, "system", TEMPLATE)
        assert [message for chunk in chunks for message in chunk] == chat
        assert all(prompt_length(chunk, "system") <= 300 for chunk in chunks)

    def test_two_long_messages_are_separated(self, set_limit):
        """Test that a chat of two messages can be split"""
        chat = make_chat(2)
        set_limit(prompt_length(chat) - 1)
        chunks = RecursiveChunker.chunk_chat(chat, "", TEMPLATE)
        assert [chunk for chunk in chunks if chunk] == [chat[:1], chat[1:]]

    def test_long_message_is_kept_whole(self, set_limit):
        """Test that a single message is never cut"""
        chat = [{"party": "Victim", "content": "x" * 1000}]
        set_limit(100)
        assert RecursiveChunker.chunk_chat(chat, "", TEMPLATE) == [chat]


class TestMergeChunkResults:
    """Test RecursiveChunker.merge_chunk_results"""

    def test_no_results(self):
        assert RecursiveChunker.merge_chunk_results([]) == "[]"

    def test_single_result_is_returned_as_it_is(self):
        assert RecursiveChunker.merge_chunk_results(["not JSON"]) == "not JSON"

    def test_arrays_and_objects(self):
        """Test that arrays are concatenated and objects appended, in order"""
        merged = RecursiveChunker.merge_chunk_results(['[{"id": 1}, {"id": 2}]', '{"id": 3}'])
        assert json.loads(merged) == [{"id": 1}, {"id": 2}, {"id": 3}]

    def test_invalid_result_is_left_out(self, caplog):
        """Test that an invalid answer is logged and does not stop the others"""
        with caplog.at_level(logging.WARNING, logger="RansomPipeline"):
            merged = RecursiveChunker.merge_chunk_results(['[1]', '', '[2]'])
        assert json.loads(merged) == [1, 2]
        assert "Failed to parse chunk result" in caplog.text

    def test_non_ascii_text_is_readable(self):
        assert "perché" in RecursiveChunker.merge_chunk_results(['["perché"]', '[]'])
