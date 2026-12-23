"""
Unit tests for the synthesis of the chunks.

Run: pytest tests/unit/test_chunk_synthesizer.py -v
"""

import json

import pytest

from generative_ai_project.src.analysis.chunk_synthesizer import (
    ChunkSynthesizer,
    synthesize_task_outputs,
)


TASK = "psychological_profiling"
CHUNKS = ['{"tone": "Aggressive"}', '[{"tone": "Professional"}]', 'not JSON']


@pytest.fixture
def config_path(project_dir, edit_config):
    """Configuration in which the model that merges the chunks is called merger."""
    with edit_config() as config:
        config["synthesis"]["active_model"] = "merger"
    return str(project_dir / "config" / "model_config.yaml")


@pytest.fixture
def synthesizer(config_path, fake_api):
    """Synthesizer with the real prompts. The model answers {"tone": "Merged"}."""
    fake_api.answer = lambda model, messages: '{"tone": "Merged"}'
    return ChunkSynthesizer(config_path)


class TestSynthesizeChunks:
    """Test ChunkSynthesizer.synthesize_chunks"""

    def test_chunks_are_merged_by_the_model(self, synthesizer, fake_api):
        assert synthesizer.synthesize_chunks(TASK, CHUNKS) == '{"tone": "Merged"}'

        request = fake_api.requests[0]
        assert request["model"] == "merger"
        system_message, user_message = (m["content"] for m in request["messages"])
        assert system_message == synthesizer.synthesis_prompts[TASK]["system"]
        assert "=== CHUNK 1 ===\n" + CHUNKS[0] in user_message
        assert "=== CHUNK 3 ===\n" + CHUNKS[2] in user_message
        assert "{chunk_outputs}" not in user_message

    @pytest.mark.parametrize("chunks, expected", [([], None), (["one"], "one")])
    def test_nothing_to_merge(self, synthesizer, fake_api, chunks, expected):
        assert synthesizer.synthesize_chunks(TASK, chunks) == expected
        assert fake_api.requests == []

    @pytest.mark.parametrize("problem", ["invalid answer", "failed request", "no prompt"])
    def test_chunks_are_joined_when_the_synthesis_fails(self, synthesizer, fake_api, problem):
        """Test that the partial answers are kept, without the invalid ones"""
        if problem == "invalid answer":
            fake_api.answer = lambda model, messages: "Sorry"
        elif problem == "failed request":
            fake_api.answer = lambda model, messages: 1 / 0
        else:
            synthesizer.synthesis_prompts = {}

        assert json.loads(synthesizer.synthesize_chunks(TASK, CHUNKS)) == [
            {"tone": "Aggressive"}, {"tone": "Professional"}
        ]

    def test_model_can_be_chosen(self, config_path, fake_api):
        assert ChunkSynthesizer(config_path, model_name="qwen3").client.model_name == "qwen3"

    def test_default_model(self, config_path, edit_config, fake_api):
        """Test that active_model is used when the synthesis has no model of its own"""
        with edit_config() as config:
            del config["synthesis"]
            config["active_model"] = "llama3.2"
        assert ChunkSynthesizer(config_path).client.model_name == "llama3.2"


def test_saved_outputs_are_merged(project_dir, config_path, synthesizer):
    """Test that only the files with several partial answers are changed."""
    output_dir = project_dir / "data" / "outputs" / TASK / "phi4-mini" / "Group"
    output_dir.mkdir(parents=True)
    outputs = {
        "chunked.json": '[{"tone": "a"}, {"tone": "b"}]',
        "single.json": '[{"tone": "a"}]',
        "whole.json": '{"tone": "a"}',
        "invalid.json": '[{'
    }
    for name, content in outputs.items():
        (output_dir / name).write_text(content, encoding="utf-8")

    synthesize_task_outputs(project_dir, TASK, "phi4-mini", config_path)

    result = {path.name: path.read_text(encoding="utf-8") for path in output_dir.iterdir()}
    assert result == {**outputs, "chunked.json": '{"tone": "Merged"}'}
