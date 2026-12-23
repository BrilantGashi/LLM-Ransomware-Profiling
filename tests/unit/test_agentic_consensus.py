"""
Unit tests for the consensus by adjudication.

Run: pytest tests/unit/test_agentic_consensus.py -v
"""

import json

import pytest

from generative_ai_project.src.analysis.agentic_consensus import AgenticConsensusManager


TASK = "speech_act_analysis"
MODELS = ["model_a", "model_b", "model_c"]


@pytest.fixture
def manager(project_dir, fake_api):
    """Manager with the real configuration. The adjudicator answers [{"id": 1}]."""
    fake_api.answer = lambda model, messages: '[{"id": 1}]'
    return AgenticConsensusManager(project_dir, consensus_model="phi4")


@pytest.fixture
def save_output(project_dir):
    """Function that saves the answer of a source model. A string is written as it is."""
    def save(model, content):
        path = project_dir / "data" / "outputs" / TASK / model / "Group" / "chat_1.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(content, str):
            content = json.dumps(content)
        path.write_text(content, encoding="utf-8")
    return save


class TestInitialization:
    """Test the choice of the model and of its parameters"""

    @pytest.fixture(autouse=True)
    def configuration(self, edit_config):
        with edit_config() as config:
            config["llm_parameters"] = {"temperature": 0.8, "max_tokens": 2048, "top_p": 0.9}
            config["consensus"]["agentic"] = {
                "active_model": "judge", "temperature": 0.1, "max_tokens": 500
            }

    def test_configuration(self, project_dir, fake_api):
        """Test that consensus.agentic replaces only the parameters it contains"""
        manager = AgenticConsensusManager(project_dir)
        assert manager.llm_client.model_name == "judge"
        assert manager.llm_client.llm_params == {
            "temperature": 0.1, "max_tokens": 500, "top_p": 0.9
        }

    def test_model_can_be_chosen(self, project_dir, fake_api):
        manager = AgenticConsensusManager(project_dir, consensus_model="phi4")
        assert manager.llm_client.model_name == "phi4"

    def test_missing_configuration(self, project_dir, fake_api):
        (project_dir / "config" / "model_config.yaml").unlink()
        with pytest.raises(FileNotFoundError, match="Configuration file not found"):
            AgenticConsensusManager(project_dir)

    def test_missing_prompts(self, project_dir, fake_api):
        (project_dir / "config" / "agentic_consensus_prompts.yaml").unlink()
        with pytest.raises(FileNotFoundError, match="Prompt configuration not found"):
            AgenticConsensusManager(project_dir)


class TestPrompt:
    """Test construct_prompt"""

    def test_template(self, manager):
        manager.prompts = {TASK: {
            "system_prompt": "You are the adjudicator.",
            "user_template": "{{ num_models }} answers:{{ model_inputs }}"
        }}
        system_prompt, user_message = manager.construct_prompt(TASK, {"a": [1], "b": [2]})
        assert system_prompt == "You are the adjudicator."
        assert user_message == (
            "2 answers:"
            "\n--- MODEL: a ---\n[\n  1\n]\n"
            "\n--- MODEL: b ---\n[\n  2\n]\n"
        )

    def test_task_without_template(self, manager):
        manager.prompts = {}
        _, user_message = manager.construct_prompt(TASK, {"a": [1]})
        assert user_message == 'Merge these JSON inputs into one:\n{"a": [1]}'


class TestConsensusForChat:
    """Test run_consensus_for_chat"""

    def run(self, manager):
        return manager.run_consensus_for_chat(TASK, "Group", "chat_1", MODELS)

    def saved_file(self, project_dir):
        return project_dir / "data" / "consensus_agentic" / TASK / "Group" / "chat_1.json"

    def test_result_is_saved(self, manager, save_output, fake_api, project_dir):
        for model in MODELS:
            save_output(model, [{"model": model}])

        assert self.run(manager) is True

        assert json.loads(self.saved_file(project_dir).read_text(encoding="utf-8")) == {
            "metadata": {
                "consensus_method": "agentic_adjudication",
                "aggregator_model": "phi4",
                "source_models_count": 3,
                "source_models": MODELS,
                "reliability_tier": "high"
            },
            "consensus_result": [{"id": 1}]
        }
        assert len(fake_api.requests) == 1
        user_message = fake_api.requests[0]["messages"][1]["content"]
        assert all(model in user_message for model in MODELS)

    @pytest.mark.parametrize("answer", [
        '{"a": 1}', '```json\n{"a": 1}\n```', '```\n{"a": 1}\n```\n'
    ], ids=["plain", "json fence", "fence without language"])
    def test_code_fences_are_removed(self, manager, save_output, fake_api, project_dir, answer):
        save_output("model_a", [{"id": 1}])
        fake_api.answer = lambda model, messages: answer
        assert self.run(manager) is True
        saved = json.loads(self.saved_file(project_dir).read_text(encoding="utf-8"))
        assert saved["consensus_result"] == {"a": 1}

    def test_unusable_answers_are_left_out(self, manager, save_output, project_dir):
        """Test an empty file, an empty list and invalid JSON"""
        save_output("model_a", [{"id": 1}])
        save_output("model_b", "")
        save_output("model_c", [])

        assert self.run(manager) is True

        saved = json.loads(self.saved_file(project_dir).read_text(encoding="utf-8"))
        assert saved["metadata"]["source_models"] == ["model_a"]
        assert saved["metadata"]["reliability_tier"] == "partial_data"

    def test_chat_without_answers(self, manager, save_output, fake_api):
        """Test that no request is sent when there is nothing to merge"""
        save_output("model_a", "[{")
        assert self.run(manager) is False
        assert fake_api.requests == []

    def test_invalid_answer_is_not_saved(self, manager, save_output, fake_api, project_dir):
        save_output("model_a", [{"id": 1}])
        fake_api.answer = lambda model, messages: "I cannot do that."
        assert self.run(manager) is False
        assert not self.saved_file(project_dir).exists()
