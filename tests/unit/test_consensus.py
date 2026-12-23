"""
Unit tests for the majority vote.

Run: pytest tests/unit/test_consensus.py -v
"""

import json

import pytest

from generative_ai_project.src.analysis.consensus import (
    ConsensusManager,
    load_models_from_config,
    run_batch_consensus,
)


MODELS = ["model_a", "model_b", "model_c"]


@pytest.fixture
def speech(tmp_path):
    """Consensus of the speech acts"""
    return ConsensusManager(tmp_path, "speech_act_analysis")


@pytest.fixture
def tactical(tmp_path):
    """Consensus of the tactical extraction"""
    return ConsensusManager(tmp_path, "tactical_extraction")


def save_output(base_dir, task, model, chat_id, content):
    """Save the answer of a model as run_pipeline.py does."""
    path = base_dir / "data" / "outputs" / task / model / "Group" / f"{chat_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def message(primary_act, function="GROUNDS_FACTS", **fields):
    return {"primary_act": primary_act, "argumentative_function": function, **fields}


class TestInitialization:
    """Test the arguments of ConsensusManager"""

    @pytest.mark.parametrize("arguments", [
        {"min_models": 1}, {"min_confidence": 1.5}, {"min_confidence": -0.1},
        {"task_name": "unknown_task"}
    ])
    def test_invalid_arguments(self, tmp_path, arguments):
        with pytest.raises(ValueError):
            ConsensusManager(tmp_path, **arguments)


class TestSpeechActs:
    """Test the vote on each message"""

    def test_majority_wins(self, speech):
        consensus, summary = speech.compute_consensus({
            "model_a": [message("DIRECTIVE")],
            "model_b": [message("COMMISSIVE")],
            "model_c": [message("DIRECTIVE")]
        })
        assert consensus[0]["primary_act"] == "DIRECTIVE"
        # 2/3 for the speech act and 3/3 for the argumentative function
        assert consensus[0]["consensus_score"] == pytest.approx(0.8335, abs=0.001)
        assert summary["total_messages"] == 1
        assert summary["models_used"] == 3
        assert summary["tie_cases"] == 0

    def test_tie_goes_to_the_first_label_in_alphabetical_order(self, speech):
        consensus, summary = speech.compute_consensus({
            "model_a": [message("DIRECTIVE")],
            "model_b": [message("COMMISSIVE")]
        })
        assert consensus[0]["primary_act"] == "COMMISSIVE"
        assert summary["tie_cases"] == 1

    def test_missing_labels_do_not_vote(self, speech):
        """Test empty labels, missing labels and a shorter answer"""
        consensus, _ = speech.compute_consensus({
            "model_a": [message("DIRECTIVE"), message("DIRECTIVE")],
            "model_b": [message(""), {"party": "Victim"}],
            "model_c": [message(None)]
        })
        assert [m["primary_act"] for m in consensus] == ["DIRECTIVE", "DIRECTIVE"]

    def test_no_label_at_all(self, speech):
        consensus, summary = speech.compute_consensus({"model_a": [{"party": "Victim"}]})
        assert consensus == [{
            "party": "Victim",
            "primary_act": "Unknown",
            "argumentative_function": "Unknown",
            "consensus_score": 0.0
        }]
        assert summary["low_confidence_cases"] == 1

    def test_other_fields_come_from_the_first_model(self, speech):
        model_data = {
            "model_a": [message("DIRECTIVE", phase="OPENING_CONTACT")],
            "model_b": [message("DIRECTIVE", phase="OTHER", party="Victim")]
        }
        consensus, _ = speech.compute_consensus(model_data)
        assert consensus[0]["phase"] == "OPENING_CONTACT"
        assert "party" not in consensus[0]
        assert "consensus_score" not in model_data["model_a"][0]


class TestFields:
    """Test the vote on each field"""

    def test_nested_fields(self, tactical):
        consensus, summary = tactical.compute_consensus({
            "model_a": {"metadata": {"victim_size": "SME"}, "price": 100},
            "model_b": {"metadata": {"victim_size": "SME", "attack_type": "Unknown"}},
            "model_c": {"metadata": {"victim_size": "Enterprise"}, "price": None}
        })
        assert consensus == {
            "metadata": {"attack_type": "Unknown", "victim_size": "SME"},
            "price": 100
        }
        assert summary["total_fields"] == 3
        assert summary["min_confidence"] == 0.667

    def test_lists_are_compared_as_a_whole(self, tactical):
        consensus, _ = tactical.compute_consensus({
            "model_a": {"tactics": ["Authority", "Scarcity"]},
            "model_b": {"tactics": ["Authority", "Scarcity"]},
            "model_c": {"tactics": ["Authority"]}
        })
        assert consensus == {"tactics": ["Authority", "Scarcity"]}

    def test_field_that_is_always_null(self, tactical):
        consensus, _ = tactical.compute_consensus({
            "model_a": {"price": None}, "model_b": {"price": None}
        })
        assert consensus == {"price": None}

    def test_no_models(self, tactical, speech):
        assert tactical.compute_consensus({}) == ({}, {})
        assert speech.compute_consensus({}) == ([], {})


class TestConsensusFiles:
    """Test the files read from data/outputs and written to data/consensus"""

    def test_result_is_saved(self, tmp_path, speech):
        for model in MODELS:
            save_output(tmp_path, "speech_act_analysis", model, "chat_1", [message("DIRECTIVE")])

        assert speech.run_consensus_pipeline("Group", "chat_1", MODELS) is True

        saved = tmp_path / "data" / "consensus" / "speech_act_analysis" / "Group" / "chat_1.json"
        assert json.loads(saved.read_text(encoding="utf-8"))[0]["consensus_score"] == 1.0
        assert speech.get_consensus_stats()["chats_processed"] == 1

    def test_unusable_answers_are_left_out(self, tmp_path, speech):
        """Test a missing file, an invalid file, an empty list and the wrong type"""
        save_output(tmp_path, "speech_act_analysis", "model_a", "chat_1", [message("DIRECTIVE")])
        save_output(tmp_path, "speech_act_analysis", "model_b", "chat_1", {"not": "a list"})
        save_output(tmp_path, "speech_act_analysis", "model_c", "chat_1", [])
        save_output(tmp_path, "speech_act_analysis", "model_d", "chat_1", [])
        outputs_dir = tmp_path / "data" / "outputs" / "speech_act_analysis"
        (outputs_dir / "model_d" / "Group" / "chat_1.json").write_text("[{", encoding="utf-8")

        model_data = speech.load_model_outputs(
            "Group", "chat_1", ["model_a", "model_b", "model_c", "model_d", "model_e"]
        )

        assert list(model_data) == ["model_a"]
        assert speech.stats["missing_annotations"] == 2

    def test_chat_without_answers(self, tmp_path, speech):
        assert speech.run_consensus_pipeline("Group", "chat_1", MODELS) is False
        assert speech.get_consensus_stats()["failed_chats"] == 1
        assert not (tmp_path / "data" / "consensus" / "speech_act_analysis" / "Group").exists()

    def test_batch(self, project_dir, capsys):
        """Test the consensus of all the chats, with the models of model_config.yaml"""
        models = load_models_from_config(project_dir)
        for model in models:
            for chat_id in ["chat_1", "chat_2"]:
                save_output(project_dir, "tactical_extraction", model, chat_id, {"price": 1})

        run_batch_consensus(project_dir, ["tactical_extraction", "speech_act_analysis"])

        saved = project_dir / "data" / "consensus" / "tactical_extraction" / "Group"
        assert sorted(path.name for path in saved.iterdir()) == ["chat_1.json", "chat_2.json"]
        output = capsys.readouterr().out
        assert "Complete: 2/2 chats (confidence: 100.0%)" in output
        assert "No outputs directory" in output

    def test_models_from_config(self, project_dir, edit_config):
        with edit_config() as config:
            config["ensemble_models"] = MODELS
            config["active_model"] = "model_d"
        assert load_models_from_config(project_dir) == MODELS

        with edit_config() as config:
            del config["ensemble_models"]
        assert load_models_from_config(project_dir) == ["model_d"]

        assert load_models_from_config(project_dir / "missing") == []
