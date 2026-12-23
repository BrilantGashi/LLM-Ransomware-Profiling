"""
Unit tests for the CSV datasets.

Run: pytest tests/unit/test_aggregator.py -v
"""

import json

import pytest

from generative_ai_project.src.analysis import aggregator
from generative_ai_project.src.analysis.aggregator import DataAggregator


TACTICAL = {
    "metadata": {"victim_size": "SME", "attack_type": "Double_Extortion"},
    "financial_negotiation": {
        "initial_demand": 100000, "final_agreed_price": 60000,
        "discount_percentage": 40, "currency": "USD"
    },
    "technical_indicators": {"data_volume_gb": 120, "exfiltration_confirmed": True},
    "negotiation_dynamics": {"outcome_status": "Paid", "attacker_flexibility": "Medium"}
}

PROFILE = {
    "attacker_profile": {
        "communication_tone": "Professional", "competence_level": "Organized_Group",
        "primary_strategy": "Competing", "influence_tactics": ["Authority", "Scarcity"]
    },
    "victim_profile": {
        "emotional_trajectory": "Panic", "negotiation_tactic": "Defiance",
        "tactic_effectiveness": "Medium"
    }
}


def speech_message(primary_act="DIRECTIVE", function="GROUNDS_FACTS", **fields):
    return {"party": "Victim", "primary_act": primary_act, "argumentative_function": function,
            "consensus_score": 1.0, **fields}


@pytest.fixture
def save_consensus(tmp_path):
    """Function that writes one consensus file. A string is written as it is."""
    def save(task, group, chat_id, content):
        path = tmp_path / "data" / "consensus" / task / group / f"{chat_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(content, str):
            content = json.dumps(content)
        path.write_text(content, encoding="utf-8")
    return save


class TestNegotiations:
    """Test the dataset with one row per chat"""

    def test_all_columns(self, tmp_path, save_consensus):
        save_consensus("tactical_extraction", "Akira", "chat_1", TACTICAL)
        save_consensus("psychological_profiling", "Akira", "chat_1", PROFILE)

        df = DataAggregator(tmp_path).aggregate_negotiations()

        assert df.to_dict("records") == [{
            "chat_id": "chat_1", "group": "Akira",
            "victim_size": "SME", "attack_type": "Double_Extortion",
            "initial_demand": 100000, "final_price": 60000, "discount_pct": 40,
            "currency": "USD", "data_volume_gb": 120, "exfiltration_confirmed": True,
            "outcome": "Paid", "attacker_flexibility": "Medium",
            "attacker_tone": "Professional", "attacker_competence": "Organized_Group",
            "attacker_strategy": "Competing", "influence_tactics": "Authority, Scarcity",
            "victim_emotion": "Panic", "victim_strategy": "Defiance",
            "victim_effectiveness": "Medium"
        }]

    def test_field_names_of_the_earlier_prompt(self, tmp_path, save_consensus):
        save_consensus("tactical_extraction", "Akira", "chat_1", TACTICAL)
        save_consensus("psychological_profiling", "Akira", "chat_1", {
            "attacker_profile": {
                "primary_strategy_dual_concern": "Collaborating",
                "cialdini_influence_tactics": ["Authority"]
            },
            "victim_profile": {"primary_negotiation_tactic": "Technical_Stalling"}
        })

        row = DataAggregator(tmp_path).aggregate_negotiations().iloc[0]

        assert row["attacker_strategy"] == "Collaborating"
        assert row["influence_tactics"] == "Authority"
        assert row["victim_strategy"] == "Technical_Stalling"

    def test_rows_are_sorted_ignoring_case(self, tmp_path, save_consensus):
        for group, chat_id in [("LockBit", "1"), ("Conti", "B"), ("Conti", "a"), ("akira", "1")]:
            save_consensus("tactical_extraction", group, chat_id, TACTICAL)

        df = DataAggregator(tmp_path).aggregate_negotiations()

        assert list(zip(df["group"], df["chat_id"])) == [
            ("akira", "1"), ("Conti", "a"), ("Conti", "B"), ("LockBit", "1")
        ]

    @pytest.mark.parametrize("section, field, value", [
        ("financial_negotiation", "discount_percentage", 120),
        ("financial_negotiation", "discount_percentage", -5),
        ("financial_negotiation", "initial_demand", "about 5k"),
        ("technical_indicators", "data_volume_gb", -1)
    ])
    def test_invalid_record_is_left_out(self, tmp_path, save_consensus, section, field, value):
        invalid = {**TACTICAL, section: {**TACTICAL[section], field: value}}
        save_consensus("tactical_extraction", "Akira", "good", TACTICAL)
        save_consensus("tactical_extraction", "Akira", "bad", invalid)

        agg = DataAggregator(tmp_path)

        assert list(agg.aggregate_negotiations()["chat_id"]) == ["good"]
        assert agg.get_aggregation_stats()["validation_failures"] == 1

    def test_sections_that_are_not_objects(self, tmp_path, save_consensus):
        """Test that null or wrong sections give empty columns"""
        save_consensus("tactical_extraction", "Akira", "chat_1", {
            "metadata": None, "financial_negotiation": "none", "technical_indicators": []
        })
        row = DataAggregator(tmp_path).aggregate_negotiations().iloc[0]
        assert row["chat_id"] == "chat_1"
        assert row["victim_size"] is None
        assert row["initial_demand"] is None

    def test_no_data(self, tmp_path):
        assert DataAggregator(tmp_path).aggregate_negotiations().empty


class TestSpeechActs:
    """Test the dataset with one row per message"""

    def test_position_in_the_chat(self, tmp_path, save_consensus):
        save_consensus("speech_act_analysis", "Akira", "chat_1", [speech_message()] * 10)
        df = DataAggregator(tmp_path).aggregate_speech_acts()
        assert list(df["msg_index"]) == list(range(10))
        assert list(df["progress"]) == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        assert df["progress_bin"].iloc[0] == 3
        assert df["progress_bin"].iloc[-1] == 20
        assert list(df["phase"]) == ["opening"] * 3 + ["middle"] * 3 + ["closing"] * 4

    def test_phase_of_the_model_is_kept(self, tmp_path, save_consensus):
        save_consensus("speech_act_analysis", "Akira", "chat_1",
                       [speech_message(phase="BARGAINING_CONCESSION")])
        df = DataAggregator(tmp_path).aggregate_speech_acts()
        assert df["phase"].iloc[0] == "BARGAINING_CONCESSION"

    def test_no_data(self, tmp_path):
        agg = DataAggregator(tmp_path)
        assert agg.aggregate_speech_acts().empty
        assert all(df.empty for df in agg.aggregate_temporal_evolution())
        assert all(df.empty for df in agg.aggregate_group_profiles())


class TestFrequencies:
    """Test the frequencies over time and by group"""

    @pytest.fixture
    def agg(self, tmp_path, save_consensus):
        """Two groups with two messages each"""
        save_consensus("speech_act_analysis", "Akira", "chat_1",
                       [speech_message("DIRECTIVE"), speech_message("COMMISSIVE")])
        save_consensus("speech_act_analysis", "Conti", "chat_2",
                       [speech_message("DIRECTIVE"), speech_message("DIRECTIVE")])
        return DataAggregator(tmp_path)

    def test_temporal_evolution(self, agg):
        """Test the number of messages in each bin"""
        primary, functions = agg.aggregate_temporal_evolution()
        assert primary.to_dict("index") == {
            11: {"COMMISSIVE": 0.0, "DIRECTIVE": 2.0},
            20: {"COMMISSIVE": 1.0, "DIRECTIVE": 1.0}
        }
        assert functions["GROUNDS_FACTS"].sum() == 4

    def test_group_profiles(self, agg):
        """Test that the shares of a group add up to 1"""
        primary, functions = agg.aggregate_group_profiles()
        assert primary.to_dict("index") == {
            "Akira": {"COMMISSIVE": 0.5, "DIRECTIVE": 0.5},
            "Conti": {"COMMISSIVE": 0.0, "DIRECTIVE": 1.0}
        }
        assert list(functions.sum(axis=1)) == [1.0, 1.0]

    def test_column_without_a_name_is_removed(self, tmp_path, save_consensus):
        save_consensus("speech_act_analysis", "Akira", "chat_1",
                       [speech_message("DIRECTIVE"), speech_message(" ")])
        primary, _ = DataAggregator(tmp_path).aggregate_temporal_evolution()
        assert list(primary.columns) == ["DIRECTIVE"]


class TestStatistics:
    """Test get_aggregation_stats"""

    def test_statistics(self, tmp_path, save_consensus):
        no_price = {**TACTICAL, "financial_negotiation": {"initial_demand": 1000}}
        save_consensus("tactical_extraction", "Akira", "chat_1", TACTICAL)
        save_consensus("tactical_extraction", "Conti", "chat_2", no_price)
        save_consensus("psychological_profiling", "Akira", "chat_1", PROFILE)
        save_consensus("speech_act_analysis", "Akira", "chat_1", [speech_message()] * 3)
        save_consensus("speech_act_analysis", "Akira", "chat_3", "[{")

        assert DataAggregator(tmp_path).get_aggregation_stats() == {
            "total_chats": 2,
            "chats_with_psychological": 1,
            "psychological_coverage_pct": 50.0,
            "financial_completeness_pct": 66.67,
            "groups_processed": 2,
            "total_messages": 3,
            "avg_messages_per_chat": 3.0,
            "avg_consensus_score": 1.0,
            "corrupted_files": 1,
            "validation_failures": 0,
            "missing_consensus_data": 0
        }

    def test_chats_without_profiles(self, tmp_path, save_consensus):
        save_consensus("tactical_extraction", "Akira", "chat_1", TACTICAL)
        stats = DataAggregator(tmp_path).get_aggregation_stats()
        assert stats["chats_with_psychological"] == 0
        assert stats["missing_consensus_data"] == 2

    def test_no_data(self, tmp_path):
        assert DataAggregator(tmp_path).get_aggregation_stats() == {
            "status": "NO_DATA", "missing_consensus_data": 3
        }


class TestMain:
    """Test the script, in a temporary project folder"""

    @pytest.fixture(autouse=True)
    def temporary_project(self, tmp_path, monkeypatch):
        script = tmp_path / "src" / "analysis" / "aggregator.py"
        monkeypatch.setattr(aggregator, "__file__", str(script))

    def test_all_files_are_written(self, tmp_path, save_consensus):
        save_consensus("tactical_extraction", "Akira", "chat_1", TACTICAL)
        save_consensus("psychological_profiling", "Akira", "chat_1", PROFILE)
        save_consensus("speech_act_analysis", "Akira", "chat_1", [speech_message()] * 3)

        aggregator.main()

        processed_dir = tmp_path / "data" / "processed"
        assert sorted(path.name for path in processed_dir.iterdir()) == [
            "AGGREGATION_METADATA.json",
            "dataset_negotiations.csv", "dataset_speech_acts.csv",
            "group_argumentative.csv", "group_speech_acts.csv",
            "temporal_argumentative.csv", "temporal_speech_acts.csv"
        ]

    def test_exit_code_without_data(self, capsys):
        with pytest.raises(SystemExit) as error:
            aggregator.main()
        assert error.value.code == 1
        assert "NO CONSENSUS DATA FOUND" in capsys.readouterr().out
