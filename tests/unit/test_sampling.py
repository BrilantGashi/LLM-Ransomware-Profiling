"""
Unit tests for the selection of the chats.

Run: pytest tests/unit/test_sampling.py -v
"""

import json
from pathlib import Path

import pytest

from generative_ai_project.src.utils.sampling import (
    filter_db_by_sample,
    length_bin,
    load_sample_manifest,
    save_sample_manifest,
    stratified_sample_chats,
)


DATA_DIR = Path(__file__).resolve().parents[2] / "generative_ai_project" / "data"


def make_dataset(*message_counts):
    """Dataset with one group and one chat for each number of messages."""
    return {"Group": {
        f"chat_{i}": {"dialogue": [{}] * count} for i, count in enumerate(message_counts)
    }}


@pytest.mark.parametrize("message_count, expected", [
    (0, "<10"), (9, "<10"), (10, "10-30"), (30, "10-30"), (31, "30-60"), (60, "30-60"),
    (61, "60-100"), (100, "60-100"), (101, "100-150"), (150, "100-150"), (151, ">150")
])
def test_length_bin(message_count, expected):
    assert length_bin(message_count) == expected


class TestStratifiedSample:
    """Test stratified_sample_chats"""

    def test_only_chats_from_31_to_60_messages(self):
        sampled = stratified_sample_chats(make_dataset(5, 30, 31, 45, 60, 61, 200), verbose=False)
        assert sorted(sampled) == [
            ("Group", "chat_2", 31), ("Group", "chat_3", 45), ("Group", "chat_4", 60)
        ]

    def test_at_most_40_chats(self):
        sampled = stratified_sample_chats(make_dataset(*[45] * 50), verbose=False)
        assert len(sampled) == len(set(sampled)) == 40

    def test_seed(self):
        """Test that the sample depends only on the seed"""
        dataset = make_dataset(*[45] * 50)
        first = stratified_sample_chats(dataset, random_seed=1, verbose=False)
        assert stratified_sample_chats(dataset, random_seed=1, verbose=False) == first
        assert stratified_sample_chats(dataset, random_seed=2, verbose=False) != first

    def test_no_chat_to_sample(self, capsys):
        """Test that the printed percentage does not divide by zero"""
        assert stratified_sample_chats(make_dataset(5, 200)) == []
        assert "PERCENTAGE: 0.0% of eligible data" in capsys.readouterr().out


def test_filter_keeps_only_the_sampled_chats():
    dataset = {"A": {"1": {}, "2": {}}, "B": {"1": {}}}
    assert filter_db_by_sample(dataset, [("A", "2", 40)]) == {"A": {"2": {}}}


def test_manifest_is_saved_and_loaded(tmp_path):
    sampled = [("Group", "chat_1", 45), ("Group", "chat_2", 31)]
    manifest_path = tmp_path / "data" / "manifest.json"
    save_sample_manifest(sampled, manifest_path, random_seed=7)

    assert load_sample_manifest(manifest_path) == sampled
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["random_seed"] == 7
    assert manifest["total_sampled"] == 2


def test_sample_of_the_thesis_can_be_drawn_again():
    """Test that data/sample_manifest.json is the sample drawn with its seed."""
    manifest_path = DATA_DIR / "sample_manifest.json"
    seed = json.loads(manifest_path.read_text(encoding="utf-8"))["random_seed"]
    messages_db = json.loads((DATA_DIR / "raw" / "messages.json").read_text(encoding="utf-8"))

    sampled = stratified_sample_chats(messages_db, random_seed=seed, verbose=False)

    assert sampled == load_sample_manifest(manifest_path), (
        "The dataset changed after the sample was drawn. To draw a new one, run "
        "run_pipeline.py --use-sampling --new-sample"
    )
