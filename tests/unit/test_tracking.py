"""
Unit tests for the timings and the counters of the pipeline.

Run: pytest tests/unit/test_tracking.py -v
"""

import json
from pathlib import Path

import pytest

from generative_ai_project.src.pipeline.tracking import PerformanceTracker, PipelineStats


class TestPerformanceTracker:
    """Test the performance report"""

    def test_nothing_to_report(self, tmp_path):
        """Test that no file is written when nothing was recorded"""
        report_path = tmp_path / "report.json"
        assert PerformanceTracker().save_report(report_path) is False
        assert not report_path.exists()

    def test_report(self, tmp_path):
        """Test the totals and the times of each length band"""
        tracker = PerformanceTracker()
        for message_count, seconds in [(5, 1.0), (40, 2.0), (60, 4.0), (151, 8.0)]:
            tracker.record_execution("chat", "Group", message_count, "phi4-mini", "task", seconds)

        report_path = tmp_path / "data" / "report.json"
        assert tracker.save_report(report_path) is True

        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["total_operations"] == 4
        assert report["total_time_seconds"] == 15.0
        assert list(report["by_length_bin"]) == ["<10", "30-60", ">150"]
        assert report["by_length_bin"]["30-60"] == {
            "count": 2,
            "mean_seconds": 3.0,
            "min_seconds": 2.0,
            "max_seconds": 4.0,
            "total_seconds": 6.0
        }


class TestPipelineStats:
    """Test the final summary"""

    @pytest.fixture
    def stats(self):
        """Counters of a run with one valid answer, one invalid answer and one error."""
        stats = PipelineStats()
        stats.total_chats = stats.completed_chats = 2
        stats.increment_task("phi4-mini", "speech_act_analysis")
        stats.add_success("phi4-mini")
        stats.increment_task("phi4-mini", "speech_act_analysis")
        stats.add_warning("chat_2", "Invalid JSON", model="phi4-mini")
        stats.add_error("chat_3", "Timeout")
        stats.add_chunked_chat("chat_1", 9)
        stats.add_few_shot_loaded("speech_act_analysis", 2)
        return stats

    def test_counters(self, stats):
        assert stats.model_stats["phi4-mini"] == {"valid": 1, "invalid": 1, "tasks": 2}
        assert stats.task_completion["speech_act_analysis"] == 2
        assert stats.chat_warnings["chat_2"] == ["Invalid JSON"]
        assert stats.chat_errors["chat_3"] == ["Timeout"]
        assert (stats.chunked_chats, stats.total_chunks_processed) == (1, 9)

    def test_summary(self, stats, capsys):
        stats.print_summary(Path("logs/pipeline_1.log"))
        output = capsys.readouterr().out
        assert "Completed:          2 (100.0%)" in output
        assert "1 chats -> 9 chunks" in output
        assert "1/  2 valid JSON ( 50.0%)" in output
        assert "chat_2: 1 issue(s)" in output
        assert "chat_3: Timeout" in output
        assert "Logs:    pipeline_1.log" in output

    def test_summary_without_chats(self, capsys):
        """Test that an empty run does not divide by zero"""
        PipelineStats().print_summary()
        assert "Completed:          0 (0.0%)" in capsys.readouterr().out
