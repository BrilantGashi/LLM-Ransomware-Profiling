"""Counters and timings collected while the pipeline runs."""

import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Optional

from ..utils.sampling import LENGTH_BINS, length_bin


logger = logging.getLogger("RansomPipeline")


class PerformanceTracker:
    """Records how long each chat took. Safe to use from several threads."""

    def __init__(self):
        self.metrics = []
        self._lock = Lock()

    def record_execution(
        self,
        chat_id: str,
        group: str,
        message_count: int,
        model: str,
        task: str,
        execution_time: float
    ):
        """
        Record the time one model spent on one chat for one task.

        Args:
            chat_id: Chat identifier
            group: Ransomware group name
            message_count: Number of messages in the chat
            model: Model name
            task: Task name
            execution_time: Elapsed time in seconds
        """
        with self._lock:
            self.metrics.append({
                'chat_id': chat_id,
                'group': group,
                'message_count': message_count,
                'model': model,
                'task': task,
                'execution_time_seconds': execution_time,
                'timestamp': datetime.now().isoformat()
            })

    def save_report(self, output_path: Path) -> bool:
        """
        Write the timings, grouped by chat length, to a JSON file.

        Args:
            output_path: File to write

        Returns:
            True if the report was written, False if nothing was recorded
        """
        if not self.metrics:
            return False

        bins = {name: [] for name in LENGTH_BINS}
        for metric in self.metrics:
            bins[length_bin(metric['message_count'])].append(metric['execution_time_seconds'])

        report = {
            'total_operations': len(self.metrics),
            'total_time_seconds': sum(m['execution_time_seconds'] for m in self.metrics),
            'by_length_bin': {
                bin_name: {
                    'count': len(times),
                    'mean_seconds': sum(times) / len(times),
                    'min_seconds': min(times),
                    'max_seconds': max(times),
                    'total_seconds': sum(times)
                }
                for bin_name, times in bins.items() if times
            }
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info(f"Performance report saved: {output_path}")
        return True


class PipelineStats:
    """Counters for the final summary. Safe to update from several threads."""

    def __init__(self):
        self.start_time = datetime.now()
        self.total_chats = 0
        self.completed_chats = 0
        self.chunked_chats = 0
        self.total_chunks_processed = 0
        self.chat_warnings = defaultdict(list)
        self.chat_errors = defaultdict(list)
        self.model_stats = defaultdict(
            lambda: {'valid': 0, 'invalid': 0, 'tasks': 0}
        )
        self.few_shot_stats = defaultdict(int)
        self.chunk_stats = defaultdict(int)
        self.task_completion = defaultdict(int)
        self._lock = Lock()

    def add_warning(self, chat_id: str, message: str, model: Optional[str] = None):
        """Record a warning for a chat. If a model is given, count one invalid answer for it."""
        with self._lock:
            self.chat_warnings[chat_id].append(message)
            logger.warning(f"{chat_id}: {message}")
            if model:
                self.model_stats[model]['invalid'] += 1

    def add_error(self, chat_id: str, error: str):
        """Record an error for a chat."""
        with self._lock:
            self.chat_errors[chat_id].append(error)
            logger.error(f"{chat_id}: {error}")

    def add_success(self, model: str):
        """Count one valid answer for a model."""
        with self._lock:
            self.model_stats[model]['valid'] += 1

    def increment_task(self, model: str, task_name: Optional[str] = None):
        """Count one chat assigned to a model, and to a task if its name is given."""
        with self._lock:
            self.model_stats[model]['tasks'] += 1
            if task_name:
                self.task_completion[task_name] += 1

    def add_few_shot_loaded(self, task_name: str, count: int):
        """Record how many few-shot examples a task has."""
        with self._lock:
            self.few_shot_stats[task_name] = count

    def add_chunked_chat(self, chat_id: str, num_chunks: int):
        """Record that a chat was split into num_chunks chunks."""
        with self._lock:
            self.chunked_chats += 1
            self.total_chunks_processed += num_chunks
            self.chunk_stats[chat_id] = num_chunks

    def duration(self) -> str:
        """Return the time elapsed since the start as H:MM:SS."""
        elapsed = datetime.now() - self.start_time
        return str(elapsed).split('.')[0]

    def print_summary(self, log_file: Optional[Path] = None):
        """
        Print the counters collected during the run.

        Args:
            log_file: Log file to mention at the end, if there is one
        """
        completed_pct = (
            self.completed_chats / self.total_chats * 100 if self.total_chats else 0.0
        )

        print("\n" + "=" * 70)
        print("PIPELINE EXECUTION COMPLETE")
        print("=" * 70)
        print(f"Duration: {self.duration()}")

        print("\nSUMMARY")
        print(f"  Total Chats:        {self.total_chats}")
        print(f"  Completed:          {self.completed_chats} ({completed_pct:.1f}%)")
        print(f"  Chunked:            {self.chunked_chats} chats "
              f"-> {self.total_chunks_processed} chunks")
        print(f"  With Warnings:      {len(self.chat_warnings)}")
        print(f"  Errors:             {len(self.chat_errors)}")

        if self.task_completion:
            print("\nTASK COMPLETION")
            for task_name, count in sorted(self.task_completion.items()):
                print(f"  {task_name:30s}: {count:4d} completions")

        if self.few_shot_stats:
            print("\nFEW-SHOT EXAMPLES LOADED")
            for task_name, count in sorted(self.few_shot_stats.items()):
                print(f"  {task_name:25s}: {count} examples")

        if self.chunk_stats:
            print("\nTOP CHUNKED CHATS")
            sorted_chunks = sorted(
                self.chunk_stats.items(),
                key=lambda item: item[1],
                reverse=True
            )
            for chat_id, num_chunks in sorted_chunks[:5]:
                print(f"  {chat_id:25s}: {num_chunks} chunks")

        if self.model_stats:
            print("\nMODEL PERFORMANCE")
            for model, stats in sorted(self.model_stats.items()):
                total = stats['valid'] + stats['invalid']
                if total == 0:
                    continue
                success_rate = stats['valid'] / total * 100
                print(f"  {model:12s}: {stats['tasks']:3d} tasks, "
                      f"{stats['valid']:3d}/{total:3d} valid JSON "
                      f"({success_rate:5.1f}%)")

        if self.chat_warnings:
            print(f"\nWARNINGS ({len(self.chat_warnings)} chats)")
            for chat_id, warnings in sorted(self.chat_warnings.items())[:5]:
                print(f"  {chat_id}: {len(warnings)} issue(s)")
            if len(self.chat_warnings) > 5:
                print(f"  ... +{len(self.chat_warnings) - 5} more (see logs)")

        if self.chat_errors:
            print(f"\nERRORS ({len(self.chat_errors)} chats)")
            for chat_id, errors in sorted(self.chat_errors.items())[:3]:
                print(f"  {chat_id}: {errors[0][:60]}")
            if len(self.chat_errors) > 3:
                print(f"  ... +{len(self.chat_errors) - 3} more (see logs)")

        print("\n" + "=" * 70)
        print("Outputs: data/outputs/")
        if log_file:
            print(f"Logs:    {log_file.name}")
        print("=" * 70 + "\n")
