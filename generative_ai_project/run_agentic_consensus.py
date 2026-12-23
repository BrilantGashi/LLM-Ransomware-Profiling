#!/usr/bin/env python3
"""
Merges the outputs of the models with one more model, the adjudicator.

For each chat in data/outputs the adjudicator receives the answers of the
source models and returns a single JSON. The results are saved in
data/consensus_agentic. The majority vote in data/consensus is a separate step:
run_pipeline.py and src/analysis/consensus.py compute it without calling a model.

Usage:
    python run_agentic_consensus.py
    python run_agentic_consensus.py --task tactical_extraction --model gpt-oss
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Set, Tuple

from src.analysis.agentic_consensus import AgenticConsensusManager


PROJECT_ROOT = Path(__file__).resolve().parent

TASKS = ['speech_act_analysis', 'psychological_profiling', 'tactical_extraction']

# Models whose outputs are merged. They should match the ensemble that produced
# data/outputs: a model without outputs is skipped.
SOURCE_MODELS = ['qwen3', 'phi4-mini', 'llama3.2']

logger = logging.getLogger("ConsensusRunner")


def parse_arguments() -> argparse.Namespace:
    """Parse the command line options."""
    parser = argparse.ArgumentParser(description="Run Agentic Consensus Pipeline")
    parser.add_argument(
        "--task",
        type=str,
        choices=[*TASKS, 'all'],
        default='all',
        help="Specific task to process"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="phi4",
        help="Model to use for the consensus agent (adjudicator, default: phi4)"
    )
    return parser.parse_args()


def setup_logging() -> None:
    """Send the log to the console and to logs/consensus_pipeline.log."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "consensus_pipeline.log", mode='a', encoding='utf-8')
        ]
    )


def find_chats(task_dir: Path) -> Set[Tuple[str, str]]:
    """Return the (group, chat_id) pairs that have an output from any model."""
    return {
        (chat_file.parent.name, chat_file.stem)
        for chat_file in task_dir.glob("*/*/*.json")
    }


def process_task(manager: AgenticConsensusManager, task: str) -> None:
    """Merge the outputs of all the chats of one task."""
    logger.info(f"--- Task: {task} ---")

    task_dir = PROJECT_ROOT / "data" / "outputs" / task
    if not task_dir.exists():
        logger.warning(f"Output directory for task {task} does not exist. Skipping.")
        return

    chats = find_chats(task_dir)
    if not chats:
        logger.warning(f"No chats found for task {task}.")
        return

    success_count = 0
    for group, chat_id in sorted(chats):
        try:
            if manager.run_consensus_for_chat(task, group, chat_id, SOURCE_MODELS):
                success_count += 1
        except Exception as e:
            logger.error(f"Unexpected error processing {chat_id}: {e}")

    logger.info(
        f"Task {task} completed: {success_count}/{len(chats)} chats processed successfully.\n"
    )


def main():
    """Run the adjudicator on the selected tasks."""
    args = parse_arguments()
    setup_logging()

    tasks: List[str] = TASKS if args.task == 'all' else [args.task]
    manager = AgenticConsensusManager(PROJECT_ROOT, consensus_model=args.model)

    logger.info("=" * 60)
    logger.info("STARTING AGENTIC CONSENSUS PIPELINE")
    logger.info(f"Adjudicator Model: {args.model}")
    logger.info(f"Target Tasks: {tasks}")
    logger.info("=" * 60)

    for task in tasks:
        process_task(manager, task)

    logger.info("Consensus pipeline execution finished.")


if __name__ == "__main__":
    main()
