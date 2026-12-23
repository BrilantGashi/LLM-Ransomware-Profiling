#!/usr/bin/env python3
"""
Ransomware negotiation analysis pipeline.

Each model of the ensemble labels each chat for three tasks: speech acts,
psychological profile and tactical indicators. The answers are saved in
data/outputs and their majority vote in data/consensus.

Usage:
    python run_pipeline.py
    python run_pipeline.py --use-sampling --use-existing-sample
    python run_pipeline.py --help

Author: Brilant Gashi
Institution: University of Brescia
Academic Year: 2024-2025
"""

import argparse
import logging
import sys
from pathlib import Path

from src.pipeline.logging_setup import setup_logging
from src.pipeline.runner import RansomwarePipeline


BASE_DIR = Path(__file__).resolve().parent

logger = logging.getLogger("RansomPipeline")


def parse_arguments() -> argparse.Namespace:
    """Parse the command line options."""
    parser = argparse.ArgumentParser(
        description='Execute ransomware negotiation analysis pipeline'
    )
    parser.add_argument(
        '--use-sampling',
        action='store_true',
        help='Process a random sample of the chats with 31 to 60 messages (at most 40 chats)'
    )
    parser.add_argument(
        '--use-existing-sample',
        action='store_true',
        help='With --use-sampling: reuse data/sample_manifest.json if it exists'
    )
    parser.add_argument(
        '--new-sample',
        action='store_true',
        help='With --use-sampling: draw a new sample even if --use-existing-sample is given'
    )
    parser.add_argument(
        '--max-chats',
        type=int,
        default=None,
        help='Maximum number of chats to process'
    )
    parser.add_argument(
        '--sample-seed',
        type=int,
        default=42,
        help='Random seed for sampling reproducibility (default: 42)'
    )
    return parser.parse_args()


def main():
    """Run the pipeline with the command line options."""
    args = parse_arguments()
    log_file = setup_logging(BASE_DIR / "logs")

    try:
        pipeline = RansomwarePipeline(args, log_file=log_file)
        pipeline.load_resources()
        pipeline.run(max_chats=args.max_chats)

    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user.")
        sys.exit(0)

    except Exception as e:
        print(f"\nFatal Error: {e}")
        logger.critical(e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
