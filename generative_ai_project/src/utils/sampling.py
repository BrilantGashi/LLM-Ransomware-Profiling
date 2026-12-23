"""Selection of the chats to analyze, based on how many messages they have."""

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


# Labels of the length bands, from the shortest chats to the longest.
LENGTH_BINS = ('<10', '10-30', '30-60', '60-100', '100-150', '>150')

SAMPLED_BIN = '30-60'
SAMPLE_SIZE = 40


def length_bin(message_count: int) -> str:
    """Return the length band of a chat. The upper bound belongs to the band."""
    if message_count < 10:
        return '<10'
    if message_count <= 30:
        return '10-30'
    if message_count <= 60:
        return '30-60'
    if message_count <= 100:
        return '60-100'
    if message_count <= 150:
        return '100-150'
    return '>150'


def stratified_sample_chats(
    messages_db: Dict,
    random_seed: int = 42,
    verbose: bool = True
) -> List[Tuple[str, str, int]]:
    """
    Group the chats by length and draw a random sample from the 30-60 band.

    At most 40 chats are drawn. The other bands are counted and skipped.

    Args:
        messages_db: Content of messages.json, {group: {chat_id: {dialogue: [...]}}}
        random_seed: Seed of the draw. The same seed on the same messages.json
            gives the same sample.
        verbose: Print how many chats each band has and how many were drawn

    Returns:
        List of (group, chat_id, message_count) tuples
    """
    bins = {name: [] for name in LENGTH_BINS}

    for group, chats in messages_db.items():
        for chat_id, chat_data in chats.items():
            msg_count = len(chat_data.get('dialogue', []))
            bins[length_bin(msg_count)].append((group, chat_id, msg_count))

    eligible = bins[SAMPLED_BIN]
    sampled = random.Random(random_seed).sample(eligible, k=min(SAMPLE_SIZE, len(eligible)))

    if verbose:
        _print_distribution(bins)
        _print_sampling(bins, sampled)

    return sampled


def _print_distribution(bins: Dict[str, List]) -> None:
    """Print the number of chats in each length band."""
    print("\n" + "=" * 50)
    print("DATASET DISTRIBUTION")
    print("=" * 50)
    for bin_name, chats in bins.items():
        print(f"{bin_name:>10}: {len(chats):>3} chats")
    print(f"{'TOTAL':>10}: {sum(len(chats) for chats in bins.values()):>3} chats")
    print("=" * 50 + "\n")


def _print_sampling(bins: Dict[str, List], sampled: List[Tuple[str, str, int]]) -> None:
    """Print how many chats were drawn from each length band."""
    print("STRATIFIED SAMPLING EXECUTION")
    print("-" * 50)
    print(f"Excluded chats <10 messages: {len(bins['<10'])}")
    for bin_name in LENGTH_BINS[1:]:
        if bin_name == SAMPLED_BIN:
            print(f"Sampled {bin_name}: {len(sampled)}/{len(bins[bin_name])}")
        else:
            print(f"Sampled {bin_name}: 0/{len(bins[bin_name])} (skipped)")

    eligible = len(bins[SAMPLED_BIN])
    percentage = len(sampled) / eligible * 100 if eligible else 0.0
    print("-" * 50)
    print(f"TOTAL SAMPLED: {len(sampled)} chats")
    print(f"PERCENTAGE: {percentage:.1f}% of eligible data")
    print("=" * 50 + "\n")


def save_sample_manifest(
    sampled: List[Tuple[str, str, int]],
    output_path: Path,
    random_seed: int = 42
) -> None:
    """
    Write the sampled chats to a JSON file, so that later runs can reuse them.

    Args:
        sampled: Result of stratified_sample_chats
        output_path: File to write
        random_seed: Seed the sample was drawn with
    """
    manifest = {
        "total_sampled": len(sampled),
        "sampling_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": random_seed,
        "chats": [
            {
                "group": group,
                "chat_id": chat_id,
                "message_count": msg_count
            }
            for group, chat_id, msg_count in sampled
        ]
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Sample manifest saved: {output_path.name}\n")


def load_sample_manifest(manifest_path: Path) -> List[Tuple[str, str, int]]:
    """Read a manifest written by save_sample_manifest."""
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    sampled = [
        (chat['group'], chat['chat_id'], chat['message_count'])
        for chat in manifest['chats']
    ]

    print(f" Loaded existing sample: {len(sampled)} chats")
    print(f"  Date: {manifest['sampling_date']}\n")

    return sampled


def filter_db_by_sample(
    messages_db: Dict,
    sampled: List[Tuple[str, str, int]]
) -> Dict:
    """
    Keep only the sampled chats.

    Returns:
        New dictionary in the format of messages_db, without the groups that
        have no sampled chat
    """
    sampled_set = {(group, chat_id) for group, chat_id, _ in sampled}

    filtered_db = {}
    for group, chats in messages_db.items():
        kept = {
            chat_id: chat_data
            for chat_id, chat_data in chats.items()
            if (group, chat_id) in sampled_set
        }
        if kept:
            filtered_db[group] = kept

    return filtered_db
