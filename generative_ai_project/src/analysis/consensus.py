"""
Consensus by majority vote over the answers of the models.

run_pipeline.py uses ConsensusManager at the end of each run. Run this file to
compute the consensus again from the answers saved in data/outputs:

    python src/analysis/consensus.py

Author: Brilant Gashi
Supervisors: Prof. Federico Cerutti, Prof. Pietro Baroni
Institution: University of Brescia
"""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple, Union

import yaml


logger = logging.getLogger(__name__)

TASKS = ['speech_act_analysis', 'tactical_extraction', 'psychological_profiling']


class ConsensusManager:
    """
    Merges the answers of several models for one task.

    Speech acts are voted message by message. The other tasks are voted field by
    field. In both cases the most frequent value wins, and a tie goes to the
    first value in alphabetical order.
    """

    def __init__(
        self,
        base_dir: Path,
        task_name: str = 'speech_act_analysis',
        min_models: int = 2,
        min_confidence: float = 0.5
    ):
        """
        Args:
            base_dir: Folder that contains data/
            task_name: One of TASKS
            min_models: Number of models the vote is meant for, at least 2. A
                chat with fewer answers is still processed.
            min_confidence: Items with a lower score are counted as low
                confidence in the statistics

        Raises:
            ValueError: If an argument is out of range
        """
        if min_models < 2:
            raise ValueError(f"min_models must be >= 2, got {min_models}")
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0, 1], got {min_confidence}")
        if task_name not in TASKS:
            raise ValueError(f"task_name must be one of {TASKS}, got {task_name}")

        self.base_dir = base_dir
        self.task_name = task_name
        self.min_models = min_models
        self.min_confidence = min_confidence

        self.outputs_dir = base_dir / "data" / "outputs" / task_name
        self.consensus_dir = base_dir / "data" / "consensus" / task_name
        self.consensus_dir.mkdir(parents=True, exist_ok=True)

        self.stats = {
            'chats_processed': 0,
            'items_processed': 0,
            'low_confidence_items': 0,
            'tie_cases': 0,
            'missing_annotations': 0,
            'failed_chats': 0,
            'confidence_scores': [],
            'models_per_chat': []
        }

    def load_model_outputs(
        self,
        group: str,
        chat_id: str,
        models: List[str]
    ) -> Dict[str, Union[List[Dict], Dict]]:
        """
        Read the answers of the models for one chat.

        Returns:
            Dictionary from model name to parsed JSON. An answer is left out if
            the file is missing, is not valid JSON or has the wrong type (a
            non-empty list for speech acts, an object for the other tasks).
        """
        model_data = {}

        for model in models:
            file_path = self.outputs_dir / model / group / f"{chat_id}.json"

            if not file_path.exists():
                self.stats['missing_annotations'] += 1
                continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception as e:
                logger.warning(f"Could not read {file_path}: {e}")
                self.stats['missing_annotations'] += 1
                continue

            if self.task_name == 'speech_act_analysis':
                is_usable = isinstance(data, list) and len(data) > 0
            else:
                is_usable = isinstance(data, dict)

            if is_usable:
                model_data[model] = data

        return model_data

    def compute_consensus(
        self,
        model_data: Dict[str, Union[List[Dict], Dict]]
    ) -> Tuple[Union[List[Dict], Dict], Dict[str, Any]]:
        """
        Vote on the answers for one chat.

        Args:
            model_data: Result of load_model_outputs

        Returns:
            Consensus in the format of the task, and a summary of the scores
        """
        is_speech_act = self.task_name == 'speech_act_analysis'

        if not model_data:
            return ([] if is_speech_act else {}), {}
        if is_speech_act:
            return self._compute_consensus_messages(model_data)
        return self._compute_consensus_fields(model_data)

    def _compute_consensus_messages(
        self,
        model_data: Dict[str, List[Dict]]
    ) -> Tuple[List[Dict], Dict[str, Any]]:
        """
        Vote on primary_act and argumentative_function of each message.

        Messages are matched by position. The other fields come from the first
        model that has the message.
        """
        max_len = max(len(data) for data in model_data.values())

        if max_len == 0:
            return [], {}

        consensus_chat = []
        scores = []
        tie_count = 0

        for i in range(max_len):
            votes_primary = []
            votes_arg = []
            base_msg = None

            for messages in model_data.values():
                if i < len(messages):
                    msg = messages[i]
                    if base_msg is None:
                        base_msg = msg.copy()
                    votes_primary.append(msg.get('primary_act', 'MISSING_LABEL'))
                    votes_arg.append(msg.get('argumentative_function', 'MISSING_LABEL'))
                else:
                    votes_primary.append("MISSING_MSG")
                    votes_arg.append("MISSING_MSG")

            final_primary, score_primary, meta_primary = self._resolve_vote(votes_primary)
            final_arg, score_arg, meta_arg = self._resolve_vote(votes_arg)

            score = (score_primary + score_arg) / 2
            scores.append(score)

            if meta_primary['is_tie'] or meta_arg['is_tie']:
                tie_count += 1

            base_msg['primary_act'] = final_primary
            base_msg['argumentative_function'] = final_arg
            base_msg['consensus_score'] = round(score, 3)
            consensus_chat.append(base_msg)

        summary = self._record_items('total_messages', scores, tie_count, len(model_data))
        return consensus_chat, summary

    def _compute_consensus_fields(
        self,
        model_data: Dict[str, Dict]
    ) -> Tuple[Dict, Dict[str, Any]]:
        """Vote on each field that at least one model returned."""
        all_paths = set()
        for data in model_data.values():
            all_paths.update(self._get_all_paths(data))

        consensus_dict = {}
        scores = []
        tie_count = 0

        for path in sorted(all_paths):
            votes = [self._get_nested_value(data, path) for data in model_data.values()]
            final_value, score, meta = self._resolve_vote_values(votes)
            scores.append(score)

            if meta['is_tie']:
                tie_count += 1

            self._set_nested_value(consensus_dict, path, final_value)

        summary = self._record_items('total_fields', scores, tie_count, len(model_data))
        return consensus_dict, summary

    def _record_items(
        self,
        total_key: str,
        scores: List[float],
        tie_count: int,
        num_models: int
    ) -> Dict[str, Any]:
        """Add the items of one chat to the statistics and return their summary."""
        low_confidence_count = sum(score < self.min_confidence for score in scores)

        self.stats['items_processed'] += len(scores)
        self.stats['tie_cases'] += tie_count
        self.stats['low_confidence_items'] += low_confidence_count
        self.stats['confidence_scores'].extend(scores)
        self.stats['models_per_chat'].append(num_models)

        return {
            total_key: len(scores),
            **self._summarize_scores(scores),
            'tie_cases': tie_count,
            'low_confidence_cases': low_confidence_count,
            'models_used': num_models
        }

    @staticmethod
    def _summarize_scores(scores: List[float]) -> Dict[str, float]:
        """Return mean, minimum and maximum of the scores (0 if there are none)."""
        return {
            'avg_confidence': round(sum(scores) / len(scores), 3) if scores else 0.0,
            'min_confidence': round(min(scores), 3) if scores else 0.0,
            'max_confidence': round(max(scores), 3) if scores else 0.0
        }

    def _get_all_paths(self, d: Dict, parent_path: str = '') -> List[str]:
        """Return the path of every value in a nested dictionary, such as "metadata.victim_size"."""
        paths = []
        for key, value in d.items():
            current_path = f"{parent_path}.{key}" if parent_path else key
            if isinstance(value, dict):
                paths.extend(self._get_all_paths(value, current_path))
            else:
                paths.append(current_path)
        return paths

    def _get_nested_value(self, d: Dict, path: str) -> Any:
        """Return the value at a path, or "MISSING_VALUE" if the path does not exist."""
        value = d
        try:
            for key in path.split('.'):
                value = value[key]
            return value
        except (KeyError, TypeError):
            return "MISSING_VALUE"

    def _set_nested_value(self, d: Dict, path: str, value: Any):
        """Set the value at a path, creating the dictionaries on the way."""
        *parents, last_key = path.split('.')
        current = d
        for key in parents:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[last_key] = value

    def _resolve_vote(self, votes: List[str]) -> Tuple[str, float, Dict[str, Any]]:
        """
        Return the most frequent label, "Unknown" if no model gave one.

        Args:
            votes: One label per model. Missing labels do not count.

        Returns:
            Label, share of the valid votes it received, details of the vote
        """
        valid_votes = [v for v in votes if v not in ["MISSING_MSG", "MISSING_LABEL", None, ""]]

        if not valid_votes:
            return "Unknown", 0.0, {
                'valid_votes': 0,
                'missing_votes': len(votes),
                'distribution': {},
                'is_tie': False,
                'tied_labels': []
            }

        counts = Counter(valid_votes)
        max_count = max(counts.values())
        tied_labels = sorted(label for label, count in counts.items() if count == max_count)
        is_tie = len(tied_labels) > 1

        return tied_labels[0], round(max_count / len(valid_votes), 3), {
            'valid_votes': len(valid_votes),
            'missing_votes': len(votes) - len(valid_votes),
            'distribution': dict(counts),
            'is_tie': is_tie,
            'tied_labels': tied_labels if is_tie else []
        }

    def _resolve_vote_values(self, votes: List[Any]) -> Tuple[Any, float, Dict[str, Any]]:
        """
        Return the most frequent value of a field, None if no model gave one.

        Args:
            votes: One value per model. Missing and null values do not count.
                Two lists are the same value if they have the same items in the
                same order.

        Returns:
            Value, share of the valid votes it received, details of the vote
        """
        valid_votes = [v for v in votes if v != "MISSING_VALUE" and v is not None]

        if not valid_votes:
            return None, 0.0, {
                'valid_votes': 0,
                'missing_votes': len(votes),
                'distribution': {},
                'is_tie': False
            }

        # Counter needs hashable values
        counts = Counter(tuple(v) if isinstance(v, list) else v for v in valid_votes)
        max_count = max(counts.values())
        tied_values = sorted(
            (value for value, count in counts.items() if count == max_count),
            key=str
        )

        winner = tied_values[0]
        if isinstance(winner, tuple):
            winner = list(winner)

        return winner, round(max_count / len(valid_votes), 3), {
            'valid_votes': len(valid_votes),
            'missing_votes': len(votes) - len(valid_votes),
            'distribution': {str(value): count for value, count in counts.items()},
            'is_tie': len(tied_values) > 1
        }

    def run_consensus_pipeline(self, group: str, chat_id: str, models: List[str]) -> bool:
        """
        Compute and save the consensus of one chat.

        Args:
            group: Ransomware group name
            chat_id: Chat identifier
            models: Models that take part in the vote

        Returns:
            True if the file was saved in data/consensus
        """
        model_data = self.load_model_outputs(group, chat_id, models)

        try:
            consensus, _ = self.compute_consensus(model_data)
        except Exception as e:
            logger.warning(f"Consensus failed for {group}/{chat_id} ({self.task_name}): {e}")
            consensus = None

        if not consensus:
            self.stats['failed_chats'] += 1
            return False

        out_group_dir = self.consensus_dir / group
        out_group_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_group_dir / f"{chat_id}.json"

        try:
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(consensus, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Could not write {out_path}: {e}")
            self.stats['failed_chats'] += 1
            return False

        self.stats['chats_processed'] += 1
        return True

    def get_consensus_stats(self) -> Dict[str, Any]:
        """Return the counters of all the chats processed so far."""
        return {
            'task_name': self.task_name,
            'chats_processed': self.stats['chats_processed'],
            'failed_chats': self.stats['failed_chats'],
            'items_processed': self.stats['items_processed'],
            **self._summarize_scores(self.stats['confidence_scores']),
            'low_confidence_items': self.stats['low_confidence_items'],
            'tie_cases': self.stats['tie_cases'],
            'missing_annotations': self.stats['missing_annotations']
        }


def load_models_from_config(project_root: Path) -> List[str]:
    """
    Return the ensemble_models of model_config.yaml.

    If the list is empty, active_model is used. The result is an empty list if
    the file is missing or cannot be read.
    """
    config_path = project_root / "config" / "model_config.yaml"

    if not config_path.exists():
        return []

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        models = config.get('ensemble_models', [])
        if not models and config.get('active_model'):
            models = [config['active_model']]
        return models

    except Exception as e:
        logger.error(f"Could not read {config_path}: {e}")
        return []


def find_all_chats(outputs_dir: Path, models: List[str]) -> Dict[str, Set[str]]:
    """
    Find the chats to process in the outputs of one task.

    Args:
        outputs_dir: Output folder of the task
        models: Models of the ensemble. The chats are those of the first model.

    Returns:
        Chat identifiers of each group
    """
    chats_by_group = defaultdict(set)

    for json_file in sorted((outputs_dir / models[0]).glob("*/*.json")):
        chats_by_group[json_file.parent.name].add(json_file.stem)

    return chats_by_group


def run_batch_consensus(project_root: Path, tasks: List[str]):
    """
    Compute the consensus of all the chats found in data/outputs.

    Args:
        project_root: Folder that contains config/ and data/
        tasks: Tasks to process
    """
    print("\n" + "=" * 70)
    print("BATCH CONSENSUS GENERATION")
    print("=" * 70)

    models = load_models_from_config(project_root)

    if not models:
        print("No models found in configuration")
        return

    print(f"Models: {', '.join(models)}")
    print(f"Tasks:  {', '.join(tasks)}\n")

    for task in tasks:
        print(f"Processing: {task}")

        outputs_dir = project_root / "data" / "outputs" / task

        if not outputs_dir.exists():
            print("   No outputs directory\n")
            continue

        chats_by_group = find_all_chats(outputs_dir, models)

        if not chats_by_group:
            print("   No chats found\n")
            continue

        manager = ConsensusManager(base_dir=project_root, task_name=task)

        chats = [
            (group_name, chat_id)
            for group_name, chat_ids in chats_by_group.items()
            for chat_id in sorted(chat_ids)
        ]
        total_chats = len(chats)
        success_count = 0

        for processed, (group_name, chat_id) in enumerate(chats, 1):
            if processed % max(1, total_chats // 10) == 0 or processed == total_chats:
                pct = int((processed / total_chats) * 100)
                print(f"   [{pct:3d}%] {processed}/{total_chats}", end='\r', flush=True)

            try:
                if manager.run_consensus_pipeline(group_name, chat_id, models):
                    success_count += 1
            except Exception as e:
                logger.error(f"Consensus error {chat_id}/{task}: {e}")

        stats = manager.get_consensus_stats()
        print(f"   Complete: {success_count}/{total_chats} chats "
              f"(confidence: {stats['avg_confidence']:.1%})   \n")

    print("=" * 70)
    print("CONSENSUS COMPLETE")
    print("=" * 70 + "\n")


def main():
    """Compute the consensus of the three tasks."""
    logging.basicConfig(level=logging.ERROR, format='%(message)s')
    run_batch_consensus(Path(__file__).resolve().parents[2], TASKS)


if __name__ == "__main__":
    main()
