"""
Collects the consensus files into CSV datasets.

It reads data/consensus and writes to data/processed one row per chat, one row
per message, and the frequencies of the speech acts over time and by group.

    python src/analysis/aggregator.py

Author: Brilant Gashi
Supervisors: Prof. Federico Cerutti, Prof. Pietro Baroni
Institution: University of Brescia
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


logger = logging.getLogger(__name__)


class DataAggregator:
    """
    Builds the datasets from the consensus files.

    Attributes:
        base_dir (Path): Folder that contains data/
        consensus_dir (Path): data/consensus
        tactical_dir, profiling_dir, speech_dir (Path): Consensus of each task
    """

    def __init__(self, base_dir: Path):
        """
        Args:
            base_dir: Folder that contains data/
        """
        self.base_dir = base_dir
        self.consensus_dir = base_dir / "data" / "consensus"

        self.tactical_dir = self.consensus_dir / "tactical_extraction"
        self.profiling_dir = self.consensus_dir / "psychological_profiling"
        self.speech_dir = self.consensus_dir / "speech_act_analysis"

        # Sets, so that a file read twice is counted once
        self._corrupted_files = set()
        self._invalid_chats = set()

        self._missing_dirs = self._find_missing_dirs()

    def _find_missing_dirs(self) -> List[str]:
        """Return the tasks without a consensus folder, and log a warning for them."""
        missing_dirs = [
            path.name
            for path in (self.tactical_dir, self.profiling_dir, self.speech_dir)
            if not path.exists()
        ]

        for task in missing_dirs:
            logger.warning(f"Missing consensus directory: {task}")

        if missing_dirs:
            logger.warning(
                f"Consensus data not found for: {', '.join(missing_dirs)}. "
                f"Run consensus.py to generate consensus data."
            )
        else:
            logger.info("All consensus directories found")

        return missing_dirs

    def _get_available_chats(self, directory: Path) -> Dict[str, List[str]]:
        """
        List the chats in the consensus folder of a task.

        Groups and chats are sorted by name, ignoring case. This is also the
        order of the rows in the CSV files.

        Returns:
            Chat identifiers of each group
        """
        chats_by_group = {}

        for group_dir in sorted(directory.iterdir(), key=lambda path: path.name.upper()):
            if not group_dir.is_dir():
                continue

            chat_files = sorted(group_dir.glob("*.json"), key=lambda path: path.name.upper())
            if chat_files:
                chats_by_group[group_dir.name] = [chat_file.stem for chat_file in chat_files]

        return chats_by_group

    def load_json_safe(self, file_path: Path) -> Any:
        """Read a JSON file. Returns an empty dict if it is missing or cannot be read."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.debug(f"File not found: {file_path.name}")
        except json.JSONDecodeError as e:
            logger.warning(f"Invalid JSON in {file_path.name}: {str(e)[:50]}")
            self._corrupted_files.add(file_path)
        except Exception as e:
            logger.error(f"Unexpected error loading {file_path.name}: {e}")
            self._corrupted_files.add(file_path)
        return {}

    @staticmethod
    def _get_section(data: Dict[str, Any], name: str) -> Dict[str, Any]:
        """Return a section of a consensus file, empty if it is missing or not an object."""
        section = data.get(name)
        return section if isinstance(section, dict) else {}

    @staticmethod
    def _first_value(section: Dict[str, Any], *keys: str) -> Any:
        """Return the first value that is not None among the given keys."""
        for key in keys:
            if section.get(key) is not None:
                return section[key]
        return None

    def validate_negotiation_record(self, record: Dict[str, Any]) -> bool:
        """
        Check the fields of a chat record.

        Args:
            record: Row of the negotiations dataset

        Returns:
            False if chat_id or group is missing, if a numeric field has another
            type, if the discount is outside 0-100 or the data volume is negative
        """
        problem = self._find_problem(record)
        if problem:
            logger.warning(problem)
            self._invalid_chats.add((record.get('group'), record.get('chat_id')))
        return problem is None

    @staticmethod
    def _find_problem(record: Dict[str, Any]) -> Optional[str]:
        """Return a description of the first invalid field, None if the record is valid."""
        if 'chat_id' not in record or 'group' not in record:
            return f"Missing required fields in {record.get('chat_id', 'unknown')}"

        chat_id = record['chat_id']

        for field in ('initial_demand', 'final_price', 'discount_pct', 'data_volume_gb'):
            value = record.get(field)
            if value is not None and not isinstance(value, (int, float)):
                return f"Invalid type for {field} in {chat_id}: {type(value)}"

        discount = record.get('discount_pct')
        if discount is not None and not 0 <= discount <= 100:
            return f"Discount percentage out of range in {chat_id}: {discount}"

        data_volume = record.get('data_volume_gb')
        if data_volume is not None and data_volume < 0:
            return f"Negative data volume in {chat_id}: {data_volume}"

        return None

    def aggregate_negotiations(self) -> pd.DataFrame:
        """
        Build the dataset with one row per chat.

        Chats come from the tactical consensus. The psychological profile is
        added when the chat has one. Records that are not valid are left out.

        Returns:
            Financial, technical and psychological features of each chat
        """
        if not self.tactical_dir.exists():
            logger.error(f"Tactical consensus directory not found: {self.tactical_dir}")
            logger.info("Run consensus.py to generate tactical_extraction consensus")
            return pd.DataFrame()

        tactical_chats = self._get_available_chats(self.tactical_dir)

        if not tactical_chats:
            logger.warning("No tactical consensus data found")
            return pd.DataFrame()

        total_chats = sum(len(chats) for chats in tactical_chats.values())
        logger.info(f"Found {total_chats} chats in tactical consensus")

        data_records = []
        profile_count = 0

        for group_name, chat_ids in tactical_chats.items():
            for chat_id in chat_ids:
                file_name = f"{chat_id}.json"

                tactical_data = self.load_json_safe(self.tactical_dir / group_name / file_name)
                if not tactical_data or not isinstance(tactical_data, dict):
                    continue

                record = {
                    "chat_id": chat_id,
                    "group": group_name,
                    **self._tactical_features(tactical_data)
                }

                profile_data = self.load_json_safe(self.profiling_dir / group_name / file_name)
                if profile_data and isinstance(profile_data, dict):
                    record.update(self._psychological_features(profile_data))
                    profile_count += 1

                if self.validate_negotiation_record(record):
                    data_records.append(record)

        df = pd.DataFrame(data_records)

        if df.empty:
            logger.warning("No valid negotiation records generated")
        else:
            logger.info(
                f"Aggregated {len(df)} negotiations from consensus data "
                f"({profile_count} with psychological profiles)"
            )

        return df

    def _tactical_features(self, tactical_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract the columns that come from the tactical consensus."""
        meta = self._get_section(tactical_data, "metadata")
        finance = self._get_section(tactical_data, "financial_negotiation")
        tech = self._get_section(tactical_data, "technical_indicators")
        dynamics = self._get_section(tactical_data, "negotiation_dynamics")

        return {
            "victim_size": meta.get("victim_size"),
            "attack_type": meta.get("attack_type"),
            "initial_demand": finance.get("initial_demand"),
            "final_price": finance.get("final_agreed_price"),
            "discount_pct": finance.get("discount_percentage"),
            "currency": finance.get("currency"),
            "data_volume_gb": tech.get("data_volume_gb"),
            "exfiltration_confirmed": tech.get("exfiltration_confirmed"),
            "outcome": dynamics.get("outcome_status"),
            "attacker_flexibility": dynamics.get("attacker_flexibility")
        }

    def _psychological_features(self, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract the columns that come from the psychological consensus.

        Three fields have two possible names: the first one is from an earlier
        version of the prompt, the second from the current one.
        """
        attacker = self._get_section(profile_data, "attacker_profile")
        victim = self._get_section(profile_data, "victim_profile")

        tactics = self._first_value(attacker, "cialdini_influence_tactics", "influence_tactics")
        if isinstance(tactics, (list, dict)):
            tactics = ", ".join(str(tactic) for tactic in tactics)

        return {
            "attacker_tone": attacker.get("communication_tone"),
            "attacker_competence": attacker.get("competence_level"),
            "attacker_strategy": self._first_value(
                attacker, "primary_strategy_dual_concern", "primary_strategy"
            ),
            "influence_tactics": tactics or None,
            "victim_emotion": victim.get("emotional_trajectory"),
            "victim_strategy": self._first_value(
                victim, "primary_negotiation_tactic", "negotiation_tactic"
            ),
            "victim_effectiveness": victim.get("tactic_effectiveness")
        }

    def aggregate_speech_acts(self) -> pd.DataFrame:
        """
        Build the dataset with one row per message.

        The position of a message in the chat gives its progress (from 0 to 1),
        its progress_bin (from 1 to 20) and, if the message has none, its phase.

        Returns:
            Speech act, argumentative function and consensus score of each message
        """
        if not self.speech_dir.exists():
            logger.error(f"Speech acts consensus directory not found: {self.speech_dir}")
            logger.info("Run consensus.py to generate speech_act_analysis consensus")
            return pd.DataFrame()

        speech_chats = self._get_available_chats(self.speech_dir)

        if not speech_chats:
            logger.warning("No speech act consensus data found")
            return pd.DataFrame()

        total_chats = sum(len(chats) for chats in speech_chats.values())
        logger.info(f"Found {total_chats} chats in speech act consensus")

        speech_records = []

        for group_name, chat_ids in speech_chats.items():
            for chat_id in chat_ids:
                messages = self.load_json_safe(self.speech_dir / group_name / f"{chat_id}.json")
                if not isinstance(messages, list):
                    continue

                for idx, msg in enumerate(messages):
                    progress = (idx + 1) / len(messages)

                    if progress <= 0.33:
                        phase = "opening"
                    elif progress <= 0.67:
                        phase = "middle"
                    else:
                        phase = "closing"

                    speech_records.append({
                        "chat_id": chat_id,
                        "group": group_name,
                        "msg_index": idx,
                        "progress": round(progress, 3),
                        "progress_bin": min(int(progress * 20) + 1, 20),
                        "phase": msg.get("phase", phase),
                        "party": msg.get("party"),
                        "primary_act": msg.get("primary_act"),
                        "argumentative_func": msg.get("argumentative_function"),
                        "text_length": len(msg.get("text", "") or ""),
                        "consensus_score": msg.get("consensus_score", 1.0)
                    })

        df = pd.DataFrame(speech_records)

        if df.empty:
            logger.warning("No valid speech act records generated")
        else:
            logger.info(
                f"Aggregated {len(df)} individual speech acts from consensus data"
            )

        return df

    def aggregate_temporal_evolution(
        self,
        df_speech: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Count the messages of each type in each of the 20 progress bins.

        Args:
            df_speech: Result of aggregate_speech_acts. If it is not given, the
                consensus files are read again.

        Returns:
            Counts of the speech acts and counts of the argumentative functions,
            with one row per bin
        """
        if df_speech is None:
            df_speech = self.aggregate_speech_acts()

        if df_speech.empty:
            logger.warning("No speech act data for temporal evolution")
            return pd.DataFrame(), pd.DataFrame()

        temporal_primary = self._pivot_counts(df_speech, 'progress_bin', 'primary_act')
        temporal_arg = self._pivot_counts(df_speech, 'progress_bin', 'argumentative_func')

        logger.info(f"Generated temporal evolution data ({len(temporal_primary)} bins)")

        return temporal_primary, temporal_arg

    def aggregate_group_profiles(
        self,
        df_speech: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compute the share of each type of message in the chats of each group.

        Args:
            df_speech: Result of aggregate_speech_acts. If it is not given, the
                consensus files are read again.

        Returns:
            Shares of the speech acts and shares of the argumentative functions,
            with one row per group. Each row adds up to 1.
        """
        if df_speech is None:
            df_speech = self.aggregate_speech_acts()

        if df_speech.empty:
            logger.warning("No speech act data for group profiles")
            return pd.DataFrame(), pd.DataFrame()

        group_primary = self._pivot_counts(df_speech, 'group', 'primary_act', normalize=True)
        group_arg = self._pivot_counts(df_speech, 'group', 'argumentative_func', normalize=True)

        logger.info(f"Generated group profiles for {len(group_primary)} groups")

        return group_primary, group_arg

    def _pivot_counts(
        self,
        df: pd.DataFrame,
        index: str,
        columns: str,
        normalize: bool = False
    ) -> pd.DataFrame:
        """
        Count the rows for each pair of values of two columns.

        Args:
            df: Speech acts dataset
            index: Column whose values become the rows
            columns: Column whose values become the columns
            normalize: Divide the counts by the total of the row
        """
        counts = df.groupby([index, columns]).size().reset_index(name='count')

        if normalize:
            counts['count'] = counts['count'] / counts.groupby(index)['count'].transform('sum')

        pivot = counts.pivot(index=index, columns=columns, values='count').fillna(0)
        return self._clean_pivot_columns(pivot)

    def _clean_pivot_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove the columns without a name or without values."""
        df = df.loc[:, ~df.columns.str.contains('^Unnamed', na=False)]
        df = df.dropna(axis=1, how='all')
        return df.loc[:, df.columns.str.strip() != '']

    def get_aggregation_stats(
        self,
        df_neg: Optional[pd.DataFrame] = None,
        df_speech: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Describe the size and the completeness of the datasets.

        Args:
            df_neg: Result of aggregate_negotiations
            df_speech: Result of aggregate_speech_acts. A dataset that is not
                given is built again from the consensus files.

        Returns:
            Dictionary of statistics. If both datasets are empty, its "status"
            is "NO_DATA".
        """
        if df_neg is None:
            df_neg = self.aggregate_negotiations()
        if df_speech is None:
            df_speech = self.aggregate_speech_acts()

        if df_neg.empty and df_speech.empty:
            logger.warning("Cannot generate stats: empty datasets")
            return {
                'status': 'NO_DATA',
                'missing_consensus_data': len(self._missing_dirs)
            }

        stats = {}

        if not df_neg.empty:
            total_chats = len(df_neg)

            # The column does not exist if no chat has a psychological profile
            chats_with_psych = 0
            if 'attacker_tone' in df_neg.columns:
                chats_with_psych = int(df_neg['attacker_tone'].notna().sum())

            financial_cols = ['initial_demand', 'final_price', 'discount_pct']
            completeness = (
                df_neg[financial_cols].notna().sum().sum() /
                (total_chats * len(financial_cols))
            ) * 100

            stats.update({
                'total_chats': total_chats,
                'chats_with_psychological': chats_with_psych,
                'psychological_coverage_pct': round((chats_with_psych / total_chats) * 100, 2),
                'financial_completeness_pct': round(completeness, 2),
                'groups_processed': df_neg['group'].nunique()
            })

        if not df_speech.empty:
            avg_messages = df_speech.groupby('chat_id').size().mean()
            avg_consensus = df_speech['consensus_score'].mean()

            stats.update({
                'total_messages': len(df_speech),
                'avg_messages_per_chat': round(avg_messages, 2),
                'avg_consensus_score': round(avg_consensus, 3)
            })

        stats.update({
            'corrupted_files': len(self._corrupted_files),
            'validation_failures': len(self._invalid_chats),
            'missing_consensus_data': len(self._missing_dirs)
        })

        return stats

    def save_aggregation_metadata(
        self,
        output_dir: Path,
        stats: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Write AGGREGATION_METADATA.json: sources, statistics and software versions.

        Args:
            output_dir: Folder of the file
            stats: Result of get_aggregation_stats, computed again if not given
        """
        if stats is None:
            stats = self.get_aggregation_stats()

        metadata = {
            'aggregation_timestamp': datetime.now().isoformat(),
            'data_source': 'CONSENSUS_VALIDATED',
            'source_directories': {
                'tactical': str(self.tactical_dir),
                'profiling': str(self.profiling_dir),
                'speech_consensus': str(self.speech_dir)
            },
            'statistics': stats,
            'software': {
                'pandas_version': pd.__version__,
                'python_version': sys.version.split()[0]
            },
            'thesis': {
                'student': 'Brilant Gashi',
                'institution': 'University of Brescia',
                'supervisors': ['Prof. Federico Cerutti', 'Prof. Pietro Baroni'],
                'year': '2025-2026'
            }
        }

        metadata_file = output_dir / 'AGGREGATION_METADATA.json'
        try:
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved aggregation metadata: {metadata_file.name}")
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")


def print_statistics(stats: Dict[str, Any]) -> None:
    """Print the result of DataAggregator.get_aggregation_stats."""
    print("\n" + "=" * 70)
    print("AGGREGATION STATISTICS")
    print("=" * 70)

    if 'total_chats' in stats:
        print(f"  Total Chats Processed:        {stats['total_chats']}")
        print(f"  With Psychological Data:      {stats['chats_with_psychological']} "
              f"({stats['psychological_coverage_pct']:.1f}%)")
        print(f"  Financial Completeness:       {stats['financial_completeness_pct']:.1f}%")
        print(f"  Groups Processed:             {stats['groups_processed']}")

    if 'total_messages' in stats:
        print(f"  Total Messages:               {stats['total_messages']}")
        print(f"  Avg Messages per Chat:        {stats['avg_messages_per_chat']}")
        print(f"  Avg Consensus Score:          {stats['avg_consensus_score']:.3f}")

    print(f"  Corrupted Files:              {stats['corrupted_files']}")
    print(f"  Validation Failures:          {stats['validation_failures']}")


def main():
    """Build all the datasets and save them in data/processed."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("DATA AGGREGATION & PROCESSING MODULE")
    print("CONSENSUS-VALIDATED DATA")
    print("=" * 70)
    print(f"Project Root:  {project_root}")
    print(f"Output Dir:    {processed_dir}")
    print("Data Source:   data/consensus/")
    print("-" * 70)

    agg = DataAggregator(project_root)
    df_neg = agg.aggregate_negotiations()
    df_speech = agg.aggregate_speech_acts()
    stats = agg.get_aggregation_stats(df_neg, df_speech)

    if stats.get('status') == 'NO_DATA':
        print("\n" + "=" * 70)
        print("NO CONSENSUS DATA FOUND")
        print("=" * 70)
        print("The pipeline writes the consensus files at the end of a run:")
        print("   python run_pipeline.py")
        print("If data/outputs already has the answers of the models, run only:")
        print("   python src/analysis/consensus.py")
        print("=" * 70 + "\n")
        sys.exit(1)

    print("\nAggregating negotiations...")
    if not df_neg.empty:
        out_csv = processed_dir / "dataset_negotiations.csv"
        df_neg.to_csv(out_csv, index=False)
        print(f"   Saved: {out_csv.name} ({len(df_neg)} rows)")
    else:
        print("   No negotiation data generated")

    print("\nAggregating speech acts...")
    if not df_speech.empty:
        out_csv = processed_dir / "dataset_speech_acts.csv"
        df_speech.to_csv(out_csv, index=False)
        print(f"   Saved: {out_csv.name} ({len(df_speech)} rows)")
    else:
        print("   No speech act data generated")

    print("\nGenerating temporal evolution...")
    temporal_primary, temporal_arg = agg.aggregate_temporal_evolution(df_speech)
    if not temporal_primary.empty:
        temporal_primary.to_csv(processed_dir / "temporal_speech_acts.csv", index=True)
        temporal_arg.to_csv(processed_dir / "temporal_argumentative.csv", index=True)
        print(f"   Saved: temporal_*.csv ({len(temporal_primary)} time bins)")
    else:
        print("   No temporal data generated")

    print("\nGenerating group profiles...")
    group_primary, group_arg = agg.aggregate_group_profiles(df_speech)
    if not group_primary.empty:
        group_primary.to_csv(processed_dir / "group_speech_acts.csv", index=True)
        group_arg.to_csv(processed_dir / "group_argumentative.csv", index=True)
        print(f"   Saved: group_*.csv ({len(group_primary)} groups)")
    else:
        print("   No group profile data generated")

    print("\nSaving metadata...")
    agg.save_aggregation_metadata(processed_dir, stats)

    print_statistics(stats)

    print("=" * 70)
    print("AGGREGATION COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
