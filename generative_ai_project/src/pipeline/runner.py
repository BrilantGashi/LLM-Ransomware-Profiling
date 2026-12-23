"""Runs every task with every model on every chat, then the consensus."""

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import yaml

from ..analysis.chunk_synthesizer import ChunkSynthesizer
from ..analysis.consensus import ConsensusManager
from ..llm.unibs_client import LLMClient
from ..utils.data_loader import clean_message_list, download_and_load_messages_db
from ..utils.progress import tqdm
from ..utils.sampling import (
    filter_db_by_sample,
    load_sample_manifest,
    save_sample_manifest,
    stratified_sample_chats
)
from .chunking import ChunkConfig, RecursiveChunker
from .json_cleaning import clean_json_output
from .tracking import PerformanceTracker, PipelineStats


logger = logging.getLogger("RansomPipeline")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Prompt file of each task, inside config/. Tasks run in this order.
TASK_FILES = {
    'speech_act_analysis': 'prompt_speech_act_analysis.yaml',
    'psychological_profiling': 'prompt_psychological_profiling.yaml',
    'tactical_extraction': 'prompt_tactical_extraction.yaml'
}

# Tasks that describe the chat as a whole. Their chunk answers are merged by a
# model. Speech acts are labeled message by message, so they are concatenated.
HOLISTIC_TASKS = ('psychological_profiling', 'tactical_extraction')

# Pause after each request and after each saved chat, in seconds.
RATE_LIMIT_PAUSE = 0.5


class ChatJob(NamedTuple):
    """One chat to analyze with one model for one task."""

    group_name: str
    chat_id: str
    dialogue: List[Dict[str, Any]]
    out_file: Path


def print_banner(
    models: List[str],
    max_chats: Optional[int],
    num_tasks: int,
    max_workers: int,
    log_file: Optional[Path] = None
):
    """
    Print the settings of the run.

    Args:
        models: Names of the models
        max_chats: Maximum number of chats to process (None = all)
        num_tasks: Number of tasks
        max_workers: Maximum number of chats processed at the same time
        log_file: Log file of the run, if there is one
    """
    print()
    print("=" * 70)
    print("RANSOMWARE NEGOTIATION ANALYSIS PIPELINE")
    print("=" * 70)
    print(f"Date:           {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Target Chats:   {max_chats if max_chats else 'All'}")
    print(f"Models:         {', '.join(models)}")
    print(f"Parallelism:    {max_workers}/{len(models)} concurrent models")
    print(f"Tasks:          {num_tasks} (processed sequentially)")
    print("Few-Shot:       Adaptive (reduced for long chats)")
    print(f"Chunking:       Recursive 3-way (max {ChunkConfig.MAX_PROMPT_CHARS:,} chars)")
    print("Strategy:       Task-first (all models on one task, then next)")
    if log_file:
        print(f"Log File:       {log_file.name}")
    print("=" * 70)
    print()


class RansomwarePipeline:
    """
    Analyzes ransomware negotiation chats with several models.

    Tasks run one after the other. Within a task all models run in parallel,
    and each model gets a share of the processing.max_workers threads. Answers
    are saved in data/outputs. A chat that already has an output file is skipped,
    so an interrupted run can be started again. With more than one model, the
    majority vote of each task is saved in data/consensus at the end.
    """

    def __init__(self, args=None, log_file: Optional[Path] = None, base_dir: Path = PROJECT_ROOT):
        """
        Read the model configuration and prepare the output folder.

        Args:
            args: Parsed command line options (see run_pipeline.py)
            log_file: Log file of the run, shown in the banner and in the summary
            base_dir: Folder that contains config/ and data/
        """
        self.args = args
        self.log_file = log_file
        self.base_dir = base_dir
        self.config_dir = self.base_dir / "config"
        self.output_dir = self.base_dir / "data" / "outputs"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model_config_path = self.config_dir / "model_config.yaml"
        with open(self.model_config_path, 'r', encoding='utf-8') as f:
            self.model_config = yaml.safe_load(f)

        processing = self.model_config.get('processing', {})
        ChunkConfig.MAX_PROMPT_CHARS = processing.get(
            'chunk_max_chars', ChunkConfig.MAX_PROMPT_CHARS
        )

        self.models_list = self.model_config.get(
            'ensemble_models',
            [self.model_config.get('active_model')]
        )
        self.max_workers = processing.get('max_workers', len(self.models_list))
        self.workers_per_model = self._calculate_worker_allocation()

        self.prompts_config = {}
        self.full_dataset = {}
        self.stats = PipelineStats()
        self.performance_tracker = PerformanceTracker()
        self.few_shot_cache = {}
        self.chunker = RecursiveChunker()

        # At most max_workers chats are in progress at any time, over all models.
        self.api_semaphore = threading.Semaphore(self.max_workers)

    def _calculate_worker_allocation(self) -> Dict[str, int]:
        """
        Divide max_workers among the models.

        The first models in the list get the remainder. Every model gets at
        least one worker.
        """
        num_models = len(self.models_list)
        if num_models == 0:
            return {}

        base_workers, extra_workers = divmod(self.max_workers, num_models)
        workers_per_model = {
            model_name: max(1, base_workers + (1 if idx < extra_workers else 0))
            for idx, model_name in enumerate(self.models_list)
        }

        logger.info(
            f"Dynamic worker allocation: {self.max_workers} total workers "
            f"distributed among {num_models} models"
        )
        for model, workers in workers_per_model.items():
            logger.info(f"  - {model}: {workers} worker(s)")

        return workers_per_model

    def load_resources(self):
        """
        Load the prompts and the dataset, then apply the sampling options.

        Raises:
            FileNotFoundError: If a prompt file is missing
            ValueError: If the dataset is empty
        """
        self.prompts_config = {'tasks': self._load_prompts()}

        try:
            data_path = self.base_dir / self.model_config['paths']['raw_data']
            logger.info(f"Loading dataset from {data_path}")

            self.full_dataset = download_and_load_messages_db(str(data_path))
            if not self.full_dataset:
                raise ValueError("Dataset is empty")

            logger.info(f"Dataset loaded. Groups: {len(self.full_dataset)}")

        except Exception as e:
            logger.critical(f"Failed to load dataset: {e}")
            raise

        self._apply_sampling()

    def _load_prompts(self) -> Dict[str, Dict[str, str]]:
        """Read the prompt file of each task."""
        prompts = {}

        for task_name, filename in TASK_FILES.items():
            try:
                with open(self.config_dir / filename, 'r', encoding='utf-8') as f:
                    task_data = yaml.safe_load(f)

                prompts[task_name] = {
                    'output_format': task_data.get('output_format', 'json'),
                    'system_prompt': task_data.get('system_prompt', ''),
                    'user_template': task_data.get('user_prompt', '')
                }
                logger.info(f"Loaded prompt template: {task_name}")

            except FileNotFoundError:
                logger.error(f"Prompt file not found: {filename}")
                raise
            except Exception as e:
                logger.error(f"Failed to load {filename}: {e}")
                raise

        logger.info(f"Loaded {len(prompts)} task templates: {list(prompts)}")
        return prompts

    def _apply_sampling(self):
        """Reduce the dataset to the sampled chats, if --use-sampling was given."""
        if not self.args or not self.args.use_sampling:
            return

        manifest_path = self.base_dir / "data" / "sample_manifest.json"
        reuse_sample = (
            self.args.use_existing_sample
            and manifest_path.exists()
            and not self.args.new_sample
        )

        if reuse_sample:
            print("\nLoading existing sample manifest...")
            sampled_chats = load_sample_manifest(manifest_path)
        else:
            print("\nGenerating stratified sample...")
            sampled_chats = stratified_sample_chats(
                self.full_dataset,
                random_seed=self.args.sample_seed,
                verbose=True
            )
            save_sample_manifest(sampled_chats, manifest_path, self.args.sample_seed)

        self.full_dataset = filter_db_by_sample(self.full_dataset, sampled_chats)

        sampled_count = sum(len(chats) for chats in self.full_dataset.values())
        logger.info(f"Dataset filtered to {sampled_count} sampled chats")

    def _load_few_shot_examples(
        self,
        task_name: str,
        max_examples: Optional[int] = None
    ) -> List[Dict]:
        """
        Return the few-shot examples of a task. The file is read once and cached.

        Args:
            task_name: Task name
            max_examples: Maximum number of examples to return (None = all)

        Returns:
            List of examples, empty if the task has none
        """
        if task_name not in self.few_shot_cache:
            self.few_shot_cache[task_name] = self._read_few_shot_file(task_name)

        examples = self.few_shot_cache[task_name]
        return examples if max_examples is None else examples[:max_examples]

    def _read_few_shot_file(self, task_name: str) -> List[Dict]:
        """Read config/few_shot_examples/<task_name>.json."""
        few_shot_path = self.config_dir / "few_shot_examples" / f"{task_name}.json"

        if not few_shot_path.exists():
            logger.warning(f"No few-shot file found: {few_shot_path}")
            return []

        try:
            with open(few_shot_path, 'r', encoding='utf-8') as f:
                examples = json.load(f).get('examples', [])
        except Exception as e:
            logger.error(f"Failed to load few-shot for {task_name}: {e}")
            return []

        if not examples:
            logger.warning(f"No examples in few-shot file for {task_name}")
            return []

        logger.info(f"Loaded {len(examples)} few-shot examples for {task_name}")
        self.stats.add_few_shot_loaded(task_name, len(examples))
        return examples

    def _build_messages_with_few_shot(
        self,
        task_name: str,
        task_cfg: Dict,
        chat_json_str: str,
        user_template: str,
        dialogue_length: int
    ) -> List[Dict]:
        """
        Build the message list for one request.

        Few-shot examples come before the chat, as user/assistant pairs. With
        more than ChunkConfig.LONG_CHAT_THRESHOLD_MESSAGES messages only the
        first example is used.

        Args:
            task_name: Task name
            task_cfg: Prompts of the task
            chat_json_str: Messages to analyze, as JSON
            user_template: User message containing the {{chat_json}} placeholder
            dialogue_length: Number of messages in chat_json_str

        Returns:
            Messages in the format of the chat completions API
        """
        if dialogue_length > ChunkConfig.LONG_CHAT_THRESHOLD_MESSAGES:
            max_few_shot = 1
            logger.debug(
                f"Long chat detected ({dialogue_length} msgs), "
                f"limiting few-shot to {max_few_shot}"
            )
        else:
            max_few_shot = None

        few_shot_examples = self._load_few_shot_examples(task_name, max_examples=max_few_shot)

        messages = [{"role": "system", "content": task_cfg['system_prompt']}]

        for example in few_shot_examples:
            input_data = example.get('input', [])
            if isinstance(input_data, list):
                input_json = json.dumps(input_data, indent=2, ensure_ascii=False)
                user_example = user_template.replace("{{chat_json}}", input_json)
            else:
                user_example = str(input_data)

            output_data = example.get('output')
            if isinstance(output_data, (dict, list)):
                assistant_response = json.dumps(output_data, indent=2, ensure_ascii=False)
            else:
                assistant_response = str(output_data)

            messages.append({"role": "user", "content": user_example})
            messages.append({"role": "assistant", "content": assistant_response})

        final_prompt = user_template.replace("{{chat_json}}", chat_json_str)
        messages.append({"role": "user", "content": final_prompt})

        logger.debug(
            f"Built message with {len(few_shot_examples)} "
            f"few-shot examples for {task_name}"
        )

        return messages

    def _process_single_chat(
        self,
        client: LLMClient,
        model_name: str,
        group_name: str,
        chat_id: str,
        dialogue: List[Dict],
        task_name: str,
        task_cfg: Dict
    ) -> Optional[str]:
        """
        Send one chat to a model, in chunks if it is too long.

        A chunk whose request fails counts as an empty answer.

        Args:
            client: Client of the model
            model_name: Model name
            group_name: Ransomware group name
            chat_id: Chat identifier
            dialogue: Messages of the chat
            task_name: Task name
            task_cfg: Prompts of the task

        Returns:
            Answer of the model, or the merged answers of all chunks
        """
        start_time = time.time()

        dialogue = clean_message_list(dialogue)
        user_template = task_cfg['user_template']
        chunks = self.chunker.chunk_chat(dialogue, task_cfg['system_prompt'], user_template)

        if len(chunks) > 1:
            logger.info(
                f"[{model_name}] Chat {chat_id} chunked: "
                f"{len(dialogue)} msgs -> {len(chunks)} chunks"
            )
            self.stats.add_chunked_chat(chat_id, len(chunks))

        chunk_results = []
        for idx, chunk in enumerate(chunks, 1):
            try:
                messages = self._build_messages_with_few_shot(
                    task_name,
                    task_cfg,
                    json.dumps(chunk, indent=2, ensure_ascii=False),
                    user_template,
                    len(chunk)
                )
                response = client.generate_response(messages)
                chunk_results.append(response.get('content', ''))

                progress = f" chunk {idx}/{len(chunks)}" if len(chunks) > 1 else ""
                logger.info(f"[{model_name}] Completed {chat_id}/{task_name}{progress}")

                time.sleep(RATE_LIMIT_PAUSE)

            except Exception as e:
                logger.error(f"[{model_name}] Error processing chunk {idx}: {e}")
                chunk_results.append("")

        self.performance_tracker.record_execution(
            chat_id, group_name, len(dialogue),
            model_name, task_name, time.time() - start_time
        )

        if len(chunks) == 1:
            return chunk_results[0]

        if task_name not in HOLISTIC_TASKS:
            return self.chunker.merge_chunk_results(chunk_results)

        synthesizer = ChunkSynthesizer(config_path=str(self.model_config_path))
        merged_content = synthesizer.synthesize_chunks(task_name, chunk_results)
        logger.info(
            f"[{model_name}] Synthesized {len(chunks)} chunks for {chat_id}/{task_name}"
        )
        return merged_content

    def _run_job(
        self,
        client: LLMClient,
        model_name: str,
        task_name: str,
        task_cfg: Dict,
        job: ChatJob,
        pbar
    ):
        """
        Analyze one chat and save the answer.

        Nothing is saved when the answer is not valid JSON or is an empty list.
        Errors are recorded in the statistics and do not stop the other chats.
        """
        try:
            with self.api_semaphore:
                content = self._process_single_chat(
                    client, model_name, job.group_name, job.chat_id,
                    job.dialogue, task_name, task_cfg
                )

            if task_cfg.get('output_format') == 'json':
                content = clean_json_output(content)

                if content is None or content == "[]":
                    problem = "Invalid JSON in" if content is None else "Empty result for"
                    self.stats.add_warning(job.chat_id, f"{problem} {task_name}", model_name)
                    return

                self.stats.add_success(model_name)

            with open(job.out_file, 'w', encoding='utf-8') as f:
                f.write(content)

            time.sleep(RATE_LIMIT_PAUSE)

        except Exception as e:
            self.stats.add_error(job.chat_id, f"[{model_name}] {task_name}: {str(e)[:60]}")
            logger.error(f"{job.chat_id}: {e}", exc_info=True)

        finally:
            pbar.update(1)

    def _pending_jobs(
        self,
        model_name: str,
        task_name: str,
        task_cfg: Dict,
        chat_queue: List[Tuple[str, str, Dict]],
        pbar
    ) -> Iterator[ChatJob]:
        """Yield the chats that have messages and no output file yet."""
        extension = 'json' if task_cfg.get('output_format') == 'json' else 'txt'

        for group_name, chat_id, chat_content in chat_queue:
            dialogue = chat_content.get('dialogue', [])
            if not dialogue:
                pbar.update(1)
                continue

            self.stats.increment_task(model_name, task_name)

            out_dir = self.output_dir / task_name / model_name / group_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{chat_id}.{extension}"

            if out_file.exists():
                logger.debug(f"[{model_name}] Skip {chat_id}/{task_name}")
                pbar.update(1)
                continue

            yield ChatJob(group_name, chat_id, dialogue, out_file)

    def _process_model_for_task(
        self,
        model_name: str,
        task_name: str,
        task_cfg: Dict,
        chat_queue: List[Tuple[str, str, Dict]],
        pbar
    ):
        """
        Run one task on all chats with one model.

        Args:
            model_name: Model name
            task_name: Task name
            task_cfg: Prompts of the task
            chat_queue: List of (group_name, chat_id, chat_content) tuples
            pbar: Progress bar
        """
        client = LLMClient(
            config_path=str(self.model_config_path),
            model_override=model_name
        )
        num_workers = self.workers_per_model.get(model_name, 1)

        logger.info(
            f"[{model_name}] Started task '{task_name}' "
            f"for {len(chat_queue)} chats with {num_workers} worker(s)"
        )

        jobs = self._pending_jobs(model_name, task_name, task_cfg, chat_queue, pbar)

        if num_workers > 1:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        self._run_job, client, model_name, task_name, task_cfg, job, pbar
                    )
                    for job in jobs
                ]
            for future in futures:
                future.result()
        else:
            for job in jobs:
                self._run_job(client, model_name, task_name, task_cfg, job, pbar)

        logger.info(f"[{model_name}] Completed task '{task_name}'")

    def run(self, max_chats: Optional[int] = None):
        """
        Run all tasks, the consensus and the final reports.

        Args:
            max_chats: Maximum number of chats to process (None = all)
        """
        tasks = self.prompts_config.get('tasks', {})

        all_jobs = [
            (group_name, chat_id, chat_content)
            for group_name, chats in self.full_dataset.items()
            for chat_id, chat_content in chats.items()
        ]
        if max_chats:
            all_jobs = all_jobs[:max_chats]

        self.stats.total_chats = len(all_jobs)

        print_banner(self.models_list, max_chats, len(tasks), self.max_workers, self.log_file)

        self._run_tasks(tasks, all_jobs)

        if len(self.models_list) > 1:
            self._run_consensus(tasks, all_jobs)

        self.stats.completed_chats = len(all_jobs)
        self.stats.print_summary(self.log_file)

        report_path = self.base_dir / "data" / "performance_report.json"
        if self.performance_tracker.save_report(report_path):
            print(f"\nPerformance report saved: {report_path.name}")

    def _run_tasks(self, tasks: Dict[str, Dict], all_jobs: List[Tuple[str, str, Dict]]):
        """Run the tasks in order, each with all models in parallel."""
        with tqdm(
            total=len(all_jobs) * len(self.models_list) * len(tasks),
            desc="Processing",
            unit="op",
            bar_format="{desc}: {percentage:3.0f}%|{bar:25}| "
                       "{n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            colour="cyan",
            ncols=120
        ) as pbar:
            for task_idx, (task_name, task_cfg) in enumerate(tasks.items(), 1):
                pbar.set_description(f"Task {task_idx}/{len(tasks)}: {task_name[:30]}")

                with ThreadPoolExecutor(max_workers=len(self.models_list)) as executor:
                    futures = [
                        (model_name, executor.submit(
                            self._process_model_for_task,
                            model_name, task_name, task_cfg, all_jobs, pbar
                        ))
                        for model_name in self.models_list
                    ]

                    for model_name, future in futures:
                        try:
                            future.result()
                        except Exception as e:
                            logger.error(
                                f"{model_name} failed on {task_name}: {e}",
                                exc_info=True
                            )

                tqdm.write(f"Task '{task_name}' completed by all models")

    def _run_consensus(self, tasks: Dict[str, Dict], all_jobs: List[Tuple[str, str, Dict]]):
        """Compute the majority vote of the models for each task and chat."""
        print("\nRunning consensus analysis...")

        for task_name in tasks:
            print(f"  Consensus: {task_name}")
            manager = ConsensusManager(self.base_dir, task_name=task_name)

            for group_name, chat_id, _ in all_jobs:
                try:
                    manager.run_consensus_pipeline(group_name, chat_id, self.models_list)
                except Exception as e:
                    logger.error(f"Consensus error {chat_id}/{task_name}: {e}")
