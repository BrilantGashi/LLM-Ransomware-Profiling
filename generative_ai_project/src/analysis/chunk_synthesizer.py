"""
Merges the answers given for the chunks of one chat, using a model.

It is used for the tasks that describe the chat as a whole: psychological
profiling and tactical extraction.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from ..llm.unibs_client import LLMClient


logger = logging.getLogger("ChunkSynthesizer")


class ChunkSynthesizer:
    """
    Asks a model to merge several partial answers into one.

    The prompts are in config/synthesis_prompts.yaml and the model is
    synthesis.active_model in config/model_config.yaml.
    """

    def __init__(self, config_path: str, model_name: Optional[str] = None):
        """
        Read the configuration and create the client.

        Args:
            config_path: Path to model_config.yaml
            model_name: Model to use in place of synthesis.active_model
        """
        self.config_path = Path(config_path)
        self.base_dir = self.config_path.parent.parent

        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.model_config = yaml.safe_load(f)

        if model_name is None:
            model_name = self.model_config.get('synthesis', {}).get('active_model')
            if not model_name:
                logger.warning(
                    "No synthesis.active_model found in config, "
                    "using default active_model"
                )
                model_name = self.model_config.get('active_model')

        self.client = LLMClient(config_path=str(self.config_path), model_override=model_name)
        self.model_name = model_name
        self.synthesis_prompts = self._load_synthesis_prompts()

        logger.info(f"ChunkSynthesizer initialized with model: {self.model_name}")

    def _load_synthesis_prompts(self) -> Dict[str, Dict[str, str]]:
        """Read synthesis_prompts.yaml. Returns an empty dict if it cannot be read."""
        prompts_path = self.base_dir / "config" / "synthesis_prompts.yaml"

        if not prompts_path.exists():
            logger.error(f"Synthesis prompts file not found: {prompts_path}")
            return {}

        try:
            with open(prompts_path, 'r', encoding='utf-8') as f:
                prompts = yaml.safe_load(f)

            logger.info(
                f"Loaded synthesis prompts for {len(prompts)} tasks: "
                f"{list(prompts.keys())}"
            )
            return prompts

        except Exception as e:
            logger.error(f"Failed to load synthesis prompts: {e}")
            return {}

    def synthesize_chunks(self, task_name: str, chunk_outputs: List[str]) -> Optional[str]:
        """
        Merge the answers of all chunks.

        If the task has no synthesis prompt, the request fails or the answer is
        not valid JSON, the partial answers are joined into one JSON array.

        Args:
            task_name: Task name, for example 'psychological_profiling'
            chunk_outputs: One JSON string per chunk

        Returns:
            Merged JSON string. A single answer is returned as it is, and None is
            returned if there are no answers.
        """
        if len(chunk_outputs) <= 1:
            return chunk_outputs[0] if chunk_outputs else None

        if task_name not in self.synthesis_prompts:
            logger.warning(
                f"No synthesis prompt defined for '{task_name}', "
                f"concatenating outputs"
            )
            return self._simple_concatenate(chunk_outputs)

        prompts = self.synthesis_prompts[task_name]
        system_prompt = prompts.get('system', '')
        user_template = prompts.get('user_template', '')

        if not system_prompt or not user_template:
            logger.error(
                f"Incomplete synthesis prompts for '{task_name}', "
                f"falling back to concatenation"
            )
            return self._simple_concatenate(chunk_outputs)

        formatted_chunks = self._format_chunk_outputs(chunk_outputs)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_template.replace("{chunk_outputs}", formatted_chunks)}
        ]

        logger.info(
            f"Synthesizing {len(chunk_outputs)} chunks for '{task_name}' "
            f"using model '{self.model_name}' (~{len(formatted_chunks)} chars)"
        )

        try:
            synthesized = self.client.generate_response(messages).get('content', '')
            json.loads(synthesized)
        except json.JSONDecodeError:
            logger.error(f"Synthesis produced invalid JSON for '{task_name}'")
            return self._simple_concatenate(chunk_outputs)
        except Exception as e:
            logger.error(f"Synthesis failed for '{task_name}': {e}")
            return self._simple_concatenate(chunk_outputs)

        logger.info(f"Synthesis successful for '{task_name}'")
        return synthesized

    def _format_chunk_outputs(self, chunk_outputs: List[str]) -> str:
        """Join the partial answers, each under a numbered title."""
        return "\n".join(
            f"=== CHUNK {idx} ===\n{output}\n"
            for idx, output in enumerate(chunk_outputs, 1)
        )

    def _simple_concatenate(self, chunk_outputs: List[str]) -> str:
        """Join the partial answers into one JSON array, leaving out invalid JSON."""
        all_items = []

        for output in chunk_outputs:
            try:
                parsed = json.loads(output)
            except json.JSONDecodeError:
                continue

            if isinstance(parsed, list):
                all_items.extend(parsed)
            elif isinstance(parsed, dict):
                all_items.append(parsed)

        return json.dumps(all_items, indent=2, ensure_ascii=False)


def synthesize_task_outputs(
    base_dir: Path,
    task_name: str,
    model_name: str,
    config_path: str,
    synthesizer_model: Optional[str] = None
):
    """
    Merge the saved outputs that still contain one item per chunk.

    An output file with a list of two or more items is treated as a list of
    partial answers, and is overwritten with the merged one. run_pipeline.py
    already merges the chunks, so it does not call this function.

    Args:
        base_dir: Folder that contains data/
        task_name: Task to process
        model_name: Model whose outputs are processed
        config_path: Path to model_config.yaml
        synthesizer_model: Model that merges the answers (default: synthesis.active_model)
    """
    synthesizer = ChunkSynthesizer(config_path, synthesizer_model)

    task_dir = base_dir / "data" / "outputs" / task_name / model_name
    if not task_dir.exists():
        logger.warning(f"Task directory not found: {task_dir}")
        return

    for chat_file in sorted(task_dir.glob("*/*.json")):
        try:
            data = json.loads(chat_file.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            continue

        if not isinstance(data, list) or len(data) < 2:
            continue

        synthesized = synthesizer.synthesize_chunks(
            task_name, [json.dumps(item) for item in data]
        )
        if synthesized:
            with open(chat_file, 'w', encoding='utf-8') as f:
                f.write(synthesized)
            logger.info(f"Synthesized {chat_file.stem}")
