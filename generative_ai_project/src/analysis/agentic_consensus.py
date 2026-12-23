"""
Consensus by adjudication: one model merges the answers of the others.

run_agentic_consensus.py runs this step on all the chats.

Author: Brilant Gashi
Project: LLM-Ransomware-Profiling
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ..llm.unibs_client import LLMClient


logger = logging.getLogger(__name__)


class AgenticConsensusManager:
    """Sends the answers of the source models to the adjudicator and saves the merged result."""

    def __init__(self, project_root: Path, consensus_model: Optional[str] = None):
        """
        Read the configuration and create the client of the adjudicator.

        The consensus.agentic section of model_config.yaml sets temperature and
        max_tokens. The other parameters come from llm_parameters.

        Args:
            project_root: Folder that contains config/ and data/
            consensus_model: Adjudicator. If it is not given, the model comes from
                consensus.agentic.active_model, or phi4 if that is missing too.

        Raises:
            FileNotFoundError: If a configuration file is missing
        """
        self.project_root = project_root
        self.outputs_dir = project_root / "data" / "outputs"
        self.consensus_dir = project_root / "data" / "consensus_agentic"
        self.config_path = project_root / "config" / "model_config.yaml"
        self.prompt_path = project_root / "config" / "agentic_consensus_prompts.yaml"

        self.consensus_dir.mkdir(parents=True, exist_ok=True)

        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found at {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.app_config = yaml.safe_load(f)

        agentic_config = self.app_config.get('consensus', {}).get('agentic', {})
        self.model_name = consensus_model or agentic_config.get('active_model') or 'phi4'

        try:
            self.llm_client = LLMClient(str(self.config_path), model_override=self.model_name)
        except Exception as e:
            logger.critical(f"Failed to initialize LLM Client: {e}")
            raise

        for parameter in ('temperature', 'max_tokens'):
            if parameter in agentic_config:
                self.llm_client.llm_params[parameter] = agentic_config[parameter]

        logger.info(f"AgenticConsensusManager initialized with model: {self.model_name}")

        self._load_prompts()

    def _load_prompts(self):
        """Read the consensus_prompts section of agentic_consensus_prompts.yaml."""
        if not self.prompt_path.exists():
            raise FileNotFoundError(f"Prompt configuration not found at {self.prompt_path}")

        with open(self.prompt_path, 'r', encoding='utf-8') as f:
            self.prompts = yaml.safe_load(f).get('consensus_prompts', {})

        if not self.prompts:
            logger.warning("No 'consensus_prompts' section found in agentic_consensus_prompts.yaml")

    def load_model_outputs(
        self,
        task: str,
        group: str,
        chat_id: str,
        models: List[str]
    ) -> Dict[str, Any]:
        """
        Read the answers of the source models for one chat.

        Returns:
            Dictionary from model name to parsed JSON. Models whose file is
            missing, empty or not valid JSON are left out.
        """
        valid_data = {}

        for model in models:
            file_path = self.outputs_dir / task / model / group / f"{chat_id}.json"

            if not file_path.exists():
                logger.debug(f"File not found: {file_path}")
                continue

            try:
                content = file_path.read_text(encoding='utf-8').strip()
                if not content:
                    logger.warning(f"Empty file encountered: {file_path}")
                    continue

                data = json.loads(content)
                if data == [] or data == {}:
                    kind = "list" if isinstance(data, list) else "object"
                    logger.warning(f"Empty JSON {kind} in {file_path}")
                    continue

                valid_data[model] = data

            except json.JSONDecodeError:
                logger.error(f"Invalid JSON format in {file_path}")
            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")

        return valid_data

    def construct_prompt(self, task: str, inputs: Dict[str, Any]) -> Tuple[str, str]:
        """
        Build the system prompt and the user message for one chat.

        A task without an entry in consensus_prompts gets a generic request to
        merge the answers.

        Args:
            task: Task name
            inputs: Result of load_model_outputs

        Returns:
            System prompt and user message
        """
        template_config = self.prompts.get(task)
        if not template_config:
            logger.warning(
                f"No specific prompt template for task '{task}'. Using generic fallback."
            )
            return (
                "You are a data aggregation assistant.",
                f"Merge these JSON inputs into one:\n{json.dumps(inputs)}"
            )

        input_str = "".join(
            f"\n--- MODEL: {model} ---\n{json.dumps(data, indent=2)}\n"
            for model, data in inputs.items()
        )

        user_message = template_config.get('user_template', '')
        user_message = user_message.replace('{{ num_models }}', str(len(inputs)))
        user_message = user_message.replace('{{ model_inputs }}', input_str)

        return template_config.get('system_prompt', ''), user_message

    def _parse_llm_response(self, response_content: str) -> Any:
        """Parse the JSON of the adjudicator, after removing Markdown code fences."""
        cleaned = re.sub(r'^```json\s*', '', response_content, flags=re.MULTILINE)
        cleaned = re.sub(r'^```\s*', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'```\s*$', '', cleaned, flags=re.MULTILINE)

        return json.loads(cleaned.strip())

    def run_consensus_for_chat(
        self,
        task: str,
        group: str,
        chat_id: str,
        models: List[str]
    ) -> bool:
        """
        Merge the answers for one chat and save the result.

        The output file has the merged JSON under "consensus_result" and the
        models involved under "metadata".

        Args:
            task: Task name
            group: Ransomware group name
            chat_id: Chat identifier
            models: Source models

        Returns:
            True if the result was saved
        """
        inputs = self.load_model_outputs(task, group, chat_id, models)

        if not inputs:
            logger.error(f"Skipping {chat_id}: No valid model outputs found.")
            return False

        logger.info(f"Processing {chat_id} | Task: {task} | Sources: {len(inputs)}/{len(models)}")

        system_prompt, user_message = self.construct_prompt(task, inputs)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]

        try:
            response = self.llm_client.generate_response(messages)
            result_json = self._parse_llm_response(response['content'])
        except Exception as e:
            logger.error(f"Consensus generation failed for {chat_id}: {e}")
            return False

        output_data = {
            "metadata": {
                "consensus_method": "agentic_adjudication",
                "aggregator_model": self.llm_client.model_name,
                "source_models_count": len(inputs),
                "source_models": list(inputs.keys()),
                "reliability_tier": "high" if len(inputs) >= 3 else "partial_data"
            },
            "consensus_result": result_json
        }

        save_dir = self.consensus_dir / task / group
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{chat_id}.json"

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
        except OSError as e:
            logger.error(f"Failed to write output file {save_path}: {e}")
            return False

        logger.info(f"Saved consensus to: {save_path}")
        return True
