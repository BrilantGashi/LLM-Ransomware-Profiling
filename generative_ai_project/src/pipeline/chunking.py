"""Splits long chats into chunks and joins the answers given for each chunk."""

import json
import logging
from typing import Any, Dict, List


logger = logging.getLogger("RansomPipeline")


class ChunkConfig:
    """
    Limits that decide when a chat is split and when few-shot examples are cut.

    Attributes:
        MAX_PROMPT_CHARS: Maximum length of system prompt plus user message, in
            characters. RansomwarePipeline replaces it with the value of
            processing.chunk_max_chars in model_config.yaml.
        LONG_CHAT_THRESHOLD_MESSAGES: A prompt with more messages than this gets
            a single few-shot example.
    """

    MAX_PROMPT_CHARS = 5000
    LONG_CHAT_THRESHOLD_MESSAGES = 30


class RecursiveChunker:
    """
    Splits a chat into three parts, again and again, until every part fits.

    The length is measured on the rendered prompt (system prompt plus user
    message). Few-shot examples are added later and are not counted.
    """

    @staticmethod
    def chunk_chat(
        dialogue: List[Dict[str, Any]],
        system_prompt: str,
        user_template: str
    ) -> List[List[Dict[str, Any]]]:
        """
        Split a chat into chunks that fit in ChunkConfig.MAX_PROMPT_CHARS.

        Args:
            dialogue: Messages of the chat, in order
            system_prompt: System prompt of the task
            user_template: User message containing the {{chat_json}} placeholder

        Returns:
            List of chunks. A single message that is too long is kept whole.
        """
        chat_json = json.dumps(dialogue, indent=2, ensure_ascii=False)
        user_msg = user_template.replace("{{chat_json}}", chat_json)
        combined_length = len(system_prompt) + len(user_msg)

        if combined_length <= ChunkConfig.MAX_PROMPT_CHARS or len(dialogue) <= 1:
            return [dialogue]

        third = max(1, len(dialogue) // 3)
        two_third = max(third + 1, 2 * len(dialogue) // 3)

        logger.debug(
            f"Splitting {len(dialogue)} messages into 3 chunks: "
            f"[0:{third}], [{third}:{two_third}], [{two_third}:{len(dialogue)}]"
        )

        return (
            RecursiveChunker.chunk_chat(dialogue[:third], system_prompt, user_template)
            + RecursiveChunker.chunk_chat(dialogue[third:two_third], system_prompt, user_template)
            + RecursiveChunker.chunk_chat(dialogue[two_third:], system_prompt, user_template)
        )

    @staticmethod
    def merge_chunk_results(chunk_results: List[str]) -> str:
        """
        Join the JSON answers of several chunks into one JSON array.

        Arrays are concatenated and objects are appended. An answer that is not
        valid JSON is logged and left out. A single answer is returned as it is.

        Args:
            chunk_results: One JSON string per chunk, in chat order

        Returns:
            JSON array as a string
        """
        if not chunk_results:
            return "[]"

        if len(chunk_results) == 1:
            return chunk_results[0]

        all_items = []
        for result in chunk_results:
            try:
                parsed = json.loads(result)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse chunk result: {e}")
                continue

            if isinstance(parsed, list):
                all_items.extend(parsed)
            elif isinstance(parsed, dict):
                all_items.append(parsed)

        return json.dumps(all_items, indent=2, ensure_ascii=False)
