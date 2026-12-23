"""Extracts JSON from the text returned by the models."""

import json
import logging
import re
from typing import Any, Optional


logger = logging.getLogger("RansomPipeline")


def _reformat(text: str) -> Optional[str]:
    """Return text as indented JSON, or None if it is not valid JSON."""
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        return None


def clean_json_output(text: Any) -> Optional[str]:
    """
    Find valid JSON in a model answer.

    The whole answer is tried first, then the text from the first "[" to the
    last "]", then the answer without Markdown code fences.

    Args:
        text: Answer of the model. Lists and dicts are converted to JSON directly.

    Returns:
        Indented JSON, an empty string if the answer is None, or None if no
        valid JSON is found.
    """
    if isinstance(text, (list, dict)):
        return json.dumps(text, indent=2, ensure_ascii=False)

    if not isinstance(text, str):
        return str(text) if text is not None else ""

    text = text.strip()

    cleaned = _reformat(text)
    if cleaned is not None:
        return cleaned

    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        cleaned = _reformat(match.group(0))
        if cleaned is not None:
            return cleaned

    text = re.sub(r'```json\s*|\s*```', '', text)
    cleaned = _reformat(text)
    if cleaned is None:
        logger.debug(f"JSON unrepairable: {text[:200]}")
    return cleaned
