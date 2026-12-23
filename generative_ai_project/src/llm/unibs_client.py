"""
Client for the GPUStack server of the University of Brescia.

The server exposes an OpenAI-compatible API, so the official OpenAI SDK is used.
Run this file to test the connection: python src/llm/unibs_client.py
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from dotenv import load_dotenv
from openai import OpenAI


logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://gpustack.ing.unibs.it/v1"

load_dotenv()


class LLMClient:
    """Sends chat requests to one model, with the parameters of model_config.yaml."""

    def __init__(self, config_path: str, model_override: Optional[str] = None):
        """
        Read the configuration and create the SDK client.

        The API key is read from GPUSTACK_API_KEY. The server address is read
        from GPUSTACK_BASE_URL and defaults to the University of Brescia server.

        Args:
            config_path: Path to model_config.yaml
            model_override: Model to use in place of active_model

        Raises:
            ValueError: If GPUSTACK_API_KEY is not set
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.model_name = model_override or self.config.get('active_model', 'qwen3')

        api_key = os.environ.get("GPUSTACK_API_KEY")
        if not api_key:
            raise ValueError(
                "GPUSTACK_API_KEY not found. "
                "Ensure .env file exists in project root with: GPUSTACK_API_KEY=your_key"
            )

        self.client = OpenAI(
            base_url=os.environ.get("GPUSTACK_BASE_URL") or DEFAULT_BASE_URL,
            api_key=api_key,
            timeout=10000.0
        )

        self.llm_params = self.config.get('llm_parameters', {})

        logger.debug(f"LLMClient initialized | Model: {self.model_name}")

    def generate_response(self, messages: List[Dict[str, str]]) -> Dict[str, Optional[str]]:
        """
        Send a list of messages and return the answer of the model.

        Args:
            messages: Messages with 'role' and 'content'

        Returns:
            Dict with 'content', and 'reasoning' if the model returned any

        Raises:
            RuntimeError: If the API call fails
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.llm_params.get('temperature', 0.6),
                top_p=self.llm_params.get('top_p', 0.95),
                max_tokens=self.llm_params.get('max_tokens', 1024),
                frequency_penalty=self.llm_params.get('frequency_penalty', 0),
                presence_penalty=self.llm_params.get('presence_penalty', 0),
            )

            message = response.choices[0].message
            result = {'content': message.content}

            reasoning = getattr(message, 'reasoning_content', None)
            if reasoning:
                result['reasoning'] = reasoning

            return result

        except Exception as e:
            raise RuntimeError(f"API call failed for model {self.model_name}: {e}") from e


def main():
    """Send one test message and print the answer."""
    print("=" * 70)
    print("LLM Client - Connection Test")
    print("=" * 70)

    config_path = Path(__file__).resolve().parents[2] / "config" / "model_config.yaml"

    try:
        client = LLMClient(config_path=str(config_path), model_override="phi4-mini")

        print("Sending test request...")
        response = client.generate_response([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'Hello, world!' in one sentence."}
        ])

        print("\nConnection test successful!")
        print(f"Response: {response['content']}")
        if 'reasoning' in response:
            print(f"Reasoning: {response['reasoning'][:100]}...")
        print("=" * 70)

    except Exception as e:
        print(f"\nTest failed: {e}")
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
