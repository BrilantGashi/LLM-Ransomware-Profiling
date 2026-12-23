"""
Client for the embedding models of the GPUStack server.

Supported models: qwen3-embedding, nomic-embed-text-v1.5.
"""

import logging
import os
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

from .unibs_client import DEFAULT_BASE_URL


logger = logging.getLogger("EmbeddingClient")

SUPPORTED_MODELS = ["qwen3-embedding", "nomic-embed-text-v1.5"]

load_dotenv()


class EmbeddingClient:
    """Turns texts into embedding vectors."""

    def __init__(self, model: str = "nomic-embed-text-v1.5"):
        """
        Create the SDK client from GPUSTACK_API_KEY and GPUSTACK_BASE_URL.

        Args:
            model: Embedding model. A model outside SUPPORTED_MODELS only logs a warning.

        Raises:
            ValueError: If GPUSTACK_API_KEY is not set
        """
        self.base_url = os.getenv("GPUSTACK_BASE_URL") or DEFAULT_BASE_URL
        self.api_key = os.getenv("GPUSTACK_API_KEY")

        if not self.api_key:
            raise ValueError("GPUSTACK_API_KEY environment variable not configured")

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        self.model = model

        if model not in SUPPORTED_MODELS:
            logger.warning(f"Model {model} not in supported list: {SUPPORTED_MODELS}")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Compute one embedding for each text.

        Args:
            texts: Texts to embed. The list must not be empty.

        Returns:
            Embedding vectors, in the order of the texts
        """
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )

            embeddings = [item.embedding for item in response.data]
            logger.info(f"Generated {len(embeddings)} embeddings (dim={len(embeddings[0])})")
            return embeddings

        except Exception as e:
            logger.error(f"Embedding error: {e}")
            raise
