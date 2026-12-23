"""
Unit tests for the EmbeddingClient module.

Client initialization, requests to the API and error handling.
Run: pytest tests/unit/test_embedding_client.py -v
"""

import logging
from unittest.mock import MagicMock, patch

import pytest

from generative_ai_project.src.llm.embedding_client import EmbeddingClient


@pytest.fixture
def api_key(monkeypatch):
    """Set a fake API key"""
    monkeypatch.setenv('GPUSTACK_API_KEY', 'test-key-123')


@pytest.fixture
def mock_openai():
    """Replace the OpenAI class of the SDK"""
    with patch('generative_ai_project.src.llm.embedding_client.OpenAI') as mock:
        yield mock


@pytest.fixture
def mock_create(api_key, mock_openai):
    """The method of the SDK that sends a request. It returns one vector per text."""
    create = mock_openai.return_value.embeddings.create
    create.side_effect = lambda model, input: MagicMock(
        data=[MagicMock(embedding=[float(i), 0.5, 1.0]) for i in range(len(input))]
    )
    return create


class TestEmbeddingClientInitialization:
    """Test EmbeddingClient initialization and configuration"""

    def test_initialization_with_default_model(self, api_key, mock_openai, monkeypatch):
        """Test initialization with default model"""
        monkeypatch.setenv('GPUSTACK_BASE_URL', 'https://test.api.com/v1')
        client = EmbeddingClient()
        assert client.model == "nomic-embed-text-v1.5"
        assert client.api_key == "test-key-123"
        assert client.base_url == "https://test.api.com/v1"

    def test_initialization_with_custom_model(self, api_key, mock_openai, caplog):
        """Test initialization with custom model"""
        client = EmbeddingClient(model="qwen3-embedding")
        assert client.model == "qwen3-embedding"
        assert caplog.text == ""

    def test_missing_api_key_raises_error(self):
        """Test that missing API key raises ValueError"""
        with pytest.raises(ValueError, match="GPUSTACK_API_KEY environment variable not configured"):
            EmbeddingClient()

    def test_default_base_url_used(self, api_key, mock_openai):
        """Test that default base URL is used when not in env"""
        assert EmbeddingClient().base_url == "https://gpustack.ing.unibs.it/v1"

    def test_unsupported_model_logs_warning(self, api_key, mock_openai, caplog):
        """Test that unsupported model logs warning"""
        client = EmbeddingClient(model="unsupported-model")
        assert "not in supported list" in caplog.text
        assert client.model == "unsupported-model"

    def test_openai_client_initialized(self, api_key, mock_openai):
        """Test that OpenAI client is initialized correctly"""
        client = EmbeddingClient()
        mock_openai.assert_called_once_with(base_url=client.base_url, api_key=client.api_key)


class TestEmbedTexts:
    """Test embedding generation functionality"""

    def test_successful_single_text_embedding(self, mock_create):
        """Test successful embedding generation for single text"""
        assert EmbeddingClient().embed_texts(["Hello world"]) == [[0.0, 0.5, 1.0]]
        mock_create.assert_called_once_with(model="nomic-embed-text-v1.5", input=["Hello world"])

    def test_successful_multiple_texts_embedding(self, mock_create):
        """Test that the vectors are in the order of the texts, in a single request"""
        embeddings = EmbeddingClient().embed_texts(["Text 1", "Text 2", "Text 3"])
        assert embeddings == [[0.0, 0.5, 1.0], [1.0, 0.5, 1.0], [2.0, 0.5, 1.0]]
        assert mock_create.call_count == 1

    def test_empty_text_list_raises_error(self, mock_create):
        """Test that empty text list causes IndexError (expected behavior)"""
        with pytest.raises(IndexError):
            EmbeddingClient().embed_texts([])

    def test_model_parameter_passed_correctly(self, mock_create):
        """Test that custom model is passed to API"""
        EmbeddingClient(model="qwen3-embedding").embed_texts(["Test"])
        mock_create.assert_called_once_with(model="qwen3-embedding", input=["Test"])

    def test_logging_on_successful_embedding(self, mock_create, caplog):
        """Test that successful embedding logs info"""
        with caplog.at_level(logging.INFO, logger='EmbeddingClient'):
            EmbeddingClient().embed_texts(["Text 1", "Text 2"])

        assert "Generated 2 embeddings (dim=3)" in caplog.text


class TestErrorHandling:
    """Test error handling in embedding generation"""

    def test_api_error_raised_and_logged(self, mock_create, caplog):
        """Test that API errors are raised and logged"""
        mock_create.side_effect = Exception("API Error: Connection failed")

        with pytest.raises(Exception, match="API Error: Connection failed"):
            EmbeddingClient().embed_texts(["Test"])

        assert "Embedding error: API Error: Connection failed" in caplog.text

    def test_network_error_handled(self, mock_create):
        """Test that the type of the original error is kept"""
        mock_create.side_effect = ConnectionError("Network unreachable")
        with pytest.raises(ConnectionError):
            EmbeddingClient().embed_texts(["Test"])

    def test_invalid_response_format_handled(self, mock_create):
        """Test handling of invalid API response format"""
        mock_create.side_effect = None
        mock_create.return_value = MagicMock(data=None)
        with pytest.raises(TypeError):
            EmbeddingClient().embed_texts(["Test"])


class TestEdgeCases:
    """Test edge cases and special scenarios"""

    @pytest.mark.parametrize("text", [
        "word " * 10000,
        "Hello! @#$%^&*() 你好 مرحبا",
        "Emoji 🚀🎉",
        "   \n\t  ",
        "Line 1\nLine 2\tTabbed\r\nWindows line"
    ], ids=["very long", "special characters", "emoji", "whitespace", "newlines and tabs"])
    def test_text_sent_unchanged(self, mock_create, text):
        """Test that the text is sent as it is"""
        assert len(EmbeddingClient().embed_texts([text])) == 1
        assert mock_create.call_args.kwargs['input'] == [text]

    def test_large_batch_of_texts(self, mock_create):
        """Test embedding generation for large batch"""
        embeddings = EmbeddingClient().embed_texts([f"Text {i}" for i in range(100)])
        assert len(embeddings) == 100
        assert embeddings[99][0] == 99.0
