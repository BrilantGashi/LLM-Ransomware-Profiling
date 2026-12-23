"""
Unit tests for the LLMClient module.

Client initialization, response generation, error handling and configuration.
Run: pytest tests/unit/test_llm_client.py -v
"""

from unittest.mock import MagicMock, patch

import pytest
from openai import APIError, APITimeoutError

from generative_ai_project.src.llm.unibs_client import LLMClient


CONFIG = """
active_model: qwen3

llm_parameters:
  temperature: 0.7
  top_p: 0.9
  max_tokens: 2048
  frequency_penalty: 0.1
  presence_penalty: 0.1
"""


def make_response(content, reasoning=None):
    """Build a response with the structure used by the OpenAI SDK."""
    message = MagicMock(content=content, reasoning_content=reasoning)
    return MagicMock(choices=[MagicMock(message=message)])


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set a fake API key"""
    monkeypatch.setenv("GPUSTACK_API_KEY", "test_api_key_12345")


@pytest.fixture
def write_config(tmp_path):
    """Function that writes a configuration file and returns its path"""
    def write(content):
        config_file = tmp_path / "model_config.yaml"
        config_file.write_text(content, encoding="utf-8")
        return str(config_file)
    return write


@pytest.fixture
def mock_config_file(write_config):
    """Create temporary config file for testing"""
    return write_config(CONFIG)


@pytest.fixture
def mock_openai():
    """Replace the OpenAI class of the SDK"""
    with patch('generative_ai_project.src.llm.unibs_client.OpenAI') as mock:
        yield mock


@pytest.fixture
def mock_create(mock_openai):
    """The method of the SDK that sends a request. It answers "Test response"."""
    create = mock_openai.return_value.chat.completions.create
    create.return_value = make_response("Test response")
    return create


class TestLLMClientInitialization:
    """Test LLMClient initialization and configuration loading"""

    def test_initialization_with_valid_config(self, mock_env_vars, mock_openai, mock_config_file):
        """Test successful initialization with valid config"""
        client = LLMClient(config_path=mock_config_file)
        assert client.model_name == "qwen3"
        assert client.llm_params['temperature'] == 0.7
        assert client.llm_params['max_tokens'] == 2048

    def test_initialization_with_model_override(self, mock_env_vars, mock_openai, mock_config_file):
        """Test initialization with model override"""
        client = LLMClient(config_path=mock_config_file, model_override="phi4-mini")
        assert client.model_name == "phi4-mini"

    def test_missing_api_key_raises_error(self, mock_config_file):
        """Test that missing API key raises ValueError"""
        with pytest.raises(ValueError, match="GPUSTACK_API_KEY not found"):
            LLMClient(config_path=mock_config_file)

    def test_config_file_not_found(self, mock_env_vars, mock_openai, tmp_path):
        """Test handling of missing config file"""
        with pytest.raises(FileNotFoundError):
            LLMClient(config_path=str(tmp_path / "nonexistent.yaml"))

    def test_default_parameters_used(self, mock_env_vars, mock_openai, write_config):
        """Test that default parameters are used when not in config"""
        client = LLMClient(config_path=write_config("active_model: qwen3"))
        assert client.model_name == "qwen3"
        assert client.llm_params == {}

    def test_openai_client_initialized_correctly(
        self, mock_env_vars, mock_openai, mock_config_file
    ):
        """Test that OpenAI client is initialized with correct parameters"""
        LLMClient(config_path=mock_config_file)

        mock_openai.assert_called_once_with(
            base_url="https://gpustack.ing.unibs.it/v1",
            api_key="test_api_key_12345",
            timeout=10000.0
        )

    def test_base_url_from_environment(
        self, mock_env_vars, mock_openai, mock_config_file, monkeypatch
    ):
        """Test that GPUSTACK_BASE_URL replaces the default server"""
        monkeypatch.setenv("GPUSTACK_BASE_URL", "http://localhost:8000/v1")
        LLMClient(config_path=mock_config_file)
        assert mock_openai.call_args.kwargs['base_url'] == "http://localhost:8000/v1"


class TestGenerateResponse:
    """Test response generation functionality"""

    def test_successful_response_generation(self, mock_env_vars, mock_create, mock_config_file):
        """Test successful API call and response extraction"""
        client = LLMClient(config_path=mock_config_file)

        result = client.generate_response([
            {"role": "system", "content": "You are a test assistant."},
            {"role": "user", "content": "Hello"}
        ])

        assert result == {'content': "Test response"}

    def test_response_with_reasoning(self, mock_env_vars, mock_create, mock_config_file):
        """Test response extraction with reasoning content"""
        mock_create.return_value = make_response("Answer content", "Reasoning steps")
        client = LLMClient(config_path=mock_config_file)

        result = client.generate_response([{"role": "user", "content": "Test"}])

        assert result['content'] == "Answer content"
        assert result['reasoning'] == "Reasoning steps"

    def test_api_parameters_passed_correctly(self, mock_env_vars, mock_create, mock_config_file):
        """Test that LLM parameters are passed to API call"""
        messages = [{"role": "user", "content": "Test"}]
        LLMClient(config_path=mock_config_file).generate_response(messages)

        mock_create.assert_called_once_with(
            model="qwen3",
            messages=messages,
            temperature=0.7,
            top_p=0.9,
            max_tokens=2048,
            frequency_penalty=0.1,
            presence_penalty=0.1
        )

    def test_empty_messages_handled(self, mock_env_vars, mock_create, mock_config_file):
        """Test handling of empty message list"""
        mock_create.side_effect = Exception("Empty messages")
        client = LLMClient(config_path=mock_config_file)

        with pytest.raises(RuntimeError, match="API call failed"):
            client.generate_response([])

    def test_multiple_messages_in_conversation(self, mock_env_vars, mock_create, mock_config_file):
        """Test handling of multi-turn conversation"""
        client = LLMClient(config_path=mock_config_file)
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Question 1"},
            {"role": "assistant", "content": "Answer 1"},
            {"role": "user", "content": "Question 2"}
        ]

        assert 'content' in client.generate_response(messages)
        assert mock_create.call_args.kwargs['messages'] == messages


class TestErrorHandling:
    """Test error handling in API calls"""

    @pytest.fixture
    def client(self, mock_env_vars, mock_create, mock_config_file):
        """Client of the model test-model"""
        return LLMClient(config_path=mock_config_file, model_override="test-model")

    @pytest.fixture
    def messages(self):
        return [{"role": "user", "content": "Test"}]

    def test_api_timeout_error_raised(self, client, mock_create, messages):
        """Test that timeout errors are properly raised"""
        mock_create.side_effect = APITimeoutError("Timeout")
        with pytest.raises(RuntimeError, match="API call failed"):
            client.generate_response(messages)

    def test_api_error_raised(self, client, mock_create, messages):
        """Test that API errors are properly raised"""
        mock_create.side_effect = APIError("Invalid key", request=MagicMock(), body=MagicMock())
        with pytest.raises(RuntimeError, match="API call failed"):
            client.generate_response(messages)

    def test_generic_exception_handling(self, client, mock_create, messages):
        """Test handling of unexpected exceptions"""
        mock_create.side_effect = Exception("Unexpected error")
        with pytest.raises(RuntimeError, match="API call failed") as error:
            client.generate_response(messages)
        assert str(error.value.__cause__) == "Unexpected error"

    def test_error_message_includes_model_name(self, client, mock_create, messages):
        """Test that error messages include the model name"""
        mock_create.side_effect = Exception("Test error")
        with pytest.raises(RuntimeError, match="test-model"):
            client.generate_response(messages)


class TestModelConfiguration:
    """Test model configuration and parameter handling"""

    def test_custom_temperature(self, mock_env_vars, mock_openai, write_config):
        """Test custom temperature parameter"""
        config_path = write_config("active_model: qwen3\nllm_parameters:\n  temperature: 0.3\n")
        assert LLMClient(config_path=config_path).llm_params['temperature'] == 0.3

    def test_missing_parameters_use_defaults(self, mock_env_vars, mock_create, write_config):
        """Test that missing parameters use default values in API call"""
        client = LLMClient(config_path=write_config("active_model: qwen3\nllm_parameters: {}\n"))
        client.generate_response([{"role": "user", "content": "Test"}])

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs['temperature'] == 0.6
        assert call_kwargs['top_p'] == 0.95
        assert call_kwargs['max_tokens'] == 1024
        assert call_kwargs['frequency_penalty'] == 0
        assert call_kwargs['presence_penalty'] == 0

    def test_all_llm_parameters_configurable(self, mock_env_vars, mock_openai, write_config):
        """Test that all LLM parameters can be configured"""
        client = LLMClient(config_path=write_config("""
active_model: qwen3
llm_parameters:
  temperature: 0.8
  top_p: 0.95
  max_tokens: 4096
  frequency_penalty: 0.5
  presence_penalty: 0.5
"""))

        assert client.llm_params == {
            'temperature': 0.8,
            'top_p': 0.95,
            'max_tokens': 4096,
            'frequency_penalty': 0.5,
            'presence_penalty': 0.5
        }


class TestEdgeCases:
    """Test edge cases and special scenarios"""

    @pytest.mark.parametrize("content", [
        "x" * 10000,
        "Test with special chars @#$%",
        "Perché? 你好 🔒"
    ], ids=["very long", "special characters", "unicode"])
    def test_message_sent_unchanged(self, mock_env_vars, mock_create, mock_config_file, content):
        """Test that the text of a message is sent as it is"""
        client = LLMClient(config_path=mock_config_file)
        client.generate_response([{"role": "user", "content": content}])
        assert mock_create.call_args.kwargs['messages'][0]['content'] == content

    @pytest.mark.parametrize("content", ["", None, "Ciao, perché? 你好"])
    def test_response_returned_unchanged(
        self, mock_env_vars, mock_create, mock_config_file, content
    ):
        """Test that the text of the answer is returned as it is"""
        mock_create.return_value = make_response(content)
        client = LLMClient(config_path=mock_config_file)
        assert client.generate_response([{"role": "user", "content": "Test"}]) == {
            'content': content
        }


class TestIntegrationScenarios:
    """Test realistic usage scenarios"""

    def test_typical_conversation_flow(self, mock_env_vars, mock_create, mock_config_file):
        """Test a typical multi-turn conversation"""
        mock_create.side_effect = [make_response("Response 1"), make_response("Response 2")]
        client = LLMClient(config_path=mock_config_file)

        conversation = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"}
        ]
        first = client.generate_response(conversation)
        assert first['content'] == "Response 1"

        conversation.append({"role": "assistant", "content": first['content']})
        conversation.append({"role": "user", "content": "Follow up"})
        assert client.generate_response(conversation)['content'] == "Response 2"
        assert mock_create.call_count == 2
