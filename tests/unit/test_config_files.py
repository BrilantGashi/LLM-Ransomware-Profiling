"""
Unit tests for the files in config/.

Run: pytest tests/unit/test_config_files.py -v
"""

import json
from pathlib import Path

import pytest
import yaml

from generative_ai_project.src.pipeline.runner import HOLISTIC_TASKS, TASK_FILES


CONFIG_DIR = Path(__file__).resolve().parents[2] / "generative_ai_project" / "config"


def load_yaml(name):
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("filename", TASK_FILES.values())
def test_prompts(filename):
    prompt = load_yaml(filename)
    assert prompt["output_format"] == "json"
    assert prompt["system_prompt"].strip()
    assert prompt["user_prompt"].count("{{chat_json}}") == 1


@pytest.mark.parametrize("task_name", TASK_FILES)
def test_few_shot_examples(task_name):
    path = CONFIG_DIR / "few_shot_examples" / f"{task_name}.json"
    examples = json.loads(path.read_text(encoding="utf-8"))["examples"]
    assert examples
    for example in examples:
        assert isinstance(example["input"], list)
        expected_type = dict if task_name in HOLISTIC_TASKS else list
        assert isinstance(example["output"], expected_type)


def test_synthesis_prompts():
    """Test that each task merged by a model has its prompts."""
    prompts = load_yaml("synthesis_prompts.yaml")
    assert set(prompts) == set(HOLISTIC_TASKS)
    for prompt in prompts.values():
        assert prompt["system"].strip()
        assert "{chunk_outputs}" in prompt["user_template"]


def test_models_are_in_the_list_of_available_models():
    config = load_yaml("model_config.yaml")
    available = config["available_models"]["llm"]
    assert set(config["ensemble_models"]) <= set(available)
    assert config["active_model"] in available
    assert config["consensus"]["agentic"]["active_model"] in available
    assert config["synthesis"]["active_model"] in available
