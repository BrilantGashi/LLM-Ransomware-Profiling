"""
Integration tests for the pipeline: from the dataset to the charts.

The models are replaced with a function that answers at once. Everything else is
the real code with the real prompts, in a temporary folder.
Run: pytest tests/integration/test_pipeline.py -v
"""

import json
from argparse import Namespace
from collections import Counter

import matplotlib.pyplot as plt
import pytest
import yaml

from generative_ai_project.src.analysis import aggregator
from generative_ai_project.src.analysis.visualizer import DataVisualizer
from generative_ai_project.src.pipeline.chunking import ChunkConfig
from generative_ai_project.src.pipeline.runner import TASK_FILES, RansomwarePipeline


MODELS = ["granite3.3", "llama3.2", "phi4-mini"]
CHATS = [("GroupA", "chat_1"), ("GroupA", "chat_2"), ("GroupB", "chat_3")]

PROFILE = {
    "attacker_profile": {"communication_tone": "Professional", "primary_strategy": "Competing"},
    "victim_profile": {"negotiation_tactic": "Defiance"}
}
TACTICAL = {
    "financial_negotiation": {
        "initial_demand": 100000, "final_agreed_price": 60000, "discount_percentage": 40
    },
    "negotiation_dynamics": {"outcome_status": "Paid"}
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FakeModels:
    """Answers the requests of the pipeline like well-behaved models would."""

    def __init__(self, config_dir):
        self.tasks = {
            yaml.safe_load((config_dir / filename).read_text(encoding="utf-8"))["system_prompt"]: task
            for task, filename in TASK_FILES.items()
        }

    def task_of(self, messages):
        """Return the task of a request, None for the synthesis of the chunks."""
        return self.tasks.get(messages[0]["content"])

    @staticmethod
    def chat_of(messages):
        """Return the messages of the chat that the model has to analyze."""
        return json.loads(messages[-1]["content"].split("Chat JSON:\n")[-1])

    def answer(self, model, messages):
        task = self.task_of(messages)
        if task is None:
            return '{"merged": true}'
        if task == "psychological_profiling":
            # Many models put the JSON in a code fence
            return "```json\n" + json.dumps(PROFILE) + "\n```"
        if task == "tactical_extraction":
            return json.dumps(TACTICAL)

        # phi4-mini disagrees with the other two models
        primary_act = "COMMISSIVE" if model == "phi4-mini" else "DIRECTIVE"
        return json.dumps([
            {
                "party": message["party"], "primary_act": primary_act,
                "argumentative_function": "GROUNDS_FACTS"
            }
            for message in self.chat_of(messages)
        ])


@pytest.fixture(autouse=True)
def restore_chunk_limit(monkeypatch):
    """Undo the change that each RansomwarePipeline makes to the limit."""
    monkeypatch.setattr(ChunkConfig, "MAX_PROMPT_CHARS", ChunkConfig.MAX_PROMPT_CHARS)


@pytest.fixture
def models(project_dir, fake_api, edit_config):
    """Fake models. Chats are not split unless a test lowers the limit."""
    with edit_config() as config:
        config["ensemble_models"] = MODELS
        config["synthesis"]["active_model"] = "merger"
        config["processing"]["max_workers"] = len(MODELS)
        config["processing"]["chunk_max_chars"] = 20000
    models = FakeModels(project_dir / "config")
    fake_api.answer = models.answer
    return models


@pytest.fixture
def run_pipeline(project_dir, models):
    """Function that runs the pipeline and returns it."""
    def run(max_chats=None, **options):
        args = Namespace(**{
            "use_sampling": False, "use_existing_sample": False, "new_sample": False,
            "sample_seed": 42, **options
        })
        pipeline = RansomwarePipeline(args, base_dir=project_dir)
        pipeline.load_resources()
        pipeline.run(max_chats=max_chats)
        return pipeline
    return run


def test_full_run(project_dir, run_pipeline, fake_api, capsys):
    """Test the files written by a run and the final summary."""
    pipeline = run_pipeline()

    # chat_4 has no messages, so it is not sent to the models
    requests_per_model = Counter(request["model"] for request in fake_api.requests)
    assert requests_per_model == {model: len(TASK_FILES) * len(CHATS) for model in MODELS}

    for task in TASK_FILES:
        for model in MODELS:
            for group, chat_id in CHATS:
                answer = read_json(
                    project_dir / "data" / "outputs" / task / model / group / f"{chat_id}.json"
                )
                assert answer

    speech_acts = read_json(
        project_dir / "data" / "consensus" / "speech_act_analysis" / "GroupB" / "chat_3.json"
    )
    assert [message["primary_act"] for message in speech_acts] == ["DIRECTIVE"] * 4
    assert [message["party"] for message in speech_acts] == ["Victim", "GroupB"] * 2

    tactical = read_json(
        project_dir / "data" / "consensus" / "tactical_extraction" / "GroupA" / "chat_1.json"
    )
    assert tactical == TACTICAL

    report = read_json(project_dir / "data" / "performance_report.json")
    assert report["total_operations"] == 27
    assert list(report["by_length_bin"]) == ["<10"]

    assert pipeline.stats.model_stats["phi4-mini"] == {"valid": 9, "invalid": 0, "tasks": 9}
    assert "PIPELINE EXECUTION COMPLETE" in capsys.readouterr().out


def test_text_of_the_chat_reaches_the_models(run_pipeline, models, fake_api):
    """Test that messages are sent with their original text and accents."""
    run_pipeline()
    texts = {
        message["content"]
        for request in fake_api.requests for message in models.chat_of(request["messages"])
    }
    assert "Perché ci avete attaccato?" in texts
    assert len(texts) == 9


def test_second_run_sends_no_requests(run_pipeline, fake_api):
    """Test that the chats with an output file are skipped."""
    run_pipeline()
    fake_api.requests.clear()
    run_pipeline()
    assert fake_api.requests == []


@pytest.mark.parametrize("bad_answer", ["I cannot help with that.", "[]", ConnectionError("offline")],
                         ids=["invalid JSON", "empty list", "failed request"])
def test_missing_answer_is_requested_again(
    project_dir, run_pipeline, models, fake_api, bad_answer
):
    """Test that a bad answer is not saved, and that the next run asks for it again."""
    def answer(model, messages):
        if model == "llama3.2" and models.task_of(messages) == "tactical_extraction" \
                and len(models.chat_of(messages)) == 2:
            if isinstance(bad_answer, Exception):
                raise bad_answer
            return bad_answer
        return models.answer(model, messages)

    fake_api.answer = answer
    pipeline = run_pipeline()

    outputs_dir = project_dir / "data" / "outputs" / "tactical_extraction"
    assert not (outputs_dir / "llama3.2" / "GroupA" / "chat_2.json").exists()
    assert (outputs_dir / "llama3.2" / "GroupA" / "chat_1.json").exists()
    assert list(pipeline.stats.chat_warnings) == ["chat_2"]
    assert pipeline.stats.model_stats["llama3.2"]["invalid"] == 1

    # The other two models are enough for the consensus
    consensus_dir = project_dir / "data" / "consensus" / "tactical_extraction"
    assert read_json(consensus_dir / "GroupA" / "chat_2.json") == TACTICAL

    fake_api.answer = models.answer
    fake_api.requests.clear()
    run_pipeline()
    assert [request["model"] for request in fake_api.requests] == ["llama3.2"]
    assert (outputs_dir / "llama3.2" / "GroupA" / "chat_2.json").exists()


def test_long_chats_are_split(project_dir, run_pipeline, models, fake_api, edit_config):
    """Test that chunks are concatenated for speech acts and merged by a model otherwise."""
    with edit_config() as config:
        # The prompts alone are longer, so every message becomes a chunk
        config["processing"]["chunk_max_chars"] = 1000
    pipeline = run_pipeline()

    outputs_dir = project_dir / "data" / "outputs"
    speech_acts = read_json(
        outputs_dir / "speech_act_analysis" / "granite3.3" / "GroupB" / "chat_3.json"
    )
    assert [message["party"] for message in speech_acts] == ["Victim", "GroupB"] * 2

    for task in ["psychological_profiling", "tactical_extraction"]:
        answer = read_json(outputs_dir / task / "granite3.3" / "GroupB" / "chat_3.json")
        assert answer == {"merged": True}

    synthesis_requests = [
        request for request in fake_api.requests if models.task_of(request["messages"]) is None
    ]
    assert len(synthesis_requests) == 2 * len(MODELS) * len(CHATS)
    assert {request["model"] for request in synthesis_requests} == {"merger"}
    assert pipeline.stats.chunked_chats == len(TASK_FILES) * len(MODELS) * len(CHATS)


def test_few_shot_examples(project_dir, run_pipeline, models, fake_api):
    """Test that a chat with more than 30 messages gets only the first example."""
    few_shot_dir = project_dir / "config" / "few_shot_examples"
    num_examples = len(read_json(few_shot_dir / "tactical_extraction.json")["examples"])

    dataset = {"Group": {
        f"chat_{count}": {"dialogue": [{"party": "Victim", "content": "Hi"}] * count}
        for count in (30, 31)
    }}
    (project_dir / "data" / "raw" / "messages.json").write_text(
        json.dumps(dataset), encoding="utf-8"
    )

    run_pipeline()

    roles = {
        len(models.chat_of(request["messages"])): [m["role"] for m in request["messages"]]
        for request in fake_api.requests
        if models.task_of(request["messages"]) == "tactical_extraction"
    }
    assert roles == {
        30: ["system"] + ["user", "assistant"] * num_examples + ["user"],
        31: ["system", "user", "assistant", "user"]
    }


def test_task_without_examples(project_dir, run_pipeline, models, fake_api):
    """Test that the few-shot examples are optional."""
    (project_dir / "config" / "few_shot_examples" / "tactical_extraction.json").unlink()
    run_pipeline(max_chats=1)
    roles = [
        [m["role"] for m in request["messages"]]
        for request in fake_api.requests
        if models.task_of(request["messages"]) == "tactical_extraction"
    ]
    assert roles == [["system", "user"]] * len(MODELS)


def test_missing_prompt(project_dir, run_pipeline, fake_api):
    (project_dir / "config" / TASK_FILES["tactical_extraction"]).unlink()
    with pytest.raises(FileNotFoundError):
        run_pipeline()
    assert fake_api.requests == []


def test_empty_dataset(project_dir, run_pipeline):
    (project_dir / "data" / "raw" / "messages.json").unlink()
    with pytest.raises(ValueError, match="Dataset is empty"):
        run_pipeline()


def test_max_chats(run_pipeline, fake_api):
    pipeline = run_pipeline(max_chats=1)
    assert pipeline.stats.total_chats == 1
    assert len(fake_api.requests) == len(TASK_FILES) * len(MODELS)


def test_more_workers_than_models(project_dir, run_pipeline, edit_config):
    """Test that the workers are divided among the models and that every chat is saved."""
    with edit_config() as config:
        config["processing"]["max_workers"] = 7
    pipeline = run_pipeline()

    assert pipeline.workers_per_model == {"granite3.3": 3, "llama3.2": 2, "phi4-mini": 2}
    outputs = list((project_dir / "data" / "outputs").rglob("*.json"))
    assert len(outputs) == len(TASK_FILES) * len(MODELS) * len(CHATS)


def test_single_model(project_dir, run_pipeline, edit_config):
    """Test that there is no vote with a single model."""
    with edit_config() as config:
        config["ensemble_models"] = ["phi4-mini"]
    run_pipeline()

    assert len(list((project_dir / "data" / "outputs").rglob("*.json"))) == 9
    assert not (project_dir / "data" / "consensus").exists()


class TestSamplingOptions:
    """Test --use-sampling, --use-existing-sample and --new-sample"""

    @pytest.fixture(autouse=True)
    def long_chats(self, project_dir):
        """Dataset with 50 chats of 45 messages, 40 of which are sampled."""
        dialogue = [{"party": "Victim", "content": "Hi"}] * 45
        dataset = {"Group": {f"chat_{i}": {"dialogue": dialogue} for i in range(50)}}
        (project_dir / "data" / "raw" / "messages.json").write_text(
            json.dumps(dataset), encoding="utf-8"
        )

    @pytest.fixture
    def sampled_chats(self, project_dir, models):
        """Function that applies the options and returns the chats that would be processed."""
        def sample(**options):
            args = Namespace(**{
                "use_sampling": True, "use_existing_sample": False, "new_sample": False,
                "sample_seed": 42, **options
            })
            pipeline = RansomwarePipeline(args, base_dir=project_dir)
            pipeline.load_resources()
            return set(pipeline.full_dataset["Group"])
        return sample

    def test_no_sampling(self, sampled_chats):
        assert len(sampled_chats(use_sampling=False)) == 50

    def test_new_sample_is_saved(self, project_dir, sampled_chats):
        chats = sampled_chats()
        manifest = read_json(project_dir / "data" / "sample_manifest.json")
        assert len(chats) == 40
        assert {chat["chat_id"] for chat in manifest["chats"]} == chats

    def test_existing_sample(self, sampled_chats):
        """Test that the saved sample is reused, unless a new one is requested"""
        chats = sampled_chats(sample_seed=1)
        assert sampled_chats(sample_seed=2, use_existing_sample=True) == chats
        assert sampled_chats(sample_seed=2, use_existing_sample=True, new_sample=True) != chats

    def test_existing_sample_not_found(self, sampled_chats):
        """Test that a sample is drawn when there is no saved one"""
        assert len(sampled_chats(use_existing_sample=True)) == 40


def test_datasets_and_charts(project_dir, run_pipeline, monkeypatch):
    """Test that the aggregator and the visualizer read what the pipeline writes."""
    run_pipeline()

    monkeypatch.setattr(
        aggregator, "__file__", str(project_dir / "src" / "analysis" / "aggregator.py")
    )
    aggregator.main()

    with plt.rc_context():
        visualizer = DataVisualizer(project_dir)
        plt.rcParams['figure.dpi'] = 30
        visualizer.generate_all_plots()

    assert len(visualizer.df_neg) == 3
    assert list(visualizer.df_neg["attacker_strategy"]) == ["Competing"] * 3
    assert list(visualizer.df_neg["victim_strategy"]) == ["Defiance"] * 3
    assert len(visualizer.df_speech) == 9
    # The strategy matrix needs at least two different victim strategies
    assert len(visualizer.saved_plots) == 11
