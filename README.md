# LLM-based ransomware negotiation profiling

This repository contains the code of a thesis at the University of Brescia. It uses Large Language Models (LLMs) to analyze the chats between ransomware groups and their victims, and turns them into structured data for forensic analysis.

Several models read each chat independently. They label the speech act of every message, describe how the attacker and the victim behave, and extract facts such as the ransom demand, the final price and the amount of stolen data. The answers are merged, by majority vote or by another model, and then collected into CSV datasets and charts.

## Research objectives

1. Turn unstructured negotiation logs into structured datasets on the behavior of the two parties.
2. Classify the intent of each message in a cyber-extortion, based on Speech Act Theory.
3. Mitigate the inconsistencies of single LLMs with an ensemble whose answers are merged into one.
4. Extract the correlations between language, psychological traits and negotiation tactics.

## How it works

```mermaid
flowchart TD
    raw["data/raw"] -->|run_pipeline.py| outputs["data/outputs<br>one answer per model"]
    outputs -->|majority vote| consensus["data/consensus"]
    outputs -->|run_agentic_consensus.py| agentic["data/consensus_agentic"]
    consensus -->|aggregator.py| processed["data/processed<br>CSV datasets"]
    processed -->|visualizer.py| plots["data/plots<br>charts"]
```

### Dataset

The chats come from [Ransomchats](https://github.com/Casualtek/Ransomchats), a public collection of real negotiations. `data/raw` has the version of 8 February 2026: 234 chats with 24 ransomware groups, for a total of 11,106 messages.

### Analysis

`run_pipeline.py` sends every chat to every model of the ensemble, once for each task:

| Task | Answer of the model |
|---|---|
| `speech_act_analysis` | For each message: speech act, argumentative function, phase of the negotiation |
| `psychological_profiling` | For each chat: tone, competence, strategy and influence tactics of the attacker, emotions and tactic of the victim, balance of power |
| `tactical_extraction` | For each chat: size of the victim, type of attack, stolen data, ransom demand, final price, discount, outcome |

The ensemble is granite3.3, llama3.2 and phi4-mini, and can be changed in `config/model_config.yaml`. The models run on the GPUStack server of the University of Brescia, which has an OpenAI-compatible API. The prompts are in `config/prompt_*.yaml` and the few-shot examples in `config/few_shot_examples/`.

A chat is split into chunks when its prompt, instructions included, is longer than 5,000 characters. For the speech acts the answers of the chunks are concatenated. For the other two tasks phi4-mini merges them.

### Consensus

At the end of a run the pipeline takes a majority vote, message by message for the speech acts and field by field for the other two tasks. A tie goes to the first value in alphabetical order. Each message also gets a `consensus_score` between 0 and 1, which is higher when more models agree on its labels.

`run_agentic_consensus.py` merges the answers in another way. It sends them to one more model, the adjudicator, which returns a single JSON. It also works when some of the models have no answer for a chat, and it saves the names of the models it used together with the result.

The datasets and the charts are based on the majority vote.

### Datasets and charts

`src/analysis/aggregator.py` writes these files to `data/processed`:

| File | Content |
|---|---|
| `dataset_negotiations.csv` | One row per chat: demand, final price, discount, outcome, profiles of attacker and victim |
| `dataset_speech_acts.csv` | One row per message: position in the chat, party, speech act, argumentative function, consensus score |
| `temporal_speech_acts.csv`, `temporal_argumentative.csv` | Number of messages of each type in 20 steps, from the start to the end of the chats |
| `group_speech_acts.csv`, `group_argumentative.csv` | Share of each type of message for each ransomware group |
| `AGGREGATION_METADATA.json` | Source folders, statistics and software versions |

`src/analysis/visualizer.py` reads them and saves up to 12 charts in `data/plots`.

## Installation

You need Python 3.9 or later. To run the models you also need a key for the UniBS GPUStack API, or access to another server with an OpenAI-compatible API.

```bash
git clone https://github.com/BrilantGashi/LLM-Ransomware-Profiling.git
cd LLM-Ransomware-Profiling/generative_ai_project
pip install -r requirements.txt
cp .env.example .env
```

On the Windows command prompt, use `copy` in place of `cp`.

Open `.env` and insert your key in `GPUSTACK_API_KEY`. If you use another server, change `GPUSTACK_BASE_URL` as well, and the names of the models in `config/model_config.yaml`. To check the connection, run:

```bash
python src/llm/unibs_client.py
```

## Usage

Run the scripts from the `generative_ai_project` folder:

```bash
python run_pipeline.py                 # Analysis and majority vote
python run_agentic_consensus.py        # Optional: merge with the adjudicator
python src/analysis/aggregator.py      # CSV datasets
python src/analysis/visualizer.py      # Charts
```

The last two scripts do not need an API key. The repository already has the speech act consensus of 19 chats, which is enough to draw seven of the charts.

`run_pipeline.py` has these options:

| Option | Effect |
|---|---|
| `--max-chats N` | Process only the first N chats |
| `--use-sampling` | Process a random sample of 40 chats, taken from the 65 that have between 31 and 60 messages. The sample is saved in `data/sample_manifest.json` |
| `--use-existing-sample` | With `--use-sampling`: use the saved sample |
| `--new-sample` | With `--use-sampling`: draw a new sample even if `--use-existing-sample` is given |
| `--sample-seed N` | Random seed of the sample (default: 42) |

A chat that already has a file in `data/outputs` is skipped, so an interrupted run can be started again. To repeat the analysis of a chat, delete its files first.

`run_agentic_consensus.py` works on all the tasks, or on the one given with `--task`. The adjudicator is phi4, or the model given with `--model`. It merges the answers of the models in the `SOURCE_MODELS` list of the script, which are qwen3, phi4-mini and llama3.2. Change the list to match your ensemble.

There are two more scripts:

```bash
python src/analysis/consensus.py       # Majority vote on the answers already in data/outputs
python update_database.py              # Download of the latest version of Ransomchats
```

`consensus.py` replaces the files in `data/consensus` for the chats it processes. `update_database.py` moves the previous version of the dataset to `data/raw/archive`.

The notebook `notebooks/model_experimentation.ipynb` explores the dataset. It needs Jupyter, which is not in `requirements.txt`.

## Project structure

```text
├── generative_ai_project/
│   ├── run_pipeline.py             # Analysis of the chats and majority vote
│   ├── run_agentic_consensus.py    # Merge with the adjudicator
│   ├── update_database.py          # Download of the dataset
│   ├── requirements.txt
│   ├── .env.example                # Template for the API key
│   │
│   ├── config/
│   │   ├── model_config.yaml       # Models, parameters and paths
│   │   ├── prompt_*.yaml           # Prompt of each task
│   │   ├── few_shot_examples/      # Examples for each task
│   │   ├── synthesis_prompts.yaml  # Prompts that merge the chunks of a chat
│   │   ├── agentic_consensus_prompts.yaml  # Prompts for the adjudicator
│   │   └── logging_config.yaml     # Optional logging setup
│   │
│   ├── src/
│   │   ├── pipeline/               # Chunking, requests, JSON cleaning, statistics of a run
│   │   ├── analysis/               # Consensus, chunk synthesis, datasets, charts
│   │   ├── llm/                    # Clients for the chat and embedding models
│   │   ├── handlers/               # Retries for calls that fail
│   │   └── utils/                  # Dataset loading, sampling, connection check
│   │
│   ├── data/
│   │   ├── raw/                    # Ransomchats dataset
│   │   ├── outputs/                # Answers of each model
│   │   ├── consensus/              # Majority vote
│   │   ├── sample_manifest.json    # Sample of 40 chats
│   │   └── performance_report.json # Times of the last run
│   │
│   └── notebooks/
│
├── tests/
│   ├── unit/                       # One file per module
│   ├── integration/                # Whole pipeline and scripts, with fake models
│   └── data/                       # Small dataset with made-up chats
│
├── pytest.ini
└── LICENSE
```

The scripts create the other folders of `data/` when they need them. The logs are in `logs/`.

## Tests

Run this command from the main folder of the repository:

```bash
python -m pytest
```

The tests need no API key and no internet connection.

## Data and license

The code is under the MIT License (see [LICENSE](LICENSE)).

The dataset is the work of Valéry Marchive and is also under the MIT License. Its chats are anonymized unless the victim was already named by the attackers or in the media. This project uses the texts as they are.

## Author

Brilant Gashi, Department of Information Engineering, University of Brescia, 2024-2025

Supervisors: Prof. Federico Cerutti, Prof. Pietro Baroni
