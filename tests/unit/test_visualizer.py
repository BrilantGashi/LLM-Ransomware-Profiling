"""
Unit tests for the charts.

Run: pytest tests/unit/test_visualizer.py -v
"""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from generative_ai_project.src.analysis.visualizer import DataVisualizer


ALL_PLOTS = [
    "01_temporal_speech_acts.png",
    "02_temporal_argumentative.png",
    "03_group_speech_acts_heatmap.png",
    "04_group_argumentative_heatmap.png",
    "05_negotiation_gap_dumbbell.png",
    "06_discount_distribution.png",
    "07_psychology_discount_matrix.png",
    "08_tactic_effectiveness_boxplot.png",
    "09_speech_act_by_party.png",
    "10_message_length_evolution.png",
    "11_negotiation_outcomes_pie.png",
    "12_dataset_overview_bars.png"
]


@pytest.fixture
def processed_dir(tmp_path):
    """Folder with small datasets in the format written by aggregator.py."""
    folder = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)

    chats = [f"chat_{i}" for i in range(6)]
    pd.DataFrame({
        "chat_id": chats,
        "group": ["Akira", "Conti"] * 3,
        "initial_demand": [100000, 200000, 300000, 50000, 80000, 90000],
        "final_price": [50000, 150000, 100000, 50000, 20000, 60000],
        "discount_pct": [50, 25, 66.7, 0, 75, 33.3],
        "outcome": ["Paid", "Unknown"] * 3,
        "attacker_strategy": ["Competing", "Compromising"] * 3,
        "victim_strategy": ["Defiance", "Defiance", "Panic", "Panic", "Defiance", "Panic"]
    }).to_csv(folder / "dataset_negotiations.csv", index=False)

    pd.DataFrame([
        {
            "chat_id": chat_id, "group": "Akira", "progress_bin": progress_bin,
            "party": "Victim" if progress_bin % 2 else "Akira",
            "primary_act": "DIRECTIVE" if progress_bin % 3 else "COMMISSIVE",
            "argumentative_func": "GROUNDS_FACTS", "text_length": 0
        }
        for chat_id in chats for progress_bin in range(1, 21)
    ]).to_csv(folder / "dataset_speech_acts.csv", index=False)

    frequencies = pd.DataFrame({"COMMISSIVE": range(1, 21), "DIRECTIVE": range(20, 0, -1)})
    frequencies.index = pd.RangeIndex(1, 21, name="progress_bin")
    frequencies.to_csv(folder / "temporal_speech_acts.csv")
    frequencies.to_csv(folder / "temporal_argumentative.csv")

    shares = pd.DataFrame({"COMMISSIVE": [0.4, 0.5], "DIRECTIVE": [0.6, 0.5]},
                          index=pd.Index(["Akira", "Conti"], name="group"))
    shares.to_csv(folder / "group_speech_acts.csv")
    shares.to_csv(folder / "group_argumentative.csv")

    return folder


@pytest.fixture
def make_visualizer(tmp_path):
    """Function that creates a DataVisualizer which draws at a low resolution, to save time."""
    with plt.rc_context():
        def make():
            visualizer = DataVisualizer(tmp_path)
            plt.rcParams['figure.dpi'] = 30
            return visualizer
        yield make
    plt.close('all')


def test_all_charts(processed_dir, make_visualizer):
    visualizer = make_visualizer()
    visualizer.generate_all_plots()

    assert visualizer.saved_plots == ALL_PLOTS
    assert sorted(path.name for path in visualizer.plots_dir.iterdir()) == ALL_PLOTS
    assert plt.get_fignums() == []


def test_charts_are_reproducible(processed_dir, make_visualizer):
    """Test that the dots of chart 08 are always in the same place."""
    visualizer = make_visualizer()
    plot_path = visualizer.plots_dir / "08_tactic_effectiveness_boxplot.png"

    visualizer.plot_tactic_effectiveness_boxplot()
    first = plot_path.read_bytes()
    visualizer.plot_tactic_effectiveness_boxplot()

    assert plot_path.read_bytes() == first


def test_charts_without_data_are_skipped(processed_dir, make_visualizer):
    """Test with the speech acts only, as when the other tasks were not run."""
    (processed_dir / "dataset_negotiations.csv").unlink()
    visualizer = make_visualizer()
    visualizer.generate_all_plots()

    assert visualizer.saved_plots == [
        name for name in ALL_PLOTS if name[:2] in {"01", "02", "03", "04", "09", "10", "12"}
    ]


def test_no_data(make_visualizer):
    visualizer = make_visualizer()
    visualizer.generate_all_plots()
    assert visualizer.saved_plots == []
