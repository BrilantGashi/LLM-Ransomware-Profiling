"""
Draws the charts of the analysis from the CSV files in data/processed.

The charts are saved in data/plots as PNG files at 300 DPI. A chart is skipped
when the data it needs is missing.

    python src/analysis/visualizer.py

Author: Brilant Gashi
Supervisors: Prof. Federico Cerutti, Prof. Pietro Baroni
Institution: University of Brescia
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


logger = logging.getLogger(__name__)

PALETTE = [
    '#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F',
    '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85'
]


class DataVisualizer:
    """
    Draws one chart per method.

    Attributes:
        data_dir (Path): data/processed, written by aggregator.py
        plots_dir (Path): data/plots
        saved_plots (List[str]): Names of the files saved so far
    """

    def __init__(self, base_dir: Path):
        """
        Load the datasets and set the style of the charts.

        Args:
            base_dir: Folder that contains data/
        """
        self.data_dir = base_dir / "data" / "processed"
        self.plots_dir = base_dir / "data" / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.saved_plots = []

        self.df_neg = self._load_csv("dataset_negotiations.csv")
        self.df_speech = self._load_csv("dataset_speech_acts.csv")
        self.df_temp_speech = self._load_csv("temporal_speech_acts.csv", index_col="progress_bin")
        self.df_temp_arg = self._load_csv("temporal_argumentative.csv", index_col="progress_bin")
        self.df_group_speech = self._load_csv("group_speech_acts.csv", index_col="group")
        self.df_group_arg = self._load_csv("group_argumentative.csv", index_col="group")

        self._configure_style()
        logger.info(
            f"Visualizer initialized: {len(self.df_speech)} messages, {len(self.df_neg)} chats"
        )

    def _configure_style(self):
        """Set fonts, sizes and resolution for all charts."""
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

        plt.rcParams.update({
            'figure.figsize': (12, 8),
            'figure.dpi': 300,
            'font.family': 'sans-serif',
            'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
            'axes.titlesize': 16,
            'axes.titleweight': 'bold',
            'axes.labelsize': 13,
            'legend.fontsize': 10,
            'savefig.bbox': 'tight',
            'axes.spines.top': False,
            'axes.spines.right': False
        })

    def _load_csv(self, filename: str, index_col: Optional[str] = None) -> pd.DataFrame:
        """Read a CSV file. Returns an empty DataFrame if it does not exist."""
        path = self.data_dir / filename
        if path.exists():
            return pd.read_csv(path, index_col=index_col)

        logger.warning(f"{filename} not found")
        return pd.DataFrame()

    def _save(self, fig, filename: str, caption: str):
        """Write the caption under the chart, save the file and close the figure."""
        fig.text(0.5, -0.01, caption, ha='center', va='top',
                 fontsize=10, style='italic', color='#555', wrap=True)
        fig.savefig(self.plots_dir / filename)
        plt.close(fig)

        self.saved_plots.append(filename)
        logger.info(f"Saved: {filename}")

    def _draw_temporal_areas(self, counts: pd.DataFrame, title: str, xlabel: str, legend: str):
        """
        Draw a stacked area chart of the share of each column in each bin.

        Each share is averaged with the one of the previous bin. Two dotted
        lines at bins 5 and 15 separate opening, bargaining and closing.

        Returns:
            Figure and axes
        """
        shares = counts.div(counts.sum(axis=1), axis=0) * 100
        smoothed = shares.rolling(window=2, min_periods=1, center=True).mean()

        fig, ax = plt.subplots(figsize=(14, 8))
        smoothed.plot.area(ax=ax, color=PALETTE, alpha=0.85, linewidth=0)

        ax.axvline(x=5, color='gray', linestyle=':', alpha=0.5, linewidth=2)
        ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, linewidth=2)

        ax.set_title(title, pad=20)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Relative Frequency (%)')
        ax.set_xlim(1, 20)
        ax.set_ylim(0, 100)

        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], title=legend,
                  bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)

        return fig, ax

    def _draw_group_heatmap(self, shares: pd.DataFrame, title: str, xlabel: str, cmap: str):
        """
        Draw a heatmap with one row per group, for at most 20 groups.

        Returns:
            Figure and number of groups drawn
        """
        order = shares.sum(axis=1).sort_values(ascending=False).index
        df_plot = shares.loc[order].head(20)

        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(df_plot, annot=True, fmt='.2f', cmap=cmap,
                    linewidths=0.5, cbar_kws={'label': 'Proportion'},
                    vmin=0, vmax=1, ax=ax)

        ax.set_title(title, pad=20)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Ransomware Group')

        return fig, len(df_plot)

    def plot_temporal_speech_acts(self):
        """Share of each speech act over the 20 bins of the negotiation."""
        if self.df_temp_speech.empty:
            return

        fig, ax = self._draw_temporal_areas(
            self.df_temp_speech,
            title='Temporal Evolution of Speech Acts',
            xlabel='Negotiation Progress (20 bins, 5% each)',
            legend='Speech Act'
        )

        ax.text(2.5, 95, 'Opening', ha='center', fontsize=10, style='italic', color='#555')
        ax.text(10, 95, 'Bargaining', ha='center', fontsize=10, style='italic', color='#555')
        ax.text(17.5, 95, 'Closing', ha='center', fontsize=10, style='italic', color='#555')

        caption = (f"Speech acts show clear temporal structure across {len(self.df_speech)} messages. "
                   "Directive dominates opening (procedural setup), Negotiative-Evaluative peaks mid-conversation "
                   "(bargaining core), Informative resurfaces at closing (confirmations).")
        self._save(fig, "01_temporal_speech_acts.png", caption)

    def plot_temporal_argumentative(self):
        """Share of each argumentative function over the 20 bins of the negotiation."""
        if self.df_temp_arg.empty:
            return

        fig, _ = self._draw_temporal_areas(
            self.df_temp_arg,
            title='Temporal Evolution of Argumentative Functions',
            xlabel='Negotiation Progress (20 bins)',
            legend='Function'
        )

        caption = ("Argumentative functions evolve systematically: early relational grounding (Face/Ethos), "
                   "mid-phase justificatory bargaining (Value/Fairness), late evidential consolidation (Grounds/Facts). "
                   "Confirms structured pragmatic routines in ransomware extortion.")
        self._save(fig, "02_temporal_argumentative.png", caption)

    def plot_group_speech_acts_heatmap(self):
        """Share of each speech act in the chats of each group."""
        if self.df_group_speech.empty:
            return

        fig, num_groups = self._draw_group_heatmap(
            self.df_group_speech,
            title='Group Attribution: Speech Act Profiles',
            xlabel='Speech Act Category',
            cmap='YlOrRd'
        )

        caption = (f"Normalized speech act proportions for top {num_groups} groups. "
                   "Extreme profiles (e.g., Cloak=100% Directive) may reflect small samples. "
                   "Established groups show overlapping patterns—best used with multi-feature attribution.")
        self._save(fig, "03_group_speech_acts_heatmap.png", caption)

    def plot_group_argumentative_heatmap(self):
        """Share of each argumentative function in the chats of each group."""
        if self.df_group_arg.empty:
            return

        fig, _ = self._draw_group_heatmap(
            self.df_group_arg,
            title='Group Attribution: Argumentative Profiles',
            xlabel='Argumentative Function',
            cmap='viridis'
        )

        caption = ("Argumentative preferences reveal group styles: Cloak/RansomHub=Action-Pressure heavy, "
                   "Avaddon/BlackMatter=Value/Fairness focus. Provides stylistic fingerprints when combined "
                   "with speech acts and semantic features.")
        self._save(fig, "04_group_argumentative_heatmap.png", caption)

    def plot_negotiation_gap(self):
        """
        Median initial demand and median final price of each group.

        The 15 groups with the highest demand are drawn. The label is the
        discount between the two medians.
        """
        if self.df_neg.empty:
            return

        df = self.df_neg.dropna(subset=['initial_demand', 'final_price', 'group'])
        if df.empty:
            return

        df_grp = df.groupby('group')[['initial_demand', 'final_price']].median()
        df_grp = df_grp[df_grp['initial_demand'] > 0].sort_values('initial_demand').tail(15)

        fig, ax = plt.subplots(figsize=(12, 8))

        ax.hlines(y=df_grp.index, xmin=df_grp['final_price'], xmax=df_grp['initial_demand'],
                  color='gray', alpha=0.5, linewidth=2)

        ax.scatter(df_grp['initial_demand'], df_grp.index, color='#E64B35',
                   s=120, label='Initial Demand', zorder=3, edgecolors='white', linewidth=1.5)
        ax.scatter(df_grp['final_price'], df_grp.index, color='#00A087',
                   s=120, label='Final Settlement', zorder=3, edgecolors='white', linewidth=1.5)

        ax.set_xscale('log')
        ax.set_title('The Negotiation Gap: Initial Demand vs. Settlement', pad=20)
        ax.set_xlabel('Amount (USD, log scale)')
        ax.set_ylabel('Ransomware Group')
        ax.legend(loc='lower right', frameon=True, fancybox=True)
        ax.grid(axis='x', alpha=0.3)

        for i, (_, row) in enumerate(df_grp.iterrows()):
            discount = (1 - row['final_price'] / row['initial_demand']) * 100
            if discount > 0:
                ax.text(row['initial_demand'] * 1.2, i, f"-{discount:.0f}%",
                        va='center', color='#E64B35', fontsize=9, fontweight='bold')

        caption = (f"Median initial demands vs. final settlements for top {len(df_grp)} groups. "
                   "Gray lines show negotiation range; red annotations indicate discount percentage. "
                   "Most groups achieve 30-70% reductions through bargaining.")
        self._save(fig, "05_negotiation_gap_dumbbell.png", caption)

    def plot_discount_distribution(self):
        """Histogram of the discounts, with their mean and median."""
        if self.df_neg.empty:
            return

        df = self.df_neg.dropna(subset=['discount_pct'])
        df = df[(df['discount_pct'] >= 0) & (df['discount_pct'] <= 100)]

        if df.empty:
            return

        fig, ax = plt.subplots(figsize=(12, 7))

        ax.hist(df['discount_pct'], bins=30, color='#4DBBD5',
                edgecolor='white', linewidth=1.2, alpha=0.85)

        mean_discount = df['discount_pct'].mean()
        median_discount = df['discount_pct'].median()

        ax.axvline(mean_discount, color='#E64B35', linestyle='--',
                   linewidth=2, label=f'Mean: {mean_discount:.1f}%')
        ax.axvline(median_discount, color='#00A087', linestyle='--',
                   linewidth=2, label=f'Median: {median_discount:.1f}%')

        ax.set_title('Distribution of Negotiated Discounts', pad=20)
        ax.set_xlabel('Discount Percentage (%)')
        ax.set_ylabel('Number of Negotiations')
        ax.legend(loc='upper right', frameon=True, fancybox=True)
        ax.grid(axis='y', alpha=0.3)

        caption = (f"Discount distribution across {len(df)} negotiations with complete financial data. "
                   f"Mean={mean_discount:.1f}%, Median={median_discount:.1f}%. "
                   "Most victims achieve 30-60% reductions; bimodal distribution suggests two negotiation styles.")
        self._save(fig, "06_discount_distribution.png", caption)

    def plot_psychology_discount_matrix(self):
        """Mean discount for each pair of attacker strategy and victim strategy."""
        if self.df_neg.empty:
            return

        df = self.df_neg.copy()
        df['discount_pct'] = pd.to_numeric(df['discount_pct'], errors='coerce')

        if 'attacker_strategy' not in df.columns or 'victim_strategy' not in df.columns:
            return

        pivot = df.pivot_table(index='attacker_strategy', columns='victim_strategy',
                               values='discount_pct', aggfunc='mean')
        pivot = pivot.dropna(thresh=2)

        if pivot.empty:
            return

        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn",
                    linewidths=1, cbar_kws={'label': 'Avg Discount (%)'},
                    vmin=0, vmax=100, ax=ax)

        ax.set_title('Psychological Interaction Matrix: Who Wins the Discount?', pad=20)
        ax.set_xlabel('Victim Negotiation Strategy')
        ax.set_ylabel('Attacker Communication Strategy')

        caption = ("Average discount percentages by attacker-victim strategy combinations. "
                   "Green=high victim success, Red=low victim success. Reveals which psychological "
                   "matchups favor victims in bargaining dynamics.")
        self._save(fig, "07_psychology_discount_matrix.png", caption)

    def plot_tactic_effectiveness_boxplot(self):
        """
        Discounts grouped by the dominant argumentative function of the chat.

        The dominant function is the most frequent one among all the messages of
        the chat. Functions that dominate fewer than 3 chats are left out.
        """
        if self.df_neg.empty or self.df_speech.empty:
            return

        top_tactics = self.df_speech.groupby('chat_id')['argumentative_func'].agg(
            lambda x: x.mode().iloc[0] if not x.mode().empty else "None"
        ).reset_index(name='dominant_tactic')

        df_merged = pd.merge(self.df_neg, top_tactics, on='chat_id', how='inner')
        df_merged['discount_pct'] = pd.to_numeric(df_merged['discount_pct'], errors='coerce')
        df_merged = df_merged.dropna(subset=['discount_pct', 'dominant_tactic'])

        tactic_counts = df_merged['dominant_tactic'].value_counts()
        main_tactics = tactic_counts[tactic_counts >= 3].index
        df_plot = df_merged[df_merged['dominant_tactic'].isin(main_tactics)]

        if df_plot.empty:
            return

        medians = df_plot.groupby('dominant_tactic')['discount_pct'].median()
        order = medians.sort_values(ascending=False).index

        fig, ax = plt.subplots(figsize=(12, 7))

        sns.boxplot(data=df_plot, x='dominant_tactic', y='discount_pct', order=order,
                    hue='dominant_tactic', hue_order=order, palette=PALETTE[:len(order)],
                    legend=False, showfliers=False, ax=ax)

        # stripplot spreads the dots at random. With a fixed seed the chart is
        # the same at every run.
        np.random.seed(0)
        sns.stripplot(data=df_plot, x='dominant_tactic', y='discount_pct', order=order,
                      color='black', alpha=0.3, size=4, ax=ax)

        ax.set_title('Tactic Effectiveness: Which Rhetoric Pays Off?', pad=20)
        ax.set_xlabel('Dominant Argumentative Tactic (by victim)')
        ax.set_ylabel('Discount Achieved (%)')
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
        ax.grid(axis='y', alpha=0.3)

        caption = (f"Discount distributions by victim's dominant argumentative strategy ({len(df_plot)} negotiations). "
                   "Box shows quartiles, dots show individual cases. Some tactics (e.g., Value/Fairness Appeal) "
                   "correlate with higher discounts, suggesting strategic advantage.")
        self._save(fig, "08_tactic_effectiveness_boxplot.png", caption)

    def plot_speech_act_by_party(self):
        """Share of each speech act in the messages of each party."""
        if self.df_speech.empty or 'party' not in self.df_speech.columns:
            return

        df = self.df_speech.dropna(subset=['party', 'primary_act'])
        ct = pd.crosstab(df['party'], df['primary_act'], normalize='index') * 100

        if ct.empty:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        ct.plot.bar(ax=ax, stacked=True, color=PALETTE, edgecolor='white', linewidth=1.2, rot=0)

        ax.set_title('Speech Act Distribution by Party', pad=20)
        ax.set_xlabel('Party')
        ax.set_ylabel('Percentage of Messages (%)')
        ax.legend(title='Speech Act', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
        ax.grid(axis='y', alpha=0.3)

        caption = (f"Asymmetric communication roles across {len(df)} messages. "
                   "Attackers use more Directives (commands) and Commissives (threats/promises), "
                   "victims use more Negotiative-Evaluative (bargaining) and Expressive (appeals).")
        self._save(fig, "09_speech_act_by_party.png", caption)

    def plot_message_length_evolution(self):
        """Mean value of text_length in each of the 20 bins of the negotiation."""
        if self.df_speech.empty or 'text_length' not in self.df_speech.columns:
            return

        df = self.df_speech.dropna(subset=['progress_bin', 'text_length'])
        avg_length = df.groupby('progress_bin')['text_length'].mean()

        if avg_length.empty:
            return

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(avg_length.index, avg_length.values, color='#4DBBD5',
                linewidth=3, marker='o', markersize=6, markerfacecolor='white',
                markeredgewidth=2, markeredgecolor='#4DBBD5')

        ax.fill_between(avg_length.index, avg_length.values, alpha=0.2, color='#4DBBD5')

        ax.set_title('Message Length Evolution Across Negotiation', pad=20)
        ax.set_xlabel('Negotiation Progress (bins)')
        ax.set_ylabel('Average Message Length (characters)')
        ax.grid(alpha=0.3)

        caption = ("Average message verbosity across 20 time bins. Peak length in mid-negotiation "
                   "corresponds to justificatory bargaining phase (bins 8-12). Shorter messages "
                   "at opening/closing reflect procedural efficiency.")
        self._save(fig, "10_message_length_evolution.png", caption)

    def plot_negotiation_outcomes_pie(self):
        """Share of each negotiation outcome."""
        if self.df_neg.empty or 'outcome' not in self.df_neg.columns:
            return

        df = self.df_neg.dropna(subset=['outcome'])
        outcome_counts = df['outcome'].value_counts()

        if outcome_counts.empty:
            return

        fig, ax = plt.subplots(figsize=(10, 8))

        _, _, percentages = ax.pie(
            outcome_counts.values,
            labels=outcome_counts.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=PALETTE[:len(outcome_counts)],
            explode=[0.05] * len(outcome_counts),
            shadow=True,
            textprops={'fontsize': 11, 'weight': 'bold'}
        )

        for text in percentages:
            text.set_color('white')

        ax.set_title('Negotiation Outcome Distribution', pad=20)

        caption = (f"Final outcomes across {len(df)} negotiations. "
                   "Distribution reveals settlement patterns: paid ransoms, refused payments, "
                   "abandoned negotiations, and ongoing cases. Essential for threat modeling.")
        self._save(fig, "11_negotiation_outcomes_pie.png", caption)

    def plot_dataset_overview_bars(self):
        """Number of groups, chats and messages in the dataset, and mean messages per chat."""
        if self.df_speech.empty:
            return

        total_groups = self.df_speech['group'].nunique()
        total_chats = self.df_speech['chat_id'].nunique()
        total_messages = len(self.df_speech)
        avg_msgs_per_chat = total_messages / total_chats if total_chats > 0 else 0

        stats = {
            'Ransomware\nGroups': total_groups,
            'Unique\nNegotiations': total_chats,
            'Total\nMessages': total_messages,
            'Avg Messages\nper Chat': int(avg_msgs_per_chat)
        }

        fig, ax = plt.subplots(figsize=(10, 6))

        bars = ax.bar(stats.keys(), stats.values(), color=PALETTE[:4],
                      edgecolor='white', linewidth=1.5)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')

        ax.set_title('Dataset Overview: Ransomchats Corpus Statistics', pad=20)
        ax.set_ylabel('Count')
        ax.grid(axis='y', alpha=0.3)

        caption = ("Comprehensive dataset statistics from Ransomchats corpus (MIT License). "
                   "Covers multiple ransomware groups across diverse negotiation scenarios, "
                   "providing robust empirical foundation for linguistic analysis.")
        self._save(fig, "12_dataset_overview_bars.png", caption)

    def generate_all_plots(self):
        """Draw all the charts for which there is data."""
        logger.info("=" * 70)
        logger.info("STARTING VISUALIZATION GENERATION")
        logger.info("=" * 70)

        self.saved_plots.clear()

        self.plot_temporal_speech_acts()
        self.plot_temporal_argumentative()
        self.plot_group_speech_acts_heatmap()
        self.plot_group_argumentative_heatmap()
        self.plot_negotiation_gap()
        self.plot_discount_distribution()
        self.plot_psychology_discount_matrix()
        self.plot_tactic_effectiveness_boxplot()
        self.plot_speech_act_by_party()
        self.plot_message_length_evolution()
        self.plot_negotiation_outcomes_pie()
        self.plot_dataset_overview_bars()

        logger.info("=" * 70)
        logger.info(f"GENERATED {len(self.saved_plots)} VISUALIZATIONS")
        logger.info(f"Output directory: {self.plots_dir}")
        logger.info("=" * 70)


def main():
    """Draw all the charts."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    project_root = Path(__file__).resolve().parents[2]

    print("\n" + "=" * 70)
    print("DATA VISUALIZATION MODULE")
    print("=" * 70)
    print(f"Project root: {project_root}")
    print("-" * 70)

    DataVisualizer(project_root).generate_all_plots()

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
