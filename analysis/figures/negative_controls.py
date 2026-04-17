"""
Negative control figures.

Layout: 3 columns (colonies) x 2 rows (ID shuffle, feature jitter 1.0x SD).
One figure per transition type (stop, start).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from pathlib import Path

from analysis.config import DATA_DIR, EXPERIMENTS
from analysis.figures.theme import THEME, COLORS, setup_theme

RESULTS_DIR = DATA_DIR / "hazard_models"
PAPER_FIGURES_DIR = DATA_DIR / "paper_figures"


def load_results(experiment, event_type):
    exp_dir = RESULTS_DIR / experiment
    controls_df = pd.read_csv(exp_dir / f"{event_type}_negative_controls.csv")
    summary_df = pd.read_csv(exp_dir / f"{event_type}_negative_controls_summary.csv")

    return {
        'experiment': experiment,
        'event_type': event_type,
        'baseline_auc': summary_df['baseline_auc'].iloc[0],
        'shuffle_aucs': controls_df[controls_df['control_type'] == 'shuffle']['auc'].values,
        'shuffle_median': summary_df['shuffle_median'].iloc[0],
        'shuffle_p_value': summary_df['shuffle_p_value'].iloc[0],
        'feature_jitter_aucs': controls_df[controls_df['control_type'] == 'feature_jitter_1.0']['auc'].values,
        'feature_jitter_median': summary_df['feature_jitter_1.0_median'].iloc[0],
        'feature_jitter_p_value': summary_df['feature_jitter_1.0_p_value'].iloc[0],
    }


def plot_kde(ax, data, fill_color):
    kde = gaussian_kde(data)
    x_range = np.linspace(data.min() - 0.5 * data.std(), data.max() + 0.5 * data.std(), 300)
    density = kde(x_range)
    ax.fill_between(x_range, density, alpha=0.5, color=fill_color)


def plot_combined(event_type):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fill_color = COLORS[event_type]['fill']
    line_color = COLORS[event_type]['line']

    for col, experiment in enumerate(EXPERIMENTS):
        results = load_results(experiment, event_type)

        # Top row: ID shuffle
        ax = axes[0, col]
        plot_kde(ax, results['shuffle_aucs'], fill_color)
        ax.axvline(results['baseline_auc'], color='red', linestyle='--', linewidth=2,
                   label=f'Observed AUC: {results["baseline_auc"]:.3f}')
        ax.axvline(results['shuffle_median'], color=line_color, linestyle='-', linewidth=2,
                   label=f'Shuffle median: {results["shuffle_median"]:.3f}')
        ax.set_xlabel('AUC-ROC')
        if col == 0:
            ax.set_ylabel('Density')
        ax.set_title(f'{experiment} - ID Shuffle\np = {results["shuffle_p_value"]:.3f}')
        ax.legend(fontsize=8)

        # Bottom row: Feature jitter (1.0x SD)
        ax = axes[1, col]
        plot_kde(ax, results['feature_jitter_aucs'], fill_color)
        ax.axvline(results['baseline_auc'], color='red', linestyle='--', linewidth=2,
                   label=f'Observed AUC: {results["baseline_auc"]:.3f}')
        ax.axvline(results['feature_jitter_median'], color=line_color, linestyle='-', linewidth=2,
                   label=f'Jitter median: {results["feature_jitter_median"]:.3f}')
        ax.set_xlabel('AUC-ROC')
        if col == 0:
            ax.set_ylabel('Density')
        ax.set_title(f'{experiment} - Feature Jitter (1.0x SD)\np = {results["feature_jitter_p_value"]:.3f}')
        ax.legend(fontsize=8)

    sns.despine()
    plt.tight_layout()

    save_path = PAPER_FIGURES_DIR / f"all_colonies_{event_type}_negative_controls.pdf"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def main():
    setup_theme()
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for event_type in ['stop', 'start']:
        plot_combined(event_type)


if __name__ == "__main__":
    main()
