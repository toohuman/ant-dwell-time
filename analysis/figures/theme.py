"""Shared plotting theme and constants for paper figures."""

import matplotlib.pyplot as plt
import seaborn as sns

THEME = {
    'background': '#F5F5F5',
    'axes_color': '#333333',
    'grid_color': '#E0E0E0',
    'spine_color': '#333333',
    'colony_colors': {
        'KA050': '#4575B4',
        'KB050': '#1A9850',
        'KC048': '#E66101',
    },
    'stop_color': '#7B3294',
    'start_color': '#E66101',
}

COLORS = {
    'stop': {'fill': '#d8b2d8', 'line': THEME['stop_color']},
    'start': {'fill': '#ffd4a3', 'line': THEME['start_color']},
}


def setup_theme():
    """Apply the muted academic theme globally."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.facecolor'] = THEME['background']
    plt.rcParams['figure.facecolor'] = THEME['background']
    plt.rcParams['savefig.facecolor'] = THEME['background']
    plt.rcParams['axes.edgecolor'] = THEME['spine_color']
    plt.rcParams['axes.labelcolor'] = THEME['axes_color']
    plt.rcParams['xtick.color'] = THEME['axes_color']
    plt.rcParams['ytick.color'] = THEME['axes_color']
    plt.rcParams['text.color'] = THEME['axes_color']
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.linewidth'] = 1.0
    plt.rcParams['lines.linewidth'] = 1.5
    plt.rcParams['grid.color'] = THEME['grid_color']
    plt.rcParams['grid.linewidth'] = 0.5
    plt.rcParams['axes.grid'] = True
    plt.rcParams['axes.axisbelow'] = True
