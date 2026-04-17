"""
Paper figure generation.

Produces the main-text figures: colony-level activity and clustering
dynamics, empirical hazard curves, model-comparison bar plots, and
pheromone-field snapshots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
from pathlib import Path
import logging

from analysis.config import DATA_DIR, FIGURES_DIR
from analysis.models.hazard_models import load_event_data, reconstruct_state_timeline
from analysis.figures.phi_reconstruction import ArrestantPhiReconstructor
from analysis.figures.theme import THEME, COLORS, setup_theme

logger = logging.getLogger(__name__)

setup_theme()

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIGS_DIR = DATA_DIR / "paper_figures"
PAPER_FIGS_DIR.mkdir(parents=True, exist_ok=True)

def plot_macroscopic_dynamics(experiment='KA050'):
    """Fig 1: Activity and Clustering over time"""
    logger.info("Plotting macroscopic dynamics...")
    
    events, features = load_event_data(experiment)
    
    # Reconstruct state timeline to get accurate activity
    tl = reconstruct_state_timeline(events)
    
    # Calculate global activity from timeline
    # Fraction moving per frame (state=1)
    activity = tl.groupby('frame')['state'].mean()
    
    # FILTER ARTIFACTS: Remove spikes at hour boundaries (0, 36000, 72000...)
    # The tracking system resets at new video files, causing spurious activity spikes.
    # We mask 10 seconds (100 frames) at the start of each hour.
    fps = 10
    frames_per_hour = 36000

    frames = activity.index.values
    is_artifact = np.zeros(len(frames), dtype=bool)

    # Mask 0.5 seconds (5 frames) at each hour boundary to remove tracking resets
    window = 5
    
    for f in frames:
        mod = f % frames_per_hour
        if mod < window or mod > (frames_per_hour - window):
            is_artifact[frames == f] = True
            
    activity_clean = activity[~is_artifact]
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    
    time_min = activity_clean.index / fps / 60
    
    # Use clean activity
    sns.lineplot(x=time_min, y=activity_clean.values, color='#333333', alpha=0.8, linewidth=1.5, label='Activity Fraction', ax=ax)
    
    # Styling
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Fraction Moving')
    ax.set_title(f'Macroscopic Colony Dynamics ({experiment})', fontweight='bold')
    ax.set_ylim(0, 1.0)
    sns.despine()
    
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_macro_dynamics.pdf")
    plt.close()
    logger.info(f"Saved {experiment}_macro_dynamics.pdf (cleaned artifacts)")

def plot_empirical_hazards(experiment='KA050'):
    """Fig 2: Empirical transition probabilities vs key covariates"""
    logger.info("Plotting empirical hazards...")
    events, features = load_event_data(experiment)
    
    # Reconstruct timeline to get states and specific features per frame
    tl = reconstruct_state_timeline(events)
    
    # Merge features
    # CAUTION: This merge can be heavy. Let's do it efficiently.
    # We only need specific columns
    cols_needed = ['ant_id', 'frame', 'local_density', 'n_neighbors']  # Ensure n_neighbors is loaded if present
    
    # We will use features for density
    if 'n_neighbors' in features.columns:
        feat_subset = features[['ant_id', 'frame', 'local_density', 'n_neighbors']]
    else:
        feat_subset = features[['ant_id', 'frame', 'local_density']]
    
    df = tl.merge(feat_subset, on=['ant_id', 'frame'], how='left')
    
    # Identify transitions: frame where state changes in next frame
    # We'll compute 'transition' flag
    # Sort by ant, frame
    df = df.sort_values(['ant_id', 'frame'])
    df['next_state'] = df.groupby('ant_id')['state'].shift(-1)
    df = df.dropna(subset=['next_state'])
    
    # 1 -> 0 is STOP
    moving_mask = df['state'] == 1
    df.loc[moving_mask, 'is_stop'] = (df.loc[moving_mask, 'next_state'] == 0).astype(int)
    
    # Plotting
    # Plotting: Two rows (Stop, Start), Two columns (Dwell, Density)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # --- STOP HAZARDS (Moving -> Resting) ---
    moving = df[df['state'] == 1].copy()
    moving = moving.dropna(subset=['next_state'])
    moving['is_stop'] = (moving['next_state'] == 0).astype(int)
    
    # Dwell Hazard (Stop)
    moving = moving[moving['dwell_time'] > 0]
    bins = np.logspace(0, 3, 20)
    moving['dwell_bin'] = pd.cut(moving['dwell_time'], bins=bins)
    h_dwell_stop = moving.groupby('dwell_bin')['is_stop'].mean()
    
    x = [b.mid for b in h_dwell_stop.index]
    y = h_dwell_stop.values
    
    sns.scatterplot(x=x, y=y, color='purple', s=80, ax=axes[0,0])
    sns.lineplot(x=x, y=y, color='purple', alpha=0.5, ax=axes[0,0])
    axes[0,0].set_xscale('log')
    axes[0,0].set_ylabel('P(Stop | Moving)')
    axes[0,0].set_title('Inertia: Stop Hazard')

    # Density Hazard (Stop)
    # Check if 'n_neighbors' is available (integer count) or scale local_density
    if 'n_neighbors' in moving.columns:
        moving['density_metric'] = moving['n_neighbors']
        xlabel = 'Number of Neighbours (N)'
    else:
        # Fallback: Scale density to approx N (Area = pi * (1.5*40)**2 = ~11300 px^2?)
        # local_density = N / Area. So N = local_density * Area
        # Area for R=1.5*40=60px is pi*3600 ~= 11310
        area = np.pi * (60.0**2)
        moving['density_metric'] = moving['local_density'] * area
        xlabel = 'Estimated Neighbours (N)'
        
    # Bin by integer values if possible
    max_N = moving['density_metric'].max()
    if max_N < 20: 
        # Use integer bins
        bins = np.arange(0, max_N + 2) - 0.5
    else:
        bins = 15
        
    moving['density_bin'] = pd.cut(moving['density_metric'], bins=bins)
    h_dens_stop = moving.groupby('density_bin')['is_stop'].mean()
    
    x_dens = [b.mid for b in h_dens_stop.index]
    y_dens = h_dens_stop.values
    
    sns.scatterplot(x=x_dens, y=y_dens, color='purple', s=80, ax=axes[0,1])
    sns.lineplot(x=x_dens, y=y_dens, color='purple', alpha=0.5, ax=axes[0,1])
    axes[0,1].set_xlabel(xlabel)
    axes[0,1].set_title('Social: Stop Hazard')

    # --- START HAZARDS (Resting -> Moving) ---
    resting = df[df['state'] == 0].copy()
    resting = resting.dropna(subset=['next_state'])
    resting['is_start'] = (resting['next_state'] == 1).astype(int)

    # Dwell Hazard (Start)
    resting = resting[resting['dwell_time'] > 0]
    bins = np.logspace(0, 3, 20)
    resting['dwell_bin'] = pd.cut(resting['dwell_time'], bins=bins)
    h_dwell_start = resting.groupby('dwell_bin')['is_start'].mean()
    
    x = [b.mid for b in h_dwell_start.index]
    y = h_dwell_start.values
    
    sns.scatterplot(x=x, y=y, color='orange', s=80, ax=axes[1,0])
    sns.lineplot(x=x, y=y, color='orange', alpha=0.5, ax=axes[1,0])
    axes[1,0].set_xscale('log')
    axes[1,0].set_xlabel('Dwell Time (frames)')
    axes[1,0].set_ylabel('P(Start | Resting)')
    axes[1,0].set_title('Inertia: Start Hazard')

    # Density Hazard (Start)
    if 'n_neighbors' in resting.columns:
        resting['density_metric'] = resting['n_neighbors']
    else:
        resting['density_metric'] = resting['local_density'] * area

    resting['density_bin'] = pd.cut(resting['density_metric'], bins=bins)
    h_dens_start = resting.groupby('density_bin')['is_start'].mean()
    
    x_dens = [b.mid for b in h_dens_start.index]
    y_dens = h_dens_start.values
    
    sns.scatterplot(x=x_dens, y=y_dens, color='orange', s=80, ax=axes[1,1])
    sns.lineplot(x=x_dens, y=y_dens, color='orange', alpha=0.5, ax=axes[1,1])
    axes[1,1].set_xlabel(xlabel)
    axes[1,1].set_title('Social: Start Hazard')
    
    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_empirical_hazards.pdf")
    plt.close()

    # --- SPLIT PLOTS (Requested by User) ---
    logger.info("Generating split hazard plots...")
    
    # Stop - Dwell
    x_stop = [b.mid for b in h_dwell_stop.index]
    y_stop = h_dwell_stop.values
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(x=x_stop, y=y_stop, color='purple', s=80, ax=ax)
    sns.lineplot(x=x_stop, y=y_stop, color='purple', alpha=0.5, ax=ax)
    ax.set_xscale('log')
    ax.set_ylabel('P(Stop | Moving)')
    ax.set_title(f'Inertia: Stop Hazard ({experiment})')
    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_hazard_stop_inertia.pdf")
    plt.close()

    # Stop - Social
    x_dens_stop = [b.mid for b in h_dens_stop.index]
    y_dens_stop = h_dens_stop.values
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(x=x_dens_stop, y=y_dens_stop, color='purple', s=80, ax=ax)
    sns.lineplot(x=x_dens_stop, y=y_dens_stop, color='purple', alpha=0.5, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_title(f'Social: Stop Hazard ({experiment})')
    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_hazard_stop_social.pdf")
    plt.close()

    # Start - Dwell
    x_start = [b.mid for b in h_dwell_start.index]
    y_start = h_dwell_start.values
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(x=x_start, y=y_start, color='orange', s=80, ax=ax)
    sns.lineplot(x=x_start, y=y_start, color='orange', alpha=0.5, ax=ax)
    ax.set_xscale('log')
    ax.set_ylabel('P(Start | Resting)')
    ax.set_title(f'Inertia: Start Hazard ({experiment})')
    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_hazard_start_inertia.pdf")
    plt.close()

    # Start - Social
    x_dens_start = [b.mid for b in h_dens_start.index]
    y_dens_start = h_dens_start.values
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(x=x_dens_start, y=y_dens_start, color='orange', s=80, ax=ax)
    sns.lineplot(x=x_dens_start, y=y_dens_start, color='orange', alpha=0.5, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_title(f'Social: Start Hazard ({experiment})')
    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_hazard_start_social.pdf")
    plt.close()

def plot_model_comparison(experiment='KA050'):
    """Fig 4: Bar chart of AUC and Information Gain"""
    logger.info("Plotting model comparison...")
    
    csv_path = DATA_DIR / f"{experiment}_comprehensive_feature_comparison.csv"
    if not csv_path.exists():
        logger.warning(f"No results file found at {csv_path}")
        return
        
    results = pd.read_csv(csv_path)

    # Clean model names for display
    name_map = {
        'neighbors_only': 'Neighbours',
        'dwell_only': 'Dwell Time',
        'phi_only': 'Stigmergy (φ)',
        'neighbors+dwell': 'Neighbours + Dwell',
        'neighbors+phi': 'Neighbours + φ',
        'dwell+phi': 'Dwell + φ',
        'all': 'Full Model'
    }

    # Separate plots for Stop and Start
    for event_type, label, color in [('stop', 'Stop Events', 'Purples_d'), ('start', 'Start Events', 'Oranges_d')]:
        sub_res = results[results['event_type'] == event_type].copy()
        if sub_res.empty: continue
        
        # Map names
        sub_res['Model Name'] = sub_res['model'].map(name_map).fillna(sub_res['model'])
        
        # Enforce consistent ordering (Logical hierarchy)
        # Order: Single Factors -> Two Factors -> Full
        # We want the "Base" concepts at the top or bottom? 
        # Usually easier to read if built up. Let's list them:
        logical_order = [
            'phi_only', 'neighbors_only', 'dwell_only', 
            'neighbors+phi', 'dwell+phi', 'neighbors+dwell', 
            'all'
        ]
        # Create a categorical type to sort
        sub_res['model'] = pd.Categorical(sub_res['model'], categories=logical_order, ordered=True)
        sub_res = sub_res.sort_values('model')

        fig, ax1 = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor(THEME['background'])
        ax1.set_facecolor(THEME['background'])
        colors = sns.color_palette(color, len(sub_res))
        
        bars = ax1.barh(sub_res['Model Name'], sub_res['auc_mean'] - 0.5, left=0.5, 
                       color=colors, alpha=0.7, height=0.6, label='AUC')
        
        ax1.errorbar(sub_res['auc_mean'], np.arange(len(sub_res)), 
                     xerr=sub_res['auc_std'], fmt='none', ecolor='black', capsize=3)
        
        ax1.set_xlim(0.40, 0.95)
        ax1.set_xlabel('AUC (Discrimination)', fontweight='bold')
        ax1.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
        
        ax1.set_title(f'Predicting {label}: Model Comparison ({experiment})', pad=20)
        sns.despine(ax=ax1, top=False, right=False)
        
        plt.tight_layout()
        plt.savefig(PAPER_FIGS_DIR / f"{experiment}_model_comparison_{event_type}.pdf")
        plt.close()

def plot_model_comparison_combined():
    """
    Combined 2x3 figure for model comparison across all colonies and transition types.
    Top row: Stop transitions, Bottom row: Start transitions
    Columns: KA050, KB050, KC048
    """
    logger.info("Plotting combined model comparison figure...")

    experiments = ['KA050', 'KB050', 'KC048']
    event_types = ['stop', 'start']

    # Model name mapping and order
    name_map = {
        'neighbors_only': 'Neighbours',
        'dwell_only': 'Dwell Time',
        'phi_only': 'Stigmergy (φ)',
        'neighbors+dwell': 'Neighbours + Dwell',
        'neighbors+phi': 'Neighbours + φ',
        'dwell+phi': 'Dwell + φ',
        'all': 'Full Model'
    }
    logical_order = [
        'phi_only', 'neighbors_only', 'dwell_only',
        'neighbors+phi', 'dwell+phi', 'neighbors+dwell',
        'all'
    ]

    # Create figure with shared axes
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True, sharex=True)
    fig.patch.set_facecolor(THEME['background'])

    row_labels = ['Stop Transitions', 'Start Transitions']
    row_colors = [THEME['stop_color'], THEME['start_color']]

    for row_idx, event_type in enumerate(event_types):
        for col_idx, exp in enumerate(experiments):
            ax = axes[row_idx, col_idx]

            csv_path = DATA_DIR / f"{exp}_comprehensive_feature_comparison.csv"
            if not csv_path.exists():
                logger.warning(f"No results file found at {csv_path}")
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                continue

            results = pd.read_csv(csv_path)
            sub_res = results[results['event_type'] == event_type].copy()

            if sub_res.empty:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                continue

            # Map names and order
            sub_res['Model Name'] = sub_res['model'].map(name_map).fillna(sub_res['model'])
            sub_res['model'] = pd.Categorical(sub_res['model'], categories=logical_order, ordered=True)
            sub_res = sub_res.sort_values('model')

            # Plot bars with varying alpha (weaker models lighter)
            n = len(sub_res)
            alphas = np.linspace(0.35, 0.85, n)
            bars = ax.barh(sub_res['Model Name'], sub_res['auc_mean'] - 0.5, left=0.5,
                          color=row_colors[row_idx], height=0.6)
            for bar, a in zip(bars, alphas):
                bar.set_alpha(a)
            ax.errorbar(sub_res['auc_mean'], np.arange(len(sub_res)),
                       xerr=sub_res['auc_std'], fmt='none', ecolor='black', capsize=3)

            # Reference line at 0.5 (chance)
            ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5)

            # Column headers (only on top row)
            if row_idx == 0:
                ax.set_title(exp, fontweight='bold', fontsize=12)

            # X-axis limits
            ax.set_xlim(0.40, 0.95)

            # Apply theme background to each axis
            ax.set_facecolor(THEME['background'])

    # Row labels on right side
    for row_idx, label in enumerate(row_labels):
        axes[row_idx, -1].annotate(label, xy=(1.05, 0.5), xycoords='axes fraction',
                                    fontsize=11, fontweight='bold', rotation=-90,
                                    ha='left', va='center')

    # Shared x-label
    fig.text(0.5, 0.02, 'AUC (Discrimination)', ha='center', fontsize=12, fontweight='bold')

    # Adjust layout
    plt.tight_layout(rect=[0, 0.05, 0.95, 1])
    sns.despine()

    plt.savefig(PAPER_FIGS_DIR / "model_comparison_combined.pdf")
    plt.savefig(PAPER_FIGS_DIR / "model_comparison_combined.png", dpi=300)
    plt.close()
    logger.info("Saved model_comparison_combined.pdf and .png")


def plot_phi_field_snapshot(experiment='KA050', frame=None, target_frames=None):
    """
    Fig 3/4: Visualisation of the pheromone field with ants.
    Priority: frame (single) > target_frames (list) > default 4 hourly snapshots.
    """
    logger.info("Plotting phi field snapshot(s)...")

    reconstructor = ArrestantPhiReconstructor()
    trajs = reconstructor.load_ant_trajectories(experiment, DATA_DIR)

    # Define target frames
    if frame is not None:
        target_frames = [frame]
    elif target_frames is not None:
        target_frames = list(target_frames)
    else:
        target_frames = [1000, 37000, 73000, 109000]
        
    last_target = max(target_frames)
    max_frame_in_data = trajs['frame'].max()
    
    # Filter targets that exist
    target_frames = [f for f in target_frames if f <= max_frame_in_data]
    if not target_frames:
        logger.warning(f"No target frames found within data range (max {max_frame_in_data})")
        return

    logger.info(f"Generating snapshots for frames: {target_frames}")

    from analysis.figures.pheromone_model import update_h1_pheromone_map
    import jax.numpy as jnp

    tau_seconds = 60.0
    ell_body_lengths = 1.0

    phi_map = jnp.zeros((reconstructor.grid_resolution, reconstructor.grid_resolution), dtype=jnp.float32)

    min_frame = int(trajs['frame'].min())
    max_sim_frame = last_target
    targets_sorted = sorted(target_frames)

    frame_groups = {frame: group for frame, group in trajs.groupby('frame')}

    # Pad positions to max_ants so JAX compiles the kernel once.
    max_ants = max(len(g) for g in frame_groups.values())
    arena_center = jnp.array(reconstructor.arena_center)

    for current_frame in range(min_frame, max_sim_frame + 1):
        if current_frame > targets_sorted[-1]:
            break

        frame_data = frame_groups.get(current_frame)

        if frame_data is not None and len(frame_data) > 0:
            n = len(frame_data)
            positions = np.zeros((max_ants, 2), dtype=np.float32)
            positions[:n] = frame_data[['x', 'y']].values
            is_emitter_np = np.zeros(max_ants, dtype=bool)
            is_emitter_np[:n] = True

            positions_centered = jnp.asarray(positions) - arena_center
            is_emitter = jnp.asarray(is_emitter_np)

            phi_map = update_h1_pheromone_map(
                phi_map,
                positions_centered,
                is_emitter,
                tau_seconds,
                ell_body_lengths,
                reconstructor.dt,
                reconstructor.arena_radius,
                reconstructor.grid_resolution,
                reconstructor.ant_length
            )
        else:
            phi_map = reconstructor._apply_decay_only(phi_map, tau_seconds)
            
        if current_frame in targets_sorted:
            logger.info(f"Capturing snapshot at frame {current_frame}...")
            fd = frame_data if frame_data is not None else pd.DataFrame(columns=['x', 'y', 'state'])
            _save_snapshot(experiment, current_frame, np.array(phi_map), fd, reconstructor)

def _save_snapshot(experiment, frame, phi_map, frame_data, reconstructor):
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(THEME['background'])
    ax.set_facecolor(THEME['background'])
    ax.grid(False)

    R = reconstructor.arena_radius
    cx, cy = reconstructor.arena_center
    extent = [cx - R, cx + R, cy - R, cy + R]
    
    p_99 = np.percentile(phi_map, 99)
    im = ax.imshow(phi_map.T, extent=extent, origin='lower', cmap='viridis', alpha=0.8, vmin=0, vmax=p_99)
    plt.colorbar(im, ax=ax, label='Arrestant Pheromone (φ)')
    
    moving = frame_data[frame_data['state'] == 1]
    ax.scatter(moving['x'], moving['y'], c='white', edgecolor='blue', s=20, label='Moving', alpha=0.7)
    
    resting = frame_data[frame_data['state'] == 0]
    ax.scatter(resting['x'], resting['y'], c='red', marker='x', s=30, label='Resting', alpha=0.9)
    
    circle = plt.Circle((cx, cy), R, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.5)
    ax.add_artist(circle)
    
    time_sec = frame / reconstructor.fps
    hours = int(time_sec // 3600)
    mins = int((time_sec % 3600) // 60)
    time_label = f"{hours}h {mins}m" if hours > 0 else f"{mins}m {int(time_sec%60)}s"
    
    ax.set_title(f'Pheromone Field (t={time_label}, Frame {frame})')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    filename = f"{experiment}_phi_snapshot_f{frame}.pdf"
    plt.savefig(PAPER_FIGS_DIR / filename)
    plt.close()
    logger.info(f"Saved {filename}")

def plot_negative_controls(experiment='KA050'):
    """
    Plot negative control results from saved CSV data.
    2-panel layout: ID shuffle | feature jitter (1.0x SD).
    Uses purple for stop events and orange for start events.
    """
    logger.info(f"Plotting negative controls for {experiment}...")

    hazard_dir = DATA_DIR / "hazard_models" / experiment

    for event_type in ['stop', 'start']:
        controls_path = hazard_dir / f"{event_type}_negative_controls.csv"
        summary_path = hazard_dir / f"{event_type}_negative_controls_summary.csv"

        if not controls_path.exists() or not summary_path.exists():
            logger.warning(f"Missing negative controls data for {experiment} {event_type}")
            continue

        controls_df = pd.read_csv(controls_path)
        summary_df = pd.read_csv(summary_path)

        shuffle_aucs = controls_df[controls_df['control_type'] == 'shuffle']['auc'].values
        feature_jitter_aucs = controls_df[controls_df['control_type'] == 'feature_jitter_1.0']['auc'].values
        baseline_auc = summary_df['baseline_auc'].values[0]
        shuffle_median = summary_df['shuffle_median'].values[0]
        shuffle_p_value = summary_df['shuffle_p_value'].values[0]
        feature_jitter_median = summary_df['feature_jitter_1.0_median'].values[0]
        feature_jitter_p_value = summary_df['feature_jitter_1.0_p_value'].values[0]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.patch.set_facecolor(THEME['background'])

        if event_type == 'stop':
            fill_color = '#d8b2d8'
            line_color = THEME['stop_color']
        else:
            fill_color = '#ffd4a3'
            line_color = THEME['start_color']

        def _plot_kde(ax, data):
            kde = gaussian_kde(data)
            x = np.linspace(data.min() - 0.5 * data.std(), data.max() + 0.5 * data.std(), 300)
            ax.fill_between(x, kde(x), alpha=0.5, color=fill_color)

        # Panel 1: ID shuffle
        _plot_kde(ax1, shuffle_aucs)
        ax1.axvline(baseline_auc, color='red', linestyle='--', linewidth=2,
                    label=f'Observed AUC: {baseline_auc:.3f}')
        ax1.axvline(shuffle_median, color=line_color, linestyle='-', linewidth=2,
                    label=f'Shuffle median: {shuffle_median:.3f}')
        ax1.set_xlabel('AUC-ROC')
        ax1.set_ylabel('Density')
        ax1.set_title(f'{experiment} {event_type} - ID Shuffle\np = {shuffle_p_value:.3f}')
        ax1.legend()
        ax1.set_facecolor(THEME['background'])

        # Panel 2: Feature jitter (1.0x SD)
        _plot_kde(ax2, feature_jitter_aucs)
        ax2.axvline(baseline_auc, color='red', linestyle='--', linewidth=2,
                    label=f'Observed AUC: {baseline_auc:.3f}')
        ax2.axvline(feature_jitter_median, color=line_color, linestyle='-', linewidth=2,
                    label=f'Jitter median: {feature_jitter_median:.3f}')
        ax2.set_xlabel('AUC-ROC')
        ax2.set_ylabel('Density')
        ax2.set_title(f'{experiment} {event_type} - Feature Jitter (1.0x SD)\np = {feature_jitter_p_value:.3f}')
        ax2.legend()
        ax2.set_facecolor(THEME['background'])

        sns.despine()
        plt.tight_layout()

        plt.savefig(hazard_dir / f"{event_type}_negative_controls.png", dpi=300, bbox_inches='tight')
        plt.savefig(PAPER_FIGS_DIR / f"{experiment}_{event_type}_negative_controls.png", dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Saved {experiment}_{event_type}_negative_controls.png")


def plot_all_colonies_activity():
    """Combined 3-panel activity dynamics figure for Data section."""
    logger.info("Plotting combined activity dynamics for all colonies...")

    experiments = ['KA050', 'KB050', 'KC048']
    colony_colors = THEME['colony_colors']

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

    fps = 10
    frames_per_hour = 36000
    window = 5  # Frames to mask at hour boundaries

    for ax, exp in zip(axes, experiments):
        events, features = load_event_data(exp)
        tl = reconstruct_state_timeline(events)

        activity = tl.groupby('frame')['state'].mean()

        # Filter artifacts at hour boundaries
        frames = activity.index.values
        is_artifact = np.zeros(len(frames), dtype=bool)
        for f in frames:
            mod = f % frames_per_hour
            if mod < window or mod > (frames_per_hour - window):
                is_artifact[frames == f] = True

        activity_clean = activity[~is_artifact]
        time_min = activity_clean.index / fps / 60

        ax.plot(time_min, activity_clean.values, color=colony_colors[exp],
                alpha=0.8, linewidth=0.8)
        ax.set_xlabel('Time (min)')
        ax.set_title(exp, fontweight='bold')
        ax.set_ylim(0, 1.0)

        # Add mean activity line
        mean_act = activity_clean.mean()
        ax.axhline(mean_act, color=colony_colors[exp], linestyle='--',
                   alpha=0.5, linewidth=1.5)
        ax.text(time_min.max() * 0.95, mean_act + 0.03, f'{mean_act:.0%}',
                ha='right', fontsize=10, color=colony_colors[exp])

    axes[0].set_ylabel('Fraction Moving')
    sns.despine()

    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / "all_colonies_activity_dynamics.pdf")
    plt.savefig(PAPER_FIGS_DIR / "all_colonies_activity_dynamics.png", dpi=300)
    plt.close()
    logger.info("Saved all_colonies_activity_dynamics.pdf")


def plot_all_colonies_clustering():
    """Combined 2x3 clustering dynamics figure for Data section."""
    logger.info("Plotting combined clustering dynamics for all colonies...")

    experiments = ['KA050', 'KB050', 'KC048']
    colony_colors = THEME['colony_colors']

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)

    for col, exp in enumerate(experiments):
        cluster_path = DATA_DIR / "features" / f"{exp}_clusters.csv"
        df = pd.read_csv(cluster_path)

        # Convert time to minutes
        df['time_min'] = df['time'] / 60

        # Smooth with rolling window for clarity
        window_size = 50  # 5 second window at 0.1s sampling
        df['n_clusters_smooth'] = df['n_clusters'].rolling(window_size, center=True).mean()
        df['frac_smooth'] = df['frac_in_clusters'].rolling(window_size, center=True).mean()

        # Top row: Number of clusters
        axes[0, col].plot(df['time_min'], df['n_clusters_smooth'],
                          color=colony_colors[exp], alpha=0.8, linewidth=1)
        axes[0, col].set_title(exp, fontweight='bold')
        axes[0, col].set_ylim(0, None)

        # Bottom row: Fraction in clusters
        axes[1, col].plot(df['time_min'], df['frac_smooth'],
                          color=colony_colors[exp], alpha=0.8, linewidth=1)
        axes[1, col].set_xlabel('Time (min)')
        axes[1, col].set_ylim(0, 1.0)

    axes[0, 0].set_ylabel('Number of Clusters')
    axes[1, 0].set_ylabel('Fraction in Clusters')

    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / "all_colonies_clustering_dynamics.pdf")
    plt.savefig(PAPER_FIGS_DIR / "all_colonies_clustering_dynamics.png", dpi=300)
    plt.close()
    logger.info("Saved all_colonies_clustering_dynamics.pdf")


def plot_empirical_hazards_simplified(experiment='KA050'):
    """Simplified 2-panel dwell-time hazard figure (stop + start only)."""
    logger.info(f"Plotting simplified empirical hazards for {experiment}...")

    events, features = load_event_data(experiment)
    tl = reconstruct_state_timeline(events)

    # Merge features for density
    if 'n_neighbors' in features.columns:
        feat_subset = features[['ant_id', 'frame', 'local_density', 'n_neighbors']]
    else:
        feat_subset = features[['ant_id', 'frame', 'local_density']]

    df = tl.merge(feat_subset, on=['ant_id', 'frame'], how='left')
    df = df.sort_values(['ant_id', 'frame'])
    df['next_state'] = df.groupby('ant_id')['state'].shift(-1)
    df = df.dropna(subset=['next_state'])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor(THEME['background'])
    for ax in axes:
        ax.set_facecolor(THEME['background'])

    # --- STOP HAZARD (Moving -> Resting) ---
    moving = df[df['state'] == 1].copy()
    moving['is_stop'] = (moving['next_state'] == 0).astype(int)
    moving = moving[moving['dwell_time'] > 0]

    bins = np.logspace(0, 3, 20)
    moving['dwell_bin'] = pd.cut(moving['dwell_time'], bins=bins)
    h_dwell_stop = moving.groupby('dwell_bin')['is_stop'].mean().dropna()

    x_stop = [b.mid / 10.0 for b in h_dwell_stop.index]  # Convert frames to seconds (10 fps)
    y_stop = h_dwell_stop.values

    axes[0].scatter(x_stop, y_stop, color=THEME['stop_color'], s=60, zorder=3)
    axes[0].plot(x_stop, y_stop, color=THEME['stop_color'], alpha=0.5, linewidth=1.5)
    axes[0].set_xscale('log')
    axes[0].set_xlabel('Dwell Time (s)')
    axes[0].set_ylabel('P(Stop | Moving)')
    axes[0].set_title('Stop Hazard')

    # --- START HAZARD (Resting -> Moving) ---
    resting = df[df['state'] == 0].copy()
    resting['is_start'] = (resting['next_state'] == 1).astype(int)
    resting = resting[resting['dwell_time'] > 0]

    resting['dwell_bin'] = pd.cut(resting['dwell_time'], bins=bins)
    h_dwell_start = resting.groupby('dwell_bin')['is_start'].mean().dropna()

    x_start = [b.mid / 10.0 for b in h_dwell_start.index]  # Convert frames to seconds (10 fps)
    y_start = h_dwell_start.values

    axes[1].scatter(x_start, y_start, color=THEME['start_color'], s=60, zorder=3)
    axes[1].plot(x_start, y_start, color=THEME['start_color'], alpha=0.5, linewidth=1.5)
    axes[1].set_xscale('log')
    axes[1].set_xlabel('Dwell Time (s)')
    axes[1].set_ylabel('P(Start | Resting)')
    axes[1].set_title('Start Hazard')

    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_empirical_hazards_simple.pdf")
    plt.savefig(PAPER_FIGS_DIR / f"{experiment}_empirical_hazards_simple.png", dpi=300)
    plt.close()
    logger.info(f"Saved {experiment}_empirical_hazards_simple.pdf")


def plot_all_colonies_empirical_hazards():
    """Combined 2-panel dwell-time hazard figure showing all 3 colonies."""
    logger.info("Plotting combined empirical hazards for all colonies...")

    colonies = ['KA050', 'KB050', 'KC048']
    colors = THEME['colony_colors']

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.logspace(0, 3, 20)
    min_count = 100  # Minimum observations per bin to include
    min_events = 1  # Minimum transitions (non-zero hazard) to include

    for colony in colonies:
        events, features = load_event_data(colony)
        tl = reconstruct_state_timeline(events)

        feat_subset = features[['ant_id', 'frame', 'local_density']]
        df = tl.merge(feat_subset, on=['ant_id', 'frame'], how='left')
        df = df.sort_values(['ant_id', 'frame'])
        df['next_state'] = df.groupby('ant_id')['state'].shift(-1)
        df = df.dropna(subset=['next_state'])

        # --- STOP HAZARD ---
        moving = df[df['state'] == 1].copy()
        moving['is_stop'] = (moving['next_state'] == 0).astype(int)
        moving = moving[moving['dwell_time'] > 0]
        moving['dwell_bin'] = pd.cut(moving['dwell_time'], bins=bins)

        h_stop = moving.groupby('dwell_bin')['is_stop'].agg(['mean', 'count'])
        h_stop = h_stop[h_stop['count'] >= min_count]

        x_stop = [b.mid / 10.0 for b in h_stop.index]  # Convert frames to seconds (10 fps)
        y_stop = h_stop['mean'].values

        axes[0].plot(x_stop, y_stop, color=colors[colony], linewidth=2, label=colony)
        axes[0].scatter(x_stop, y_stop, color=colors[colony], s=40, zorder=3)

        # --- START HAZARD ---
        resting = df[df['state'] == 0].copy()
        resting['is_start'] = (resting['next_state'] == 1).astype(int)
        resting = resting[resting['dwell_time'] > 0]
        resting['dwell_bin'] = pd.cut(resting['dwell_time'], bins=bins)

        h_start = resting.groupby('dwell_bin')['is_start'].agg(['mean', 'count'])
        h_start = h_start[h_start['count'] >= min_count]

        x_start = [b.mid / 10.0 for b in h_start.index]  # Convert frames to seconds (10 fps)
        y_start = h_start['mean'].values

        axes[1].plot(x_start, y_start, color=colors[colony], linewidth=2, label=colony)
        axes[1].scatter(x_start, y_start, color=colors[colony], s=40, zorder=3)

    axes[0].set_xscale('log')
    axes[0].set_xlabel('Dwell Time (s)')
    axes[0].set_ylabel('P(Stop | Moving)')
    axes[0].set_title('Stop Hazard')
    axes[0].legend(frameon=False)

    axes[1].set_xscale('log')
    axes[1].set_xlabel('Dwell Time (s)')
    axes[1].set_ylabel('P(Start | Resting)')
    axes[1].set_title('Start Hazard')
    axes[1].legend(frameon=False)

    sns.despine()
    plt.tight_layout()
    plt.savefig(PAPER_FIGS_DIR / "all_colonies_empirical_hazards.pdf")
    plt.savefig(PAPER_FIGS_DIR / "all_colonies_empirical_hazards.png", dpi=300)
    plt.close()
    logger.info("Saved all_colonies_empirical_hazards.pdf")


if __name__ == '__main__':
    experiments = ['KA050', 'KB050', 'KC048']

    for exp in experiments:
        logger.info(f"Generating figures for {exp}...")
        try:
            plot_macroscopic_dynamics(exp)
        except Exception as e:
            logger.error(f"Failed macro dynamics for {exp}: {e}")
            
        try:
            plot_empirical_hazards(exp)
        except Exception as e:
            logger.error(f"Failed empirical hazards for {exp}: {e}")
            
        # Colony-specific pheromone field timepoints chosen to bracket
        # key aggregation events visible in the clustering dynamics
        phi_frames = {
            'KA050': [1000, 24000, 30000, 109000],   # early, pre-aggregation (~40m), mid-aggregation (~50m), late
            'KB050': [1000, 37000, 73000, 109000],    # default hourly snapshots
            'KC048': [1000, 27000, 68000, 84000],     # early, peak aggregation (~45m), split (~113m), reaggregation (~140m)
        }
        try:
            plot_phi_field_snapshot(exp, target_frames=phi_frames.get(exp))
        except Exception as e:
            logger.error(f"Failed phi snapshot for {exp}: {e}")
            
        try:
            plot_model_comparison(exp)
        except Exception as e:
            logger.error(f"Failed model comparison for {exp}: {e}")

        try:
            plot_negative_controls(exp)
        except Exception as e:
            logger.error(f"Failed negative controls for {exp}: {e}")

    # Generate combined model comparison figure
    try:
        plot_model_comparison_combined()
    except Exception as e:
        logger.error(f"Failed combined model comparison: {e}")
