"""
Systematic comparison of hazard-model feature sets.

Compares combinations of neighbour features, dwell time, and pheromone
field across colonies. Outputs a CSV summary and LaTeX table.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import logging
import warnings
warnings.filterwarnings('ignore')

from analysis.config import DATA_DIR
from analysis.models.hazard_models import (
    load_event_data,
    reconstruct_state_timeline,
    create_lagged_features,
    prepare_incidence_density_controls,
    fit_hazard_model_with_clustering,
    LAG_FRAMES
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Feature sets to compare (note: columns in data have _lagged suffix)
FEATURE_SETS = {
    # Individual
    "neighbors_only": ["local_density_lagged", "frac_resting_neighbors_lagged", "speed_diff_lagged", "heading_dispersion_lagged"],
    "dwell_only": ["dwell_time_lagged"],
    
    # Pairwise
    "neighbors+dwell": ["dwell_time_lagged", "local_density_lagged", "frac_resting_neighbors_lagged", "speed_diff_lagged", "heading_dispersion_lagged"],
    
    # For phi, we add after loading
}


def run_comprehensive_comparison(experiment: str = 'KA050') -> pd.DataFrame:
    """
    Run comprehensive feature comparison for all feature sets.
    
    Args:
        experiment: Experiment name (KA050, KB050, KC048)
        
    Returns:
        DataFrame with all comparison results
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"COMPREHENSIVE FEATURE COMPARISON: {experiment}")
    logger.info(f"{'='*80}\n")
    
    # Load data
    logger.info("Loading data...")
    events, features = load_event_data(experiment)
    
    # Create lagged features (also reconstructs state_timeline internally)
    # Create lagged features (returns tuple: features_lagged, state_timeline)
    logger.info("Creating lagged features...")
    features_lagged, state_timeline = create_lagged_features(features, events, lag_frames=LAG_FRAMES)
    
    # Check for phi data
    # Check for phi data - prefer arrestant model, fall back to resting-only
    phi_arrestant_path = DATA_DIR / "phi_at_events" / f"{experiment}_phi_arrestant_at_events.parquet"
    phi_resting_path = DATA_DIR / "phi_at_events" / f"{experiment}_phi_at_events.parquet"
    
    if phi_arrestant_path.exists():
        phi_path = phi_arrestant_path
        logger.info(f"Loading ARRESTANT φ data from {phi_path}")
    elif phi_resting_path.exists():
        phi_path = phi_resting_path
        logger.info(f"Loading resting-only φ data from {phi_path}")
    else:
        phi_path = None
        
    has_phi = phi_path is not None
    if has_phi:
        phi_data = pd.read_parquet(phi_path)
        # Merge phi with features_lagged
        features_lagged = features_lagged.merge(
            phi_data[['ant_id', 'frame', 'phi', 'phi_residual']],
            on=['ant_id', 'frame'],
            how='left'
        )
        # Add phi feature sets
        FEATURE_SETS["phi_only"] = ["phi_residual"]
        FEATURE_SETS["neighbors+phi"] = ["local_density_lagged", "frac_resting_neighbors_lagged", "speed_diff_lagged", "phi_residual"]
        FEATURE_SETS["dwell+phi"] = ["dwell_time_lagged", "phi_residual"]
        FEATURE_SETS["all"] = ["dwell_time_lagged", "local_density_lagged", "frac_resting_neighbors_lagged", "speed_diff_lagged", "phi_residual"]
    else:
        logger.warning(f"No φ data found at {phi_path}")
        FEATURE_SETS["all"] = ["dwell_time_lagged", "local_density_lagged", "frac_resting_neighbors_lagged", "speed_diff_lagged", "heading_dispersion_lagged"]
    
    results = []
    
    for event_type in ['stop', 'start']:
        logger.info(f"\n--- Analyzing {event_type} events ---")
        
        # Prepare data with incidence density sampling
        logger.info(f"Preparing incidence density controls for {event_type}...")
        data = prepare_incidence_density_controls(
            events=events,
            features_lagged=features_lagged,
            state_timeline=state_timeline,
            event_type=event_type,
            controls_per_event=10,
            delta_frames=1,
            lag_frames=LAG_FRAMES
        )
        
        if len(data) == 0:
            logger.warning(f"No data for {event_type} events")
            continue
        
        logger.info(f"Data prepared: {len(data)} rows, event rate: {data['is_event'].mean():.3f}")
        
        # Test each feature set
        for set_name, feature_cols in FEATURE_SETS.items():
            logger.info(f"  Testing: {set_name}")
            
            # Check which features are available
            # fit_hazard_model_with_clustering adds _lagged suffix if not present
            # So we need to check both the original name and with _lagged suffix
            available = []
            for f in feature_cols:
                if f in data.columns and data[f].notna().any():
                    available.append(f)
                elif f.endswith('_lagged') and f in data.columns and data[f].notna().any():
                    available.append(f)
                    
            if len(available) == 0:
                logger.warning(f"    No features available for {set_name}")
                results.append({
                    'experiment': experiment,
                    'event_type': event_type,
                    'model': set_name,
                    'n_features': 0,
                    'auc_mean': np.nan,
                    'auc_std': np.nan,
                    'deviance_mean': np.nan,
                    'error': 'No features available'
                })
                continue
            
            # For features without _lagged suffix in data, add it to the data
            for f in list(available):
                if not f.endswith('_lagged') and f'{f}_lagged' not in data.columns:
                    data[f'{f}_lagged'] = data[f]
            
            # Convert feature names to expect _lagged suffix (for fit_hazard_model_with_clustering)
            available_lagged = [f if f.endswith('_lagged') else f'{f}_lagged' for f in available]
            
            # Fit model
            try:
                # Function returns (pipe, metrics, coef_dict, oof_preds)
                _, metrics, _, _ = fit_hazard_model_with_clustering(
                    data=data,
                    feature_set_name=set_name,
                    feature_cols=available_lagged  # Pass with _lagged suffix
                )
                
                results.append({
                    'experiment': experiment,
                    'event_type': event_type,
                    'model': set_name,
                    'n_features': len(available),
                    'features': ', '.join(available),
                    'auc_mean': metrics['auc_oof'],
                    'auc_std': metrics['auc_oof_std'],
                    'brier_mean': metrics.get('brier_oof', np.nan),
                    'log_loss_mean': metrics.get('log_loss_oof', np.nan),
                    'n_samples': metrics.get('n_samples', len(data)),
                })
                
                # Calculate Information Gain (relative to null entropy)
                if 'log_loss_oof' in metrics:
                    p = data['is_event'].mean()
                    null_entropy = -(p * np.log(p) + (1-p) * np.log(1-p))
                    # Convert to bits (log base 2) if needed, but standard sklearn log_loss is natural log (nats)
                    # Let's verify sklearn log_loss base. It uses natural log.
                    # IG (nats) = Null Entropy - Model Log Loss
                    ig_nats = null_entropy - metrics['log_loss_oof']
                    # IG (bits) = IG (nats) / ln(2)
                    ig_bits = ig_nats / np.log(2)
                    results[-1]['ig_bits'] = ig_bits
                    results[-1]['null_entropy_bits'] = null_entropy / np.log(2)

                logger.info(f"    AUC: {metrics['auc_oof']:.3f} ± {metrics['auc_oof_std']:.3f} | IG: {results[-1].get('ig_bits', 0):.4f} bits")
                
            except Exception as e:
                logger.error(f"    Failed: {e}")
                results.append({
                    'experiment': experiment,
                    'event_type': event_type,
                    'model': set_name,
                    'n_features': len(available),
                    'auc_mean': np.nan,
                    'error': str(e)
                })
    
    return pd.DataFrame(results)


def create_latex_table(results: pd.DataFrame, experiment: str) -> str:
    """Generate LaTeX table from results."""
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        f"\\caption{{Feature Comparison for {experiment}}}",
        "\\label{tab:feature_comparison}",
        "\\begin{tabular}{l|cc|cc}",
        "\\toprule",
        "\\toprule",
        " & \\multicolumn{3}{c|}{Stop Events} & \\multicolumn{3}{c}{Start Events} \\\\",
        "Model & AUC & IG (bits) & Deviance & AUC & IG (bits) & Deviance \\\\",
        "\\midrule",
    ]
    
    stop = results[results['event_type'] == 'stop'].set_index('model')
    start = results[results['event_type'] == 'start'].set_index('model')
    
    for model in FEATURE_SETS.keys():
        if model in stop.index and model in start.index:
            s, t = stop.loc[model], start.loc[model]
            sa = f"{s['auc_mean']:.3f}" if pd.notna(s['auc_mean']) else "-"
            sig = f"{s['ig_bits']:.3f}" if pd.notna(s.get('ig_bits')) else "-"
            sd = f"{s['deviance_mean']:.3f}" if pd.notna(s.get('deviance_mean')) else "-"
            ta = f"{t['auc_mean']:.3f}" if pd.notna(t['auc_mean']) else "-"
            tig = f"{t['ig_bits']:.3f}" if pd.notna(t.get('ig_bits')) else "-"
            td = f"{t['deviance_mean']:.3f}" if pd.notna(t.get('deviance_mean')) else "-"
            lines.append(f"{model} & {sa} & {sig} & {sd} & {ta} & {tig} & {td} \\\\")
    
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return '\n'.join(lines)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, default='KA050')
    args = parser.parse_args()
    
    results = run_comprehensive_comparison(args.experiment)
    
    # Display summary
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    for event_type in ['stop', 'start']:
        print(f"\n{event_type.upper()} EVENTS:")
        print("-"*60)
        subset = results[results['event_type'] == event_type]
        for _, row in subset.iterrows():
            if pd.notna(row.get('auc_mean')):
                print(f"  {row['model']:20s}  AUC: {row['auc_mean']:.3f} ± {row['auc_std']:.3f}")
            else:
                print(f"  {row['model']:20s}  {row.get('error', 'N/A')}")
    
    # Save results
    output_path = DATA_DIR / f"{args.experiment}_comprehensive_feature_comparison.csv"
    results.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")
    
    # Generate LaTeX
    latex = create_latex_table(results, args.experiment)
    latex_path = DATA_DIR / f"{args.experiment}_feature_comparison_table.tex"
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"LaTeX table saved to: {latex_path}")
    
    return results


if __name__ == '__main__':
    main()

