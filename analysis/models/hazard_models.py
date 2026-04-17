"""
Hazard models for stop/start transitions.

Uses incidence density sampling for risk sets, lagged covariates to prevent
leakage, and ant-level grouped cross-validation for AUC estimation.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import warnings
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import logging
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

# Paths
from analysis.config import DATA_DIR, EVENTS_DIR, FEATURES_DIR
RESULTS_DIR = DATA_DIR / "hazard_models_with_dwell"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
EXPERIMENTS = ["KA050", "KB050", "KC048"]
RANDOM_STATE = 42
N_JOBS = -1
LAG_FRAMES = 3  # Lag covariates by 3 frames (0.3s at 10fps) to prevent speed leakage
GUARD_FRAMES = 7  # Exclude next 7 frames (0.7s) for controls to respect minimum dwell
CONTROL_RATIO = 10  # 1:10 case:control ratio

# Trimmed feature sets (removing high VIF distance metrics)
# Note: dwell_time_lagged will be added to all models to capture duration-dependent hazards
FEATURE_SETS = {
    "density_only": ["local_density"],
    "neighbor_state": ["local_density", "frac_resting_neighbors"],
    "spatial": ["local_density", "frac_resting_neighbors", "speed_diff"],
    "alignment": ["local_density", "frac_resting_neighbors", "heading_dispersion"],
    "full": ["local_density", "frac_resting_neighbors", "speed_diff", "heading_dispersion"],
    "dwell_only": ["dwell_time_lagged"],
    "dwell_plus_density": ["dwell_time_lagged", "local_density"],
    "dwell_plus_full": ["dwell_time_lagged", "local_density", "frac_resting_neighbors", "speed_diff", "heading_dispersion"]
}

def load_event_data(experiment):
    """Load event and feature data"""
    logger.info(f"\nLoading data for {experiment}...")
    
    # Load events
    events_path = EVENTS_DIR / f"{experiment}_events.parquet"
    events = pd.read_parquet(events_path)
    
    # Load features  
    features_path = FEATURES_DIR / f"{experiment}_features.parquet"
    features = pd.read_parquet(features_path)
    
    logger.info(f"  Events shape: {events.shape}")
    logger.info(f"  Features shape: {features.shape}")
    logger.info(f"  Transition types: {events['transition'].value_counts().to_dict()}")
    
    return events, features

def reconstruct_state_timeline(events):
    """
    Reconstruct complete state timeline using run-length expansion per ant.
    For a transition at frame f, state at f is pre-transition; from f+1 forward it flips.
    Also computes dwell_time (frames since entering current state).
    """
    logger.info("    State timeline reconstruction...")

    out = []
    ant_ids = events['ant_id'].unique()
    for i, ant_id in enumerate(ant_ids):
        if i % 5 == 0 and i > 0:
            logger.info(f"      Processing ant {i+1}/{len(ant_ids)}...")

        ev = events.loc[events['ant_id'] == ant_id].sort_values('frame')
        if ev.empty:
            continue

        min_f = int(ev['frame'].min())
        max_f = int(ev['frame'].max())

        # transition frames where the flip happens *after* that frame
        t_frames = ev['frame'].to_numpy(dtype=np.int64)
        # starting state (pre first transition)
        cur = int(ev.iloc[0]['prev_state'])

        # segment boundaries: [start, f] inclusive has 'cur'; then flip; start = f+1
        seg_starts = []
        seg_ends   = []
        seg_states = []

        start = min_f
        for f in t_frames:
            seg_starts.append(start)
            seg_ends.append(f)        # inclusive
            seg_states.append(cur)
            # flip for next segment
            cur = 0 if cur == 1 else 1
            start = f + 1

        # tail segment
        if start <= max_f:
            seg_starts.append(start)
            seg_ends.append(max_f)
            seg_states.append(cur)

        # expand with dwell times
        frames_list = []
        states_list = []
        dwell_times_list = []

        for start, end, state in zip(seg_starts, seg_ends, seg_states):
            n_frames = end - start + 1
            frames_list.append(np.arange(start, end + 1, dtype=np.int64))
            states_list.append(np.full(n_frames, state, dtype=np.int8))
            # Dwell time increases from 0 to n_frames-1 within each segment
            dwell_times_list.append(np.arange(n_frames, dtype=np.int32))

        frames = np.concatenate(frames_list)
        states = np.concatenate(states_list)
        dwell_times = np.concatenate(dwell_times_list)

        out.append(pd.DataFrame({
            'ant_id': ant_id,
            'frame': frames,
            'state': states,
            'dwell_time': dwell_times
        }))

    tl = pd.concat(out, ignore_index=True)
    logger.info(f"    Reconstructed timeline for {len(ant_ids)} ants with dwell times")
    return tl

def create_lagged_features(features, events, lag_frames=LAG_FRAMES):
    """Create lagged features on a state_timeline backbone (state is never filled)."""
    logger.info(f"Creating features lagged by {lag_frames} frames...")
    state_timeline = reconstruct_state_timeline(events)

    feature_cols = [c for c in features.columns if c not in ['ant_id', 'frame', 'time']]
    # one big join
    df = state_timeline.merge(features.drop(columns=['time'], errors='ignore'),
                              on=['ant_id', 'frame'], how='left')
    # impute features only (bounded)
    if feature_cols:
        df[feature_cols] = df.groupby('ant_id', group_keys=False)[feature_cols]\
                             .apply(lambda g: g.ffill(limit=lag_frames).bfill(limit=1))
        for col in feature_cols:
            df[f"{col}_lagged"] = df.groupby('ant_id')[col].shift(lag_frames)

    # Add lagged dwell_time (duration-dependent covariate)
    df['dwell_time_lagged'] = df.groupby('ant_id')['dwell_time'].shift(lag_frames)

    keep = ['ant_id', 'frame', 'state', 'dwell_time_lagged'] + [f"{c}_lagged" for c in feature_cols]
    out = df[keep]
    logger.info(f"  Features after lagging: {len(out)} rows")
    logger.info(f"  State distribution: {out['state'].value_counts().to_dict()}")
    logger.info(f"  Dwell time stats: mean={out['dwell_time_lagged'].mean():.1f}, "
          f"median={out['dwell_time_lagged'].median():.1f}, max={out['dwell_time_lagged'].max()}")
    return out, state_timeline

def prepare_incidence_density_controls(events, features_lagged, state_timeline, event_type='stop', 
                                      controls_per_event=10, delta_frames=1, lag_frames=LAG_FRAMES):
    """
    Time-stratified incidence density sampling for robust risk set controls
    
    For each event at time te:
    1. Build risk set R(te) = all ants in same state at te  
    2. Exclude ants that transition in (te, te+Δ]
    3. Sample K controls from eligible ants
    4. Use covariates at te-lag_frames
    
    This guarantees controls by construction and avoids risk set depletion.
    
    Args:
        events: DataFrame with state transition events
        features_lagged: DataFrame with lagged features 
        event_type: 'stop' or 'start'
        controls_per_event: Number of controls to sample per event
        delta_frames: Event window (1 frame = 0.1s at 10fps)
        lag_frames: Lag for predictors (3 frames = 0.3s default)
    """
    logger.info(f"\nPreparing {event_type} hazard dataset with incidence density sampling...")
    logger.info(f"  Controls per event: {controls_per_event}")
    logger.info(f"  Event window (Δ): {delta_frames} frames ({delta_frames/10.0:.1f}s)")
    logger.info(f"  Predictor lag: {lag_frames} frames ({lag_frames/10.0:.1f}s)")
    
    # Preindex fast lookups
    features_idx = features_lagged.set_index(['ant_id', 'frame']).sort_index()

    available_by_frame = (
        features_lagged.groupby('frame')['ant_id']
        .apply(lambda s: set(s.values))
        .to_dict()
    )

    # Eligible state sets per frame (authoritative)
    moving_by_frame = (
        state_timeline[state_timeline['state'] == 1]
        .groupby('frame')['ant_id'].apply(lambda s: set(s.values)).to_dict()
    )
    resting_by_frame = (
        state_timeline[state_timeline['state'] == 0]
        .groupby('frame')['ant_id'].apply(lambda s: set(s.values)).to_dict()
    )

    # Transitioners per frame for this event type
    transition_type = 'move_to_rest' if event_type == 'stop' else 'rest_to_move'
    trans_by_frame = (
        events[events['transition'] == transition_type]
        .groupby('frame')['ant_id'].apply(lambda s: set(s.values)).to_dict()
    )

    # Quick coverage diagnostics (optional but very helpful)
    transition_type = 'move_to_rest' if event_type == 'stop' else 'rest_to_move'
    evt = events[events['transition'] == transition_type]
    if not evt.empty:
        event_coverage = np.mean([
            (aid in available_by_frame.get(te, set()))
            for aid, te in zip(evt['ant_id'].values, evt['frame'].values)
        ])
        logger.info(f"  Event-ant feature coverage at te: {event_coverage:.1%}")
    
    # Define event and eligible state mapping
    if event_type == 'stop':
        transition_type = 'move_to_rest'
        eligible_state = 1    # moving (ants at risk of stopping)
    else:
        transition_type = 'rest_to_move' 
        eligible_state = 0    # resting (ants at risk of starting)
    
    # Get target events
    target_events = events[events['transition'] == transition_type].copy()
    logger.info(f"  Processing {len(target_events)} {event_type} events...")
    
    all_samples = []
    events_attempted = 0
    events_successful = 0
    
    # Skip reason counters for debugging
    skip_no_risk_set = 0
    skip_only_event_ant = 0
    skip_no_controls = 0
    skip_no_event_features = 0
    skip_no_control_features = 0
    
    # Create RNG once to avoid bias from reseeding
    rng = np.random.default_rng(RANDOM_STATE)
    
    for _, event in target_events.iterrows():
        te = event['frame']  # Event time
        ant_id_event = event['ant_id']
        
        if events_attempted % 500 == 0:
            logger.info(f"    Processing event {events_attempted+1}/{len(target_events)}...")
        
        events_attempted += 1  # Count all attempts
        
        avail_ids = available_by_frame.get(te, set())

        # event ant must have features row
        if ant_id_event not in avail_ids:
            skip_no_event_features += 1
            continue

        ids_in_state = (moving_by_frame if eligible_state == 1 else resting_by_frame).get(te, set()).copy()
        ids_in_state.discard(ant_id_event)
        if not ids_in_state:
            skip_no_risk_set += 1
            continue

        # union of future transitioners in (te, te+Δ]
        if delta_frames == 1:
            future_transition_ants = trans_by_frame.get(te + 1, set())
        else:
            future_transition_ants = set().union(*(trans_by_frame.get(f, set())
                                                   for f in range(te + 1, te + delta_frames + 1)))

        ids_eligible = list((ids_in_state - future_transition_ants) & avail_ids)
        if not ids_eligible:
            skip_no_controls += 1
            continue

        n_controls = min(controls_per_event, len(ids_eligible))
        control_ant_ids = rng.choice(ids_eligible, size=n_controls, replace=False)

        # O(1) row grabs from MultiIndex
        try:
            event_row = features_idx.loc[(ant_id_event, te)]
        except KeyError:
            skip_no_event_features += 1
            continue

        control_rows = features_idx.loc[[(aid, te) for aid in control_ant_ids]]

        event_sample = event_row.copy()
        event_sample['ant_id'] = ant_id_event
        event_sample['frame'] = te
        event_sample['is_event'] = 1
        event_sample['strata'] = te
        event_sample['event_time'] = te
        all_samples.append(event_sample)

        for _, r in control_rows.reset_index().iterrows():
            s = r.copy()
            s['is_event'] = 0
            s['strata'] = te
            s['event_time'] = te
            all_samples.append(s)
        
        events_successful += 1
    
    if len(all_samples) == 0:
        raise ValueError("No valid samples generated - check data availability and lag settings")
    
    # Convert to DataFrame
    hazard_data = pd.DataFrame(all_samples)
    
    # Lock types to avoid floaty labels
    hazard_data['is_event'] = hazard_data['is_event'].astype(int)
    hazard_data['frame'] = hazard_data['frame'].astype(int)
    
    logger.info(f"  Final dataset: {len(hazard_data)} samples from {events_successful}/{events_attempted} events")
    logger.info(f"  Success rate: {events_successful/events_attempted*100:.1f}%")
    logger.info(f"  Event rate: {hazard_data['is_event'].mean():.3f}")
    logger.info(f"  Average controls per event: {(1/hazard_data['is_event'].mean() - 1):.1f}")
    
    # Report skip reasons for debugging
    logger.info(f"  Skip reasons: no_risk_set={skip_no_risk_set}, only_event_ant={skip_only_event_ant}, "
          f"no_controls={skip_no_controls}, no_event_features={skip_no_event_features}, "
          f"no_control_features={skip_no_control_features}")
    
    # Ensure state is authoritative (from state_timeline) before validation
    hazard_data = hazard_data.drop(columns=['state'], errors='ignore').merge(
        state_timeline[['ant_id', 'frame', 'state']],
        on=['ant_id', 'frame'],
        how='left'
    )
    
    # Validate state-specific controls
    expected_state = 1 if event_type == 'stop' else 0  # 1=moving, 0=resting
    controls = hazard_data[hazard_data['is_event'] == 0]
    if len(controls) > 0:
        wrong_state = controls['state'] != expected_state
        if wrong_state.any():
            n_wrong = wrong_state.sum()
            state_name = 'moving' if expected_state == 1 else 'resting'
            logger.info(f"  ERROR: Found {n_wrong} controls in wrong state for {event_type} model!")
            raise ValueError(f"Controls must be in '{state_name}' state for {event_type} model")
        else:
            state_name = 'moving' if expected_state == 1 else 'resting'
            logger.info(f"  PASS:Validation passed: All controls in correct '{state_name}' state")
    
    # Check for sufficient samples
    n_events = hazard_data['is_event'].sum()
    n_controls = len(hazard_data) - n_events
    logger.info(f"  Breakdown: {n_events} events, {n_controls} controls")
    
    if n_events < 50:
        logger.info(f"  WARNING: Only {n_events} events in final dataset - may affect model stability")
    
    if events_successful < events_attempted * 0.1:
        logger.info(f"  WARNING: Low success rate ({events_successful/events_attempted*100:.1f}%) - consider reducing lag or reducing delta")
    
    return hazard_data

def check_multicollinearity(data, feature_cols):
    """Calculate VIF to check multicollinearity"""
    # Mirror the modeling pipeline: impute with median instead of fillna(0)
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X = pd.DataFrame(imputer.fit_transform(data[feature_cols]), columns=feature_cols)
    
    # Calculate VIF for each feature
    vif_data = pd.DataFrame()
    vif_data["Feature"] = [f.replace("_lagged", "") for f in feature_cols]  # Clean names
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) 
                       for i in range(len(feature_cols))]
    
    # Add interpretation
    vif_data["Interpretation"] = vif_data["VIF"].apply(lambda x: 
        "Low" if x < 2.5 else "Moderate" if x < 5 else "High" if x < 10 else "Severe")
    
    return vif_data

def verify_lag_effectiveness(events, features, lag_frames=LAG_FRAMES):
    """
    Verify that lagging removes temporal leakage by checking T-minus profiles
    Compare pre-transition window mean against transition window mean
    """
    logger.info(f"  Verifying lag effectiveness (lag={lag_frames} frames)...")
    
    # Check speed_diff around transitions 
    if 'speed_diff' not in features.columns:
        logger.info("    No speed_diff column - skipping lag verification")
        return
        
    # Get stop events
    stop_events = events[events['transition'] == 'move_to_rest'].copy()
    
    profiles = []
    window = 15  # Extended window around transition
    
    for _, event in stop_events.iterrows():  # Process all events
        ant_id = event['ant_id']
        event_frame = event['frame']
        
        ant_features = features[features['ant_id'] == ant_id].copy()
        ant_window = ant_features[
            (ant_features['frame'] >= event_frame - window) &
            (ant_features['frame'] <= event_frame + window)
        ]
        
        if len(ant_window) < window:
            continue
            
        ant_window['t_relative'] = ant_window['frame'] - event_frame
        profiles.append(ant_window[['t_relative', 'speed_diff']])
    
    if profiles:
        profile_data = pd.concat(profiles, ignore_index=True)
        
        # Compare pre-transition window against transition window
        pre_window = profile_data[
            (profile_data['t_relative'] >= -lag_frames-5) & 
            (profile_data['t_relative'] <= -lag_frames-1)
        ]['speed_diff']
        
        transition_window = profile_data[
            (profile_data['t_relative'] >= 0) & 
            (profile_data['t_relative'] <= 4)
        ]['speed_diff']
        
        if len(pre_window) > 0 and len(transition_window) > 0:
            pre_mean = pre_window.mean()
            trans_mean = transition_window.mean()
            change = abs(trans_mean - pre_mean)
            
            if change > 0.3:  # Adjusted threshold for window comparison
                logger.info(f"    WARNING: Large speed_diff change between windows ({change:.2f})")
                logger.info(f"    Pre-transition: {pre_mean:.2f}, Transition: {trans_mean:.2f}")
                logger.info(f"    This suggests potential temporal leakage even with lag={lag_frames}")
            else:
                logger.info(f"    PASS:Lag appears effective (window change: {change:.2f})")
                logger.info(f"    Pre-transition: {pre_mean:.2f}, Transition: {trans_mean:.2f}")
        else:
            logger.info("    Could not verify lag effectiveness (insufficient data in windows)")
    else:
        logger.info("    Could not verify lag effectiveness (insufficient data)")

def fit_hazard_model_with_clustering(data, feature_set_name, feature_cols, natural_prevalence=None):
    """
    Fit logistic regression with proper grouped cross-validation
    Uses out-of-fold predictions for honest performance metrics
    Optionally calibrates metrics to natural prevalence
    """
    logger.info(f"\n  Fitting {feature_set_name} model with proper grouped CV...")

    # Prepare data
    # Only add "_lagged" suffix if not already present
    lagged_cols = [col if col.endswith('_lagged') else f"{col}_lagged" for col in feature_cols]
    X = data[lagged_cols].values  # Let pipeline imputer handle missing values
    y = data['is_event'].values
    groups = data['ant_id'].values
    
    n_ants = len(np.unique(groups))
    
    # Setup pipeline with imputation and scaling inside to prevent leakage
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('logit', LogisticRegression(solver='saga', penalty='elasticnet', 
                                    max_iter=2000, random_state=RANDOM_STATE))
    ])
    
    # Parameter grid for grid search
    param_grid = {
        'logit__C': np.logspace(-3, 2, 10),
        'logit__l1_ratio': [0.1, 0.5, 0.9]
    }
    
    # Setup stratified grouped cross-validation for balanced folds
    # Check distribution of positive/negative groups to avoid one-class folds
    gdf = pd.DataFrame({'g': groups, 'y': y}).groupby('g')['y'].max()
    n_pos_groups = int((gdf > 0).sum())
    n_neg_groups = int((gdf == 0).sum())
    
    # Sanity check: ensure event rows have proper ant_id (catches MultiIndex bugs)
    total_pos = int(y.sum())
    if total_pos > 0 and n_pos_groups == 0:
        raise RuntimeError("Found positives but n_pos_groups == 0. Check that event rows carry ant_id/frame.")
    
    # Ensure we don't ask for more folds than available positive/negative groups
    has_both_classes = (y.min() == 0) and (y.max() == 1)
    if not has_both_classes:
        n_splits = 2
    elif n_neg_groups == 0 or n_pos_groups == 0:
        n_splits = min(5, n_ants)
    else:
        n_splits = min(5, n_ants, max(2, min(n_pos_groups, n_neg_groups)))
    
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    logger.info(f"    Using {n_splits} folds (pos_groups={n_pos_groups}, neg_groups={n_neg_groups})")
    
    # Manual out-of-fold loop for honest metrics
    logger.info(f"    Running grouped CV with {cv.get_n_splits()} folds...")
    oof_preds = np.zeros(len(y))
    fold_models = []
    fold_scores = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
        logger.info(f"      Fold {fold_idx + 1}/{cv.get_n_splits()}")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Inner grid search on training fold with stratified grouping
        # Check if we have enough groups and classes for CV
        train_groups = groups[train_idx]
        unique_groups = len(np.unique(train_groups))
        unique_classes = len(np.unique(y_train))
        
        # Debug: Show fold composition
        logger.info(f"        Train samples: {len(y_train)}, Val samples: {len(y_val)}")
        logger.info(f"        Train events: {np.bincount(y_train.astype(int))}")
        logger.info(f"        Val events: {np.bincount(y_val.astype(int))}")
        
        if unique_groups < 6 or unique_classes < 2:
            if unique_classes < 2:
                logger.info(f"        One-class training fold; using DummyClassifier('prior') for this fold.")
                dummy = Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                    ('dummy', DummyClassifier(strategy='prior'))
                ])
                dummy.fit(X_train, y_train)
                # OOF preds from the dummy; skip best-C bookkeeping for this fold
                proba = dummy.predict_proba(X_val)
                classes = dummy.named_steps['dummy'].classes_
                
                if 1 in classes:
                    pos_idx = int(np.where(classes == 1)[0][0])
                    oof_preds[val_idx] = proba[:, pos_idx]
                else:
                    # No positive class present in training for this fold → predicted prob of class 1 is 0
                    oof_preds[val_idx] = np.zeros(len(X_val))
                try:
                    fold_auc = roc_auc_score(y_val, oof_preds[val_idx]) if len(np.unique(y_val)) > 1 else 0.5
                except ValueError:
                    fold_auc = 0.5
                fold_scores.append(fold_auc)
                logger.info(f"        Fold AUC: {fold_auc:.3f} (dummy)")
                continue  # move to next fold
            else:
                logger.info(f"        Using simple logistic model (two classes present).")
                simple_model = Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                    ('logit', LogisticRegression(C=1.0, penalty='l2', max_iter=2000,
                                               random_state=RANDOM_STATE, class_weight='balanced'))
                ])
                simple_model.fit(X_train, y_train)
                gs = simple_model
                gs.predict_proba = simple_model.predict_proba
        else:
            inner_cv = StratifiedGroupKFold(n_splits=min(3, unique_groups//2), shuffle=True, random_state=RANDOM_STATE)
            gs = GridSearchCV(pipe, param_grid, scoring='roc_auc', 
                             cv=inner_cv, refit=True, n_jobs=1, error_score='raise')
            
            try:
                # Fit with grouped inner CV
                gs.fit(X_train, y_train, groups=train_groups)
            except ValueError as e:
                if "only one class" in str(e):
                    logger.info(f"        CV failed due to class imbalance, using simple model")
                    simple_model = Pipeline([
                        ('imputer', SimpleImputer(strategy='median')),
                        ('scaler', StandardScaler()),
                        ('logit', LogisticRegression(C=1.0, penalty='l2', max_iter=2000, 
                                                   random_state=RANDOM_STATE))
                    ])
                    simple_model.fit(X_train, y_train)
                    gs = simple_model
                    gs.predict_proba = simple_model.predict_proba
                else:
                    raise e
        
        # Get out-of-fold predictions (robust to class ordering)
        proba = gs.predict_proba(X_val)
        classes_ = gs.classes_ if hasattr(gs, "classes_") else gs.named_steps['logit'].classes_
        pos_idx = int(np.where(classes_ == 1)[0][0])
        oof_preds[val_idx] = proba[:, pos_idx]
        
        # Track fold performance
        fold_auc = roc_auc_score(y_val, oof_preds[val_idx])
        fold_scores.append(fold_auc)
        
        if hasattr(gs, 'best_estimator_'):
            fold_models.append(gs.best_estimator_)
            best_C_fold = gs.best_params_['logit__C']
            best_l1_fold = gs.best_params_.get('logit__l1_ratio', 0.0)
        else:
            fold_models.append(gs)  # simple pipeline
            # Read params from the pipeline
            best_C_fold = gs.named_steps['logit'].C
            best_l1_fold = getattr(gs.named_steps['logit'], 'l1_ratio', 0.0)
        
        logger.info(f"        Fold AUC: {fold_auc:.3f}, Best C: {best_C_fold:.4f}")
    
    # Calculate honest out-of-fold metrics
    auc_oof = roc_auc_score(y, oof_preds)
    brier_oof = brier_score_loss(y, oof_preds)
    log_loss_oof = log_loss(y, oof_preds)
    auc_oof_std = np.std(fold_scores)
    
    # Refit final model on all data with best average params
    # Filter out dummy models when computing best hyperparameters
    valid_fold_models = [m for m in fold_models if 'logit' in m.named_steps]
    
    if valid_fold_models:
        best_C = np.median([m.named_steps['logit'].C for m in valid_fold_models])
        
        # Check if any models used L2-only (no l1_ratio attribute)
        l1_ratios = []
        for m in valid_fold_models:
            if hasattr(m.named_steps['logit'], 'l1_ratio'):
                l1_ratios.append(m.named_steps['logit'].l1_ratio)
    else:
        logger.info("    No valid fold models; using default L2(C=1.0) with class_weight='balanced'")
        best_C = 1.0
        l1_ratios = []
    
    if len(l1_ratios) > 0:
        # Some models used ElasticNet
        best_l1 = np.median(l1_ratios)
        final_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('logit', LogisticRegression(C=best_C, l1_ratio=best_l1, solver='saga',
                                        penalty='elasticnet', max_iter=2000, 
                                        random_state=RANDOM_STATE))
        ])
    else:
        # All models used L2-only
        logger.info("    Using L2 regularization for final model (sparse data)")
        final_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('logit', LogisticRegression(C=best_C, penalty='l2', max_iter=2000, 
                                        random_state=RANDOM_STATE))
        ])
    
    final_pipe.fit(X, y)
    
    # Get final model components
    scaler = final_pipe.named_steps['scaler']
    model = final_pipe.named_steps['logit']
    
    # Training predictions for comparison (but these are biased!)
    y_pred_train = final_pipe.predict_proba(X)[:, 1]
    auc_train = roc_auc_score(y, y_pred_train)
    
    # Calculate metrics
    metrics = {
        'feature_set': feature_set_name,
        'n_features': len(feature_cols),
        'n_samples': len(y),
        'n_ants': n_ants,
        'auc_train': auc_train,      # Biased training AUC
        'auc_oof': auc_oof,          # Honest out-of-fold AUC
        'auc_oof_std': auc_oof_std,  # Std across folds
        'brier_oof': brier_oof,      # Honest Brier score (case-control scale)
        'log_loss_oof': log_loss_oof, # Honest Log Loss
        'C': best_C,
        'l1_ratio': best_l1 if len(l1_ratios) > 0 else 0.0,
        # Keep old names for compatibility
        'auc_roc': auc_oof,          # Use honest OOF for main metric
        'auc_cv': auc_oof,
        'auc_cv_std': auc_oof_std,
        'brier_score': brier_oof
    }
    
    # Add calibrated metrics if natural prevalence provided
    if natural_prevalence is not None:
        sampled_event_rate = np.mean(y)
        calibrated_metrics = calculate_calibrated_metrics(
            y, oof_preds, natural_prevalence, sampled_event_rate
        )
        metrics['brier_calibrated'] = calibrated_metrics['brier_score_calibrated']
        metrics['mean_pred_cc'] = calibrated_metrics['mean_pred_prob_cc']
        metrics['mean_pred_calibrated'] = calibrated_metrics['mean_pred_prob_calibrated']
        metrics['natural_prevalence'] = natural_prevalence
        metrics['sampled_prevalence'] = sampled_event_rate
    
    # Get coefficients
    coef_dict = dict(zip(lagged_cols, model.coef_.ravel()))
    
    logger.info(f"    AUC-ROC (training/biased): {metrics['auc_train']:.3f}")
    logger.info(f"    AUC-ROC (OOF/honest): {metrics['auc_oof']:.3f} ± {metrics['auc_oof_std']:.3f}")
    logger.info(f"    Brier Score (OOF/case-control): {metrics['brier_oof']:.3f}")
    if natural_prevalence is not None:
        logger.info(f"    Brier Score (calibrated): {metrics['brier_calibrated']:.3f}")
        logger.info(f"    Mean predicted prob (CC): {metrics['mean_pred_cc']:.4f}")
        logger.info(f"    Mean predicted prob (calibrated): {metrics['mean_pred_calibrated']:.4f}")
    logger.info(f"    Best C: {metrics['C']:.4f}")
    logger.info(f"    Best L1 ratio: {metrics['l1_ratio']:.3f}")
    logger.info(f"    Ants: {n_ants}")
    
    return final_pipe, metrics, coef_dict, oof_preds

def calculate_confidence_intervals_clustered(model, X, y, ant_ids, n_bootstrap=100):
    """
    Calculate cluster-robust bootstrap confidence intervals for coefficients
    Bootstrap samples entire ants to account for within-ant correlation
    """
    logger.info(f"    Computing cluster-robust bootstrap CIs ({n_bootstrap} iterations)...")
    
    n_samples, n_features = X.shape
    coef_samples = []
    
    # Get unique ants and create ant-to-indices mapping
    unique_ants = np.unique(ant_ids)
    ant_to_indices = {ant: np.where(ant_ids == ant)[0] for ant in unique_ants}
    
    # Get optimal hyperparameters from fitted model
    C = model.C_[0] if hasattr(model, 'C_') else 1.0
    l1_ratio = model.l1_ratio_[0] if hasattr(model, 'l1_ratio_') else 0.5
    
    # Use local RNG to avoid global state pollution
    rng = np.random.default_rng(RANDOM_STATE)
    
    for i in range(n_bootstrap):
        if i % 100 == 0:
            logger.info(f"      Bootstrap iteration {i}/{n_bootstrap}")
            
        # Bootstrap sample ants (not individual observations)
        boot_ants = rng.choice(unique_ants, size=len(unique_ants), replace=True)
        
        # Get all indices for bootstrapped ants
        boot_indices = []
        for ant in boot_ants:
            boot_indices.extend(ant_to_indices[ant])
        
        boot_indices = np.array(boot_indices)
        X_boot = X[boot_indices]
        y_boot = y[boot_indices]
        
        # Skip if bootstrap sample is too small or all same class
        if len(X_boot) < 10 or len(np.unique(y_boot)) < 2:
            continue
        
        # Refit model with same hyperparameters (use LogisticRegression for speed)
        use_elastic = hasattr(model, "l1_ratio_")
        if use_elastic:
            model_boot = LogisticRegression(
                C=C, penalty='elasticnet', solver='saga', l1_ratio=l1_ratio,
                max_iter=1000, random_state=None
            )
        else:
            model_boot = LogisticRegression(
                C=C, penalty='l2', solver='lbfgs',
                max_iter=1000, random_state=None
            )
        
        try:
            model_boot.fit(X_boot, y_boot)
            coef_samples.append(model_boot.coef_[0])
        except:
            # If bootstrap sample fails, skip it
            continue
    
    if len(coef_samples) == 0:
        logger.info("      Warning: No bootstrap samples succeeded")
        # Return zeros if no bootstrap samples worked
        return np.zeros(n_features), np.zeros(n_features), np.ones(n_features)
    
    coef_samples = np.array(coef_samples)
    ci_lower = np.percentile(coef_samples, 2.5, axis=0)
    ci_upper = np.percentile(coef_samples, 97.5, axis=0)
    
    # Calculate p-values (two-tailed test against null hypothesis that coef = 0)
    p_values = []
    for i in range(n_features):
        # Use bootstrap distribution to compute p-value
        bootstrap_coefs = coef_samples[:, i]
        original_coef = model.coef_[i] if len(model.coef_.shape) == 1 else model.coef_[0][i]
        
        if len(bootstrap_coefs) == 0:
            p_values.append(1.0)
            continue
        
        # Two-tailed p-value: proportion of bootstrap samples more extreme than 0
        if original_coef >= 0:
            p_val = 2.0 * np.mean(bootstrap_coefs <= 0)
        else:
            p_val = 2.0 * np.mean(bootstrap_coefs >= 0)
        
        p_val = min(p_val, 1.0)  # Cap at 1.0
        p_values.append(p_val)
    
    logger.info(f"      Completed {len(coef_samples)} successful bootstrap samples")
    return ci_lower, ci_upper, np.array(p_values)

def calculate_natural_prevalence(events, features, event_type='stop', state_timeline=None):
    """
    Calculate the natural prevalence of events in the full time series
    
    CORRECT APPROACH: Properly reconstruct state timeline to count at-risk periods
    This is the scientifically rigorous method required for accurate calibration.
    
    Args:
        events: DataFrame with state transition events
        features: DataFrame with time series features
        event_type: 'stop' or 'start'
        
    Returns:
        Natural event rate per time step
    """
    # Map event type to transition format
    if event_type == 'stop':
        transition_type = 'move_to_rest'
        eligible_state = 'moving'  # Ants at risk of stopping
    else:
        transition_type = 'rest_to_move'
        eligible_state = 'resting'  # Ants at risk of starting
    
    # Count actual transitions
    n_events = len(events[events['transition'] == transition_type])
    
    # Use proper state reconstruction for accurate prevalence
    if state_timeline is None:
        logger.info("    Performing proper state timeline reconstruction for scientific accuracy...")
        state_timeline = reconstruct_state_timeline(events)
    else:
        logger.info("    Using provided state timeline for prevalence calculation...")
    
    # Count at-risk time points
    if eligible_state == 'moving':
        at_risk_frames = state_timeline[state_timeline['state'] == 1]
    else:
        at_risk_frames = state_timeline[state_timeline['state'] == 0]
    
    n_at_risk = len(at_risk_frames)
    
    # Calculate natural prevalence
    natural_prevalence = n_events / n_at_risk if n_at_risk > 0 else 0
    
    logger.info(f"    Natural prevalence calculation for {event_type} events:")
    logger.info(f"      Number of {transition_type} events: {n_events}")
    logger.info(f"      Number of at-risk timepoints ({eligible_state}): {n_at_risk}")
    logger.info(f"      Natural prevalence: {natural_prevalence:.6f} ({natural_prevalence*100:.4f}%)")
    
    return natural_prevalence

def correct_intercept_for_case_control(model, true_event_rate, sampled_event_rate):
    """
    Correct the intercept bias from case-control sampling
    
    Args:
        model: Fitted logistic regression model
        true_event_rate: True event rate in population
        sampled_event_rate: Event rate in case-control sample
        
    Returns:
        Corrected intercept value
    """
    # Calculate correction factor
    # Based on King & Zeng (2001) correction for rare events
    correction = np.log((true_event_rate / (1 - true_event_rate)) / 
                       (sampled_event_rate / (1 - sampled_event_rate)))
    
    # Apply correction to intercept
    corrected_intercept = (model.intercept_ if isinstance(model.intercept_, (int, float)) else model.intercept_[0]) + correction
    
    logger.info(f"    Intercept correction for case-control bias:")
    logger.info(f"      Original intercept: {model.intercept_ if isinstance(model.intercept_, (int, float)) else model.intercept_[0]:.3f}")
    logger.info(f"      True event rate: {true_event_rate:.4f}")
    logger.info(f"      Sampled event rate: {sampled_event_rate:.4f}")
    logger.info(f"      Correction: {correction:.3f}")
    logger.info(f"      Corrected intercept: {corrected_intercept:.3f}")
    
    return corrected_intercept

def recalibrate_probabilities(y_pred_proba, true_event_rate, sampled_event_rate):
    """
    Recalibrate predicted probabilities from case-control to natural prevalence
    
    Args:
        y_pred_proba: Predicted probabilities from case-control model
        true_event_rate: True event rate in population
        sampled_event_rate: Event rate in case-control sample
        
    Returns:
        Recalibrated probabilities
    """
    # Convert to odds
    odds_cc = y_pred_proba / (1 - y_pred_proba + 1e-10)
    
    # Apply correction factor
    correction_factor = (true_event_rate / (1 - true_event_rate)) / (sampled_event_rate / (1 - sampled_event_rate))
    odds_true = odds_cc * correction_factor
    
    # Convert back to probabilities
    prob_true = odds_true / (1 + odds_true)
    
    return prob_true

def calculate_calibrated_metrics(y_true, y_pred_proba_cc, true_event_rate, sampled_event_rate):
    """
    Calculate Brier score and other metrics on natural prevalence scale
    
    Args:
        y_true: True labels
        y_pred_proba_cc: Predicted probabilities from case-control model
        true_event_rate: True event rate in population
        sampled_event_rate: Event rate in case-control sample
        
    Returns:
        Dictionary of calibrated metrics
    """
    # Recalibrate probabilities
    y_pred_proba_calibrated = recalibrate_probabilities(
        y_pred_proba_cc, true_event_rate, sampled_event_rate
    )
    
    # Calculate metrics on calibrated scale
    brier_calibrated = brier_score_loss(y_true, y_pred_proba_calibrated)
    
    # Note: AUC is invariant to monotone transformations, so it doesn't change
    
    return {
        'brier_score_calibrated': brier_calibrated,
        'mean_pred_prob_cc': np.mean(y_pred_proba_cc),
        'mean_pred_prob_calibrated': np.mean(y_pred_proba_calibrated)
    }

def run_sensitivity_analysis(events, features, event_type='stop', 
                           delta_frames=[1, 2], lag_frames=[3, 5, 10], controls_per_event=[5, 10, 20]):
    """
    Run sensitivity analysis on incidence density sampling parameters
    
    Args:
        events: DataFrame with state transition events
        features: DataFrame with time series features
        event_type: 'stop' or 'start'
        delta_frames: List of event window sizes to test (frames)
        lag_frames: List of lag frame sizes to test
        controls_per_event: List of control ratios to test
        
    Returns:
        DataFrame with sensitivity results
    """
    logger.info(f"\n  Running sensitivity analysis for {event_type} events...")
    results = []
    
    for delta in delta_frames:
        for lag in lag_frames:
            for n_controls in controls_per_event:
                logger.info(f"\n    Testing delta={delta}, lag={lag}, controls={n_controls}...")
                
                # Create lagged features with specified lag
                features_lagged, state_timeline = create_lagged_features(features, events, lag)
                
                # Prepare incidence density controls with specified parameters
                hazard_data = prepare_incidence_density_controls(
                    events, features_lagged, state_timeline, event_type, 
                    controls_per_event=n_controls, delta_frames=delta, lag_frames=lag
                )
                
                # Calculate natural prevalence
                natural_prevalence = calculate_natural_prevalence(events, features, event_type, state_timeline)
                
                # Fit model with full feature set
                pipeline, metrics, _, _ = fit_hazard_model_with_clustering(
                    hazard_data, 'full', FEATURE_SETS['full'], natural_prevalence
                )
                
                # Store results
                result = {
                    'event_type': event_type,
                    'delta_frames': delta,
                    'lag_frames': lag,
                    'controls_per_event': n_controls,
                    'delta_seconds': delta / 10.0,  # Assuming 10 fps
                    'lag_seconds': lag / 10.0,
                    'auc_oof': metrics['auc_oof'],
                    'auc_oof_std': metrics['auc_oof_std'],
                    'brier_calibrated': metrics.get('brier_calibrated', metrics['brier_oof']),
                    'n_samples': metrics['n_samples'],
                    'natural_prevalence': natural_prevalence
                }
                results.append(result)
    
    sensitivity_df = pd.DataFrame(results)
    
    # Print summary
    logger.info(f"\n  Sensitivity Analysis Summary for {event_type} events:")
    logger.info("\n%s", sensitivity_df[['delta_frames', 'lag_frames', 'controls_per_event', 'auc_oof', 'auc_oof_std']].to_string(index=False))
    
    # Check stability
    auc_range = sensitivity_df['auc_oof'].max() - sensitivity_df['auc_oof'].min()
    logger.info(f"\n  AUC range across parameters: {auc_range:.3f}")
    if auc_range < 0.05:
        logger.info("  PASS:AUC is stable across parameter choices")
    else:
        logger.info("  WARNING:AUC varies significantly with parameter choices")
    
    return sensitivity_df

def create_t_minus_profiles(events, features, event_type='stop', window=50):
    """
    Create T-minus plots showing covariate trajectories around transitions
    """
    # Map to corrected event format
    if event_type == 'stop':
        transition_type = 'move_to_rest'  # Corrected format
    else:
        transition_type = 'rest_to_move'  # Corrected format
    
    # Get events
    event_data = events[events['transition'] == transition_type].copy()
    logger.info(f"  Found {len(event_data)} {event_type} events for T-minus profiles")
    
    # For each event, extract trajectory around it (sample for speed)
    profiles = []
    for _, event in event_data.iterrows():  # Process all events
        ant_id = event['ant_id']
        event_frame = event['frame']
        
        # Get ant's feature trajectory
        ant_features = features[features['ant_id'] == ant_id].copy()
        ant_features = ant_features[
            (ant_features['frame'] >= event_frame - window) &
            (ant_features['frame'] <= event_frame + window)
        ]
        
        if len(ant_features) < window * 0.2:  # Require only 20% coverage
            continue
            
        # Add time relative to event
        ant_features['t_relative'] = ant_features['frame'] - event_frame
        ant_features['event_id'] = f"{ant_id}_{event_frame}"
        profiles.append(ant_features)
    
    if not profiles:
        logger.info("  No valid T-minus profiles generated")
        return None
        
    profile_data = pd.concat(profiles, ignore_index=True)
    logger.info(f"  Generated T-minus profiles from {len(profiles)} events")
    return profile_data

def plot_t_minus_profiles(profile_data, save_path, event_type='stop'):
    """Plot trajectories of key covariates around transitions"""
    if profile_data is None:
        return
        
    key_features = ['speed_diff', 'frac_resting_neighbors', 'local_density']
    
    fig, axes = plt.subplots(1, len(key_features), figsize=(15, 4))
    
    for i, feature in enumerate(key_features):
        if feature not in profile_data.columns:
            continue
            
        # Calculate mean and CI across events
        grouped = profile_data.groupby('t_relative')[feature]
        mean_vals = grouped.mean()
        se_vals = grouped.sem()
        
        axes[i].plot(mean_vals.index / 10.0, mean_vals.values, 'b-', linewidth=2)
        axes[i].fill_between(
            mean_vals.index / 10.0,
            mean_vals.values - 1.96 * se_vals.values,
            mean_vals.values + 1.96 * se_vals.values,
            alpha=0.3
        )
        
        axes[i].axvline(x=0, color='red', linestyle='--', alpha=0.7)
        axes[i].set_xlabel('Time to transition (s)')
        axes[i].set_ylabel(feature.replace('_', ' ').title())
        axes[i].set_title(f'{feature} - {event_type} events')
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle(f'Covariate Trajectories Around {event_type.title()} Events', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main analysis pipeline"""
    
    all_results = []
    
    for experiment in EXPERIMENTS:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {experiment}")
        logger.info('='*60)
        
        # Load data
        events, features = load_event_data(experiment)
        
        # Create lagged features with state information
        features_lagged, state_timeline = create_lagged_features(features, events, LAG_FRAMES)
        
        # Create results directory
        exp_results_dir = RESULTS_DIR / experiment
        exp_results_dir.mkdir(exist_ok=True)
        
        # Process each event type
        for event_type in ['stop', 'start']:
            logger.info(f"\n--- {event_type.upper()} HAZARD MODELS ---")
            
            # Prepare incidence density control dataset
            hazard_data = prepare_incidence_density_controls(
                events, features_lagged, state_timeline, event_type, controls_per_event=10, 
                delta_frames=1, lag_frames=LAG_FRAMES
            )
            
            # Debug: Check hazard data distribution
            logger.info(f"\n  HAZARD DATA DIAGNOSTIC:")
            logger.info(f"    Total samples: {len(hazard_data)}")
            if len(hazard_data) > 0:
                logger.info(f"    Event distribution: {hazard_data['is_event'].value_counts().to_dict()}")
                logger.info(f"    Unique ants: {hazard_data['ant_id'].nunique()}")
                logger.info(f"    Frame range: {hazard_data['frame'].min()} - {hazard_data['frame'].max()}")
            else:
                logger.info(f"    WARNING: Empty hazard dataset!")
                continue
            
            # Save dataset
            hazard_data.to_parquet(exp_results_dir / f"{event_type}_hazard_data.parquet")
            
            # Verify lag effectiveness and check multicollinearity
            verify_lag_effectiveness(events, features, LAG_FRAMES)
            
            vif_data = check_multicollinearity(
                hazard_data, 
                [f"{col}_lagged" for col in FEATURE_SETS['full']]
            )
            logger.info(f"\n  VIF Analysis:")
            logger.info("\n%s", vif_data.to_string(index=False))
            vif_data.to_csv(exp_results_dir / f"{event_type}_vif_analysis.csv", index=False)
            
            # Check for high VIF values
            high_vif = vif_data[vif_data['VIF'] > 10]
            if len(high_vif) > 0:
                logger.info(f"  WARNING: Features with high VIF (>10): {', '.join(high_vif['Feature'].tolist())}")
            
            # Calculate natural prevalence for calibration
            natural_prevalence = calculate_natural_prevalence(events, features, event_type, state_timeline)
            
            # Test feature sets
            model_results = []
            best_auc = 0
            best_model = None
            
            for feature_set_name, feature_cols in FEATURE_SETS.items():
                pipeline, metrics, coef_dict, y_pred = fit_hazard_model_with_clustering(
                    hazard_data, feature_set_name, feature_cols, natural_prevalence
                )
                
                metrics['experiment'] = experiment
                metrics['event_type'] = event_type
                model_results.append(metrics)
                
                # Track best model
                if metrics['auc_roc'] > best_auc:
                    best_auc = metrics['auc_roc'] 
                    best_model = (pipeline, feature_cols, feature_set_name)
            
            # Save results
            if best_model:
                pipeline, feature_cols, feature_set_name = best_model
                logger.info(f"\n  Best model: {feature_set_name} (AUC: {best_auc:.3f})")
                
                # Calculate cluster-robust confidence intervals
                # Only add "_lagged" suffix if not already present
                lagged_cols = [col if col.endswith('_lagged') else f"{col}_lagged" for col in feature_cols]
                X = hazard_data[lagged_cols].values
                y = hazard_data['is_event'].values
                ant_ids = hazard_data['ant_id'].values
                
                # Use full preprocessing pipeline (imputer + scaler)
                preproc = pipeline[:-1]  # everything except 'logit'
                X_proc = preproc.transform(X)
                model = pipeline.named_steps['logit']
                
                # Calculate confidence intervals with ant-level clustering
                ci_lower, ci_upper, p_values = calculate_confidence_intervals_clustered(
                    model, X_proc, y, ant_ids, n_bootstrap=100
                )
                
                # Correct intercept for case-control bias using actual natural prevalence
                sampled_event_rate = hazard_data['is_event'].mean()
                corrected_intercept = correct_intercept_for_case_control(
                    model, natural_prevalence, sampled_event_rate
                )
                
                # Save best model
                model_data = {
                    'pipeline': pipeline,
                    'features': lagged_cols,
                    'feature_set': feature_set_name,
                    'experiment': experiment,
                    'event_type': event_type,
                    'methodology': 'corrected',
                    'lag_frames': LAG_FRAMES,
                    'control_ratio': CONTROL_RATIO,
                    'corrected_intercept': corrected_intercept
                }
                
                with open(exp_results_dir / f"{event_type}_best_model.pkl", 'wb') as f:
                    pickle.dump(model_data, f)
                
                # Create enhanced coefficient table
                # Ensure all arrays are 1D
                coef_values = model.coef_.flatten() if hasattr(model.coef_, 'flatten') else model.coef_
                coef_df = pd.DataFrame({
                    'feature': feature_cols,  # Original feature names
                    'coefficient': coef_values,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'p_value': p_values,
                    'odds_ratio': np.exp(coef_values),
                    'or_ci_lower': np.exp(ci_lower),
                    'or_ci_upper': np.exp(ci_upper),
                    'abs_coefficient': np.abs(coef_values)
                })
                coef_df = coef_df.sort_values('abs_coefficient', ascending=False)
                coef_df.to_csv(exp_results_dir / f"{event_type}_coefficients.csv", index=False)
                
                # Print significant results
                significant = coef_df[coef_df['p_value'] < 0.05]
                if len(significant) > 0:
                    logger.info(f"    Significant predictors (p < 0.05):")
                    for _, row in significant.iterrows():
                        logger.info(f"      {row['feature']}: beta={row['coefficient']:.3f}, p={row['p_value']:.3f}")
                else:
                    logger.info("    No significant predictors at p < 0.05")
            
            # Save model comparison
            comparison_df = pd.DataFrame(model_results)
            comparison_df.to_csv(exp_results_dir / f"{event_type}_model_comparison.csv", index=False)
            all_results.extend(model_results)
            
            # Create T-minus profiles
            logger.info(f"  Creating T-minus profiles...")
            profile_data = create_t_minus_profiles(events, features, event_type)
            if profile_data is not None:
                plot_t_minus_profiles(
                    profile_data, 
                    exp_results_dir / f"{event_type}_tminus_profiles.png",
                    event_type
                )
    
    # Save summary
    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(RESULTS_DIR / "all_model_comparisons.csv", index=False)
    
    # Print final summary
    logger.info("\n" + "="*60)
    logger.info("METHODOLOGY RESULTS")
    logger.info("="*60)
    
    # Compare performance - show both training and CV AUC
    pivot_train = summary_df.pivot_table(
        values='auc_roc', 
        index='experiment', 
        columns='event_type',
        aggfunc='max'
    )
    
    if 'auc_cv' in summary_df.columns:
        pivot_cv = summary_df.pivot_table(
            values='auc_cv', 
            index='experiment', 
            columns='event_type',
            aggfunc='max'
        )
        logger.info("\nBest Training AUC by experiment and event type:")
        logger.info(pivot_train.round(3))
        logger.info("\nBest Cross-Validation AUC by experiment and event type:")
        logger.info(pivot_cv.round(3))
        logger.info("\nNote: CV AUC provides more realistic performance estimates")
    else:
        logger.info("\nBest AUC by experiment and event type:")
        logger.info(pivot_train.round(3))
    
    logger.info(f"\nHazard model analysis complete!")
    logger.info(f"Results saved to: {RESULTS_DIR}")

if __name__ == "__main__":
    main()