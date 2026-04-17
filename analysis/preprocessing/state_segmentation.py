"""
Hidden Semi-Markov Model for behavioral state segmentation.
Segments ant trajectories into move/rest states based on speed.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class HiddenSemiMarkovModel:
    """
    Hidden Semi-Markov Model for move/rest state segmentation.
    
    States:
        0: Resting
        1: Moving
    """
    
    def __init__(self, 
                 min_rest_duration: float = 1.0,
                 min_move_duration: float = 0.5,
                 speed_threshold: float = 3.0,
                 fps: float = 10.0):
        """
        Initialize HSMM.
        
        Args:
            min_rest_duration: Minimum duration for rest state (seconds)
            min_move_duration: Minimum duration for move state (seconds)
            speed_threshold: Speed threshold for initial state estimation
            fps: Frame rate of data
        """
        self.min_rest_frames = int(min_rest_duration * fps)
        self.min_move_frames = int(min_move_duration * fps)
        self.speed_threshold = speed_threshold
        self.fps = fps
        
        # Model parameters (will be learned)
        self.transition_probs = np.array([[0.95, 0.05],  # P(stay rest | rest), P(move | rest)
                                          [0.1, 0.9]])     # P(rest | move), P(stay move | move)
        
        # Emission parameters (speed distributions for each state)
        self.emission_params = {
            0: {'mean': 0.5, 'std': 0.5},  # Rest: low speed
            1: {'mean': 5.0, 'std': 2.0}   # Move: higher speed
        }
        
        # Duration parameters (Gamma distribution)
        self.duration_params = {
            0: {'shape': 2.0, 'scale': fps * 2.0},  # Rest: longer durations
            1: {'shape': 2.0, 'scale': fps * 1.0}   # Move: shorter durations
        }
    
    def emission_prob(self, speed: float, state: int) -> float:
        """
        Calculate emission probability P(speed | state).
        
        Uses log-normal distribution for speeds.
        """
        params = self.emission_params[state]
        
        # Use log-normal for speed (always positive)
        if speed <= 0:
            speed = 1e-6
        
        # Log-normal parameters
        mu = np.log(params['mean'])
        sigma = params['std'] / params['mean']  # Coefficient of variation
        
        return stats.lognorm.pdf(speed, s=sigma, scale=np.exp(mu))
    
    def duration_prob(self, duration: int, state: int) -> float:
        """
        Calculate duration probability P(duration | state).
        
        Uses Gamma distribution for durations.
        """
        params = self.duration_params[state]
        
        # Enforce minimum durations
        min_duration = self.min_rest_frames if state == 0 else self.min_move_frames
        if duration < min_duration:
            return 0.0
        
        return stats.gamma.pdf(duration, a=params['shape'], scale=params['scale'])
    
    def viterbi_segmentation(self, speeds: np.ndarray) -> np.ndarray:
        """
        Perform Viterbi decoding to find most likely state sequence.
        Simplified version using threshold-based segmentation with duration constraints.
        
        Args:
            speeds: Array of speed values
        
        Returns:
            Array of states (0=rest, 1=move)
        """
        n_frames = len(speeds)
        
        # Handle NaN values
        valid_mask = ~np.isnan(speeds)
        if not np.any(valid_mask):
            return np.zeros(n_frames, dtype=int)
        
        # Simple threshold-based initial segmentation
        states = np.zeros(n_frames, dtype=int)
        states[speeds > self.speed_threshold] = 1
        
        # Fill NaN regions with nearest valid state
        for i in range(n_frames):
            if not valid_mask[i]:
                if i > 0:
                    states[i] = states[i-1]
                elif i < n_frames - 1:
                    # Find next valid
                    for j in range(i+1, n_frames):
                        if valid_mask[j]:
                            states[i] = states[j]
                            break
        
        # Apply minimum duration constraints
        states = self._enforce_minimum_durations(states)
        
        return states
    
    
    def _enforce_minimum_durations(self, states: np.ndarray) -> np.ndarray:
        """Post-process states to enforce minimum duration constraints."""
        result = states.copy()
        n = len(states)
        
        i = 0
        while i < n:
            current_state = result[i]
            
            # Find duration of current segment
            j = i + 1
            while j < n and result[j] == current_state:
                j += 1
            
            duration = j - i
            min_duration = self.min_rest_frames if current_state == 0 else self.min_move_frames
            
            # If segment is too short, try to merge with neighbors
            if duration < min_duration:
                # Look at neighbors
                prev_state = result[i-1] if i > 0 else None
                next_state = result[j] if j < n else None
                
                # Merge with longer neighbor
                if prev_state is not None and prev_state == next_state:
                    # Merge with surrounding state
                    result[i:j] = prev_state
                elif duration < min_duration // 2:
                    # Very short - just merge with previous
                    if i > 0:
                        result[i:j] = prev_state
                    elif j < n:
                        result[i:j] = next_state
            
            i = j
        
        return result
    
    def fit(self, speeds: np.ndarray, states: Optional[np.ndarray] = None):
        """
        Fit model parameters using EM algorithm or from labeled data.
        
        Args:
            speeds: Array of speed values
            states: Optional array of known states for supervised learning
        """
        valid_mask = ~np.isnan(speeds)
        valid_speeds = speeds[valid_mask]
        
        if states is not None:
            # Supervised learning from labeled states
            valid_states = states[valid_mask]
            
            # Estimate emission parameters
            for state in [0, 1]:
                state_speeds = valid_speeds[valid_states == state]
                if len(state_speeds) > 0:
                    self.emission_params[state]['mean'] = np.mean(state_speeds)
                    self.emission_params[state]['std'] = np.std(state_speeds)
            
            # Estimate transition probabilities
            for i in range(2):
                for j in range(2):
                    transitions = np.sum((valid_states[:-1] == i) & (valid_states[1:] == j))
                    total = np.sum(valid_states[:-1] == i)
                    if total > 0:
                        self.transition_probs[i, j] = transitions / total
        else:
            # Unsupervised learning using simple threshold initialization
            initial_states = (valid_speeds > self.speed_threshold).astype(int)
            
            # Estimate parameters from initial segmentation
            for state in [0, 1]:
                state_speeds = valid_speeds[initial_states == state]
                if len(state_speeds) > 0:
                    self.emission_params[state]['mean'] = np.mean(state_speeds)
                    self.emission_params[state]['std'] = np.std(state_speeds)
        
        logger.info(f"Fitted HSMM parameters:")
        logger.info(f"  Rest: mean speed = {self.emission_params[0]['mean']:.2f}")
        logger.info(f"  Move: mean speed = {self.emission_params[1]['mean']:.2f}")


def segment_trajectories(trajectories: Dict, config: Dict) -> Dict:
    """
    Segment all trajectories into move/rest states.
    
    Args:
        trajectories: Dictionary of trajectory data
        config: Configuration parameters
    
    Returns:
        Dictionary with added state information
    """
    hsmm = HiddenSemiMarkovModel(
        min_rest_duration=config.get('min_rest_duration', 1.0),
        min_move_duration=config.get('min_move_duration', 0.5),
        speed_threshold=config.get('speed_threshold', 3.0),
        fps=config.get('target_fps', 10.0)
    )
    
    # Collect all speeds for parameter fitting
    all_speeds = []
    for ant_id, traj_data in trajectories.items():
        if 'kinematics' in traj_data and 'speed' in traj_data['kinematics']:
            all_speeds.extend(traj_data['kinematics']['speed'])
    
    # Fit model parameters
    all_speeds = np.array(all_speeds)
    hsmm.fit(all_speeds)
    
    # Segment each trajectory
    segmented = {}
    for ant_id, traj_data in trajectories.items():
        if 'kinematics' in traj_data and 'speed' in traj_data['kinematics']:
            speeds = traj_data['kinematics']['speed']
            
            # Perform segmentation
            states = hsmm.viterbi_segmentation(speeds)
            
            # Add to trajectory data
            traj_data['states'] = states
            
            # Calculate state statistics
            n_frames = len(states)
            n_rest = np.sum(states == 0)
            n_move = np.sum(states == 1)
            
            traj_data['state_stats'] = {
                'percent_resting': 100 * n_rest / n_frames,
                'percent_moving': 100 * n_move / n_frames,
                'n_transitions': np.sum(np.diff(states) != 0)
            }
            
            logger.debug(f"Ant {ant_id}: {traj_data['state_stats']['percent_moving']:.1f}% moving")
        
        segmented[ant_id] = traj_data
    
    return segmented


def extract_state_events(trajectories: Dict, fps: float = 10.0) -> pd.DataFrame:
    """
    Extract state transition events for hazard modeling.
    
    Args:
        trajectories: Dictionary with segmented trajectories
        fps: Frame rate
    
    Returns:
        DataFrame with transition events
    """
    events = []
    
    for ant_id, traj_data in trajectories.items():
        if 'states' not in traj_data:
            continue
        
        states = traj_data['states']
        positions = traj_data['positions']
        
        # Find state transitions
        transitions = np.where(np.diff(states) != 0)[0] + 1
        
        for t in transitions:
            if t >= len(states):
                continue
            
            prev_state = states[t-1]
            new_state = states[t]
            
            # Get position and kinematics at transition
            x, y = positions[t]
            
            event = {
                'ant_id': ant_id,
                'frame': t,
                'time': t / fps,
                'transition': f"{'rest' if prev_state == 0 else 'move'}_to_{'rest' if new_state == 0 else 'move'}",
                'x': x,
                'y': y,
                'prev_state': prev_state,
                'new_state': new_state
            }
            
            # Add kinematics if available
            if 'kinematics' in traj_data:
                for key in ['speed', 'heading', 'angular_velocity']:
                    if key in traj_data['kinematics']:
                        event[key] = traj_data['kinematics'][key][t]
            
            events.append(event)
    
    events_df = pd.DataFrame(events)
    logger.info(f"Extracted {len(events_df)} transition events")
    
    return events_df