"""
Track linking module to handle discontinuities between hourly recordings.
Uses Hungarian algorithm to match tracks based on position and velocity.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class TrackLinker:
    """Link fragmented tracks across recording gaps."""
    
    def __init__(self, max_distance: float = 100.0, max_time_gap: float = 2.0):
        """
        Initialize track linker.
        
        Args:
            max_distance: Maximum distance (pixels) to consider for linking
            max_time_gap: Maximum time gap (seconds) to bridge
        """
        self.max_distance = max_distance
        self.max_time_gap = max_time_gap
    
    def compute_link_cost(self, 
                          end_state: Dict[str, float], 
                          start_state: Dict[str, float],
                          time_gap: float) -> float:
        """
        Compute cost of linking two track segments.
        
        Args:
            end_state: Last state of ending track (x, y, vx, vy)
            start_state: First state of starting track (x, y, vx, vy)
            time_gap: Time between segments (seconds)
        
        Returns:
            Link cost (lower is better match)
        """
        # Position distance
        dx = start_state['x'] - end_state['x']
        dy = start_state['y'] - end_state['y']
        position_dist = np.sqrt(dx**2 + dy**2)
        
        # Predicted position based on velocity
        if 'vx' in end_state and 'vy' in end_state:
            pred_x = end_state['x'] + end_state['vx'] * time_gap
            pred_y = end_state['y'] + end_state['vy'] * time_gap
            
            pred_dx = start_state['x'] - pred_x
            pred_dy = start_state['y'] - pred_y
            prediction_error = np.sqrt(pred_dx**2 + pred_dy**2)
        else:
            prediction_error = position_dist
        
        # Velocity similarity (if available)
        if all(k in end_state for k in ['vx', 'vy']) and \
           all(k in start_state for k in ['vx', 'vy']):
            dvx = start_state['vx'] - end_state['vx']
            dvy = start_state['vy'] - end_state['vy']
            velocity_diff = np.sqrt(dvx**2 + dvy**2)
        else:
            velocity_diff = 0
        
        # Combined cost
        cost = position_dist + 0.5 * prediction_error + 0.2 * velocity_diff
        
        # Penalty for large gaps
        if position_dist > self.max_distance:
            cost += 1000  # Large penalty
        
        return cost
    
    def link_tracks_between_hours(self, 
                                  tracks_hour1: Dict[int, pd.DataFrame],
                                  tracks_hour2: Dict[int, pd.DataFrame],
                                  fps: float = 60.0) -> Dict[int, int]:
        """
        Link tracks between consecutive hours.
        
        Args:
            tracks_hour1: Trajectories from first hour
            tracks_hour2: Trajectories from second hour
            fps: Frame rate
        
        Returns:
            Mapping from hour1 track IDs to hour2 track IDs
        """
        # Extract end states from hour1
        end_states = {}
        for track_id, traj in tracks_hour1.items():
            valid_mask = traj[['x', 'y']].notna().all(axis=1)
            if valid_mask.any():
                last_valid = traj[valid_mask].iloc[-1]
                end_states[track_id] = {
                    'x': last_valid['x'],
                    'y': last_valid['y'],
                    'vx': last_valid.get('vx', 0),
                    'vy': last_valid.get('vy', 0),
                    'frame': last_valid['frame']
                }
        
        # Extract start states from hour2
        start_states = {}
        for track_id, traj in tracks_hour2.items():
            valid_mask = traj[['x', 'y']].notna().all(axis=1)
            if valid_mask.any():
                first_valid = traj[valid_mask].iloc[0]
                start_states[track_id] = {
                    'x': first_valid['x'],
                    'y': first_valid['y'],
                    'vx': first_valid.get('vx', 0),
                    'vy': first_valid.get('vy', 0),
                    'frame': first_valid['frame']
                }
        
        # Build cost matrix
        end_ids = list(end_states.keys())
        start_ids = list(start_states.keys())
        
        n_end = len(end_ids)
        n_start = len(start_ids)
        
        # Handle size mismatch
        max_size = max(n_end, n_start)
        cost_matrix = np.full((max_size, max_size), 1e6)
        
        # Compute actual costs
        for i, end_id in enumerate(end_ids):
            for j, start_id in enumerate(start_ids):
                # Assume small time gap between recordings
                time_gap = 1.0 / fps  # One frame gap
                
                cost = self.compute_link_cost(
                    end_states[end_id],
                    start_states[start_id],
                    time_gap
                )
                cost_matrix[i, j] = cost
        
        # Solve assignment problem
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Extract valid links
        links = {}
        for i, j in zip(row_ind, col_ind):
            if i < n_end and j < n_start:
                end_id = end_ids[i]
                start_id = start_ids[j]
                
                # Only accept links below threshold
                if cost_matrix[i, j] < self.max_distance:
                    links[end_id] = start_id
                    logger.debug(f"Linked track {end_id} -> {start_id} (cost: {cost_matrix[i, j]:.2f})")
        
        logger.info(f"Successfully linked {len(links)} out of {n_end} tracks")
        
        return links
    
    def merge_linked_tracks(self,
                           all_tracks: List[Dict[int, pd.DataFrame]],
                           links: List[Dict[int, int]]) -> Dict[int, pd.DataFrame]:
        """
        Merge linked tracks across multiple hours.
        
        Args:
            all_tracks: List of track dictionaries for each hour
            links: List of link mappings between consecutive hours
        
        Returns:
            Merged tracks with consistent IDs
        """
        merged = {}
        used_tracks = set()
        
        # Start with tracks from first hour
        for track_id, traj in all_tracks[0].items():
            merged_traj = [traj]
            current_id = track_id
            
            # Follow links through subsequent hours
            for hour_idx in range(len(links)):
                if current_id in links[hour_idx]:
                    next_id = links[hour_idx][current_id]
                    if next_id in all_tracks[hour_idx + 1]:
                        merged_traj.append(all_tracks[hour_idx + 1][next_id])
                        used_tracks.add((hour_idx + 1, next_id))
                        current_id = next_id
                    else:
                        break
                else:
                    break
            
            # Concatenate all segments
            if len(merged_traj) > 0:
                merged[track_id] = pd.concat(merged_traj, ignore_index=True)
        
        # Add unlinked tracks from later hours
        new_id = max(merged.keys()) + 1 if merged else 0
        for hour_idx, tracks in enumerate(all_tracks[1:], 1):
            for track_id, traj in tracks.items():
                if (hour_idx, track_id) not in used_tracks:
                    merged[new_id] = traj
                    new_id += 1
        
        logger.info(f"Merged {len(all_tracks)} hours into {len(merged)} continuous tracks")
        
        return merged


def link_hourly_tracks(hourly_data: List[pd.DataFrame], 
                       config: dict) -> Dict[int, pd.DataFrame]:
    """
    Main function to link tracks across hourly recordings.
    
    Args:
        hourly_data: List of DataFrames for each hour
        config: Configuration parameters
    
    Returns:
        Dictionary of linked trajectories
    """
    linker = TrackLinker(
        max_distance=config.get('max_link_distance', 100.0),
        max_time_gap=config.get('max_link_frames', 120) / config.get('fps', 60.0)
    )
    
    # Extract tracks from each hour
    all_hour_tracks = []
    for hour_data in hourly_data:
        # Extract individual tracks (implementation depends on data format)
        tracks = extract_tracks_from_dataframe(hour_data)
        all_hour_tracks.append(tracks)
    
    # Link consecutive hours
    all_links = []
    for i in range(len(all_hour_tracks) - 1):
        links = linker.link_tracks_between_hours(
            all_hour_tracks[i],
            all_hour_tracks[i + 1],
            fps=config.get('fps', 60.0)
        )
        all_links.append(links)
    
    # Merge linked tracks
    merged_tracks = linker.merge_linked_tracks(all_hour_tracks, all_links)
    
    return merged_tracks


def extract_tracks_from_dataframe(data: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    """Extract individual ant tracks from multi-column DataFrame."""
    tracks = {}
    
    # Get unique ant IDs from column structure
    ant_ids = set([col[0] for col in data.columns if isinstance(col, tuple)])
    
    for ant_id in ant_ids:
        if (ant_id, 'x') in data.columns and (ant_id, 'y') in data.columns:
            track = pd.DataFrame({
                'frame': data.index,
                'x': data[(ant_id, 'x')].values,
                'y': data[(ant_id, 'y')].values
            })
            
            # Only keep if has some valid data
            if track[['x', 'y']].notna().any().any():
                tracks[ant_id] = track
    
    return tracks