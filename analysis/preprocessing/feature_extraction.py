"""
Feature extraction for Hypothesis 0 analysis.
Computes neighborhood features, spatial correlations, and clustering metrics.
"""

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class NeighborhoodFeatureExtractor:
    """Extract neighborhood-based features for ant behavior analysis."""
    
    def __init__(self,
                 body_length_px: float = 30.0,
                 neighborhood_radius_bl: float = 1.5,
                 fps: float = 10.0):
        """
        Initialize feature extractor.
        
        Args:
            body_length_px: Ant body length in pixels
            neighborhood_radius_bl: Neighborhood radius in body lengths
            fps: Frame rate
        """
        self.body_length = body_length_px
        self.neighborhood_radius = neighborhood_radius_bl * body_length_px
        self.fps = fps
    
    def extract_frame_features(self,
                               positions: np.ndarray,
                               states: np.ndarray,
                               headings: np.ndarray,
                               speeds: np.ndarray) -> Dict:
        """
        Extract features for all ants at a single time frame.
        
        Args:
            positions: (n_ants, 2) array of x,y positions
            states: (n_ants,) array of behavioral states (0=rest, 1=move)
            headings: (n_ants,) array of heading angles
            speeds: (n_ants,) array of speeds
        
        Returns:
            Dictionary of features for each ant
        """
        n_ants = len(positions)
        
        # Build KD-tree for efficient neighbor queries
        valid_mask = ~np.isnan(positions[:, 0])
        valid_positions = positions[valid_mask]
        
        if len(valid_positions) < 2:
            # Not enough ants for neighborhood features
            return {i: self._empty_features() for i in range(n_ants)}
        
        tree = KDTree(valid_positions)
        
        features = {}
        
        for ant_idx in range(n_ants):
            if not valid_mask[ant_idx]:
                features[ant_idx] = self._empty_features()
                continue
            
            pos = positions[ant_idx]
            
            # Find neighbors within radius
            neighbor_indices = tree.query_ball_point(pos, self.neighborhood_radius)
            neighbor_indices = [i for i in neighbor_indices if valid_mask[i] and i != ant_idx]
            
            if len(neighbor_indices) == 0:
                features[ant_idx] = self._empty_features()
                continue
            
            # Compute features
            feat = {}
            
            # Density features
            feat['local_density'] = len(neighbor_indices) / (np.pi * self.neighborhood_radius**2)
            feat['n_neighbors'] = len(neighbor_indices)
            
            # Neighbor state features
            neighbor_states = states[neighbor_indices]
            feat['n_resting_neighbors'] = np.sum(neighbor_states == 0)
            feat['n_moving_neighbors'] = np.sum(neighbor_states == 1)
            feat['frac_resting_neighbors'] = feat['n_resting_neighbors'] / len(neighbor_indices)
            feat['frac_moving_neighbors'] = feat['n_moving_neighbors'] / len(neighbor_indices)
            
            # Distance features
            neighbor_positions = positions[neighbor_indices]
            distances = np.linalg.norm(neighbor_positions - pos, axis=1)
            feat['nearest_neighbor_dist'] = np.min(distances)
            feat['mean_neighbor_dist'] = np.mean(distances)
            
            # Heading alignment
            if not np.isnan(headings[ant_idx]):
                neighbor_headings = headings[neighbor_indices]
                valid_headings = ~np.isnan(neighbor_headings)
                
                if np.any(valid_headings):
                    heading_diffs = neighbor_headings[valid_headings] - headings[ant_idx]
                    # Wrap to [-pi, pi]
                    heading_diffs = np.arctan2(np.sin(heading_diffs), np.cos(heading_diffs))
                    
                    feat['heading_alignment'] = np.mean(np.cos(heading_diffs))
                    feat['heading_dispersion'] = np.std(heading_diffs)
                else:
                    feat['heading_alignment'] = 0
                    feat['heading_dispersion'] = 0
            else:
                feat['heading_alignment'] = 0
                feat['heading_dispersion'] = 0
            
            # Speed correlation
            neighbor_speeds = speeds[neighbor_indices]
            valid_speeds = ~np.isnan(neighbor_speeds)
            if np.any(valid_speeds):
                feat['mean_neighbor_speed'] = np.mean(neighbor_speeds[valid_speeds])
                feat['speed_diff'] = speeds[ant_idx] - feat['mean_neighbor_speed']
            else:
                feat['mean_neighbor_speed'] = 0
                feat['speed_diff'] = 0
            
            features[ant_idx] = feat
        
        return features
    
    def _empty_features(self) -> Dict:
        """Return empty feature dictionary for invalid ants."""
        return {
            'local_density': 0,
            'n_neighbors': 0,
            'n_resting_neighbors': 0,
            'n_moving_neighbors': 0,
            'frac_resting_neighbors': 0,
            'frac_moving_neighbors': 0,
            'nearest_neighbor_dist': np.nan,
            'mean_neighbor_dist': np.nan,
            'heading_alignment': 0,
            'heading_dispersion': 0,
            'mean_neighbor_speed': 0,
            'speed_diff': 0
        }
    
    def extract_trajectory_features(self, trajectories: Dict) -> pd.DataFrame:
        """
        Extract features for all ants across all time frames.
        
        Args:
            trajectories: Dictionary of trajectory data
        
        Returns:
            DataFrame with features for each ant at each time
        """
        all_features = []
        
        # Get number of frames
        n_frames = max(len(traj['positions']) for traj in trajectories.values())
        
        for frame_idx in range(n_frames):
            # Collect data for this frame
            positions = []
            states = []
            headings = []
            speeds = []
            ant_ids = []
            
            for ant_id, traj in trajectories.items():
                if frame_idx < len(traj['positions']):
                    positions.append(traj['positions'][frame_idx])
                    
                    if 'states' in traj:
                        states.append(traj['states'][frame_idx])
                    else:
                        states.append(0)  # Default to resting
                    
                    if 'kinematics' in traj:
                        headings.append(traj['kinematics'].get('heading', [np.nan]*n_frames)[frame_idx])
                        speeds.append(traj['kinematics'].get('speed', [0]*n_frames)[frame_idx])
                    else:
                        headings.append(np.nan)
                        speeds.append(0)
                    
                    ant_ids.append(ant_id)
            
            if len(positions) > 0:
                positions = np.array(positions)
                states = np.array(states)
                headings = np.array(headings)
                speeds = np.array(speeds)
                
                # Extract features for this frame
                frame_features = self.extract_frame_features(positions, states, headings, speeds)
                
                # Add to list
                for i, ant_id in enumerate(ant_ids):
                    if i in frame_features:
                        feat_dict = frame_features[i].copy()
                        feat_dict['ant_id'] = ant_id
                        feat_dict['frame'] = frame_idx
                        feat_dict['time'] = frame_idx / self.fps
                        all_features.append(feat_dict)
        
        features_df = pd.DataFrame(all_features)
        logger.info(f"Extracted {len(features_df)} feature vectors")
        
        return features_df
    
    def extract_trajectory_features_sampled(self, trajectories: Dict, sample_interval: int = 10) -> pd.DataFrame:
        """
        Extract features for all ants across sampled time frames for efficiency.
        
        Args:
            trajectories: Dictionary of trajectory data
            sample_interval: Sample every Nth frame
        
        Returns:
            DataFrame with features for sampled frames
        """
        all_features = []
        
        # Get number of frames
        n_frames = max(len(traj['positions']) for traj in trajectories.values())
        
        # Sample frames for efficiency
        sample_frames = list(range(0, n_frames, sample_interval))
        logger.info(f"Processing {len(sample_frames)} sampled frames out of {n_frames}")
        
        for frame_idx in sample_frames:
            # Collect data for this frame
            positions = []
            states = []
            headings = []
            speeds = []
            ant_ids = []
            
            for ant_id, traj in trajectories.items():
                if frame_idx < len(traj['positions']):
                    positions.append(traj['positions'][frame_idx])
                    
                    if 'states' in traj:
                        states.append(traj['states'][frame_idx])
                    else:
                        states.append(0)  # Default to resting
                    
                    if 'kinematics' in traj:
                        headings.append(traj['kinematics'].get('heading', [np.nan]*n_frames)[frame_idx])
                        speeds.append(traj['kinematics'].get('speed', [0]*n_frames)[frame_idx])
                    else:
                        headings.append(np.nan)
                        speeds.append(0)
                    
                    ant_ids.append(ant_id)
            
            if len(positions) > 0:
                positions = np.array(positions)
                states = np.array(states)
                headings = np.array(headings)
                speeds = np.array(speeds)
                
                # Extract features for this frame
                frame_features = self.extract_frame_features(positions, states, headings, speeds)
                
                # Add to list
                for i, ant_id in enumerate(ant_ids):
                    if i in frame_features:
                        feat_dict = frame_features[i].copy()
                        feat_dict['ant_id'] = ant_id
                        feat_dict['frame'] = frame_idx
                        feat_dict['time'] = frame_idx / self.fps
                        all_features.append(feat_dict)
        
        features_df = pd.DataFrame(all_features)
        logger.info(f"Extracted {len(features_df)} feature vectors from sampled frames")
        
        return features_df


class ClusteringAnalyzer:
    """Analyze clustering patterns in ant colonies."""
    
    def __init__(self,
                 body_length_px: float = 30.0,
                 dbscan_eps_bl: float = 1.5,
                 dbscan_min_samples: int = 3):
        """
        Initialize clustering analyzer.

        Args:
            body_length_px: Ant body length in pixels
            dbscan_eps_bl: DBSCAN epsilon in body lengths (default 1.5, matching neighbourhood radius)
            dbscan_min_samples: Minimum samples for DBSCAN
        """
        self.body_length = body_length_px
        self.dbscan_eps = dbscan_eps_bl * body_length_px
        self.dbscan_min_samples = dbscan_min_samples
    
    def detect_clusters(self, positions: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Detect clusters using DBSCAN.
        
        Args:
            positions: (n_ants, 2) array of positions
        
        Returns:
            Cluster labels and statistics
        """
        # Filter valid positions
        valid_mask = ~np.isnan(positions[:, 0])
        valid_positions = positions[valid_mask]
        
        if len(valid_positions) < self.dbscan_min_samples:
            return np.full(len(positions), -1), {'n_clusters': 0}
        
        # Run DBSCAN
        clustering = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples)
        labels = clustering.fit_predict(valid_positions)
        
        # Map back to full array
        full_labels = np.full(len(positions), -1)
        full_labels[valid_mask] = labels
        
        # Compute statistics
        stats = self._compute_cluster_stats(valid_positions, labels)
        
        return full_labels, stats
    
    def _compute_cluster_stats(self, positions: np.ndarray, labels: np.ndarray) -> Dict:
        """Compute clustering statistics."""
        stats = {}
        
        # Number of clusters (excluding noise)
        unique_labels = set(labels[labels >= 0])
        stats['n_clusters'] = len(unique_labels)
        
        if stats['n_clusters'] == 0:
            stats['largest_cluster_size'] = 0
            stats['mean_cluster_size'] = 0
            stats['frac_in_clusters'] = 0
            return stats
        
        # Cluster sizes
        cluster_sizes = []
        for label in unique_labels:
            size = np.sum(labels == label)
            cluster_sizes.append(size)
        
        stats['largest_cluster_size'] = max(cluster_sizes)
        stats['mean_cluster_size'] = np.mean(cluster_sizes)
        stats['frac_in_clusters'] = np.sum(labels >= 0) / len(labels)
        
        # Largest cluster properties
        largest_label = list(unique_labels)[np.argmax(cluster_sizes)]
        largest_positions = positions[labels == largest_label]
        
        # Centroid
        centroid = np.mean(largest_positions, axis=0)
        stats['largest_cluster_centroid'] = centroid
        
        # Radius (mean distance from centroid)
        distances_from_centroid = np.linalg.norm(largest_positions - centroid, axis=1)
        stats['largest_cluster_radius'] = np.mean(distances_from_centroid)
        
        return stats
    
    def analyze_temporal_clusters(self, trajectories: Dict) -> pd.DataFrame:
        """
        Analyze clustering over time.
        
        Args:
            trajectories: Dictionary of trajectory data
        
        Returns:
            DataFrame with clustering statistics over time
        """
        n_frames = max(len(traj['positions']) for traj in trajectories.values())
        
        cluster_stats = []
        
        for frame_idx in range(0, n_frames, 10):  # Sample every 10 frames
            # Collect positions at this frame
            positions = []
            
            for ant_id, traj in trajectories.items():
                if frame_idx < len(traj['positions']):
                    positions.append(traj['positions'][frame_idx])
            
            if len(positions) > 0:
                positions = np.array(positions)
                labels, stats = self.detect_clusters(positions)
                
                stats['frame'] = frame_idx
                stats['time'] = frame_idx / 10.0  # Assuming 10 fps
                cluster_stats.append(stats)
        
        cluster_df = pd.DataFrame(cluster_stats)
        logger.info(f"Analyzed clustering for {len(cluster_df)} time points")
        
        return cluster_df


def compute_spatial_correlations(positions: np.ndarray, 
                                 max_distance: float = 300.0,
                                 n_bins: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute radial distribution function g(r).
    
    Args:
        positions: (n_ants, 2) array of positions
        max_distance: Maximum distance to consider
        n_bins: Number of distance bins
    
    Returns:
        Distance bins and g(r) values
    """
    # Filter valid positions
    valid_mask = ~np.isnan(positions[:, 0])
    valid_positions = positions[valid_mask]
    
    if len(valid_positions) < 2:
        return np.zeros(n_bins), np.zeros(n_bins)
    
    # Compute pairwise distances
    distances = pdist(valid_positions)
    
    # Create histogram
    bins = np.linspace(0, max_distance, n_bins + 1)
    hist, _ = np.histogram(distances, bins=bins)
    
    # Normalize by area of annulus
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_width = bins[1] - bins[0]
    
    # Area of each annulus
    areas = 2 * np.pi * bin_centers * bin_width
    
    # Normalize
    n_ants = len(valid_positions)
    density = n_ants / (np.pi * max_distance**2)  # Average density
    expected_count = areas * density * (n_ants - 1) / 2
    
    # Avoid division by zero
    expected_count[expected_count == 0] = 1
    
    g_r = hist / expected_count
    
    return bin_centers, g_r


def extract_event_features(trajectories: Dict, 
                          events_df: pd.DataFrame,
                          config: Dict) -> pd.DataFrame:
    """
    Extract features at state transition events for hazard modeling.
    
    Args:
        trajectories: Dictionary of trajectory data
        events_df: DataFrame of transition events
        config: Configuration parameters
    
    Returns:
        DataFrame with event features
    """
    extractor = NeighborhoodFeatureExtractor(
        body_length_px=config.get('ant_body_length_px', 30.0),
        neighborhood_radius_bl=config.get('neighborhood_radius', 1.5),
        fps=config.get('target_fps', 10.0)
    )
    
    event_features = []
    
    for _, event in events_df.iterrows():
        frame = int(event['frame'])
        ant_id = event['ant_id']
        
        # Collect data for this frame
        positions = []
        states = []
        headings = []
        speeds = []
        
        for other_id, traj in trajectories.items():
            if frame < len(traj['positions']):
                positions.append(traj['positions'][frame])
                
                if 'states' in traj:
                    states.append(traj['states'][frame])
                else:
                    states.append(0)
                
                if 'kinematics' in traj:
                    headings.append(traj['kinematics'].get('heading', [np.nan]*len(traj['positions']))[frame])
                    speeds.append(traj['kinematics'].get('speed', [0]*len(traj['positions']))[frame])
                else:
                    headings.append(np.nan)
                    speeds.append(0)
        
        if len(positions) > 0:
            positions = np.array(positions)
            states = np.array(states)
            headings = np.array(headings)
            speeds = np.array(speeds)
            
            # Extract features
            frame_features = extractor.extract_frame_features(positions, states, headings, speeds)
            
            # Find the ant's index in the arrays
            ant_idx = None
            for i, (other_id, _) in enumerate(trajectories.items()):
                if other_id == ant_id:
                    ant_idx = i
                    break
            
            if ant_idx is not None and ant_idx in frame_features:
                # Combine event info with features
                event_feat = event.to_dict()
                event_feat.update(frame_features[ant_idx])
                event_features.append(event_feat)
    
    event_features_df = pd.DataFrame(event_features)
    logger.info(f"Extracted features for {len(event_features_df)} events")
    
    return event_features_df