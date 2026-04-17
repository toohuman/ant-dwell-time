"""
Memory-efficient pipeline for processing raw ant tracking data.
Uses downsampling and HDF5 storage to reduce memory requirements.
"""

import pickle
import pandas as pd
import numpy as np
import h5py
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
import hydra
from omegaconf import DictConfig
from analysis.config import DATA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ProcessingConfig:
    """Configuration for data processing pipeline."""
    # Data paths
    raw_data_dir: str = str(DATA_DIR / "2023_2")
    processed_dir: str = str(DATA_DIR / "processed")
    features_dir: str = str(DATA_DIR / "features")
    events_dir: str = str(DATA_DIR / "events")
    
    # Data reduction
    target_fps: float = 10.0  # Downsample from 60fps to 10fps
    original_fps: float = 60.0
    downsample_factor: int = 6  # 60/10 = 6
    
    # Processing parameters
    pixel_to_mm: float = 0.083  # 10cm arena = ~1200 pixels
    ant_body_length_px: float = 30.0  # pixels
    
    # Interpolation (adjusted for lower fps)
    max_gap_frames: int = 10  # 1 second at 10fps
    smoothing_window: int = 5  # frames for Savitzky-Golay at 10fps
    
    # State segmentation
    min_rest_duration: float = 1.0  # seconds
    min_move_duration: float = 0.5  # seconds
    speed_threshold: float = 3.0  # pixels/frame at 10fps (adjusted from 0.5 at 60fps)
    
    # Track quality
    max_missing_percent: float = 70.0
    min_track_duration: float = 30.0  # seconds
    
    # Neighborhood
    neighborhood_radius: float = 1.5  # body lengths
    
    # Track linking
    max_link_distance: float = 100.0  # pixels
    max_link_frames: int = 20  # 2 seconds at 10fps
    
    # Storage
    use_compression: bool = True
    compression_level: int = 4  # 0-9, higher = more compression


class EfficientTrackProcessor:
    """Memory-efficient processor for ant tracking data."""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.experiments = {
            'KA050': {'ants': 50, 'date': '20230614'},
            'KB050': {'ants': 50, 'date': '20230615'},
            'KC048': {'ants': 48, 'date': '20230610'}
        }
    
    def downsample_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Downsample data to reduce memory usage.
        Uses mean pooling over windows to preserve smooth trajectories.
        """
        factor = self.config.downsample_factor
        
        # Group frames into windows and take mean
        # This preserves position better than simple decimation
        n_frames = len(data)
        n_windows = n_frames // factor
        
        downsampled_frames = []
        
        for i in range(n_windows):
            start_idx = i * factor
            end_idx = min(start_idx + factor, n_frames)
            
            # Take mean of positions in window (ignoring NaNs)
            window_data = data.iloc[start_idx:end_idx].mean(skipna=True)
            downsampled_frames.append(window_data)
        
        downsampled = pd.DataFrame(downsampled_frames)
        downsampled.index = np.arange(len(downsampled)) * factor
        
        logger.info(f"Downsampled from {len(data)} to {len(downsampled)} frames "
                   f"({self.config.original_fps}fps -> {self.config.target_fps}fps)")
        
        return downsampled
    
    def process_hour_chunk(self, file_path: Path, hour_offset: int) -> Dict[int, np.ndarray]:
        """
        Process a single hour file and return compact numpy arrays.
        
        Returns:
            Dictionary mapping ant_id to array of shape (n_frames, 2) for x,y positions
        """
        logger.info(f"Processing {file_path.name}")
        
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        # Downsample immediately to reduce memory
        data = self.downsample_data(data)
        
        # Extract trajectories as numpy arrays (more memory efficient)
        trajectories = {}
        ant_ids = set([col[0] for col in data.columns if isinstance(col, tuple)])
        
        for ant_id in ant_ids:
            if (ant_id, 'x') in data.columns and (ant_id, 'y') in data.columns:
                x = data[(ant_id, 'x')].values
                y = data[(ant_id, 'y')].values
                
                # Check data quality
                n_valid = np.sum(~np.isnan(x) & ~np.isnan(y))
                percent_valid = 100 * n_valid / len(x)
                
                if percent_valid > (100 - self.config.max_missing_percent):
                    # Store as compact array
                    positions = np.column_stack([x, y])
                    
                    # Add frame offset for this hour
                    frame_offset = hour_offset * len(data)
                    trajectories[ant_id] = {
                        'positions': positions,
                        'start_frame': frame_offset,
                        'percent_valid': percent_valid
                    }
        
        return trajectories
    
    def save_to_hdf5(self, trajectories: Dict, exp_name: str, output_file: Path):
        """
        Save trajectories to HDF5 format for efficient storage and loading.
        
        HDF5 structure:
        /experiment_name/
            metadata/
                fps
                downsample_factor
                n_ants
            ant_000/
                positions  (n_frames, 2)
                valid_mask (n_frames,)
                kinematics/
                    speed (n_frames,)
                    heading (n_frames,)
        """
        with h5py.File(output_file, 'w') as f:
            # Save metadata
            meta = f.create_group('metadata')
            meta.attrs['fps'] = self.config.target_fps
            meta.attrs['original_fps'] = self.config.original_fps
            meta.attrs['downsample_factor'] = self.config.downsample_factor
            meta.attrs['experiment'] = exp_name
            meta.attrs['n_ants'] = len(trajectories)
            meta.attrs['ant_body_length_px'] = self.config.ant_body_length_px
            
            # Save each ant's data
            for ant_id, traj_data in trajectories.items():
                ant_group = f.create_group(f'ant_{ant_id:03d}')
                
                # Positions
                positions = traj_data['positions']
                if self.config.use_compression:
                    ant_group.create_dataset(
                        'positions', 
                        data=positions,
                        compression='gzip',
                        compression_opts=self.config.compression_level
                    )
                else:
                    ant_group['positions'] = positions
                
                # Valid mask (where data is not NaN)
                valid_mask = ~np.isnan(positions[:, 0])
                ant_group['valid_mask'] = valid_mask
                
                # Calculate and store kinematics
                if 'kinematics' in traj_data:
                    kin_group = ant_group.create_group('kinematics')
                    for key, values in traj_data['kinematics'].items():
                        if self.config.use_compression:
                            kin_group.create_dataset(
                                key,
                                data=values,
                                compression='gzip',
                                compression_opts=self.config.compression_level
                            )
                        else:
                            kin_group[key] = values
                
                # Store metadata
                ant_group.attrs['percent_valid'] = traj_data.get('percent_valid', 0)
                ant_group.attrs['start_frame'] = traj_data.get('start_frame', 0)
        
        # Check file size
        file_size_mb = output_file.stat().st_size / (1024 * 1024)
        logger.info(f"Saved to {output_file} ({file_size_mb:.1f} MB)")
    
    def calculate_kinematics_efficient(self, positions: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate kinematics from position array.
        
        Args:
            positions: Array of shape (n_frames, 2) with x,y coordinates
        
        Returns:
            Dictionary with speed, heading, etc.
        """
        from scipy.signal import savgol_filter
        
        kinematics = {}
        
        # Get valid data mask
        valid = ~np.isnan(positions[:, 0])
        
        if np.sum(valid) < self.config.smoothing_window:
            # Not enough data
            n = len(positions)
            kinematics['speed'] = np.full(n, np.nan)
            kinematics['heading'] = np.full(n, np.nan)
            return kinematics
        
        # Smooth positions (only valid segments)
        smooth_x = positions[:, 0].copy()
        smooth_y = positions[:, 1].copy()
        
        # Apply Savitzky-Golay to valid segments
        valid_idx = np.where(valid)[0]
        if len(valid_idx) > self.config.smoothing_window:
            window = min(self.config.smoothing_window, len(valid_idx))
            if window % 2 == 0:
                window -= 1
            
            smooth_x[valid_idx] = savgol_filter(
                positions[valid_idx, 0], window, polyorder=3
            )
            smooth_y[valid_idx] = savgol_filter(
                positions[valid_idx, 1], window, polyorder=3
            )
        
        # Calculate velocity
        dx = np.diff(smooth_x, prepend=smooth_x[0])
        dy = np.diff(smooth_y, prepend=smooth_y[0])
        
        # Speed
        speed = np.sqrt(dx**2 + dy**2)
        kinematics['speed'] = speed
        
        # Heading
        heading = np.arctan2(dy, dx)
        
        # Fill heading during stops
        is_moving = speed > self.config.speed_threshold
        heading[~is_moving] = np.nan
        
        # Forward fill NaN headings
        mask = ~np.isnan(heading)
        if np.any(mask):
            idx = np.where(mask)[0]
            heading = np.interp(np.arange(len(heading)), idx, heading[idx])
        
        kinematics['heading'] = heading
        
        # Angular velocity
        angular_vel = np.diff(heading, prepend=heading[0])
        angular_vel = np.arctan2(np.sin(angular_vel), np.cos(angular_vel))
        kinematics['angular_velocity'] = angular_vel
        
        return kinematics
    
    def process_experiment(self, exp_name: str):
        """Process all data for one experiment with memory efficiency."""
        logger.info(f"Processing experiment {exp_name}")
        
        exp_info = self.experiments[exp_name]
        date = exp_info['date']
        
        # Process each hour separately to avoid loading all data at once
        all_trajectories = {}
        
        for hour in range(4):
            file_path = Path(self.config.raw_data_dir) / f"{exp_name}_10cm_5h_{date}_{hour}h.pkl"
            
            # Process this hour
            hour_trajectories = self.process_hour_chunk(file_path, hour)
            
            # Merge or link with existing trajectories
            for ant_id, traj_data in hour_trajectories.items():
                if ant_id not in all_trajectories:
                    all_trajectories[ant_id] = {
                        'positions': [],
                        'start_frames': [],
                        'percent_valid': []
                    }
                
                all_trajectories[ant_id]['positions'].append(traj_data['positions'])
                all_trajectories[ant_id]['start_frames'].append(traj_data['start_frame'])
                all_trajectories[ant_id]['percent_valid'].append(traj_data['percent_valid'])
        
        # Concatenate all hours for each ant
        final_trajectories = {}
        for ant_id, traj_parts in all_trajectories.items():
            # Concatenate position arrays
            positions = np.vstack(traj_parts['positions'])
            
            # Calculate overall validity
            percent_valid = np.mean(traj_parts['percent_valid'])
            
            # Calculate kinematics
            kinematics = self.calculate_kinematics_efficient(positions)
            
            final_trajectories[ant_id] = {
                'positions': positions,
                'kinematics': kinematics,
                'percent_valid': percent_valid,
                'start_frame': traj_parts['start_frames'][0]
            }
            
            logger.debug(f"Ant {ant_id}: {len(positions)} frames, {percent_valid:.1f}% valid")
        
        # Save to HDF5
        output_dir = Path(self.config.processed_dir) / exp_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / f'{exp_name}_trajectories.h5'
        self.save_to_hdf5(final_trajectories, exp_name, output_file)
        
        # Also save a lightweight summary CSV
        summary = []
        for ant_id, traj_data in final_trajectories.items():
            summary.append({
                'ant_id': ant_id,
                'n_frames': len(traj_data['positions']),
                'percent_valid': traj_data['percent_valid'],
                'mean_speed': np.nanmean(traj_data['kinematics']['speed']),
                'max_speed': np.nanmax(traj_data['kinematics']['speed'])
            })
        
        summary_df = pd.DataFrame(summary)
        summary_file = output_dir / f'{exp_name}_summary.csv'
        summary_df.to_csv(summary_file, index=False)
        
        logger.info(f"Saved summary to {summary_file}")
        
        return final_trajectories
    
    def process_all_experiments(self):
        """Process all experiments in the dataset."""
        for exp_name in self.experiments.keys():
            self.process_experiment(exp_name)


def load_trajectories_from_hdf5(file_path: Path, ant_ids: Optional[List[int]] = None) -> Dict:
    """
    Efficiently load trajectories from HDF5 file.
    
    Args:
        file_path: Path to HDF5 file
        ant_ids: Optional list of specific ant IDs to load
    
    Returns:
        Dictionary with trajectory data
    """
    trajectories = {}
    
    with h5py.File(file_path, 'r') as f:
        # Load metadata
        metadata = dict(f['metadata'].attrs)
        
        # Load ant data
        for ant_group_name in f.keys():
            if ant_group_name.startswith('ant_'):
                ant_id = int(ant_group_name.split('_')[1])
                
                # Skip if not requested
                if ant_ids is not None and ant_id not in ant_ids:
                    continue
                
                ant_group = f[ant_group_name]
                
                # Load positions
                positions = ant_group['positions'][:]
                valid_mask = ant_group['valid_mask'][:]
                
                # Load kinematics if present
                kinematics = {}
                if 'kinematics' in ant_group:
                    for key in ant_group['kinematics'].keys():
                        kinematics[key] = ant_group['kinematics'][key][:]
                
                trajectories[ant_id] = {
                    'positions': positions,
                    'valid_mask': valid_mask,
                    'kinematics': kinematics,
                    'metadata': dict(ant_group.attrs)
                }
    
    return {'trajectories': trajectories, 'metadata': metadata}


if __name__ == "__main__":
    # Run with efficient settings
    config = ProcessingConfig()
    processor = EfficientTrackProcessor(config)
    processor.process_all_experiments()