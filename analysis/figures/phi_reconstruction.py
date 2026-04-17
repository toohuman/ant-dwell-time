"""
Arrestant pheromone field reconstruction from tracked ant positions.

All ants deposit pheromone continuously (arrestant model), regardless of
behavioural state. The deposit/decay balance produces spatial accumulation
in areas with sustained ant traffic.
"""
import numpy as np
import pandas as pd
import h5py
import jax

import jax.numpy as jnp
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

from analysis.figures.pheromone_model import update_h1_pheromone_map
from analysis.config import DATA_DIR, EVENTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ArrestantPhiReconstructor:
    """
    Reconstructs pheromone field φ with arrestant pheromone model.
    
    All ants deposit pheromone continuously, regardless of state.
    This models substrate marking from normal walking behavior.
    """

    def __init__(self,
                 arena_radius: float = 650.0,
                 arena_center: Tuple[float, float] = (640.0, 640.0),
                 ant_length: float = 40.0,
                 grid_resolution: int = 200,
                 fps: float = 10.0,
                 deposition_rate: float = 1.0):
        """
        Initialize arrestant φ reconstruction.

        Args:
            arena_radius: Arena radius in pixels (default 650 for 1280x1024/1280 videos)
            arena_center: Arena center (x, y) in pixels. Default (640, 640).
            ant_length: Ant body length in pixels (approx 45px for 2.5mm?)
            grid_resolution: Grid cells per axis
            fps: Frame rate of data
            deposition_rate: Relative deposition rate per ant per frame
        """
        self.arena_radius = arena_radius
        self.arena_center = arena_center if arena_center else (640.0, 640.0)
        self.ant_length = ant_length
        self.grid_resolution = grid_resolution

        self.fps = fps
        self.dt = 1.0 / fps
        self.deposition_rate = deposition_rate

    def load_ant_trajectories(self, experiment: str, data_dir: Path) -> pd.DataFrame:
        """
        Load ant trajectory data from HDF5 and merge with event states.
        Uses REAL positions from processed trajectories, not interpolation.
        """
        # Paths
        h5_path = data_dir / "processed" / experiment / f"{experiment}_trajectories.h5"
        events_path = data_dir / "events" / f"{experiment}_events.parquet"

        if not h5_path.exists():
            raise FileNotFoundError(f"Trajectories H5 not found: {h5_path}")
        if not events_path.exists():
            raise FileNotFoundError(f"Events file not found: {events_path}")

        logger.info(f"Loading full trajectories from {h5_path}")
        
        # Load Events for state mapping
        events_df = pd.read_parquet(events_path).sort_values(['ant_id', 'frame'])
        
        # Load Trajectories
        trajectories = []
        with h5py.File(h5_path, 'r') as f:
            # Get sorted ant keys (ant_000, ant_001...)
            ant_keys = sorted([k for k in f.keys() if k.startswith('ant_')])
            
            for ant_key in ant_keys:
                try:
                    ant_id = int(ant_key.split('_')[1])
                except ValueError:
                    continue
                    
                # positions: (n_frames, 2)
                pos_dset = f[f"{ant_key}/positions"]
                positions = pos_dset[:]
                n_frames = len(positions)
                
                # Create base dataframe
                df = pd.DataFrame({
                    'frame': np.arange(n_frames),
                    'x': positions[:, 0],
                    'y': positions[:, 1],
                    'ant_id': ant_id,
                    'time': np.arange(n_frames) / self.fps
                })
                
                # Filter invalid positions (NaNs)
                valid_mask = ~np.isnan(df['x']) & ~np.isnan(df['y'])
                df = df[valid_mask].copy()
                
                if len(df) == 0:
                    continue
                
                df['state'] = 0
                ant_events = events_df[events_df['ant_id'] == ant_id]

                if len(ant_events) > 0:
                    first_event = ant_events.iloc[0]
                    df.loc[df['frame'] < first_event['frame'], 'state'] = first_event['prev_state']

                    for idx in range(len(ant_events) - 1):
                        curr_evt = ant_events.iloc[idx]
                        next_evt = ant_events.iloc[idx+1]
                        df.loc[(df['frame'] >= curr_evt['frame']) &
                               (df['frame'] < next_evt['frame']), 'state'] = curr_evt['new_state']

                    last_event = ant_events.iloc[-1]
                    df.loc[df['frame'] >= last_event['frame'], 'state'] = last_event['new_state']
                
                trajectories.append(df)
        
        full_df = pd.concat(trajectories, ignore_index=True)
        # Ensure correct types
        full_df['state'] = full_df['state'].astype(int)
        
        logger.info(f"Loaded {len(full_df)} frames for {len(ant_keys)} ants")
        return full_df

    def reconstruct_phi_timeline(self,
                                 trajectories: pd.DataFrame,
                                 tau_seconds: float,
                                 ell_body_lengths: float,
                                 max_frames: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reconstruct φ field with ALL ants depositing (arrestant model).

        Args:
            trajectories: DataFrame with ant positions and states over time
            tau_seconds: Decay time constant
            ell_body_lengths: Diffusion length in body lengths
            max_frames: Limit reconstruction to first N frames

        Returns:
            phi_maps: (n_frames, grid_resolution, grid_resolution) field evolution
            timestamps: (n_frames,) time points in seconds
        """
        traj = trajectories.copy()
        if max_frames is not None:
            max_frame = traj['frame'].min() + max_frames
            traj = traj[traj['frame'] < max_frame]

        min_frame = int(traj['frame'].min())
        max_frame = int(traj['frame'].max())
        n_frames = max_frame - min_frame + 1

        logger.info(f"Reconstructing ARRESTANT φ for frames {min_frame} to {max_frame} ({n_frames} frames)")
        logger.info(f"Parameters: τ={tau_seconds}s, ℓ={ell_body_lengths} BL")
        logger.info(f"ALL ants deposit pheromone (arrestant model)")

        frame_groups = {frame: group for frame, group in traj.groupby('frame')}

        # Pad positions to max_ants so JAX compiles the kernel once.
        max_ants = max(len(g) for g in frame_groups.values())
        arena_center = jnp.array(self.arena_center)

        phi_map = jnp.zeros((self.grid_resolution, self.grid_resolution), dtype=jnp.float32)
        phi_maps = []
        timestamps = []

        for frame_idx in range(n_frames):
            current_frame = min_frame + frame_idx
            frame_data = frame_groups.get(current_frame)

            if frame_data is None or len(frame_data) == 0:
                phi_map = self._apply_decay_only(phi_map, tau_seconds)
                phi_maps.append(np.array(phi_map))
                timestamps.append(current_frame / self.fps)
                continue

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
                self.dt,
                self.arena_radius,
                self.grid_resolution,
                self.ant_length
            )

            phi_maps.append(np.array(phi_map))
            timestamps.append(current_frame / self.fps)

            if frame_idx % 100 == 0:
                total_mass = np.sum(phi_map) * (2 * self.arena_radius / self.grid_resolution)**2
                logger.info(f"Frame {current_frame}: φ total mass = {total_mass:.3f}")

        phi_maps = np.array(phi_maps)
        timestamps = np.array(timestamps)

        logger.info(f"Completed arrestant φ reconstruction: {phi_maps.shape}")
        return phi_maps, timestamps

    def _apply_decay_only(self, phi_map: jnp.ndarray, tau_seconds: float) -> jnp.ndarray:
        """Apply only decay step (no deposition) for missing frames."""
        tau_frames = tau_seconds / self.dt
        decay_factor = jnp.exp(-1.0 / tau_frames)
        return phi_map * decay_factor

    def extract_phi_at_events(self,
                             phi_maps: np.ndarray,
                             timestamps: np.ndarray,
                             events: pd.DataFrame,
                             lag_frames: int = 3) -> pd.DataFrame:
        """Extract φ values at event locations with proper temporal lag."""
        logger.info(f"Extracting φ at {len(events)} events with {lag_frames}-frame lag")

        frame_to_idx = {int(ts * self.fps): idx for idx, ts in enumerate(timestamps)}
        phi_values = []

        for _, event in events.iterrows():
            event_frame = int(event['frame'])
            lagged_frame = event_frame - lag_frames

            if lagged_frame in frame_to_idx:
                phi_idx = frame_to_idx[lagged_frame]
                phi_map = phi_maps[phi_idx]

                # Need to center the event coordinates as well before mapping to grid
                # But wait, logic below assumes x goes from [-R, R]?
                # The formula (x + R) / (2R) implies x is in [-R, R].
                
                x, y = event['x'], event['y']
                
                # Shift to centered coordinates
                x_cent = x - self.arena_center[0]
                y_cent = y - self.arena_center[1]
                
                grid_x = int((x_cent + self.arena_radius) / (2 * self.arena_radius) * self.grid_resolution)
                grid_y = int((y_cent + self.arena_radius) / (2 * self.arena_radius) * self.grid_resolution)

                grid_x = np.clip(grid_x, 0, self.grid_resolution - 1)
                grid_y = np.clip(grid_y, 0, self.grid_resolution - 1)

                phi_value = phi_map[grid_y, grid_x]
            else:
                phi_value = 0.0

            phi_values.append(phi_value)

        events_with_phi = events.copy()
        events_with_phi['phi'] = phi_values

        logger.info(f"φ statistics: mean={np.mean(phi_values):.4f}, "
                   f"std={np.std(phi_values):.4f}, "
                   f"max={np.max(phi_values):.4f}")

        return events_with_phi


def generate_arrestant_phi(experiment: str = 'KA050',
                           tau: float = 60.0,
                           ell: float = 1.0,
                           max_frames: int = None,
                           lag_frames: int = 3):
    """Generate arrestant pheromone phi values at all events.

    Streams through frames holding only one phi_map at a time,
    extracting phi at event locations on the fly. Memory usage
    is O(grid_resolution^2) regardless of recording length.
    """
    logger.info("Generating arrestant phi for %s (tau=%.0fs, ell=%.1f BL)", experiment, tau, ell)

    output_dir = DATA_DIR / "phi_at_events"
    output_dir.mkdir(parents=True, exist_ok=True)

    reconstructor = ArrestantPhiReconstructor()

    logger.info("Loading ant trajectories for %s...", experiment)
    trajectories = reconstructor.load_ant_trajectories(experiment, DATA_DIR)
    logger.info("  Loaded %d trajectory frames", len(trajectories))

    events_path = EVENTS_DIR / f"{experiment}_events.parquet"
    events = pd.read_parquet(events_path)
    logger.info("  Loaded %d events", len(events))

    traj = trajectories.copy()
    min_frame = int(traj['frame'].min())
    max_frame_data = int(traj['frame'].max())
    if max_frames is not None:
        max_frame_data = min(max_frame_data, min_frame + max_frames - 1)
        traj = traj[traj['frame'] <= max_frame_data]
        events = events[events['frame'] <= max_frame_data]

    n_frames = max_frame_data - min_frame + 1
    logger.info("  Streaming %d frames (%d to %d)", n_frames, min_frame, max_frame_data)

    # Build lookup: for each lagged frame, which event indices need phi
    needed_frames = {}
    for evt_idx, event in events.iterrows():
        lagged = int(event['frame']) - lag_frames
        if lagged >= min_frame:
            needed_frames.setdefault(lagged, []).append(evt_idx)

    R = reconstructor.arena_radius
    cx, cy = reconstructor.arena_center
    G = reconstructor.grid_resolution

    frame_groups = {frame: group for frame, group in traj.groupby('frame')}

    # Fixed shape for JAX: pad positions to max_ants per frame so the
    # pheromone kernel compiles once and reuses the cached artifact.
    max_ants = max(len(g) for g in frame_groups.values())
    arena_center = jnp.array(reconstructor.arena_center)

    phi_map = jnp.zeros((G, G), dtype=jnp.float32)
    phi_values = pd.Series(0.0, index=events.index, dtype=float)

    for frame_offset in range(n_frames):
        current_frame = min_frame + frame_offset
        frame_data = frame_groups.get(current_frame)

        if frame_data is None or len(frame_data) == 0:
            phi_map = reconstructor._apply_decay_only(phi_map, tau)
        else:
            n = len(frame_data)
            positions = np.zeros((max_ants, 2), dtype=np.float32)
            positions[:n] = frame_data[['x', 'y']].values
            is_emitter_np = np.zeros(max_ants, dtype=bool)
            is_emitter_np[:n] = True

            positions_centered = jnp.asarray(positions) - arena_center
            is_emitter = jnp.asarray(is_emitter_np)

            phi_map = update_h1_pheromone_map(
                phi_map, positions_centered, is_emitter,
                tau, ell,
                reconstructor.dt, R, G, reconstructor.ant_length
            )

        # Extract phi at event locations that need this frame
        if current_frame in needed_frames:
            phi_np = np.array(phi_map)
            for evt_idx in needed_frames[current_frame]:
                row = events.loc[evt_idx]
                gx = int((row['x'] - cx + R) / (2 * R) * G)
                gy = int((row['y'] - cy + R) / (2 * R) * G)
                gx = np.clip(gx, 0, G - 1)
                gy = np.clip(gy, 0, G - 1)
                phi_values.loc[evt_idx] = phi_np[gy, gx]

        if frame_offset % 1000 == 0:
            total_mass = float(np.sum(phi_map)) * (2 * R / G) ** 2
            logger.info("Frame %d / %d: phi total mass = %.3f", current_frame, max_frame_data, total_mass)

    events_with_phi = events.copy()
    events_with_phi['phi'] = phi_values

    logger.info("phi statistics: mean=%.4f, std=%.4f, max=%.4f",
                phi_values.mean(), phi_values.std(), phi_values.max())

    logger.info("Residualizing phi against local density...")
    try:
        from analysis.models.phi_residualization import PhiResidualizer
        residualizer = PhiResidualizer()
        events_with_phi = residualizer.residualize_phi_against_features(
            events_with_phi,
            feature_columns=['local_density', 'frac_resting_neighbors']
        )
    except Exception as e:
        logger.warning("Residualization failed: %s", e)
        events_with_phi['phi_residual'] = events_with_phi['phi']

    output_path = output_dir / f"{experiment}_phi_arrestant_at_events.parquet"
    events_with_phi.to_parquet(output_path, index=False)
    logger.info("Saved to: %s", output_path)

    logger.info("Summary: %d events, phi mean=%.4f, std=%.4f",
                len(events_with_phi), events_with_phi['phi'].mean(), events_with_phi['phi'].std())
    if 'phi_residual' in events_with_phi.columns:
        logger.info("  phi_residual mean=%.4f, std=%.4f",
                    events_with_phi['phi_residual'].mean(), events_with_phi['phi_residual'].std())

    return events_with_phi


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, default='KA050')
    parser.add_argument('--tau', type=float, default=60.0)
    parser.add_argument('--ell', type=float, default=1.0)
    parser.add_argument('--max_frames', type=int, default=None)
    args = parser.parse_args()

    generate_arrestant_phi(args.experiment, args.tau, args.ell, args.max_frames)
