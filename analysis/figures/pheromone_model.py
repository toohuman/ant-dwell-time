"""
Pheromone field model: deposition, diffusion, and decay on a grid.

Extracted from simulation/ant_simulation.py for standalone use in
the analysis pipeline. These functions reconstruct a hypothetical
stigmergic pheromone field from observed ant positions.
"""

import jax
import jax.numpy as jnp
from functools import partial


@partial(jax.jit, static_argnames=('size',))
def create_circular_mask(size, radius_cells):
    """Creates a circular mask of a given size and radius."""
    center = (size - 1) / 2.0
    x = jnp.arange(size) - center
    y = jnp.arange(size) - center
    xx, yy = jnp.meshgrid(x, y)
    distances_sq = xx**2 + yy**2
    mask = distances_sq <= radius_cells**2
    return mask.astype(jnp.float32)


@partial(jax.jit, static_argnames=('grid_resolution'))
def pos_to_grid_idx(position, arena_radius, grid_resolution):
    """Converts world coordinates (x, y) to grid indices (row, col)."""
    idx = (position + arena_radius) / (2 * arena_radius) * grid_resolution + 1e-6
    idx_clipped = jnp.clip(idx, 0, grid_resolution - 1)
    return idx_clipped.astype(jnp.int32)


def h1_pheromone_deposition_fixed_stencil(positions, is_emitter, deposition_rate_per_ant,
                                          arena_radius, grid_resolution, deposition_radius_cells):
    """
    H1 pheromone deposition with fixed stencil (0.25 BL radius) for unit-mass normalization.
    Each stopped ant deposits uniformly over a fixed circular region.
    """
    num_ants = positions.shape[0]

    grid_indices = pos_to_grid_idx(positions, arena_radius, grid_resolution)

    stencil_size = 2 * deposition_radius_cells + 1
    circular_mask = create_circular_mask(stencil_size, deposition_radius_cells)
    circular_mask = circular_mask / jnp.sum(circular_mask)

    deposition_grid = jnp.zeros((grid_resolution, grid_resolution), dtype=jnp.float32)

    def add_ant_deposition(grid, ant_idx):
        def add_contribution():
            center_row, center_col = grid_indices[ant_idx, 0], grid_indices[ant_idx, 1]

            dr_array = jnp.arange(stencil_size) - deposition_radius_cells
            dc_array = jnp.arange(stencil_size) - deposition_radius_cells
            dr_grid, dc_grid = jnp.meshgrid(dr_array, dc_array, indexing='ij')

            r_grid = (center_row + dr_grid) % grid_resolution
            c_grid = (center_col + dc_grid) % grid_resolution

            contribution = circular_mask * deposition_rate_per_ant
            updated_grid = grid.at[r_grid, c_grid].add(contribution)
            return updated_grid

        def no_contribution():
            return grid

        return jax.lax.cond(is_emitter[ant_idx], add_contribution, no_contribution)

    def scan_body(carry, ant_idx):
        updated_grid = add_ant_deposition(carry, ant_idx)
        return updated_grid, None

    final_grid, _ = jax.lax.scan(scan_body, deposition_grid, jnp.arange(num_ants))
    return final_grid


@jax.jit
def h1_diffusion_decay_step(pheromone_map, tau_frames, ell_cells, dt_frames, grid_resolution):
    """
    H1 time-coupled diffusion-decay step using operator splitting.
    phi_{t+dt} = exp(-dt/tau) * (phi_t * N(0, 2D*dt))
    where D = ell^2 / tau
    """
    decay_factor = jnp.exp(-dt_frames / tau_frames)
    decayed_map = pheromone_map * decay_factor

    diffusion_variance_cells = 2.0 * ell_cells**2 * dt_frames / tau_frames
    diffusion_std_cells = jnp.sqrt(diffusion_variance_cells)

    def do_diffusion():
        max_kernel_size = 15
        effective_kernel_size = jnp.int32(jnp.minimum(max_kernel_size, 6 * diffusion_std_cells + 1))
        effective_kernel_size = effective_kernel_size + (1 - effective_kernel_size % 2)

        center = max_kernel_size // 2
        x = jnp.arange(max_kernel_size) - center
        y = jnp.arange(max_kernel_size) - center
        xx, yy = jnp.meshgrid(x, y)

        kernel_raw = jnp.exp(-(xx**2 + yy**2) / (2 * diffusion_variance_cells))

        distance_from_center = jnp.sqrt(xx**2 + yy**2)
        kernel_mask = distance_from_center <= (effective_kernel_size // 2)
        kernel = jnp.where(kernel_mask, kernel_raw, 0.0)
        kernel = kernel / jnp.sum(kernel)

        pad_size = max_kernel_size // 2
        padded_map = jnp.pad(decayed_map, pad_size, mode='wrap')

        def convolve_kernel(carry, kernel_idx):
            diffused_map = carry
            i, j = kernel_idx // max_kernel_size, kernel_idx % max_kernel_size

            shifted_map = jnp.roll(jnp.roll(padded_map, i - center, axis=0),
                                  j - center, axis=1)
            cropped_map = shifted_map[pad_size:-pad_size, pad_size:-pad_size]
            diffused_map += kernel[i, j] * cropped_map
            return diffused_map, None

        diffused_map = jnp.zeros_like(decayed_map)
        kernel_indices = jnp.arange(max_kernel_size * max_kernel_size)
        final_diffused_map, _ = jax.lax.scan(convolve_kernel, diffused_map, kernel_indices)
        return final_diffused_map

    def skip_diffusion():
        return decayed_map

    return jax.lax.cond(diffusion_std_cells < 0.1, skip_diffusion, do_diffusion)


def update_h1_pheromone_map(current_map, positions, is_emitter, tau_seconds, ell_body_lengths,
                           dt, arena_radius, grid_resolution, ant_length, k_deposition=1.0, phi_max=10.0):
    """
    H1 pheromone map update with logistic saturation for positive feedback.

    Parameters:
        current_map: Current pheromone field grid.
        positions: Ant positions, shape (n_ants, 2).
        is_emitter: Boolean mask for depositing ants.
        tau_seconds: Decay time constant in seconds.
        ell_body_lengths: Diffusion length in body lengths.
        dt: Time step in seconds.
        arena_radius: Arena radius in arena units.
        grid_resolution: Grid side length in cells.
        ant_length: Ant body length in arena units.
        k_deposition: Deposition rate multiplier.
        phi_max: Saturation level per cell.

    Dynamics: dphi/dt = alpha*s*(1 - phi/phi_max) - delta*phi
    where alpha = k_deposition/tau (deposition rate), delta = 1/tau (decay rate)
    """
    tau_frames = tau_seconds / dt
    ell_arena_units = ell_body_lengths * ant_length
    cell_size = 2.0 * arena_radius / grid_resolution
    ell_cells = ell_arena_units / cell_size
    dt_frames = 1.0

    alpha = k_deposition / tau_frames
    delta = 1.0 / tau_frames

    deposition_radius_cells = max(1, int(0.25 * ant_length / cell_size))

    diffused_map = h1_diffusion_decay_step(current_map, tau_frames, ell_cells,
                                          dt_frames, grid_resolution)

    raw_deposits = h1_pheromone_deposition_fixed_stencil(
        positions, is_emitter, alpha,
        arena_radius, grid_resolution, deposition_radius_cells
    )

    saturation_factor = 1.0 - (diffused_map / phi_max)
    saturation_factor = jnp.maximum(0.0, saturation_factor)

    saturated_deposits = raw_deposits * saturation_factor
    updated_map = diffused_map + saturated_deposits

    return jnp.clip(updated_map, 0.0, phi_max * 1.1)
