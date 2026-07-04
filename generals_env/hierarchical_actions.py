import jax
import jax.numpy as jnp
from typing import Tuple
from generals_env.env import State

class HierarchicalOptionSpace:
    def __init__(self, height: int = 18, width: int = 18):
        self.height = height
        self.width = width
        self.grid_size = height * width
        self.max_path_len = height + width

    def compute_shortest_paths(
        self,
        target_mask: jnp.ndarray, # (H, W) bool
        impassable: jnp.ndarray   # (H, W) bool
    ) -> jnp.ndarray:
        """
        JAX-native Flood-Fill BFS to find the shortest distance from every cell
        to the closest target cell. Returns distance grid of shape (H, W).
        """
        # Initialize distance: 0.0 at targets, 1e9 elsewhere
        init_dist = jnp.where(target_mask, 0.0, 1e9)
        # Block impassable cells from being targets initially
        init_dist = jnp.where(impassable, 1e9, init_dist)

        def step_fn(dist, _):
            # Shift in 4 directions
            up = jnp.pad(dist[1:, :], ((0, 1), (0, 0)), constant_values=1e9)
            down = jnp.pad(dist[:-1, :], ((1, 0), (0, 0)), constant_values=1e9)
            left = jnp.pad(dist[:, 1:], ((0, 0), (0, 1)), constant_values=1e9)
            right = jnp.pad(dist[:, :-1], ((0, 0), (1, 0)), constant_values=1e9)

            neighbor_min = jnp.minimum(jnp.minimum(up, down), jnp.minimum(left, right))
            next_dist = jnp.minimum(dist, neighbor_min + 1.0)
            
            # Mask out impassable cells and lock target cells to 0.0
            next_dist = jnp.where(impassable, 1e9, next_dist)
            next_dist = jnp.where(target_mask, 0.0, next_dist)
            return next_dist, None

        # Propagate wave for (H + W) iterations
        final_dist, _ = jax.lax.scan(step_fn, init_dist, None, length=self.max_path_len)
        return final_dist

    def select_action_for_option(
        self,
        option_idx: int,       # scalar int (0: Expand, 1: Scout, 2: Fortify, 3: Siege)
        state: State,
        player_idx: int
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Decodes a chosen Option into a low-level move [row, col, direction] for the highest-value stack.
        Returns:
            start_row, start_col: (1,) starting cell
            direction: (1,) move direction (0: UP, 1: DOWN, 2: LEFT, 3: RIGHT)
        """
        grid_owners = state.grid_owners
        grid_types = state.grid_types
        grid_troops = state.grid_troops
        
        own_mask = (grid_owners == player_idx)
        enemy_mask = (grid_owners == 1 - player_idx)
        neutral_mask = (grid_owners == -1)
        
        # 1. Identify starting cell: The owned cell with the maximum troops (> 1)
        owned_troops = jnp.where(own_mask, grid_troops, 0)
        # Exclude cells that have 1 troop since they cannot initiate a move
        valid_start = owned_troops > 1
        flat_idx = jnp.argmax(jnp.where(valid_start, owned_troops, -1).reshape(-1))
        
        start_r = flat_idx // self.width
        start_c = flat_idx % self.width

        # 2. Identify target mask based on option
        # Option 0: Expand (nearest neutral normal tile)
        target_expand = neutral_mask & (grid_types == 0)
        
        # Option 1: Scout (nearest fog/invisible cell - we treat neutral normal as fallback)
        target_scout = neutral_mask & (grid_types == 0)
        
        # Option 2: Fortify (nearest owned General cell)
        own_gen_type = jnp.where(player_idx == 0, 3, 4)
        target_fortify = own_mask & (grid_types == own_gen_type)
        
        # Option 3: Siege (nearest enemy owned cell or neutral city)
        target_siege = enemy_mask | (neutral_mask & (grid_types == 2))

        # Select the active target mask based on option index
        targets = jax.lax.switch(
            option_idx,
            [
                lambda: target_expand,
                lambda: target_scout,
                lambda: target_fortify,
                lambda: target_siege
            ]
        )

        # 3. Compute shortest path wave
        # Mountains are impassable (type 1)
        impassable = (grid_types == 1)
        dist_grid = self.compute_shortest_paths(targets, impassable)

        # 4. Check neighbors of starting cell and select the one with minimum distance to target
        # Shifted coordinates (handling boundaries by setting distance to 1e9)
        d_up = jnp.where(start_r > 0, dist_grid[start_r - 1, start_c], 1e9)
        d_down = jnp.where(start_r < self.height - 1, dist_grid[start_r + 1, start_c], 1e9)
        d_left = jnp.where(start_c > 0, dist_grid[start_r, start_c - 1], 1e9)
        d_right = jnp.where(start_c < self.width - 1, dist_grid[start_r, start_c + 1], 1e9)

        # Neighbor distances list
        dists = jnp.array([d_up, d_down, d_left, d_right])
        # Find index of minimum distance
        direction = jnp.argmin(dists)

        return start_r, start_c, direction

    def select_action_from_observation(
        self,
        option_idx: jnp.ndarray,
        obs: jnp.ndarray,
        action_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        """Ground an option without accessing hidden authoritative state."""
        own_troops = obs[0]
        visible_enemy = obs[1] > 0
        visible_city = obs[2] > 0
        grid_types = obs[3]
        visible = obs[4].astype(bool)
        passable = grid_types != 1

        expand = (own_troops == 0) & passable
        scout = (~visible) & passable
        fortify = (own_troops > 0) & ((grid_types == 3) | (grid_types == 4))
        siege = visible_enemy | visible_city
        targets = jax.lax.switch(
            option_idx, (lambda: expand, lambda: scout, lambda: fortify, lambda: siege)
        )
        targets = jnp.where(targets.any(), targets, expand)
        distances = self.compute_shortest_paths(targets, ~passable)

        destination_distances = jnp.stack([
            jnp.pad(distances[:-1], ((1, 0), (0, 0)), constant_values=1e9),
            jnp.pad(distances[1:], ((0, 1), (0, 0)), constant_values=1e9),
            jnp.pad(distances[:, :-1], ((0, 0), (1, 0)), constant_values=1e9),
            jnp.pad(distances[:, 1:], ((0, 0), (0, 1)), constant_values=1e9),
        ], axis=-1)
        legal = action_mask[..., 0]
        # Prefer progress toward the option target, breaking ties with larger armies.
        scores = destination_distances - 1e-4 * own_troops[..., None]
        flat_choice = jnp.argmin(jnp.where(legal, scores, 1e9).reshape(-1))
        source = flat_choice // 4
        direction = flat_choice % 4
        return (source * 4 + direction) * 2  # move-all split
