import jax
import jax.numpy as jnp
from typing import NamedTuple, Tuple

class BeliefState(NamedTuple):
    enemy_general_prob: jnp.ndarray   # (H, W) float32
    neutral_city_prob: jnp.ndarray    # (H, W) float32
    enemy_troop_estimate: jnp.ndarray  # (H, W) float32

class BeliefTracker:
    def __init__(self, height: int = 18, width: int = 18):
        self.height = height
        self.width = width
        self.grid_size = height * width

    def init_belief(self) -> BeliefState:
        # Uniform initial probability distribution over non-general quadrant cells
        general_prob = jnp.full((self.height, self.width), 1.0 / self.grid_size, dtype=jnp.float32)
        city_prob = jnp.full((self.height, self.width), 1.0 / self.grid_size, dtype=jnp.float32)
        troops = jnp.zeros((self.height, self.width), dtype=jnp.float32)
        
        return BeliefState(
            enemy_general_prob=general_prob,
            neutral_city_prob=city_prob,
            enemy_troop_estimate=troops
        )

    def update(
        self,
        belief: BeliefState,
        vis: jnp.ndarray,         # (H, W) bool (visibility mask)
        grid_types: jnp.ndarray,  # (H, W) int8 (masked observation of cell types)
        grid_owners: jnp.ndarray, # (H, W) int8 (masked observation of owners)
        grid_troops: jnp.ndarray, # (H, W) int32 (masked observation of troops)
        player_idx: int
    ) -> BeliefState:
        """
        Updates the belief state using JAX-native conditional masking.
        """
        enemy_idx = 1 - player_idx
        enemy_gen_type = jnp.where(player_idx == 0, 4, 3)
        
        # 1. Update Enemy General Probability
        # If we see the enemy general, its probability is 1.0 there, 0 everywhere else.
        found_mask = (grid_types == enemy_gen_type) & vis
        found_any = found_mask.any()
        
        # If found, set exactly at that spot
        gen_prob_found = jnp.where(found_mask, 1.0, 0.0)
        
        # If not found, zero out all visible cells (since it's not there), and renormalize
        gen_prob_unfound = jnp.where(vis, 0.0, belief.enemy_general_prob)
        # Avoid division by zero
        sum_unfound = jnp.sum(gen_prob_unfound) + 1e-8
        gen_prob_unfound = gen_prob_unfound / sum_unfound
        
        new_gen_prob = jnp.where(found_any, gen_prob_found, gen_prob_unfound)

        # 2. Update Neutral City Probability
        # Neutral cities are type 2 with owner -1.
        city_mask = (grid_types == 2) & (grid_owners == -1) & vis
        # Zero out visible non-city cells, keep visible cities at 1.0 (relative), and keep fog cells
        new_city_prob = jnp.where(vis & ~city_mask, 0.0, belief.neutral_city_prob)
        new_city_prob = jnp.where(city_mask, 1.0, new_city_prob)
        sum_city = jnp.sum(new_city_prob) + 1e-8
        new_city_prob = new_city_prob / sum_city

        # 3. Update Enemy Troop Estimates
        # Visible enemy troops are known exactly. Fog cells are decayed/diffused.
        visible_enemy_troops = jnp.where(vis & (grid_owners == enemy_idx), grid_troops.astype(jnp.float32), 0.0)
        
        # For fog cells, perform a simple isotropic diffusion step representing movement uncertainty
        # Pad and shift to average adjacent estimates
        shifted_up = jnp.pad(belief.enemy_troop_estimate[:-1, :], ((1, 0), (0, 0)))
        shifted_down = jnp.pad(belief.enemy_troop_estimate[1:, :], ((0, 1), (0, 0)))
        shifted_left = jnp.pad(belief.enemy_troop_estimate[:, :-1], ((0, 0), (1, 0)))
        shifted_right = jnp.pad(belief.enemy_troop_estimate[:, 1:], ((0, 0), (0, 1)))
        
        diffused = 0.8 * belief.enemy_troop_estimate + 0.05 * (shifted_up + shifted_down + shifted_left + shifted_right)
        
        # Combine visible values and diffused fog estimates
        new_troops = jnp.where(vis, visible_enemy_troops, diffused)

        return BeliefState(
            enemy_general_prob=new_gen_prob,
            neutral_city_prob=new_city_prob,
            enemy_troop_estimate=new_troops
        )

    def sample_hypothesis(
        self,
        key: jnp.ndarray,
        belief: BeliefState,
        vis: jnp.ndarray,
        grid_types: jnp.ndarray,
        grid_owners: jnp.ndarray,
        grid_troops: jnp.ndarray,
        player_idx: int
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Samples a single complete board hypothesis (types, owners, troops) consistent with observations.
        """
        k0, k1, k2 = jax.random.split(key, 3)
        enemy_idx = 1 - player_idx
        enemy_gen_type = jnp.where(player_idx == 0, 4, 3)
        
        # Initialize sampled grids from visible observations
        sampled_types = jnp.copy(grid_types)
        sampled_owners = jnp.copy(grid_owners)
        sampled_troops = jnp.copy(grid_troops)
        
        # 1. Sample Enemy General Location if not visible
        gen_found = ((grid_types == enemy_gen_type) & vis).any()
        
        # Categorical sampling over flat general probabilities
        flat_probs = belief.enemy_general_prob.reshape(-1)
        sampled_flat_idx = jax.random.categorical(k0, jnp.log(flat_probs + 1e-8))
        gen_r = sampled_flat_idx // self.width
        gen_c = sampled_flat_idx % self.width
        
        # Apply sample only if enemy general is not currently visible
        sampled_types = jnp.where(
            ~gen_found,
            sampled_types.at[gen_r, gen_c].set(enemy_gen_type),
            sampled_types
        )
        sampled_owners = jnp.where(
            ~gen_found,
            sampled_owners.at[gen_r, gen_c].set(enemy_idx),
            sampled_owners
        )
        sampled_troops = jnp.where(
            ~gen_found,
            sampled_troops.at[gen_r, gen_c].set(1),
            sampled_troops
        )

        return sampled_types, sampled_owners, sampled_troops
