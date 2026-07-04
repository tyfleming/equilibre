import jax
import jax.numpy as jnp
from generals_env.belief_tracker import BeliefTracker

def test_belief_tracker():
    height, width = 8, 8
    tracker = BeliefTracker(height=height, width=width)
    
    # 1. Initialize
    belief = tracker.init_belief()
    assert belief.enemy_general_prob.shape == (height, width)
    assert belief.neutral_city_prob.shape == (height, width)
    assert belief.enemy_troop_estimate.shape == (height, width)
    
    # Create mock observation inputs
    vis = jnp.zeros((height, width), dtype=bool)
    vis = vis.at[0:3, 0:3].set(True) # visible top-left quadrant
    
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8)
    grid_troops = jnp.zeros((height, width), dtype=jnp.int32)
    
    # Place player general in top-left (visible)
    grid_types = grid_types.at[0, 0].set(3)
    grid_owners = grid_owners.at[0, 0].set(0)
    grid_troops = grid_troops.at[0, 0].set(10)
    
    # Place enemy troops in visible area
    grid_owners = grid_owners.at[1, 1].set(1)
    grid_troops = grid_troops.at[1, 1].set(5)
    
    # 2. Test update
    # JIT compile the update function to verify XLA compatibility
    jitted_update = jax.jit(tracker.update, static_argnums=(5,))
    
    new_belief = jitted_update(belief, vis, grid_types, grid_owners, grid_troops, 0)
    
    # General should not be in visible cells (so probability must be 0.0 there)
    assert float(new_belief.enemy_general_prob[0, 0]) == 0.0
    assert float(new_belief.enemy_general_prob[1, 1]) == 0.0
    
    # Visible enemy troops must be recorded exactly
    assert float(new_belief.enemy_troop_estimate[1, 1]) == 5.0
    
    # 3. Test hypothesis sampling
    key = jax.random.PRNGKey(42)
    jitted_sample = jax.jit(tracker.sample_hypothesis, static_argnums=(6,))
    
    s_types, s_owners, s_troops = jitted_sample(
        key, new_belief, vis, grid_types, grid_owners, grid_troops, 0
    )
    
    assert s_types.shape == (height, width)
    assert s_owners.shape == (height, width)
    assert s_troops.shape == (height, width)
    
    # General should have been sampled in the fog of war (where vis is False)
    enemy_gen_loc = (s_types == 4)
    assert enemy_gen_loc.any()
    # It must be located in the invisible region
    assert not vis[enemy_gen_loc][0]
    
    print("✓ Belief Tracker Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_belief_tracker()
