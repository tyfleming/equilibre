import jax
import jax.numpy as jnp
from generals_env.belief_tracker import BeliefTracker, BeliefState

def test_belief_tracker_math():
    print("\n--- Running Belief Tracker Advanced Math Verification ---")
    height, width = 6, 6
    tracker = BeliefTracker(height=height, width=width)
    
    # Initialize belief state
    belief = tracker.init_belief()
    
    # -------------------------------------------------------------
    # Test 1: Probability Mass Conservation on Boundaries
    # -------------------------------------------------------------
    # The diffusion step must conserve total probability mass (sum = 1.0)
    # let's run belief updates and check if sum remains exactly 1.0.
    
    vis = jnp.zeros((height, width), dtype=bool) # Complete fog
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8)
    grid_troops = jnp.zeros((height, width), dtype=jnp.int32)
    
    # Initial general probability sum
    p_sum_init = jnp.sum(belief.enemy_general_prob)
    print(f"Initial General Prob Sum: {float(p_sum_init):.6f}")
    assert jnp.abs(p_sum_init - 1.0) < 1e-5, "Initial general probability sum is not 1.0!"
    
    # Step updates
    jitted_update = jax.jit(tracker.update, static_argnums=(5,))
    
    current_belief = belief
    for step in range(10):
        current_belief = jitted_update(current_belief, vis, grid_types, grid_owners, grid_troops, 0)
        p_sum = jnp.sum(current_belief.enemy_general_prob)
        assert jnp.abs(p_sum - 1.0) < 1e-4, f"General probability mass leaked! Sum at step {step}: {p_sum}"
        
    print("✓ General Probability Mass conserved across 10 diffusion updates!")
    
    # -------------------------------------------------------------
    # Test 2: General Probability Collapse on Discovery
    # -------------------------------------------------------------
    # If the enemy general is discovered at (3, 4), the probability mass must collapse to exactly 1.0 there.
    vis_spotted = vis.at[3, 4].set(True)
    grid_types_spotted = grid_types.at[3, 4].set(4) # spotted player 1 general (owner index 1)
    grid_owners_spotted = grid_owners.at[3, 4].set(1)
    
    updated_spotted = jitted_update(belief, vis_spotted, grid_types_spotted, grid_owners_spotted, grid_troops, 0)
    
    # Check spotted spot probability
    spotted_prob = updated_spotted.enemy_general_prob[3, 4]
    print(f"Spotted Cell General Prob: {float(spotted_prob):.6f}")
    assert jnp.abs(spotted_prob - 1.0) < 1e-5, "General probability did not collapse to 1.0 at spotted location!"
    
    other_prob = jnp.sum(updated_spotted.enemy_general_prob) - spotted_prob
    print(f"Other Cells General Prob Sum: {float(other_prob):.6f}")
    assert jnp.abs(other_prob) < 1e-5, "Other cells retain non-zero general probability after discovery!"
    
    print("✓ General Probability collapsed successfully to 1.0 on discovery!")

if __name__ == "__main__":
    test_belief_tracker_math()
