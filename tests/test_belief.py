import jax
import jax.numpy as jnp
from generals_env.belief_tracker import BeliefTracker

def test_belief_tracker_thorough():
    height, width = 8, 8
    tracker = BeliefTracker(height=height, width=width)
    
    # 1. Initialization Checks
    belief = tracker.init_belief()
    assert jnp.allclose(jnp.sum(belief.enemy_general_prob), 1.0, atol=1e-5)
    assert jnp.allclose(jnp.sum(belief.neutral_city_prob), 1.0, atol=1e-5)
    assert jnp.all(belief.enemy_troop_estimate == 0.0)

    # 2. Edge Case: Zero Visibility Update
    vis_none = jnp.zeros((height, width), dtype=bool)
    types = jnp.zeros((height, width), dtype=jnp.int8)
    owners = jnp.full((height, width), -1, dtype=jnp.int8)
    troops = jnp.zeros((height, width), dtype=jnp.int32)
    
    # Set enemy troop estimates in fog
    belief = belief._replace(enemy_troop_estimate=belief.enemy_troop_estimate.at[3, 3].set(10.0))
    
    jitted_update = jax.jit(tracker.update, static_argnums=(5,))
    belief_none = jitted_update(belief, vis_none, types, owners, troops, 0)
    
    # Without visibility, probabilities should remain normalized and unchanged
    assert jnp.allclose(jnp.sum(belief_none.enemy_general_prob), 1.0, atol=1e-5)
    assert jnp.allclose(belief_none.enemy_general_prob, belief.enemy_general_prob)
    
    # Isotropic troop diffusion should spread values out from (3,3)
    assert float(belief_none.enemy_troop_estimate[3, 3]) < 10.0
    assert float(belief_none.enemy_troop_estimate[2, 3]) > 0.0
    assert float(belief_none.enemy_troop_estimate[3, 2]) > 0.0
    assert jnp.allclose(jnp.sum(belief_none.enemy_troop_estimate), 10.0, atol=1e-5)

    # 3. Edge Case: Full Visibility discovery
    vis_full = jnp.ones((height, width), dtype=bool)
    
    # Place enemy general at (5, 5)
    types_full = types.at[5, 5].set(4)
    owners_full = owners.at[5, 5].set(1)
    troops_full = troops.at[5, 5].set(25)
    
    belief_discovered = jitted_update(belief, vis_full, types_full, owners_full, troops_full, 0)
    
    # Probability of enemy general at (5,5) must be exactly 1.0, and 0.0 everywhere else
    assert float(belief_discovered.enemy_general_prob[5, 5]) == 1.0
    assert jnp.all(belief_discovered.enemy_general_prob.at[5, 5].set(0.0) == 0.0)
    assert jnp.allclose(jnp.sum(belief_discovered.enemy_general_prob), 1.0, atol=1e-5)
    
    # Troops must match exactly in visible spots
    assert float(belief_discovered.enemy_troop_estimate[5, 5]) == 25.0
    assert jnp.all(belief_discovered.enemy_troop_estimate.at[5, 5].set(0.0) == 0.0)

    # 4. Multi-step consecutive updates checking stability
    temp_belief = belief
    for _ in range(5):
        temp_belief = jitted_update(temp_belief, vis_none, types, owners, troops, 0)
        # Probabilities must remain strictly normalized
        assert jnp.allclose(jnp.sum(temp_belief.enemy_general_prob), 1.0, atol=1e-5)
        assert jnp.allclose(jnp.sum(temp_belief.neutral_city_prob), 1.0, atol=1e-5)

    # 5. Hypothesis sampling constraint verification
    key = jax.random.PRNGKey(42)
    s_types, s_owners, s_troops = tracker.sample_hypothesis(key, belief, vis_none, types, owners, troops, 0)
    
    # General type (4) must be placed exactly once in the grid
    assert jnp.sum(s_types == 4) == 1
    # Check that owner of sampled general is correct (enemy player 1)
    gen_loc = (s_types == 4)
    assert s_owners[gen_loc][0] == 1
    # Check troops matches initial value of 1
    assert s_troops[gen_loc][0] == 1

    print("✓ Thorough Belief Tracker Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_belief_tracker_thorough()
