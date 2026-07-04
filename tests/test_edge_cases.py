import jax
import jax.numpy as jnp
from generals_env.env import State, JaxGeneralsEnv
from generals_env.belief_tracker import BeliefTracker
from generals_env.hierarchical_actions import HierarchicalOptionSpace
from generals_env.rl_network import GeneralsRecurrentPolicyValueNet
from generals_env.mcts_pomcp import POMCPSearch

def test_extreme_edge_cases():
    height, width = 6, 6
    env = JaxGeneralsEnv(height=height, width=width, num_mountains=2, num_cities=1)
    net = GeneralsRecurrentPolicyValueNet(height=height, width=width)
    option_space = HierarchicalOptionSpace(height=height, width=width)
    search_engine = POMCPSearch(env, net, option_space)
    
    # -------------------------------------------------------------
    # EDGE CASE 1: No Valid Move Starts (All owned cells have 1 troop)
    # -------------------------------------------------------------
    grid_troops = jnp.ones((height, width), dtype=jnp.int32) # All cells have 1 troop
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8)
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    
    grid_owners = grid_owners.at[0, 0].set(0) # Owner is player 0 but only has 1 troop
    
    state_no_moves = State(
        grid_troops=grid_troops,
        grid_owners=grid_owners,
        grid_types=grid_types,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    # Selecting action should fall back gracefully without crashes or NaNs
    r, c, direction = option_space.select_action_for_option(0, state_no_moves, 0)
    assert float(r) == 0.0
    assert float(c) == 0.0
    assert direction.shape == ()

    # -------------------------------------------------------------
    # EDGE CASE 2: Empty Target Mask (Zero targets available)
    # -------------------------------------------------------------
    # Setup state where all cells are owned by Player 0 (no neutral cities, no enemies)
    grid_owners_full = jnp.zeros((height, width), dtype=jnp.int8)
    grid_troops_full = jnp.ones((height, width), dtype=jnp.int32) * 10
    
    state_no_targets = State(
        grid_troops=grid_troops_full,
        grid_owners=grid_owners_full,
        grid_types=grid_types,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    # Option 3 (Siege) targets enemies/neutral cities. Since none exist, targets is empty.
    # Pathfinder should compile and complete safely
    r_t, c_t, dir_t = option_space.select_action_for_option(3, state_no_targets, 0)
    assert dir_t.shape == ()
    assert int(dir_t) in [0, 1, 2, 3]

    # -------------------------------------------------------------
    # EDGE CASE 3: Fully Blocked Environment (All neighbors are mountains)
    # -------------------------------------------------------------
    grid_types_blocked = jnp.zeros((height, width), dtype=jnp.int8)
    # Surround (1, 1) with mountains
    grid_types_blocked = grid_types_blocked.at[0, 1].set(1)
    grid_types_blocked = grid_types_blocked.at[1, 0].set(1)
    grid_types_blocked = grid_types_blocked.at[2, 1].set(1)
    grid_types_blocked = grid_types_blocked.at[1, 2].set(1)
    
    grid_owners_blocked = jnp.full((height, width), -1, dtype=jnp.int8).at[1, 1].set(0)
    grid_troops_blocked = jnp.zeros((height, width), dtype=jnp.int32).at[1, 1].set(20)
    
    state_blocked = State(
        grid_troops=grid_troops_blocked,
        grid_owners=grid_owners_blocked,
        grid_types=grid_types_blocked,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    r_b, c_b, dir_b = option_space.select_action_for_option(0, state_blocked, 0)
    assert int(r_b) == 1
    assert int(c_b) == 1
    assert int(dir_b) in [0, 1, 2, 3] # Graceful default return

    # -------------------------------------------------------------
    # EDGE CASE 4: POMCP Search on a Finished Match
    # -------------------------------------------------------------
    state_done = State(
        grid_troops=grid_troops_full,
        grid_owners=grid_owners_full,
        grid_types=grid_types,
        turn=jnp.array(500, dtype=jnp.int32),
        dones=jnp.array([True, True], dtype=bool), # Match is marked as done
        winner=jnp.array(0, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    obs_dict = env._get_obs(state_done)
    init_key = jax.random.PRNGKey(42)
    dummy_obs = jnp.zeros((5, height, width))
    dummy_carry = jnp.zeros((height, width, net.features))
    params = net.init(init_key, dummy_carry, dummy_obs)
    tracker = BeliefTracker(height, width)
    belief = tracker.init_belief()
    
    # Run jitted search
    jitted_search = jax.jit(search_engine.search, static_argnums=(6, 7, 8))
    key = jax.random.PRNGKey(101)
    best_opt = jitted_search(
        key, state_done, obs_dict[0]["observation"], obs_dict[0]["action_mask"],
        params, belief, 0, 2, 4
    )
    assert best_opt.shape == ()
    assert int(best_opt) in [0, 1, 2, 3]

    print("✓ All Extreme Edge Case Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_extreme_edge_cases()
