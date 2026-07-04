import jax
import jax.numpy as jnp
from generals_env.env import State, JaxGeneralsEnv
from generals_env.hierarchical_actions import HierarchicalOptionSpace

def test_pathfinder_extreme_fallback():
    print("\n--- Running Pathfinder Entrapment & Decoders Edge-Cases Verification ---")
    height, width = 5, 5
    option_space = HierarchicalOptionSpace(height=height, width=width)
    
    # -------------------------------------------------------------
    # Case 1: Complete Entrapment
    # -------------------------------------------------------------
    # Setup state where player general at (2,2) is completely surrounded by mountains.
    grid_troops = jnp.ones((height, width), dtype=jnp.int32).at[2, 2].set(50)
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8).at[2, 2].set(0)
    
    # Surround (2,2) with mountains (type 1)
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    grid_types = grid_types.at[1, 2].set(1)
    grid_types = grid_types.at[3, 2].set(1)
    grid_types = grid_types.at[2, 1].set(1)
    grid_types = grid_types.at[2, 3].set(1)
    
    state_entrapped = State(
        grid_troops=grid_troops,
        grid_owners=grid_owners,
        grid_types=grid_types,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    # JIT option decoding
    jitted_decoder = jax.jit(option_space.select_action_for_option, static_argnums=(0, 2))
    
    # Run all 4 options for the entrapped player 0
    for opt in [0, 1, 2, 3]:
        r, c, d = jitted_decoder(opt, state_entrapped, 0)
        assert r.shape == ()
        assert c.shape == ()
        assert d.shape == ()
        # Should gracefully default or fail-safe without crashes
        print(f"Option {opt} on entrapped state: decoded start=({int(r)},{int(c)}), direction={int(d)}")
        assert int(r) == 2, "Pathfinder did not select the only valid starting cell!"
        assert int(c) == 2
        assert int(d) in [0, 1, 2, 3], "Returned direction is not in valid range!"

    # -------------------------------------------------------------
    # Case 2: Tie-Breaking Verification
    # -------------------------------------------------------------
    # Target option has two target cells at the exact same distance.
    # Player at (2,2). Targets at (0,2) and (4,2).
    # Since distance is identical, pathfinder should deterministically pick one.
    grid_types_tie = grid_types.at[0, 2].set(2).at[4, 2].set(2) # Two cities (option 3 target)
    state_tie = State(
        grid_troops=grid_troops,
        grid_owners=grid_owners,
        grid_types=grid_types_tie,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    r_tie, c_tie, d_tie = jitted_decoder(3, state_tie, 0)
    print(f"Decoded tie-break starting move: direction={int(d_tie)}")
    assert int(d_tie) in [0, 1, 2, 3], "Returned direction is not in valid range!"
    
    print("✓ Pathfinder Entrapment & Decoders Edge-Cases Verified Successfully!")

if __name__ == "__main__":
    test_pathfinder_extreme_fallback()
