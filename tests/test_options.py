import jax
import jax.numpy as jnp
from generals_env.env import State
from generals_env.hierarchical_actions import HierarchicalOptionSpace

def test_option_pathfinder():
    height, width = 8, 8
    option_space = HierarchicalOptionSpace(height=height, width=width)
    
    # Create mock grid structures
    grid_troops = jnp.zeros((height, width), dtype=jnp.int32)
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8)
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    
    # Starting general at (0, 0)
    grid_types = grid_types.at[0, 0].set(3)
    grid_owners = grid_owners.at[0, 0].set(0)
    grid_troops = grid_troops.at[0, 0].set(50) # High troop stack to trigger move
    
    # Neutral city at (0, 4)
    grid_types = grid_types.at[0, 4].set(2)
    grid_owners = grid_owners.at[0, 4].set(-1)
    grid_troops = grid_troops.at[0, 4].set(40)
    
    # Mountain at (0, 2) blocking straight path
    grid_types = grid_types.at[0, 2].set(1)
    
    state = State(
        grid_troops=grid_troops,
        grid_owners=grid_owners,
        grid_types=grid_types,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    # JIT compile the option selection
    jitted_select = jax.jit(option_space.select_action_for_option, static_argnums=(0, 2))
    
    # 1. Option 3: Siege (should path to neutral city at 0,4 bypassing mountain at 0,2)
    r, c, direction = jitted_select(3, state, 0)
    
    # Start cell should be (0, 0)
    assert int(r) == 0
    assert int(c) == 0
    
    # Since mountain is at (0, 2) blocking right move, the shortest path to (0, 4) must step DOWN to (1, 0)
    # Direction: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
    assert int(direction) == 1 # DOWN
    
    # 2. Verify we can run all options successfully
    for opt in range(4):
        _ = jitted_select(opt, state, 0)
        
    print("✓ Hierarchical Option Space Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_option_pathfinder()
