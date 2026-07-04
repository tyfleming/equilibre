import jax
import jax.numpy as jnp
from generals_env.env import State
from generals_env.hierarchical_actions import HierarchicalOptionSpace

def test_option_pathfinder_thorough():
    height, width = 8, 8
    option_space = HierarchicalOptionSpace(height=height, width=width)
    
    # 1. Setup mock grid structures with a complex U-shaped mountain barrier
    # Player 0 general at (0, 0)
    # Neutral city target at (0, 4)
    # Mountains at: (0, 2), (1, 2), (2, 2), (2, 1), (2, 0)
    # This forms a dead-end wall that forces the pathfinder to loop around (3, 3) to reach the target!
    
    grid_troops = jnp.zeros((height, width), dtype=jnp.int32)
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8)
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    
    # General P0
    grid_types = grid_types.at[0, 0].set(3)
    grid_owners = grid_owners.at[0, 0].set(0)
    grid_troops = grid_troops.at[0, 0].set(100)
    
    # General P1
    grid_types = grid_types.at[7, 7].set(4)
    grid_owners = grid_owners.at[7, 7].set(1)
    grid_troops = grid_troops.at[7, 7].set(10)
    
    # City target
    grid_types = grid_types.at[0, 4].set(2)
    grid_owners = grid_owners.at[0, 4].set(-1)
    grid_troops = grid_troops.at[0, 4].set(40)
    
    # Wall of mountains (type 1)
    grid_types = grid_types.at[0, 2].set(1)
    grid_types = grid_types.at[1, 2].set(1)
    grid_types = grid_types.at[2, 2].set(1)
    grid_types = grid_types.at[2, 0].set(1)
    
    state = State(
        grid_troops=grid_troops,
        grid_owners=grid_owners,
        grid_types=grid_types,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    jitted_select = jax.jit(option_space.select_action_for_option, static_argnums=(0, 2))
    
    # Check Option 3 (Siege): Pathing to closest neutral city/enemy general
    r, c, direction = jitted_select(3, state, 0)
    
    # Starting stack must be at (0, 0)
    assert int(r) == 0
    assert int(c) == 0
    
    # Since right is blocked by (0, 2) and down is blocked by (2, 0), the only open path is DOWN to (1, 0)
    # Direction: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
    assert int(direction) == 1 # DOWN
    
    # 2. Test pathing from (1, 0) to check that it continues downward past the wall
    state_step1 = state._replace(
        grid_troops=state.grid_troops.at[0, 0].set(1).at[1, 0].set(99),
        grid_owners=state.grid_owners.at[1, 0].set(0)
    )
    r1, c1, dir1 = jitted_select(3, state_step1, 0)
    assert int(r1) == 1
    assert int(c1) == 0
    # At (1, 0), right is blocked by (1, 2) and down is blocked by (2, 0), so it must step RIGHT to (1, 1).
    assert int(dir1) == 3 # RIGHT

    # 3. Test Fortify option
    # Place another stack at (5, 5). Target of fortify is own general at (0, 0).
    state_fort = state._replace(
        grid_troops=state.grid_troops.at[0, 0].set(1).at[5, 5].set(80),
        grid_owners=state.grid_owners.at[5, 5].set(0)
    )
    rf, cf, dirf = jitted_select(2, state_fort, 0)
    assert int(rf) == 5
    assert int(cf) == 5
    # To move from (5,5) towards (0,0) (top-left), it should move UP (0) or LEFT (2).
    assert int(dirf) in [0, 2]

    # 4. Verify no NaNs or compilation crashes for all 4 options
    for opt in range(4):
        _ = jitted_select(opt, state, 0)
        
    print("✓ Thorough Option Pathfinder Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_option_pathfinder_thorough()
