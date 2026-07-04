import jax
import jax.numpy as jnp
from generals_env.env import State, JaxGeneralsEnv
from generals_env.belief_tracker import BeliefTracker
from generals_env.hierarchical_actions import HierarchicalOptionSpace
from generals_env.rl_network import GeneralsPolicyValueNet
from generals_env.mcts_pomcp import POMCPSearch

def test_pomcp_search():
    height, width = 6, 6
    env = JaxGeneralsEnv(height=height, width=width, num_mountains=4, num_cities=1)
    net = GeneralsPolicyValueNet(height=height, width=width)
    option_space = HierarchicalOptionSpace(height=height, width=width)
    search_engine = POMCPSearch(env, net, option_space)
    
    # 1. Setup mock State
    grid_troops = jnp.zeros((height, width), dtype=jnp.int32)
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8)
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    
    # General at (0, 0)
    grid_types = grid_types.at[0, 0].set(3)
    grid_owners = grid_owners.at[0, 0].set(0)
    grid_troops = grid_troops.at[0, 0].set(50)
    
    # Neutral city at (0, 4)
    grid_types = grid_types.at[0, 4].set(2)
    grid_owners = grid_owners.at[0, 4].set(-1)
    grid_troops = grid_troops.at[0, 4].set(20)
    
    state = State(
        grid_troops=grid_troops,
        grid_owners=grid_owners,
        grid_types=grid_types,
        turn=jnp.array(0, dtype=jnp.int32),
        dones=jnp.array([False, False], dtype=bool),
        winner=jnp.array(-1, dtype=jnp.int8),
        key=jax.random.PRNGKey(0)
    )
    
    # Get obs dict
    obs_dict = env._get_obs(state)
    
    # Initialize network params
    init_key = jax.random.PRNGKey(42)
    dummy_obs = jnp.zeros((5, height, width))
    params = net.init(init_key, dummy_obs)
    
    # Initialize belief
    tracker = BeliefTracker(height, width)
    belief = tracker.init_belief()
    
    # 2. Test search
    # JIT compile the search to verify XLA compatibility
    jitted_search = jax.jit(search_engine.search, static_argnums=(5, 6, 7))
    
    key = jax.random.PRNGKey(101)
    best_option = jitted_search(key, state, obs_dict, params, belief, 0, 2, 4) # K=2 particles, depth=4
    
    assert best_option.shape == ()
    assert int(best_option) in [0, 1, 2, 3]
    
    print("✓ POMCP Search Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_pomcp_search()
