import jax
import jax.numpy as jnp
from generals_env.env import State, JaxGeneralsEnv
from generals_env.belief_tracker import BeliefTracker
from generals_env.hierarchical_actions import HierarchicalOptionSpace
from generals_env.rl_network import GeneralsRecurrentPolicyValueNet
from generals_env.mcts_pomcp import POMCPSearch

def test_pomcp_search_thorough():
    height, width = 6, 6
    env = JaxGeneralsEnv(height=height, width=width, num_mountains=4, num_cities=1)
    net = GeneralsRecurrentPolicyValueNet(height=height, width=width)
    option_space = HierarchicalOptionSpace(height=height, width=width)
    search_engine = POMCPSearch(env, net, option_space)
    
    # 1. Setup mock State
    grid_troops = jnp.zeros((height, width), dtype=jnp.int32)
    grid_owners = jnp.full((height, width), -1, dtype=jnp.int8)
    grid_types = jnp.zeros((height, width), dtype=jnp.int8)
    
    # General P0
    grid_types = grid_types.at[0, 0].set(3)
    grid_owners = grid_owners.at[0, 0].set(0)
    grid_troops = grid_troops.at[0, 0].set(50)
    
    # Neutral city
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
    
    obs_dict = env._get_obs(state)
    
    init_key = jax.random.PRNGKey(42)
    dummy_obs = jnp.zeros((5, height, width))
    dummy_carry = jnp.zeros((height, width, net.features))
    params = net.init(init_key, dummy_carry, dummy_obs)
    
    tracker = BeliefTracker(height, width)
    belief = tracker.init_belief()
    
    jitted_search = jax.jit(search_engine.search, static_argnums=(6, 7, 8))
    key = jax.random.PRNGKey(101)

    # 2. Test different depth scaling
    for d in [2, 4]:
        best_option = jitted_search(
            key, state, obs_dict[0]["observation"], obs_dict[0]["action_mask"], 
            params, belief, 0, 2, d
        )
        assert best_option.shape == ()
        assert int(best_option) in [0, 1, 2, 3]

    # 3. Test different particle count scaling
    for k in [1, 2]:
        best_option = jitted_search(
            key, state, obs_dict[0]["observation"], obs_dict[0]["action_mask"], 
            params, belief, 0, k, 3
        )
        assert best_option.shape == ()
        assert int(best_option) in [0, 1, 2, 3]

    print("✓ Thorough POMCP Search Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_pomcp_search_thorough()
