import jax
import jax.numpy as jnp
from typing import Tuple, Dict, Any
from generals_env.env import State, JaxGeneralsEnv
from generals_env.belief_tracker import BeliefState, BeliefTracker
from generals_env.hierarchical_actions import HierarchicalOptionSpace
from generals_env.rl_trainer import decode_flat_action

class POMCPSearch:
    def __init__(self, env: JaxGeneralsEnv, net: Any, option_space: HierarchicalOptionSpace):
        self.env = env
        self.net = net
        self.option_space = option_space

    def search(
        self,
        key: jnp.ndarray,
        state: State,
        obs_dict: Dict[int, Dict[str, jnp.ndarray]],
        params: Any,
        belief: BeliefState,
        player_idx: int,
        K: int = 4,      # number of particle hypotheses
        depth: int = 8   # rollout simulation depth
    ) -> int:
        """
        Runs limited-depth POMCP search over Option Space.
        Returns the best option index in [0, 1, 2, 3] to execute.
        """
        k_samples, k_rollouts = jax.random.split(key)
        tracker = BeliefTracker(self.env.height, self.env.width)
        
        # 1. Sample K complete world hypotheses (particles)
        sample_keys = jax.random.split(k_samples, K)
        
        def sample_one(s_key):
            return tracker.sample_hypothesis(
                s_key, belief, 
                obs_dict[player_idx]["action_mask"][:, :, 0, 0], # visibility proxy
                obs_dict[player_idx]["observation"][3].astype(jnp.int8), # cell types
                obs_dict[player_idx]["observation"][4].astype(jnp.int8) - 1, # owners
                obs_dict[player_idx]["observation"][0] + obs_dict[player_idx]["observation"][1], # troops
                player_idx
            )
            
        sampled_types, sampled_owners, sampled_troops = jax.vmap(sample_one)(sample_keys)
        
        # 2. Evaluate all 4 options
        # We compute the expected value of each option by simulating it across all K particles.
        option_values = jnp.zeros(4)
        
        def evaluate_option(opt_idx):
            # For each particle, simulate the match forward
            def simulate_particle(i):
                # Setup particle state
                part_state = State(
                    grid_troops=sampled_troops[i],
                    grid_owners=sampled_owners[i],
                    grid_types=sampled_types[i],
                    turn=state.turn,
                    dones=state.dones,
                    winner=state.winner,
                    key=state.key
                )
                
                # Executing the first macro-option action
                r, c, d = self.option_space.select_action_for_option(opt_idx, part_state, player_idx)
                
                # Low-level move
                flat_act = (r * self.env.width + c) * 8 + d * 2 # move all
                env_action = decode_flat_action(flat_act, self.env.height, self.env.width)
                
                # Player 1 default action (simple expansion or stay still)
                p1_opt = 0 # Expand
                r1, c1, d1 = self.option_space.select_action_for_option(p1_opt, part_state, 1 - player_idx)
                flat_act1 = (r1 * self.env.width + c1) * 8 + d1 * 2
                env_action1 = decode_flat_action(flat_act1, self.env.height, self.env.width)
                
                env_actions = jnp.stack([env_action, env_action1] if player_idx == 0 else [env_action1, env_action])
                
                # Take first step
                next_state, next_obs, _, _, _ = self.env.step(part_state, env_actions)
                
                # Rollout simulation for 'depth' steps using the policy network
                def step_fn(carry, step_key):
                    s, obs = carry
                    
                    obs0 = obs[0]["observation"]
                    obs1 = obs[1]["observation"]
                    mask0 = obs[0]["action_mask"]
                    mask1 = obs[1]["action_mask"]
                    
                    logits0, _ = self.net.apply(params, obs0)
                    logits1, _ = self.net.apply(params, obs1)
                    
                    m0 = jnp.where(mask0.reshape(-1), logits0, -1e9)
                    m1 = jnp.where(mask1.reshape(-1), logits1, -1e9)
                    
                    k0, k1, _ = jax.random.split(step_key, 3)
                    act0 = jax.random.categorical(k0, m0)
                    act1 = jax.random.categorical(k1, m1)
                    
                    actions = jnp.stack([
                        decode_flat_action(act0, self.env.height, self.env.width),
                        decode_flat_action(act1, self.env.height, self.env.width)
                    ], axis=0)
                    
                    s_next, obs_next, _, _, _ = self.env.step(s, actions)
                    return (s_next, obs_next), None
                
                rollout_keys = jax.random.split(k_rollouts, depth)
                (final_state, final_obs), _ = jax.lax.scan(step_fn, (next_state, next_obs), rollout_keys)
                
                # Truncate and evaluate final state using neural value network
                obs_self = final_obs[player_idx]["observation"]
                _, val = self.net.apply(params, obs_self)
                return val.squeeze()

            values = jax.vmap(simulate_particle)(jnp.arange(K))
            return jnp.mean(values)
            
        option_values = jax.vmap(evaluate_option)(jnp.arange(4))
        
        # Select best option
        return jnp.argmax(option_values)
