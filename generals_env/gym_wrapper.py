import gymnasium as gym
from gymnasium import spaces
import numpy as np
import jax
import jax.numpy as jnp
from typing import Tuple, Dict, Any, Union

from generals_env.env import JaxGeneralsEnv, State
from generals_env.bots import HeuristicBot

class GeneralsSingleGymEnv(gym.Env):
    """
    Single-agent Gymnasium environment wrapper.
    Player 0 is controlled by the RL agent.
    Player 1 is controlled by the built-in HeuristicBot.
    """
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    def __init__(self, height: int = 15, width: int = 15, num_mountains: int = 20, num_cities: int = 8):
        super().__init__()
        self.height = height
        self.width = width
        self.jax_env = JaxGeneralsEnv(height, width, num_mountains, num_cities)
        
        # Action space: [from_row, from_col, direction, split]
        self.action_space = spaces.MultiDiscrete([height, width, 4, 2])
        
        # Observation space shape: (5, H, W)
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(low=0, high=999999, shape=(5, height, width), dtype=np.int32),
            "action_mask": spaces.Box(low=0, high=1, shape=(height, width, 4, 2), dtype=np.int8)
        })
        
        self.bot = HeuristicBot(player_idx=1)
        self.state = None
        self.last_obs = None
        
    def reset(self, seed=None, options=None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        
        # Initialize JAX PRNG key using seed
        jax_seed = seed if seed is not None else np.random.randint(0, 1000000)
        key = jax.random.PRNGKey(jax_seed)
        
        # Reset core JAX env
        self.state, jax_obs = self.jax_env.reset(key)
        
        self.last_obs = {
            0: {
                "observation": np.array(jax_obs[0]["observation"]),
                "action_mask": np.array(jax_obs[0]["action_mask"])
            },
            1: {
                "observation": np.array(jax_obs[1]["observation"]),
                "action_mask": np.array(jax_obs[1]["action_mask"])
            }
        }
        
        return self.last_obs[0], {}
        
    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        # 1. Let Player 1 bot take its action based on its observation
        action_bot = self.bot.act(self.last_obs[1])
        
        # Combine actions
        combined_actions = jnp.stack([
            jnp.array(action, dtype=jnp.int32),
            jnp.array(action_bot, dtype=jnp.int32)
        ], axis=0)
        
        # 2. Run simulation step
        self.state, jax_obs, rewards, dones, info = self.jax_env.step(self.state, combined_actions)
        
        # 3. Update cached observations (converting from JAX to numpy)
        self.last_obs = {
            0: {
                "observation": np.array(jax_obs[0]["observation"]),
                "action_mask": np.array(jax_obs[0]["action_mask"])
            },
            1: {
                "observation": np.array(jax_obs[1]["observation"]),
                "action_mask": np.array(jax_obs[1]["action_mask"])
            }
        }
        
        # Players share termination condition
        terminated = bool(dones[0])
        truncated = False
        
        reward_agent = float(rewards[0])
        
        return self.last_obs[0], reward_agent, terminated, truncated, info


# We can also write a lightweight PettingZoo wrapper if the user wants MARL training
class GeneralsMultiPettingZooEnv:
    """
    Lightweight PettingZoo ParallelEnv-like interface for multi-agent training.
    """
    def __init__(self, height: int = 15, width: int = 15, num_mountains: int = 20, num_cities: int = 8):
        self.height = height
        self.width = width
        self.jax_env = JaxGeneralsEnv(height, width, num_mountains, num_cities)
        self.agents = [0, 1]
        self.possible_agents = [0, 1]
        
        self.action_spaces = {
            0: spaces.MultiDiscrete([height, width, 4, 2]),
            1: spaces.MultiDiscrete([height, width, 4, 2])
        }
        
        self.observation_spaces = {
            0: spaces.Dict({
                "observation": spaces.Box(low=0, high=999999, shape=(5, height, width), dtype=np.int32),
                "action_mask": spaces.Box(low=0, high=1, shape=(height, width, 4, 2), dtype=np.int8)
            }),
            1: spaces.Dict({
                "observation": spaces.Box(low=0, high=999999, shape=(5, height, width), dtype=np.int32),
                "action_mask": spaces.Box(low=0, high=1, shape=(height, width, 4, 2), dtype=np.int8)
            })
        }
        
        self.state = None
        
    def reset(self, seed=None, options=None) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, Any]]:
        jax_seed = seed if seed is not None else np.random.randint(0, 1000000)
        key = jax.random.PRNGKey(jax_seed)
        
        self.state, jax_obs = self.jax_env.reset(key)
        
        obs = {
            0: {
                "observation": np.array(jax_obs[0]["observation"]),
                "action_mask": np.array(jax_obs[0]["action_mask"])
            },
            1: {
                "observation": np.array(jax_obs[1]["observation"]),
                "action_mask": np.array(jax_obs[1]["action_mask"])
            }
        }
        return obs, {}
        
    def step(self, actions: Dict[int, np.ndarray]) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, float], Dict[int, bool], Dict[int, bool], Dict[str, Any]]:
        # Format actions to JAX array
        combined_actions = jnp.stack([
            jnp.array(actions[0], dtype=jnp.int32),
            jnp.array(actions[1], dtype=jnp.int32)
        ], axis=0)
        
        # Core simulation step
        self.state, jax_obs, rewards, dones, info = self.jax_env.step(self.state, combined_actions)
        
        # Convert observations and rewards to dictionary formats
        obs = {
            0: {
                "observation": np.array(jax_obs[0]["observation"]),
                "action_mask": np.array(jax_obs[0]["action_mask"])
            },
            1: {
                "observation": np.array(jax_obs[1]["observation"]),
                "action_mask": np.array(jax_obs[1]["action_mask"])
            }
        }
        
        step_rewards = {
            0: float(rewards[0]),
            1: float(rewards[1])
        }
        
        terminated = {
            0: bool(dones[0]),
            1: bool(dones[1])
        }
        
        truncated = {
            0: False,
            1: False
        }
        
        return obs, step_rewards, terminated, truncated, info
