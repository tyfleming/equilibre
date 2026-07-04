import jax
import jax.numpy as jnp
import flax
import optax
import numpy as np
from typing import NamedTuple, Tuple, Dict, Any
from generals_env.env import JaxGeneralsEnv, State
from generals_env.rl_network import GeneralsPolicyValueNet

class Transition(NamedTuple):
    obs: jnp.ndarray       # (2, 5, H, W)
    actions: jnp.ndarray   # (2,) flat actions
    log_probs: jnp.ndarray # (2,)
    values: jnp.ndarray    # (2,)
    rewards: jnp.ndarray   # (2,)
    dones: jnp.ndarray     # (2,)
    action_masks: jnp.ndarray # (2, H*W*4*2)

class TrainState(NamedTuple):
    params: Any
    opt_state: Any
    step: int

def decode_flat_action(flat_action: jnp.ndarray, height: int, width: int) -> jnp.ndarray:
    """
    Decodes flat action index in [0, H*W*4*2 - 1] to [row, col, direction, split].
    """
    split = flat_action % 2
    rem = flat_action // 2
    direction = rem % 4
    rem = rem // 4
    col = rem % width
    row = rem // width
    return jnp.stack([row, col, direction, split], axis=-1)

def compute_defensive_potential(state: State, height: int, width: int) -> jnp.ndarray:
    """
    Computes defensive clustering potential for both players.
    Rewards clustering owned troops near own general.
    """
    # Find generals
    g0_mask = state.grid_types == 3
    g1_mask = state.grid_types == 4
    
    # Grid coordinates
    r_coords = jnp.arange(height)[:, None]
    c_coords = jnp.arange(width)[None, :]
    
    # Safe coordinates: fallback to (0,0) if general not found
    g0_r = jnp.where(g0_mask.any(), jnp.argmax(g0_mask.any(axis=1)), 0)
    g0_c = jnp.where(g0_mask.any(), jnp.argmax(g0_mask.any(axis=0)), 0)
    
    g1_r = jnp.where(g1_mask.any(), jnp.argmax(g1_mask.any(axis=1)), 0)
    g1_c = jnp.where(g1_mask.any(), jnp.argmax(g1_mask.any(axis=0)), 0)
    
    # Distance grids
    dist0 = jnp.abs(r_coords - g0_r) + jnp.abs(c_coords - g0_c)
    dist1 = jnp.abs(r_coords - g1_r) + jnp.abs(c_coords - g1_c)
    
    # Exponential decay weights
    weight0 = jnp.exp(-0.5 * dist0)
    weight1 = jnp.exp(-0.5 * dist1)
    
    # Potentials
    pot0 = jnp.sum((state.grid_owners == 0) * state.grid_troops * weight0)
    pot1 = jnp.sum((state.grid_owners == 1) * state.grid_troops * weight1)
    
    return jnp.stack([pot0, pot1])

def compute_offensive_potential(state: State, height: int, width: int) -> jnp.ndarray:
    """
    Computes offensive clustering potential for both players.
    Rewards clustering owned troops near the opponent's general.
    """
    # Find generals
    g0_mask = state.grid_types == 3
    g1_mask = state.grid_types == 4
    
    # Grid coordinates
    r_coords = jnp.arange(height)[:, None]
    c_coords = jnp.arange(width)[None, :]
    
    # Safe coordinates: fallback to (0,0) if general not found
    g0_r = jnp.where(g0_mask.any(), jnp.argmax(g0_mask.any(axis=1)), 0)
    g0_c = jnp.where(g0_mask.any(), jnp.argmax(g0_mask.any(axis=0)), 0)
    
    g1_r = jnp.where(g1_mask.any(), jnp.argmax(g1_mask.any(axis=1)), 0)
    g1_c = jnp.where(g1_mask.any(), jnp.argmax(g1_mask.any(axis=0)), 0)
    
    # Distance grids
    dist0 = jnp.abs(r_coords - g0_r) + jnp.abs(c_coords - g0_c)
    dist1 = jnp.abs(r_coords - g1_r) + jnp.abs(c_coords - g1_c)
    
    # Exponential decay weights (decay factor 0.3 for wider offensive range)
    weight0 = jnp.exp(-0.3 * dist0)
    weight1 = jnp.exp(-0.3 * dist1)
    
    # Potentials: owned troops close to ENEMY general
    pot0 = jnp.sum((state.grid_owners == 0) * state.grid_troops * weight1)
    pot1 = jnp.sum((state.grid_owners == 1) * state.grid_troops * weight0)
    
    return jnp.stack([pot0, pot1])

class GeneralsPPOTrainer:
    def __init__(
        self,
        height: int = 18,
        width: int = 18,
        num_mountains: int = 28,
        num_cities: int = 12,
        learning_rate: float = 2.5e-4,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        clip_eps: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        num_envs: int = 64,
        steps_per_rollout: int = 128,
        ppo_epochs: int = 4,
        batch_size: int = 256,
        reward_shaping_coef: float = 1e-5, # weight for defensive potential
        offensive_shaping_coef: float = 5e-5, # weight for offensive potential
    ):
        self.height = height
        self.width = width
        self.num_envs = num_envs
        self.steps_per_rollout = steps_per_rollout
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.clip_eps = clip_eps
        self.reward_shaping_coef = reward_shaping_coef
        self.offensive_shaping_coef = offensive_shaping_coef
        
        # Safety checks
        flat_size = num_envs * steps_per_rollout
        assert batch_size <= flat_size, f"Batch size ({batch_size}) cannot be larger than total rollout size ({flat_size} = num_envs * steps_per_rollout)"
        
        self.env = JaxGeneralsEnv(
            height=height,
            width=width,
            num_mountains=num_mountains,
            num_cities=num_cities
        )
        self.net = GeneralsPolicyValueNet(height=height, width=width)
        self.tx = optax.chain(
            optax.clip_by_global_norm(0.5),
            optax.adam(learning_rate, eps=1e-5)
        )

    def init_train_state(self, key: jax.random.PRNGKey) -> TrainState:
        dummy_obs = jnp.zeros((5, self.height, self.width))
        params = self.net.init(key, dummy_obs)
        opt_state = self.tx.init(params)
        return TrainState(params=params, opt_state=opt_state, step=0)

    def select_action(
        self,
        params: Any,
        obs: jnp.ndarray,
        action_mask: jnp.ndarray,
        key: jax.random.PRNGKey
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Runs network forward pass, masks logits, and samples action.
        """
        # Multi-agent batched forward: obs shape is (2, 5, H, W), action_mask is (2, H, W, 4, 2)
        # We vmap over the 2 players
        net_apply = jax.vmap(lambda o: self.net.apply(params, o))
        logits, values = net_apply(obs) # logits: (2, H*W*8), values: (2, 1)
        
        # Flatten mask: (2, H*W*8)
        flat_mask = action_mask.reshape(2, -1)
        
        # Mask logits
        masked_logits = jnp.where(flat_mask, logits, -1e9)
        
        # Sample action for each player
        sample_key0, sample_key1 = jax.random.split(key)
        act0 = jax.random.categorical(sample_key0, masked_logits[0])
        act1 = jax.random.categorical(sample_key1, masked_logits[1])
        actions = jnp.stack([act0, act1]) # (2,)
        
        # Compute log probabilities
        log_probs = jax.vmap(jax.nn.log_softmax)(masked_logits)
        action_log_probs = jnp.stack([log_probs[0, act0], log_probs[1, act1]]) # (2,)
        
        return actions, action_log_probs, values.squeeze(-1)

    def play_env_step(
        self,
        state: State,
        obs_dict: Dict[int, Dict[str, jnp.ndarray]],
        params: Any,
        key: jax.random.PRNGKey
    ) -> Tuple[State, Dict[int, Dict[str, jnp.ndarray]], Transition]:
        """
        Takes one step in the environment by evaluating the policy network.
        """
        # Collate observations and masks for both players
        # obs_dict[0]["observation"] shape: (5, H, W)
        obs_stack = jnp.stack([obs_dict[0]["observation"], obs_dict[1]["observation"]], axis=0) # (2, 5, H, W)
        mask_stack = jnp.stack([obs_dict[0]["action_mask"], obs_dict[1]["action_mask"]], axis=0) # (2, H, W, 4, 2)
        
        act_key, step_key = jax.random.split(key)
        flat_actions, log_probs, values = self.select_action(params, obs_stack, mask_stack, act_key)
        
        # Decode actions to env format: (2, 4)
        env_actions = jax.vmap(lambda a: decode_flat_action(a, self.height, self.width))(flat_actions)
        
        # Step env
        # Pass a split random key for potential environment stochasticity
        state_next, obs_next, rewards, dones, info = self.env.step(state, env_actions)
        
        # Shape rewards with Defensive and Offensive Potentials
        potentials_def_before = compute_defensive_potential(state, self.height, self.width)
        potentials_def_after = compute_defensive_potential(state_next, self.height, self.width)
        potential_def_delta = potentials_def_after - potentials_def_before
        
        potentials_off_before = compute_offensive_potential(state, self.height, self.width)
        potentials_off_after = compute_offensive_potential(state_next, self.height, self.width)
        potential_off_delta = potentials_off_after - potentials_off_before
        
        shaped_rewards = rewards + self.reward_shaping_coef * potential_def_delta + self.offensive_shaping_coef * potential_off_delta
        
        # If env is done, we reset it automatically using key in state
        # In JAX RL, auto-reset is standard to keep the shapes static
        reset_key, new_key = jax.random.split(state_next.key)
        reset_state, reset_obs = self.env.reset(reset_key)
        
        state_next = jax.tree_util.tree_map(
            lambda x, y: jnp.where(dones.any(), x, y),
            reset_state,
            state_next
        )
        obs_next = jax.tree_util.tree_map(
            lambda x, y: jnp.where(dones.any(), x, y),
            reset_obs,
            obs_next
        )
        
        transition = Transition(
            obs=obs_stack,
            actions=flat_actions,
            log_probs=log_probs,
            values=values,
            rewards=shaped_rewards,
            dones=dones,
            action_masks=mask_stack.reshape(2, -1)
        )
        
        return state_next, obs_next, transition

    def collect_rollout(
        self,
        env_state: State,
        env_obs: Dict[int, Dict[str, jnp.ndarray]],
        params: Any,
        key: jax.random.PRNGKey
    ) -> Tuple[State, Dict[int, Dict[str, jnp.ndarray]], Transition]:
        """
        Runs steps_per_rollout steps in vectorized environments to gather data.
        """
        def step_fn(carry, step_key):
            state, obs = carry
            state_next, obs_next, transition = self.play_env_step(state, obs, params, step_key)
            return (state_next, obs_next), transition
            
        keys = jax.random.split(key, self.steps_per_rollout)
        (next_state, next_obs), transitions = jax.lax.scan(step_fn, (env_state, env_obs), keys)
        return next_state, next_obs, transitions

    def loss_fn(
        self,
        params: Any,
        obs: jnp.ndarray,
        actions: jnp.ndarray,
        old_log_probs: jnp.ndarray,
        advantages: jnp.ndarray,
        targets: jnp.ndarray,
        action_masks: jnp.ndarray
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        """
        Standard PPO Actor-Critic Loss.
        """
        # Forward pass: vmap over both batch and players
        # obs shape: (B, 2, 5, H, W) -> we reshape to (B*2, 5, H, W)
        B, P, C, H, W = obs.shape
        flat_obs = obs.reshape(B * P, C, H, W)
        
        logits, values = jax.vmap(lambda o: self.net.apply(params, o))(flat_obs)
        logits = logits.reshape(B, P, -1)
        values = values.reshape(B, P)
        
        # Mask and evaluate log probs
        flat_masks = action_masks.reshape(B, P, -1)
        masked_logits = jnp.where(flat_masks, logits, -1e9)
        log_probs = jax.vmap(jax.vmap(jax.nn.log_softmax))(masked_logits)
        
        # Gather selected action log probabilities
        # actions shape: (B, P)
        selected_log_probs = jnp.take_along_axis(log_probs, actions[:, :, None], axis=-1).squeeze(-1)
        
        # Ratio
        ratio = jnp.exp(selected_log_probs - old_log_probs)
        
        # Policy loss
        surr1 = ratio * advantages
        surr2 = jnp.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        pi_loss = -jnp.minimum(surr1, surr2).mean()
        
        # Value loss
        vf_loss = 0.5 * jnp.square(values - targets).mean()
        
        # Entropy loss
        probs = jax.vmap(jax.vmap(jax.nn.softmax))(masked_logits)
        entropy = -jnp.sum(probs * jnp.where(flat_masks, log_probs, 0.0), axis=-1).mean()
        
        total_loss = pi_loss + self.vf_coef * vf_loss - self.ent_coef * entropy
        
        return total_loss, (pi_loss, vf_loss, entropy)

    def compute_advantages(
        self,
        rewards: jnp.ndarray,
        values: jnp.ndarray,
        dones: jnp.ndarray,
        next_value: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Computes Generalized Advantage Estimation (GAE) backwards in time.
        rewards: (T, 2)
        values: (T, 2)
        dones: (T, 2)
        next_value: (2,)
        """
        T = rewards.shape[0]
        
        def gae_step(carry, t):
            gae, next_val = carry
            r = rewards[t]
            v = values[t]
            d = dones[t]
            
            # GAE Delta
            delta = r + self.gamma * next_val * (1.0 - d) - v
            gae = delta + self.gamma * self.gae_lambda * (1.0 - d) * gae
            
            return (gae, v), gae
            
        _, advantages = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(next_value), next_value),
            jnp.arange(T - 1, -1, -1)
        )
        
        # Reverse advantages back to standard chronological order
        advantages = advantages[::-1]
        targets = advantages + values
        return advantages, targets

    def update_epoch(
        self,
        train_state: TrainState,
        transitions: Transition,
        advantages: jnp.ndarray,
        targets: jnp.ndarray,
        key: jax.random.PRNGKey
    ) -> Tuple[TrainState, jnp.ndarray]:
        """
        Performs mini-batch SGD updates over flat rollout batch.
        """
        T, B_env, P, C, H, W = transitions.obs.shape
        flat_size = T * B_env
        
        # Flatten time and environment batch dimensions
        obs = transitions.obs.reshape(flat_size, P, C, H, W)
        actions = transitions.actions.reshape(flat_size, P)
        log_probs = transitions.log_probs.reshape(flat_size, P)
        advantages = advantages.reshape(flat_size, P)
        targets = targets.reshape(flat_size, P)
        action_masks = transitions.action_masks.reshape(flat_size, P, -1)
        
        # Standardize advantages across batch
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Shuffle and reshape indices into static mini-batches
        perm = jax.random.permutation(key, flat_size)
        num_batches = flat_size // self.batch_size
        perm = perm[:num_batches * self.batch_size].reshape(num_batches, self.batch_size)
        
        def batch_step(carry_state, i):
            state_val = carry_state
            batch_idx = perm[i]
            
            m_obs = obs[batch_idx]
            m_actions = actions[batch_idx]
            m_log_probs = log_probs[batch_idx]
            m_advantages = advantages[batch_idx]
            m_targets = targets[batch_idx]
            m_masks = action_masks[batch_idx]
            
            grad_fn = jax.value_and_grad(self.loss_fn, has_aux=True)
            (loss, aux), grads = grad_fn(
                state_val.params, m_obs, m_actions, m_log_probs, m_advantages, m_targets, m_masks
            )
            
            # Apply gradient updates
            updates, new_opt_state = self.tx.update(grads, state_val.opt_state, state_val.params)
            new_params = optax.apply_updates(state_val.params, updates)
            
            new_state = TrainState(
                params=new_params,
                opt_state=new_opt_state,
                step=state_val.step + 1
            )
            return new_state, loss
            
        new_state, losses = jax.lax.scan(batch_step, train_state, jnp.arange(num_batches))
        return new_state, losses.mean()

    def train_step(
        self,
        train_state: TrainState,
        env_state: State,
        env_obs: Dict[int, Dict[str, jnp.ndarray]],
        key: jax.random.PRNGKey
    ) -> Tuple[TrainState, State, Dict[int, Dict[str, jnp.ndarray]], jnp.ndarray, jnp.ndarray]:
        """
        Complete PPO training step:
        1. Parallel rollouts (vmap rollout collection)
        2. Compute advantages (vmap GAE calculation)
        3. Optimize parameters (scan update epochs)
        """
        rollout_key, update_key = jax.random.split(key)
        
        # 1. Vectorized rollout collection over environment dimensions
        vmap_collect = jax.vmap(
            lambda s, o, k: self.collect_rollout(s, o, train_state.params, k),
            in_axes=(0, 0, 0)
        )
        
        rollout_keys = jax.random.split(rollout_key, self.num_envs)
        next_states, next_obses, transitions = vmap_collect(env_state, env_obs, rollout_keys)
        
        # Swap axes to chronological first format: (T, B_env, P, ...)
        swap_fn = lambda x: x.swapaxes(0, 1)
        transitions = jax.tree_util.tree_map(swap_fn, transitions)
        
        # 2. Estimate next values for GAE bootstrap
        obs_stack_next = jnp.stack([next_obses[0]["observation"], next_obses[1]["observation"]], axis=1) # (B_env, P, C, H, W)
        flat_obs_next = obs_stack_next.reshape(self.num_envs * 2, 5, self.height, self.width)
        
        _, next_values = jax.vmap(lambda o: self.net.apply(train_state.params, o))(flat_obs_next)
        next_values = next_values.reshape(self.num_envs, 2)
        
        # Vectorized GAE over environments (axis 1 of rollout matrix)
        vmap_gae = jax.vmap(
            lambda r, v, d, nv: self.compute_advantages(r, v, d, nv),
            in_axes=(1, 1, 1, 0),
            out_axes=(1, 1)
        )
        advantages, targets = vmap_gae(
            transitions.rewards,
            transitions.values,
            transitions.dones,
            next_values
        )
        
        # 3. Parameter optimization epochs
        epoch_keys = jax.random.split(update_key, self.ppo_epochs)
        
        def epoch_step(carry_state, epoch_key):
            new_state, loss = self.update_epoch(carry_state, transitions, advantages, targets, epoch_key)
            return new_state, loss
            
        updated_state, losses = jax.lax.scan(epoch_step, train_state, epoch_keys)
        mean_reward = transitions.rewards.mean()
        
        return updated_state, next_states, next_obses, losses.mean(), mean_reward

