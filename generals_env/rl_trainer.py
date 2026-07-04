import jax
import jax.numpy as jnp
import flax
import optax
import numpy as np
from typing import NamedTuple, Tuple, Dict, Any, Optional
from generals_env.env import JaxGeneralsEnv, State
from generals_env.rl_network import GeneralsPolicyValueNet

class Transition(NamedTuple):
    obs: jnp.ndarray       # (2, 5, H, W)
    actions: jnp.ndarray   # (2,) flat actions
    log_probs: jnp.ndarray # (2,)
    values: jnp.ndarray    # (2,)
    rewards: jnp.ndarray   # (2,)
    dones: jnp.ndarray     # (2,)
    action_masks: jnp.ndarray # (2, H*W*4), split validity is duplicated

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

def compute_shaping_potentials(
    state: State, height: int, width: int
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute defensive and offensive potentials in one vectorized pass."""
    flat_types = state.grid_types.reshape(-1)
    general_indices = jnp.stack([
        jnp.argmax(flat_types == 3),
        jnp.argmax(flat_types == 4),
    ])
    general_rows = general_indices // width
    general_cols = general_indices % width

    rows = jnp.arange(height)[None, :, None]
    cols = jnp.arange(width)[None, None, :]
    distances = (
        jnp.abs(rows - general_rows[:, None, None])
        + jnp.abs(cols - general_cols[:, None, None])
    )
    # XLA constant-folds these small lookup tables; indexing avoids evaluating
    # four grids of exponentials on every environment turn.
    distance_axis = jnp.arange(height + width)
    defensive_weights = jnp.exp(-0.5 * distance_axis)[distances]
    offensive_weights = jnp.exp(-0.3 * distance_axis)[distances]

    players = jnp.arange(2)[:, None, None]
    owned_troops = (
        state.grid_owners[None, :, :] == players
    ) * state.grid_troops[None, :, :]
    defensive = jnp.sum(owned_troops * defensive_weights, axis=(-2, -1))
    offensive = jnp.sum(
        owned_troops * offensive_weights[::-1], axis=(-2, -1)
    )
    return defensive, offensive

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
        axis_name: Optional[str] = None,
        attention: str = "axial",
        features: int = 48,
        trunk: str = "residual",
        precision: str = "float32",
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
        self.axis_name = axis_name
        
        # Safety checks
        flat_size = num_envs * steps_per_rollout
        assert batch_size <= flat_size, f"Batch size ({batch_size}) cannot be larger than total rollout size ({flat_size} = num_envs * steps_per_rollout)"
        
        self.env = JaxGeneralsEnv(
            height=height,
            width=width,
            num_mountains=num_mountains,
            num_cities=num_cities
        )
        compute_dtype = jnp.bfloat16 if precision == "bfloat16" else jnp.float32
        self.net = GeneralsPolicyValueNet(
            height=height,
            width=width,
            features=features,
            attention=attention,
            trunk=trunk,
            compute_dtype=compute_dtype,
        )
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
        logits, values = self.net.apply(params, obs)
        
        # Flatten mask: (2, H*W*8)
        flat_mask = action_mask.reshape(2, -1)
        
        # Mask logits
        masked_logits = jnp.where(flat_mask, logits, -1e9)
        
        # Sample action for each player
        sample_keys = jax.random.split(key, masked_logits.shape[0])
        actions = jax.vmap(jax.random.categorical)(sample_keys, masked_logits)
        
        # Compute log probabilities
        log_probs = jax.nn.log_softmax(masked_logits, axis=-1)
        action_log_probs = jnp.take_along_axis(
            log_probs, actions[:, None], axis=-1
        ).squeeze(-1)
        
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
        env_actions = decode_flat_action(flat_actions, self.height, self.width)
        
        # Step env
        # Pass a split random key for potential environment stochasticity
        state_next, obs_next, rewards, dones, info = self.env.step(state, env_actions)
        
        # Shape rewards with Defensive and Offensive Potentials
        if self.reward_shaping_coef or self.offensive_shaping_coef:
            potentials_before = compute_shaping_potentials(
                state, self.height, self.width
            )
            potentials_after = compute_shaping_potentials(
                state_next, self.height, self.width
            )
            shaped_rewards = (
                rewards
                + self.reward_shaping_coef * (potentials_after[0] - potentials_before[0])
                + self.offensive_shaping_coef * (potentials_after[1] - potentials_before[1])
            )
        else:
            shaped_rewards = rewards
        
        # If env is done, we reset it automatically using key in state
        # In JAX RL, auto-reset is standard to keep the shapes static
        # Do not build a random board on every turn. lax.cond executes reset
        # only for terminal environments while retaining static JAX shapes.
        state_next, obs_next = jax.lax.cond(
            dones.any(),
            lambda reset_key: self.env.reset(reset_key),
            lambda _: (state_next, obs_next),
            step_key,
        )
        
        transition = Transition(
            obs=obs_stack,
            actions=flat_actions,
            log_probs=log_probs,
            values=values,
            rewards=shaped_rewards,
            dones=dones,
            # Both split choices have identical validity. Store one bit per
            # source/direction and broadcast it during PPO updates.
            action_masks=mask_stack[..., 0].reshape(2, -1)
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
        
        logits, values = self.net.apply(params, flat_obs)
        logits = logits.reshape(B, P, -1)
        values = values.reshape(B, P)
        
        # Mask and evaluate log probs
        direction_masks = action_masks.reshape(B, P, -1)
        flat_masks = jnp.broadcast_to(
            direction_masks[..., None],
            (*direction_masks.shape, 2),
        ).reshape(B, P, -1)
        masked_logits = jnp.where(flat_masks, logits, -1e9)
        log_probs = jax.nn.log_softmax(masked_logits, axis=-1)
        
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
        probs = jnp.exp(log_probs)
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
        rewards/values/dones: (T, ..., 2)
        next_value: (..., 2)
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
            if self.axis_name is not None:
                grads = jax.lax.pmean(grads, axis_name=self.axis_name)
                loss = jax.lax.pmean(loss, axis_name=self.axis_name)
            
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
        
        # 1. Scan time sequentially while vectorizing the independent
        # environment axis inside each turn. This directly produces
        # chronological (T, B_env, ...) transitions without a transpose.
        rollout_keys = jax.random.split(
            rollout_key, self.steps_per_rollout * self.num_envs
        ).reshape(self.steps_per_rollout, self.num_envs, 2)

        def batched_env_step(carry, step_keys):
            states, obses = carry
            next_states, next_obses, step_transitions = jax.vmap(
                lambda s, o, k: self.play_env_step(
                    s, o, train_state.params, k
                )
            )(states, obses, step_keys)
            return (next_states, next_obses), step_transitions

        (next_states, next_obses), transitions = jax.lax.scan(
            batched_env_step,
            (env_state, env_obs),
            rollout_keys,
        )
        
        # 2. Estimate next values for GAE bootstrap
        obs_stack_next = jnp.stack([next_obses[0]["observation"], next_obses[1]["observation"]], axis=1) # (B_env, P, C, H, W)
        flat_obs_next = obs_stack_next.reshape(self.num_envs * 2, 5, self.height, self.width)
        
        _, next_values = self.net.apply(train_state.params, flat_obs_next)
        next_values = next_values.reshape(self.num_envs, 2)
        
        # GAE's elementwise body naturally handles all environments/players.
        advantages, targets = self.compute_advantages(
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
        if self.axis_name is not None:
            mean_reward = jax.lax.pmean(mean_reward, axis_name=self.axis_name)
        
        return updated_state, next_states, next_obses, losses.mean(), mean_reward
