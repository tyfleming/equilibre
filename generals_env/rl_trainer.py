import jax
import jax.numpy as jnp
import flax
import optax
import numpy as np
from typing import NamedTuple, Tuple, Dict, Any, Optional
from generals_env.env import JaxGeneralsEnv, State
from generals_env.rl_network import GeneralsRecurrentPolicyValueNet
from generals_env.belief_tracker import BeliefState, BeliefTracker
from generals_env.hierarchical_actions import HierarchicalOptionSpace

class Transition(NamedTuple):
    obs: jnp.ndarray          # (2, 5, H, W)
    actions: jnp.ndarray      # (2,) flat actions
    values: jnp.ndarray       # (2,)
    rewards: jnp.ndarray      # (2,)
    dones: jnp.ndarray        # (2,)
    action_masks: jnp.ndarray  # (2, H*W*4), split validity is duplicated
    search_actions: jnp.ndarray # (2,) target action chosen by POMCP search
    search_values: jnp.ndarray  # (2,) target value chosen by POMCP search
    carry_states: jnp.ndarray   # (2, H, W, features)
    options: jnp.ndarray        # (2,) chosen options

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
        num_particles: int = 32,
        depth: int = 4,
    ):
        self.height = height
        self.width = width
        self.num_particles = num_particles
        self.depth = depth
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
        self.features = features
        self.option_space = HierarchicalOptionSpace(height, width)
        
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
        self.net = GeneralsRecurrentPolicyValueNet(
            height=height,
            width=width,
            features=features,
            compute_dtype=compute_dtype,
        )
        self.tx = optax.chain(
            optax.clip_by_global_norm(0.5),
            optax.adam(learning_rate, eps=1e-5)
        )

    def init_train_state(self, key: jax.random.PRNGKey) -> TrainState:
        dummy_obs = jnp.zeros((5, self.height, self.width))
        dummy_carry = jnp.zeros((self.height, self.width, self.features))
        params = self.net.init(key, dummy_carry, dummy_obs)
        opt_state = self.tx.init(params)
        return TrainState(params=params, opt_state=opt_state, step=0)

    def select_action(
        self,
        params: Any,
        carry_states: jnp.ndarray,
        obs: jnp.ndarray,
        action_mask: jnp.ndarray,
        key: jax.random.PRNGKey
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Fallback action selection wrapper for recurrent networks.
        """
        next_carry, (logits, values) = self.net.apply(params, carry_states, obs)
        flat_mask = action_mask.reshape(2, -1)
        masked_logits = jnp.where(flat_mask, logits, -1e9)
        sample_keys = jax.random.split(key, masked_logits.shape[0])
        actions = jax.vmap(jax.random.categorical)(sample_keys, masked_logits)
        return next_carry, actions, values.squeeze(-1)

    def play_env_step(
        self,
        state: State,
        obs_dict: Dict[int, Dict[str, jnp.ndarray]],
        carry_states: jnp.ndarray,
        params: Any,
        belief: BeliefState,
        key: jax.random.PRNGKey
    ) -> Tuple[State, Dict[int, Dict[str, jnp.ndarray]], jnp.ndarray, BeliefState, Transition]:
        """
        Takes one step in the environment using POMCP search lookahead and recurrent network.
        """
        obs_stack = jnp.stack([obs_dict[0]["observation"], obs_dict[1]["observation"]], axis=0) # (2, 5, H, W)
        mask_stack = jnp.stack([obs_dict[0]["action_mask"], obs_dict[1]["action_mask"]], axis=0) # (2, H, W, 4, 2)
        
        # 1. Update carry state and get actor-critic outputs
        next_carry_states, (logits, values) = self.net.apply(params, carry_states, obs_stack)
        
        # 2. Run POMCP search in parallel for both players
        search_key, opt_key = jax.random.split(key)
        opt_keys = jax.random.split(opt_key, 2)
        from generals_env.mcts_pomcp import POMCPSearch
        search_engine = POMCPSearch(self.env, self.net, self.option_space)
        
        def run_search(p_idx):
            p_belief = BeliefState(
                enemy_general_prob=belief.enemy_general_prob[p_idx],
                neutral_city_prob=belief.neutral_city_prob[p_idx],
                enemy_troop_estimate=belief.enemy_troop_estimate[p_idx]
            )
            return search_engine.search(opt_keys[p_idx], state, obs_stack[p_idx], mask_stack[p_idx], params, p_belief, p_idx, K=self.num_particles, depth=self.depth)
            
        best_options = jax.vmap(run_search)(jnp.arange(2))
        
        # 3. Translate options to low-level target actions
        r0, c0, d0 = self.option_space.select_action_for_option(best_options[0], state, 0)
        u0 = (r0 * self.width + c0) * 8 + d0 * 2
        
        r1, c1, d1 = self.option_space.select_action_for_option(best_options[1], state, 1)
        u1 = (r1 * self.width + c1) * 8 + d1 * 2
        
        search_actions = jnp.stack([u0, u1])
        search_values = values.squeeze(-1) # network value serves as baseline target
        
        env_actions = decode_flat_action(search_actions, self.height, self.width)
        
        # 4. Step environment
        state_next, obs_next, rewards, dones, info = self.env.step(state, env_actions)
        
        # Shape rewards
        if self.reward_shaping_coef or self.offensive_shaping_coef:
            potentials_before = compute_shaping_potentials(state, self.height, self.width)
            potentials_after = compute_shaping_potentials(state_next, self.height, self.width)
            shaped_rewards = (
                rewards
                + self.reward_shaping_coef * (potentials_after[0] - potentials_before[0])
                + self.offensive_shaping_coef * (potentials_after[1] - potentials_before[1])
            )
        else:
            shaped_rewards = rewards

        # 5. Update belief state tracker for both players
        tracker = BeliefTracker(self.height, self.width)
        
        vis_stack = jnp.stack([obs_dict[0]["action_mask"][:, :, 0, 0], obs_dict[1]["action_mask"][:, :, 0, 0]])
        obs_types_stack = jnp.stack([obs_dict[0]["observation"][3].astype(jnp.int8), obs_dict[1]["observation"][3].astype(jnp.int8)])
        obs_owners_stack = jnp.stack([obs_dict[0]["observation"][4].astype(jnp.int8) - 1, obs_dict[1]["observation"][4].astype(jnp.int8) - 1])
        obs_troops_stack = jnp.stack([
            obs_dict[0]["observation"][0] + obs_dict[0]["observation"][1],
            obs_dict[1]["observation"][0] + obs_dict[1]["observation"][1]
        ])

        def update_belief_p(p_idx):
            p_belief = BeliefState(
                enemy_general_prob=belief.enemy_general_prob[p_idx],
                neutral_city_prob=belief.neutral_city_prob[p_idx],
                enemy_troop_estimate=belief.enemy_troop_estimate[p_idx]
            )
            vis = vis_stack[p_idx]
            obs_types = obs_types_stack[p_idx]
            obs_owners = obs_owners_stack[p_idx]
            obs_troops = obs_troops_stack[p_idx]
            return tracker.update(p_belief, vis, obs_types, obs_owners, obs_troops, p_idx)
            
        next_beliefs = jax.vmap(update_belief_p)(jnp.arange(2))
        
        # Reset environment on terminal state
        state_next, obs_next = jax.lax.cond(
            dones.any(),
            lambda reset_key: self.env.reset(reset_key),
            lambda _: (state_next, obs_next),
            search_key,
        )
        
        transition = Transition(
            obs=obs_stack,
            actions=search_actions,
            values=values.squeeze(-1),
            rewards=shaped_rewards,
            dones=dones,
            action_masks=mask_stack[..., 0].reshape(2, -1),
            search_actions=search_actions,
            search_values=search_values,
            carry_states=carry_states,
            options=best_options
        )
        
        return state_next, obs_next, next_carry_states, next_beliefs, transition

    def collect_rollout(
        self,
        env_state: State,
        env_obs: Dict[int, Dict[str, jnp.ndarray]],
        carry_states: jnp.ndarray,
        belief: BeliefState,
        params: Any,
        key: jax.random.PRNGKey
    ) -> Tuple[State, Dict[int, Dict[str, jnp.ndarray]], jnp.ndarray, BeliefState, Transition]:
        """
        Runs steps_per_rollout steps in vectorized environments to gather data.
        """
        def step_fn(carry, step_key):
            state, obs, carry_s, bel = carry
            state_next, obs_next, next_carry, next_bel, transition = self.play_env_step(
                state, obs, carry_s, params, bel, step_key
            )
            return (state_next, obs_next, next_carry, next_bel), transition
            
        keys = jax.random.split(key, self.steps_per_rollout)
        (next_state, next_obs, next_carry, next_bel), transitions = jax.lax.scan(
            step_fn, (env_state, env_obs, carry_states, belief), keys
        )
        return next_state, next_obs, next_carry, next_bel, transitions

    def loss_fn(
        self,
        params: Any,
        carry_states: jnp.ndarray,      # (B, P, H, W, features)
        obs: jnp.ndarray,               # (B, P, 5, H, W)
        search_actions: jnp.ndarray,    # (B, P)
        search_values: jnp.ndarray,     # (B, P)
        action_masks: jnp.ndarray,      # (B, P, H, W, 4, 2)
        options: jnp.ndarray,           # (B, P)
        rewards: jnp.ndarray,           # (B, P)
        next_carry_states: jnp.ndarray  # (B, P, H, W, features)
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        """
        BSV-EZ Hybrid Loss (SimSiam Representation + Value Prefix + MuZero Targets).
        """
        B, P, C, H, W = obs.shape
        flat_obs = obs.reshape(B * P, C, H, W)
        
        # carry_states has shape (B, P, H, W, features)
        features = carry_states.shape[-1]
        flat_carry = carry_states.reshape(B * P, H, W, features)
        
        # Forward pass on recurrent network
        _, (logits, values) = self.net.apply(params, flat_carry, flat_obs)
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
        
        # 1. Policy Loss: Cross Entropy with respect to search actions
        policy_loss = -jnp.take_along_axis(log_probs, search_actions[:, :, None], axis=-1).squeeze(-1)
        
        # Avoid gradient explosions by masking out steps where the search target was invalid (e.g. startup/no-troops)
        target_valid = jnp.take_along_axis(flat_masks, search_actions[:, :, None], axis=-1).squeeze(-1)
        policy_loss = jnp.where(target_valid, policy_loss, 0.0)
        num_valid = jnp.maximum(jnp.sum(target_valid), 1.0)
        pi_loss = jnp.sum(policy_loss) / num_valid
        
        # 2. Value Loss: MSE with respect to search values
        vf_loss = 0.5 * jnp.square(values - search_values).mean()
        
        # 3. Dynamics Model Evaluation
        flat_options = options.reshape(-1)
        pred_next_carry, pred_rewards = self.net.apply(
            params,
            flat_carry,
            flat_options,
            method=self.net.dynamics_model
        )
        
        # 4. Self-Supervised Consistency Loss (SimSiam Representation)
        # Project predicted next carry states
        proj_pred = self.net.apply(
            params,
            pred_next_carry,
            method=self.net.project
        )
        
        # Project actual next carry states (stop-gradient to prevent representation collapse)
        flat_next_carry_target = jax.lax.stop_gradient(next_carry_states.reshape(B * P, H, W, features))
        proj_target = self.net.apply(
            params,
            flat_next_carry_target,
            method=self.net.project
        )
        
        # Cosine similarity loss (negated because we minimize loss)
        def stable_normalize(x):
            square_sum = jnp.sum(jnp.square(x), axis=-1, keepdims=True)
            return x / jnp.sqrt(square_sum + 1e-8)
            
        proj_pred_norm = stable_normalize(proj_pred)
        proj_target_norm = stable_normalize(proj_target)
        rep_loss = -jnp.sum(proj_pred_norm * proj_target_norm, axis=-1).mean()
        
        # 5. Value Prefix Loss (MSE vs actual environment step rewards)
        prefix_loss = 0.5 * jnp.square(pred_rewards - rewards.reshape(-1)).mean()
        
        total_loss = pi_loss + self.vf_coef * vf_loss + 0.1 * rep_loss + 0.1 * prefix_loss
        return total_loss, (pi_loss, vf_loss, rep_loss, prefix_loss)

    def compute_advantages(
        self,
        rewards: jnp.ndarray,
        values: jnp.ndarray,
        dones: jnp.ndarray,
        next_value: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Legacy PPO compute advantages placeholder.
        """
        return rewards, values

    def update_epoch(
        self,
        train_state: TrainState,
        transitions: Transition,
        next_carry_states: jnp.ndarray,
        key: jax.random.PRNGKey
    ) -> Tuple[TrainState, jnp.ndarray]:
        """
        Performs mini-batch SGD updates over flat rollout batch.
        """
        T, B_env, P, C, H, W = transitions.obs.shape
        flat_size = T * B_env
        
        # Flatten time and environment batch dimensions
        obs = transitions.obs.reshape(flat_size, P, C, H, W)
        features = transitions.carry_states.shape[-1]
        carry_states = transitions.carry_states.reshape(flat_size, P, H, W, features)
        search_actions = transitions.search_actions.reshape(flat_size, P)
        search_values = transitions.search_values.reshape(flat_size, P)
        action_masks = transitions.action_masks.reshape(flat_size, P, -1)
        options = transitions.options.reshape(flat_size, P)
        rewards = transitions.rewards.reshape(flat_size, P)
        next_carry_states_flat = next_carry_states.reshape(flat_size, P, H, W, features)
        
        # Shuffle and reshape indices into static mini-batches
        perm = jax.random.permutation(key, flat_size)
        num_batches = flat_size // self.batch_size
        perm = perm[:num_batches * self.batch_size].reshape(num_batches, self.batch_size)
        
        def batch_step(carry_state, i):
            state_val = carry_state
            batch_idx = perm[i]
            
            m_obs = obs[batch_idx]
            m_carry = carry_states[batch_idx]
            m_actions = search_actions[batch_idx]
            m_values = search_values[batch_idx]
            m_masks = action_masks[batch_idx]
            m_options = options[batch_idx]
            m_rewards = rewards[batch_idx]
            m_next_carry = next_carry_states_flat[batch_idx]
            
            grad_fn = jax.value_and_grad(self.loss_fn, has_aux=True)
            (loss, aux), grads = grad_fn(
                state_val.params, m_carry, m_obs, m_actions, m_values, m_masks,
                m_options, m_rewards, m_next_carry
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
        carry_states: jnp.ndarray,
        belief: BeliefState,
        key: jax.random.PRNGKey
    ) -> Tuple[TrainState, State, Dict[int, Dict[str, jnp.ndarray]], jnp.ndarray, BeliefState, jnp.ndarray, jnp.ndarray]:
        """
        Complete BSV-EZ Hybrid training step.
        """
        rollout_key, update_key = jax.random.split(key)
        
        # 1. Sequential rollout scans
        rollout_keys = jax.random.split(
            rollout_key, self.steps_per_rollout * self.num_envs
        ).reshape(self.steps_per_rollout, self.num_envs, 2)

        def batched_env_step(carry, step_keys):
            states, obses, carry_s, bel = carry
            next_states, next_obses, next_carry, next_bel, step_transitions = jax.vmap(
                lambda s, o, c, b, k: self.play_env_step(
                    s, o, c, train_state.params, b, k
                )
            )(states, obses, carry_s, bel, step_keys)
            return (next_states, next_obses, next_carry, next_bel), step_transitions

        (next_states, next_obses, next_carry, next_bel), transitions = jax.lax.scan(
            batched_env_step,
            (env_state, env_obs, carry_states, belief),
            rollout_keys,
        )
        
        # 2. Append next_carry target states
        next_carry_states = jnp.concatenate([
            transitions.carry_states[1:],
            next_carry[None, ...]
        ], axis=0)
        
        # 3. Parameter optimization epochs
        epoch_keys = jax.random.split(update_key, self.ppo_epochs)
        
        def epoch_step(carry_state, epoch_key):
            new_state, loss = self.update_epoch(carry_state, transitions, next_carry_states, epoch_key)
            return new_state, loss
            
        updated_state, losses = jax.lax.scan(epoch_step, train_state, epoch_keys)
        mean_reward = transitions.rewards.mean()
        if self.axis_name is not None:
            mean_reward = jax.lax.pmean(mean_reward, axis_name=self.axis_name)
        
        return updated_state, next_states, next_obses, next_carry, next_bel, losses.mean(), mean_reward
