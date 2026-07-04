import jax
import jax.numpy as jnp
import flax
import optax
import numpy as np
from typing import NamedTuple, Tuple, Dict, Any, Optional
from generals_env.env import JaxGeneralsEnv, State
from generals_env.rl_network import (
    GeneralsRecurrentPolicyValueNet,
    hierarchical_log_probs,
)
from generals_env.belief_tracker import BeliefState, BeliefTracker
from generals_env.hierarchical_actions import HierarchicalOptionSpace

class Transition(NamedTuple):
    obs: jnp.ndarray          # (2, 5, H, W)
    actions: jnp.ndarray      # (2,) flat actions
    values: jnp.ndarray       # (2,)
    rewards: jnp.ndarray      # (2,)
    dones: jnp.ndarray        # (2,)
    action_masks: jnp.ndarray  # (2, H*W*4), split validity is duplicated
    search_actions: jnp.ndarray # (2,) composite action chosen by latent search
    search_candidates: jnp.ndarray # (2, K) sparse composite action codes
    search_policy: jnp.ndarray  # (2, K) EfficientZero visit distribution
    search_values: jnp.ndarray  # (2,) target value chosen by POMCP search
    carry_states: jnp.ndarray   # (2, H, W, features)
    options: jnp.ndarray        # (2,) chosen options
    enemy_general_targets: jnp.ndarray # (2, H*W), training only
    enemy_troop_targets: jnp.ndarray # (2, H, W), training only
    enemy_owner_targets: jnp.ndarray # (2, H, W), training only
    opponent_option_targets: jnp.ndarray # (2,), training only
    learner_player: jnp.ndarray # scalar seat assigned to the learner
    territory_advantages: jnp.ndarray # (2,) authoritative diagnostic only
    troop_advantages: jnp.ndarray # (2,) authoritative diagnostic only

class TrainState(NamedTuple):
    params: Any
    opt_state: Any
    step: int


class TrainingMetrics(NamedTuple):
    total_loss: jnp.ndarray
    policy_loss: jnp.ndarray
    value_loss: jnp.ndarray
    consistency_loss: jnp.ndarray
    prefix_loss: jnp.ndarray
    auxiliary_loss: jnp.ndarray
    chance_entropy: jnp.ndarray
    chance_effective_codes: jnp.ndarray
    grad_norm: jnp.ndarray
    parameter_norm: jnp.ndarray
    update_norm: jnp.ndarray
    update_to_parameter_ratio: jnp.ndarray
    learning_rate: jnp.ndarray
    policy_entropy: jnp.ndarray
    value_mean: jnp.ndarray
    value_target_mae: jnp.ndarray
    search_entropy: jnp.ndarray
    search_max_probability: jnp.ndarray
    search_value_delta: jnp.ndarray
    invalid_action_rate: jnp.ndarray
    half_move_rate: jnp.ndarray
    episode_end_rate: jnp.ndarray
    learner_player1_fraction: jnp.ndarray
    option_entropy: jnp.ndarray
    territory_advantage: jnp.ndarray
    troop_advantage: jnp.ndarray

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


def select_player_axis(array: jnp.ndarray, players: jnp.ndarray) -> jnp.ndarray:
    """Select a dynamic player from axis 2 of a [B, T, P, ...] tensor."""
    batch, time = players.shape
    selected = array[
        jnp.arange(batch)[:, None],
        jnp.arange(time)[None, :],
        players.astype(jnp.int32),
    ]
    return selected[:, :, None]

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
        learner_player_only: bool = False,
        td_steps: int = 5,
        unroll_steps: int = 5,
        num_candidates: int = 16,
        num_chance_codes: int = 8,
        search_mode: str = "standard",
        beam_width: int = 4,
        action_branches: int = 2,
        chance_branches: int = 2,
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
        self.learning_rate = learning_rate
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.clip_eps = clip_eps
        self.reward_shaping_coef = reward_shaping_coef
        self.offensive_shaping_coef = offensive_shaping_coef
        self.axis_name = axis_name
        self.features = features
        self.learner_player_only = learner_player_only
        self.td_steps = td_steps
        self.unroll_steps = unroll_steps
        self.num_candidates = num_candidates
        self.num_chance_codes = num_chance_codes
        self.search_mode = search_mode
        self.beam_width = beam_width
        self.action_branches = action_branches
        self.chance_branches = chance_branches
        self.option_space = HierarchicalOptionSpace(height, width)

        # Safety checks
        flat_size = num_envs * steps_per_rollout
        assert batch_size <= flat_size, f"Batch size ({batch_size}) cannot be larger than total rollout size ({flat_size} = num_envs * steps_per_rollout)"
        if search_mode not in ("standard", "hybrid"):
            raise ValueError(f"Unknown search mode: {search_mode}")
        if min(beam_width, action_branches, chance_branches) < 1:
            raise ValueError("Hybrid beam and branch widths must be positive")
        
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
            attention=attention,
            num_chance_codes=num_chance_codes,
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
        next_carry, (policy, values) = self.net.apply(
            params, carry_states, obs
        )
        log_probs = hierarchical_log_probs(policy, action_mask)
        sample_keys = jax.random.split(key, log_probs.shape[0])
        composite = jax.vmap(jax.random.categorical)(sample_keys, log_probs)
        actions = composite % (self.height * self.width * 8)
        return next_carry, actions, values.squeeze(-1)

    def play_env_step(
        self,
        state: State,
        obs_dict: Dict[int, Dict[str, jnp.ndarray]],
        carry_states: jnp.ndarray,
        params: Any,
        belief: BeliefState,
        key: jax.random.PRNGKey,
        opponent_params: Optional[Any] = None,
        learner_player: jnp.ndarray = jnp.asarray(0, dtype=jnp.int32),
    ) -> Tuple[State, Dict[int, Dict[str, jnp.ndarray]], jnp.ndarray, BeliefState, Transition]:
        """
        Takes one step using EfficientZero latent search and recurrent representation.
        """
        obs_stack = jnp.stack([obs_dict[0]["observation"], obs_dict[1]["observation"]], axis=0) # (2, 5, H, W)
        mask_stack = jnp.stack([obs_dict[0]["action_mask"], obs_dict[1]["action_mask"]], axis=0) # (2, H, W, 4, 2)
        
        # 1. Update carry state and get actor-critic outputs
        if opponent_params is None:
            next_carry_states, (logits, values) = self.net.apply(
                params, carry_states, obs_stack
            )
        else:
            def apply_seats(learner_is_player0):
                params0 = jax.tree_util.tree_map(
                    lambda learner, opponent: jnp.where(
                        learner_is_player0, learner, opponent
                    ), params, opponent_params,
                )
                params1 = jax.tree_util.tree_map(
                    lambda learner, opponent: jnp.where(
                        learner_is_player0, opponent, learner
                    ), params, opponent_params,
                )
                carry0, outputs0 = self.net.apply(
                    params0, carry_states[0], obs_stack[0]
                )
                carry1, outputs1 = self.net.apply(
                    params1, carry_states[1], obs_stack[1]
                )
                return carry0, outputs0, carry1, outputs1

            next_carry0, (logits0, value0), next_carry1, (logits1, value1) = (
                apply_seats(learner_player == 0)
            )
            next_carry_states = jnp.stack([next_carry0, next_carry1])
            logits = jax.tree_util.tree_map(
                lambda left, right: jnp.stack([left, right]), logits0, logits1
            )
            values = jnp.stack([value0, value1])

        # 2. EfficientZero search operates entirely in learned latent space.
        search_key, action_key = jax.random.split(key)
        search_keys = jax.random.split(search_key, 2)
        action_keys = jax.random.split(action_key, 2)
        from generals_env.efficientzero_search import EfficientZeroSearch
        search_engine = EfficientZeroSearch(self.net, discount=self.gamma)
        effective_opponent_params = params if opponent_params is None else opponent_params
        params0 = jax.tree_util.tree_map(
            lambda learner, opponent: jnp.where(
                learner_player == 0, learner, opponent
            ), params, effective_opponent_params,
        )
        params1 = jax.tree_util.tree_map(
            lambda learner, opponent: jnp.where(
                learner_player == 0, opponent, learner
            ), params, effective_opponent_params,
        )

        candidates0, policy0, search_value0 = search_engine.search(
            params0, next_carry_states[0], jax.tree_util.tree_map(lambda x: x[0], logits),
            values[0], mask_stack[0], search_keys[0],
            self.num_particles, self.depth, self.num_candidates
            , search_mode=self.search_mode, beam_width=self.beam_width,
            action_branches=self.action_branches,
            chance_branches=self.chance_branches
        )
        candidates1, policy1, search_value1 = search_engine.search(
            params1, next_carry_states[1],
            jax.tree_util.tree_map(lambda x: x[1], logits),
            values[1], mask_stack[1], search_keys[1],
            self.num_particles, self.depth, self.num_candidates
            , search_mode=self.search_mode, beam_width=self.beam_width,
            action_branches=self.action_branches,
            chance_branches=self.chance_branches
        )
        search_candidates = jnp.stack([candidates0, candidates1])
        search_policy = jnp.stack([policy0, policy1])
        search_values = jnp.stack([search_value0, search_value1])
        candidate_indices = jax.vmap(jax.random.categorical)(
            action_keys, jnp.log(search_policy + 1e-8)
        )
        composite_actions = jnp.take_along_axis(
            search_candidates, candidate_indices[:, None], axis=-1
        ).squeeze(-1)
        low_actions = composite_actions % (self.height * self.width * 8)
        env_actions = decode_flat_action(low_actions, self.height, self.width)

        # Privileged labels are recorded for auxiliary representation learning
        # only. They never enter representation, prediction, or search.
        enemy_ids = jnp.array([1, 0], dtype=state.grid_owners.dtype)
        enemy_owner_targets = (
            state.grid_owners[None] == enemy_ids[:, None, None]
        ).astype(jnp.float32)
        enemy_troop_targets = (
            enemy_owner_targets * state.grid_troops[None]
        ).astype(jnp.float32)
        enemy_general_targets = jnp.stack([
            (state.grid_types == 4).reshape(-1),
            (state.grid_types == 3).reshape(-1),
        ]).astype(jnp.float32)
        enemy_general_targets /= jnp.maximum(
            enemy_general_targets.sum(axis=-1, keepdims=True), 1.0
        )
        strategic_options = composite_actions // (self.height * self.width * 8)
        opponent_option_targets = strategic_options[::-1]
        owned_cells = jnp.stack([
            jnp.sum(state.grid_owners == 0),
            jnp.sum(state.grid_owners == 1),
        ]).astype(jnp.float32)
        owned_troops = jnp.stack([
            jnp.sum(jnp.where(state.grid_owners == 0, state.grid_troops, 0)),
            jnp.sum(jnp.where(state.grid_owners == 1, state.grid_troops, 0)),
        ]).astype(jnp.float32)
        territory_advantages = owned_cells - owned_cells[::-1]
        troop_advantages = owned_troops - owned_troops[::-1]
        
        # 4. Step environment
        state_next, obs_next, rewards, dones, info = self.env.step(state, env_actions)
        
        # Shape rewards
        if self.reward_shaping_coef or self.offensive_shaping_coef:
            potentials_before = compute_shaping_potentials(state, self.height, self.width)
            potentials_after = compute_shaping_potentials(state_next, self.height, self.width)
            shaped_rewards = (
                rewards
                + self.reward_shaping_coef * (
                    self.gamma * potentials_after[0] - potentials_before[0]
                )
                + self.offensive_shaping_coef * (
                    self.gamma * potentials_after[1] - potentials_before[1]
                )
            )
        else:
            shaped_rewards = rewards

        # 5. Update belief state tracker for both players
        tracker = BeliefTracker(self.height, self.width)
        
        next_obs_stack = jnp.stack([
            obs_next[0]["observation"], obs_next[1]["observation"]
        ])
        vis_stack = next_obs_stack[:, 4].astype(bool)
        obs_types_stack = next_obs_stack[:, 3].astype(jnp.int8)
        player_ids = jnp.arange(2, dtype=jnp.int8)[:, None, None]
        own_visible = next_obs_stack[:, 0] > 0
        enemy_visible = next_obs_stack[:, 1] > 0
        obs_owners_stack = jnp.where(
            own_visible,
            player_ids,
            jnp.where(enemy_visible, 1 - player_ids, -1),
        ).astype(jnp.int8)
        obs_troops_stack = jnp.sum(next_obs_stack[:, :3], axis=1)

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
        episode_done = dones.any()
        next_carry_states = jnp.where(
            episode_done, jnp.zeros_like(next_carry_states), next_carry_states
        )
        initial_belief = tracker.init_belief()
        next_beliefs = jax.tree_util.tree_map(
            lambda current, initial: jnp.where(
                episode_done,
                jnp.broadcast_to(initial, current.shape),
                current,
            ),
            next_beliefs,
            initial_belief,
        )
        
        transition = Transition(
            obs=obs_stack,
            actions=low_actions,
            values=values.squeeze(-1),
            rewards=shaped_rewards,
            dones=dones,
            action_masks=mask_stack[..., 0].reshape(2, -1),
            search_actions=composite_actions,
            search_candidates=search_candidates,
            search_policy=search_policy,
            search_values=search_values,
            carry_states=carry_states,
            options=composite_actions,
            enemy_general_targets=enemy_general_targets,
            enemy_troop_targets=enemy_troop_targets,
            enemy_owner_targets=enemy_owner_targets,
            opponent_option_targets=opponent_option_targets,
            learner_player=learner_player,
            territory_advantages=territory_advantages,
            troop_advantages=troop_advantages,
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
        search_candidates: jnp.ndarray, # (B, P, K)
        search_policy: jnp.ndarray,     # (B, P, K)
        search_values: jnp.ndarray,     # (B, P)
        action_masks: jnp.ndarray,      # (B, P, H, W, 4, 2)
        options: jnp.ndarray,           # (B, P)
        rewards: jnp.ndarray,           # (B, P)
        next_carry_states: jnp.ndarray  # (B, P, H, W, features)
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        """
        EfficientZero policy, value-prefix, value, and consistency losses.
        """
        B, P, C, H, W = obs.shape
        if self.learner_player_only:
            obs = obs[:, :1]
            carry_states = carry_states[:, :1]
            search_actions = search_actions[:, :1]
            search_candidates = search_candidates[:, :1]
            search_policy = search_policy[:, :1]
            search_values = search_values[:, :1]
            action_masks = action_masks[:, :1]
            options = options[:, :1]
            rewards = rewards[:, :1]
            next_carry_states = next_carry_states[:, :1]
            P = 1
        flat_obs = obs.reshape(B * P, C, H, W)
        
        # carry_states has shape (B, P, H, W, features)
        features = carry_states.shape[-1]
        flat_carry = carry_states.reshape(B * P, H, W, features)
        
        # Forward pass on recurrent network
        latent_states, (policy_logits, values) = self.net.apply(
            params, flat_carry, flat_obs
        )
        values = values.reshape(B, P)
        
        # 1. Distill the complete MCTS visit distribution, not one argmax move.
        full_masks = jnp.broadcast_to(
            action_masks.reshape(B, P, -1)[..., None],
            (B, P, self.height * self.width * 4, 2),
        ).reshape(B, P, self.height, self.width, 4, 2)
        policy_logits = jax.tree_util.tree_map(
            lambda x: x.reshape(B, P, *x.shape[1:]), policy_logits
        )
        joint_log_probs = hierarchical_log_probs(policy_logits, full_masks)
        candidate_log_probs = jnp.take_along_axis(
            joint_log_probs, search_candidates, axis=-1
        )
        pi_loss = -jnp.sum(
            search_policy * candidate_log_probs, axis=-1
        ).mean()
        
        # 2. Value Loss: MSE with respect to search values
        vf_loss = 0.5 * jnp.square(values - search_values).mean()
        
        # 3. Dynamics Model Evaluation
        flat_options = options.reshape(-1)
        pred_next_carry, pred_rewards = self.net.apply(
            params,
            latent_states,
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
        proj_pred = self.net.apply(
            params, proj_pred, method=self.net.predictor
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

    def sequence_loss_fn(
        self,
        params: Any,
        initial_carry: jnp.ndarray,
        obs: jnp.ndarray,
        dones: jnp.ndarray,
        action_masks: jnp.ndarray,
        search_candidates: jnp.ndarray,
        search_policy: jnp.ndarray,
        search_values: jnp.ndarray,
        options: jnp.ndarray,
        rewards: jnp.ndarray,
        enemy_general_targets: Optional[jnp.ndarray] = None,
        enemy_troop_targets: Optional[jnp.ndarray] = None,
        enemy_owner_targets: Optional[jnp.ndarray] = None,
        opponent_option_targets: Optional[jnp.ndarray] = None,
        learner_players: Optional[jnp.ndarray] = None,
    ):
        """EfficientZero loss over recurrent trajectory unrolls."""
        if self.learner_player_only:
            if learner_players is None:
                learner_players = jnp.zeros(obs.shape[:2], dtype=jnp.int32)
            initial_carry = initial_carry[
                jnp.arange(initial_carry.shape[0]), learner_players[:, 0]
            ][:, None]
            obs = select_player_axis(obs, learner_players)
            dones = select_player_axis(dones, learner_players)
            action_masks = select_player_axis(action_masks, learner_players)
            search_candidates = select_player_axis(
                search_candidates, learner_players
            )
            search_policy = select_player_axis(search_policy, learner_players)
            search_values = select_player_axis(search_values, learner_players)
            options = select_player_axis(options, learner_players)
            rewards = select_player_axis(rewards, learner_players)
            if enemy_general_targets is not None:
                enemy_general_targets = select_player_axis(
                    enemy_general_targets, learner_players
                )
                enemy_troop_targets = select_player_axis(
                    enemy_troop_targets, learner_players
                )
                enemy_owner_targets = select_player_axis(
                    enemy_owner_targets, learner_players
                )
                opponent_option_targets = select_player_axis(
                    opponent_option_targets, learner_players
                )

        def representation_step(carry, inputs):
            observation, done = inputs
            latent, (policy_logits, value) = self.net.apply(
                params, carry, observation
            )
            next_carry = jnp.where(
                done[..., None, None, None], jnp.zeros_like(latent), latent
            )
            return next_carry, (latent, policy_logits, value.squeeze(-1))

        _, (latents_t, policy_t, values_t) = jax.lax.scan(
            representation_step,
            initial_carry,
            (obs.swapaxes(0, 1), dones.swapaxes(0, 1)),
        )
        latents = latents_t.swapaxes(0, 1)
        policy_logits = jax.tree_util.tree_map(
            lambda x: x.swapaxes(0, 1), policy_t
        )
        values = values_t.swapaxes(0, 1)

        B, U, P = search_candidates.shape[:3]
        full_masks = jnp.broadcast_to(
            action_masks[..., None],
            (*action_masks.shape, 2),
        ).reshape(B, U, P, self.height, self.width, 4, 2)
        joint_log_probs = hierarchical_log_probs(policy_logits, full_masks)
        joint_probabilities = jnp.exp(joint_log_probs)
        model_policy_entropy = -jnp.sum(
            joint_probabilities * joint_log_probs, axis=-1
        ).mean()
        candidate_log_probs = jnp.take_along_axis(
            joint_log_probs, search_candidates, axis=-1
        )
        pi_loss = -jnp.sum(search_policy * candidate_log_probs, axis=-1).mean()
        vf_loss = 0.5 * jnp.square(values - search_values).mean()

        if obs.shape[1] > 1:
            source_latents = latents[:, :-1]
            target_latents = jax.lax.stop_gradient(latents[:, 1:])
            flat_source = source_latents.reshape(-1, *source_latents.shape[-3:])
            flat_options = options[:, :-1].reshape(-1)
            afterstates = self.net.apply(
                params, flat_source, flat_options,
                method=self.net.afterstate_model
            )
            chance_logits = self.net.apply(
                params, afterstates, method=self.net.chance_model
            )
            sample_count = afterstates.shape[0]
            expanded_afterstates = jnp.broadcast_to(
                afterstates[:, None],
                (sample_count, self.num_chance_codes, *afterstates.shape[1:]),
            ).reshape(-1, *afterstates.shape[1:])
            chance_codes = jnp.broadcast_to(
                jnp.arange(self.num_chance_codes)[None],
                (sample_count, self.num_chance_codes),
            ).reshape(-1)
            predicted_latents, predicted_prefix = self.net.apply(
                params, expanded_afterstates, chance_codes,
                method=self.net.outcome_model
            )
            predicted_latents = predicted_latents.reshape(
                sample_count, self.num_chance_codes,
                *predicted_latents.shape[1:]
            )
            predicted_prefix = predicted_prefix.reshape(
                sample_count, self.num_chance_codes
            )
            predicted_projection = self.net.apply(
                params, predicted_latents, method=self.net.project
            )
            predicted_projection = self.net.apply(
                params, predicted_projection, method=self.net.predictor
            )
            target_projection = self.net.apply(
                params,
                target_latents.reshape(-1, *target_latents.shape[-3:]),
                method=self.net.project,
            )

            def normalize(x):
                return x / jnp.sqrt(
                    jnp.sum(jnp.square(x), axis=-1, keepdims=True) + 1e-8
                )

            valid = (1.0 - dones[:, :-1]).reshape(-1)
            consistency = -jnp.sum(
                normalize(predicted_projection)
                * normalize(jax.lax.stop_gradient(target_projection))[:, None],
                axis=-1,
            )
            posterior = jax.lax.stop_gradient(
                jax.nn.softmax(-consistency / 0.1, axis=-1)
            )
            denominator = jnp.maximum(valid.sum(), 1.0)
            consistency_loss = jnp.sum(
                jnp.sum(posterior * consistency, axis=-1) * valid
            ) / denominator
            chance_loss = -jnp.sum(
                posterior * jax.nn.log_softmax(chance_logits, axis=-1), axis=-1
            )
            consistency_loss = consistency_loss + 0.1 * (
                jnp.sum(chance_loss * valid) / denominator
            )
            prefix_errors = jnp.square(
                predicted_prefix - rewards[:, :-1].reshape(-1, 1)
            )
            prefix_loss = 0.5 * jnp.sum(
                jnp.sum(posterior * prefix_errors, axis=-1) * valid
            ) / denominator
            chance_probabilities = jax.nn.softmax(chance_logits, axis=-1)
            chance_entropy = -jnp.sum(
                chance_probabilities
                * jax.nn.log_softmax(chance_logits, axis=-1), axis=-1
            ).mean()
        else:
            consistency_loss = jnp.asarray(0.0)
            prefix_loss = jnp.asarray(0.0)
            chance_entropy = jnp.asarray(0.0)

        auxiliary_loss = jnp.asarray(0.0)
        if enemy_general_targets is not None:
            general_logits, troop_prediction, owner_logits, opponent_logits = (
                self.net.apply(params, latents, method=self.net.auxiliary_heads)
            )
            general_loss = -jnp.sum(
                enemy_general_targets
                * jax.nn.log_softmax(general_logits, axis=-1), axis=-1
            ).mean()
            troop_loss = optax.huber_loss(
                troop_prediction, jnp.log1p(enemy_troop_targets), delta=1.0
            ).mean()
            owner_loss = optax.sigmoid_binary_cross_entropy(
                owner_logits, enemy_owner_targets
            ).mean()
            opponent_loss = -jnp.take_along_axis(
                jax.nn.log_softmax(opponent_logits, axis=-1),
                opponent_option_targets[..., None], axis=-1,
            ).mean()
            auxiliary_loss = (
                general_loss + troop_loss + owner_loss + opponent_loss
            )

        total = (
            pi_loss + self.vf_coef * vf_loss
            + 0.1 * consistency_loss + 0.1 * prefix_loss
            + 0.05 * auxiliary_loss
        )
        return total, (
            pi_loss, vf_loss, consistency_loss, prefix_loss,
            auxiliary_loss, chance_entropy,
            model_policy_entropy,
        )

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
        del next_carry_states
        T, B_env, P, C, H, W = transitions.obs.shape
        unroll = min(self.unroll_steps, T)
        num_windows = T // unroll
        usable = num_windows * unroll

        def to_sequences(array):
            trailing = array.shape[2:]
            array = array[:usable].reshape(
                num_windows, unroll, B_env, *trailing
            )
            axes = (0, 2, 1, *range(3, array.ndim))
            return array.transpose(axes).reshape(
                num_windows * B_env, unroll, *trailing
            )

        obs = to_sequences(transitions.obs)
        dones = to_sequences(transitions.dones)
        action_masks = to_sequences(transitions.action_masks)
        search_candidates = to_sequences(transitions.search_candidates)
        search_policy = to_sequences(transitions.search_policy)
        search_values = to_sequences(transitions.search_values)
        options = to_sequences(transitions.options)
        rewards = to_sequences(transitions.rewards)
        general_targets = to_sequences(transitions.enemy_general_targets)
        troop_targets = to_sequences(transitions.enemy_troop_targets)
        owner_targets = to_sequences(transitions.enemy_owner_targets)
        opponent_targets = to_sequences(transitions.opponent_option_targets)
        learner_players = to_sequences(transitions.learner_player)
        carry_sequences = to_sequences(transitions.carry_states)
        initial_carries = carry_sequences[:, 0]

        sequence_count = obs.shape[0]
        mini_batch_size = min(self.batch_size, sequence_count)
        perm = jax.random.permutation(key, sequence_count)
        num_batches = max(sequence_count // mini_batch_size, 1)
        perm = perm[:num_batches * mini_batch_size].reshape(
            num_batches, mini_batch_size
        )
        
        def batch_step(carry_state, i):
            state_val = carry_state
            batch_idx = perm[i]
            
            m_obs = obs[batch_idx]
            m_carry = initial_carries[batch_idx]
            m_dones = dones[batch_idx]
            m_masks = action_masks[batch_idx]
            m_candidates = search_candidates[batch_idx]
            m_policy = search_policy[batch_idx]
            m_values = search_values[batch_idx]
            m_options = options[batch_idx]
            m_rewards = rewards[batch_idx]
            m_general = general_targets[batch_idx]
            m_troops = troop_targets[batch_idx]
            m_owners = owner_targets[batch_idx]
            m_opponent = opponent_targets[batch_idx]
            m_learner_players = learner_players[batch_idx]
            
            grad_fn = jax.value_and_grad(self.sequence_loss_fn, has_aux=True)
            (loss, aux), grads = grad_fn(
                state_val.params, m_carry, m_obs, m_dones,
                m_masks, m_candidates, m_policy, m_values,
                m_options, m_rewards, m_general, m_troops, m_owners,
                m_opponent, m_learner_players
            )
            if self.axis_name is not None:
                grads = jax.lax.pmean(grads, axis_name=self.axis_name)
                loss = jax.lax.pmean(loss, axis_name=self.axis_name)
                aux = jax.tree_util.tree_map(
                    lambda value: jax.lax.pmean(value, axis_name=self.axis_name),
                    aux,
                )
            
            # Apply gradient updates
            updates, new_opt_state = self.tx.update(grads, state_val.opt_state, state_val.params)
            new_params = optax.apply_updates(state_val.params, updates)
            grad_norm = optax.tree.norm(grads)
            parameter_norm = optax.tree.norm(state_val.params)
            update_norm = optax.tree.norm(updates)
            
            new_state = TrainState(
                params=new_params,
                opt_state=new_opt_state,
                step=state_val.step + 1
            )
            return new_state, jnp.stack((
                loss, *aux, grad_norm, parameter_norm, update_norm,
            ))
            
        new_state, losses = jax.lax.scan(batch_step, train_state, jnp.arange(num_batches))
        return new_state, losses.mean(axis=0)

    def train_step(
        self,
        train_state: TrainState,
        env_state: State,
        env_obs: Dict[int, Dict[str, jnp.ndarray]],
        carry_states: jnp.ndarray,
        belief: BeliefState,
        key: jax.random.PRNGKey,
        opponent_params: Optional[Any] = None,
    ) -> Tuple[TrainState, State, Dict[int, Dict[str, jnp.ndarray]], jnp.ndarray, BeliefState, jnp.ndarray, jnp.ndarray]:
        """
        Complete online EfficientZero training step.
        """
        rollout_key, update_key, seat_key = jax.random.split(key, 3)
        learner_players = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        if self.learner_player_only:
            permutation_key, offset_key = jax.random.split(seat_key)
            offset = jax.random.bernoulli(offset_key).astype(jnp.int32)
            balanced_seats = (
                jnp.arange(self.num_envs, dtype=jnp.int32) + offset
            ) % 2
            learner_players = jax.random.permutation(
                permutation_key, balanced_seats
            )
            # Policy identities can switch seats between rollouts. Reset both
            # recurrent streams so neither policy inherits the other's memory.
            carry_states = jnp.zeros_like(carry_states)
        
        # 1. Sequential rollout scans
        rollout_keys = jax.random.split(
            rollout_key, self.steps_per_rollout * self.num_envs
        ).reshape(self.steps_per_rollout, self.num_envs, 2)

        def batched_env_step(carry, step_keys):
            states, obses, carry_s, bel = carry
            next_states, next_obses, next_carry, next_bel, step_transitions = jax.vmap(
                lambda s, o, c, b, k, learner_player: self.play_env_step(
                    s, o, c, train_state.params, b, k, opponent_params,
                    learner_player,
                )
            )(states, obses, carry_s, bel, step_keys, learner_players)
            return (next_states, next_obses, next_carry, next_bel), step_transitions

        (next_states, next_obses, next_carry, next_bel), transitions = jax.lax.scan(
            batched_env_step,
            (env_state, env_obs, carry_states, belief),
            rollout_keys,
        )

        # EfficientZero n-step corrected value targets. Search values bootstrap
        # inside the rollout; the final real observation bootstraps its tail.
        final_obs0 = next_obses[0]["observation"]
        _, (_, learner_value0) = self.net.apply(
            train_state.params, next_carry[:, 0], final_obs0
        )
        effective_opponent_params = (
            train_state.params if opponent_params is None else opponent_params
        )
        final_obs1 = next_obses[1]["observation"]
        _, (_, learner_value1) = self.net.apply(
            train_state.params, next_carry[:, 1], final_obs1
        )
        _, (_, opponent_value0) = self.net.apply(
            effective_opponent_params, next_carry[:, 0], final_obs0
        )
        _, (_, opponent_value1) = self.net.apply(
            effective_opponent_params, next_carry[:, 1], final_obs1
        )
        learner_is_player0 = learner_players == 0
        final_value0 = jnp.where(
            learner_is_player0[:, None], learner_value0, opponent_value0
        )
        final_value1 = jnp.where(
            learner_is_player0[:, None], opponent_value1, learner_value1
        )
        final_values = jnp.stack([
            final_value0.squeeze(-1), final_value1.squeeze(-1)
        ], axis=1)
        value_sequence = jnp.concatenate(
            [transitions.search_values, final_values[None]], axis=0
        )
        targets = []
        rollout_length = transitions.rewards.shape[0]
        for start in range(rollout_length):
            end = min(start + self.td_steps, rollout_length)
            target = jnp.zeros_like(final_values)
            alive = jnp.ones_like(final_values)
            discount = 1.0
            for index in range(start, end):
                target = target + discount * alive * transitions.rewards[index]
                alive = alive * (1.0 - transitions.dones[index])
                discount *= self.gamma
            targets.append(target + discount * alive * value_sequence[end])
        transitions = transitions._replace(search_values=jnp.stack(targets))
        
        # 2. Append next_carry target states
        next_carry_states = jnp.concatenate([
            transitions.carry_states[1:],
            next_carry[None, ...]
        ], axis=0)
        
        # 3. Parameter optimization epochs
        epoch_keys = jax.random.split(update_key, self.ppo_epochs)
        
        def epoch_step(carry_state, epoch_key):
            new_state, metrics = self.update_epoch(
                carry_state, transitions, next_carry_states, epoch_key
            )
            return new_state, metrics
            
        updated_state, optimization_metrics = jax.lax.scan(
            epoch_step, train_state, epoch_keys
        )
        if self.learner_player_only:
            learner_rewards = transitions.rewards[
                :, jnp.arange(self.num_envs), learner_players
            ]
            mean_reward = learner_rewards.mean()
        else:
            mean_reward = transitions.rewards.mean()
        if self.axis_name is not None:
            mean_reward = jax.lax.pmean(mean_reward, axis_name=self.axis_name)

        optimization_metrics = optimization_metrics.mean(axis=0)
        probabilities = jnp.maximum(transitions.search_policy, 1e-8)
        search_entropy = -jnp.sum(
            probabilities * jnp.log(probabilities), axis=-1
        ).mean()
        search_max_probability = transitions.search_policy.max(axis=-1).mean()
        search_value_delta = jnp.abs(
            transitions.search_values - transitions.values
        ).mean()
        action_indices = transitions.actions // 2
        selected_validity = jnp.take_along_axis(
            transitions.action_masks,
            action_indices[..., None], axis=-1,
        ).squeeze(-1)
        invalid_action_rate = 1.0 - selected_validity.astype(jnp.float32).mean()
        half_move_rate = (transitions.actions % 2).astype(jnp.float32).mean()
        episode_end_rate = transitions.dones.astype(jnp.float32).mean()
        learner_player1_fraction = learner_players.astype(jnp.float32).mean()
        metric_options = transitions.options
        if self.learner_player_only:
            metric_options = transitions.options[
                :, jnp.arange(self.num_envs), learner_players
            ]
        strategic_options = metric_options // (self.height * self.width * 8)
        option_probabilities = jax.nn.one_hot(
            strategic_options, 4
        ).reshape(-1, 4).mean(axis=0)
        option_entropy = -jnp.sum(
            option_probabilities * jnp.log(option_probabilities + 1e-8)
        )
        if self.learner_player_only:
            learner_territory = transitions.territory_advantages[
                :, jnp.arange(self.num_envs), learner_players
            ]
            learner_troops = transitions.troop_advantages[
                :, jnp.arange(self.num_envs), learner_players
            ]
            territory_advantage = learner_territory.mean()
            troop_advantage = learner_troops.mean()
        else:
            territory_advantage = transitions.territory_advantages.mean()
            troop_advantage = transitions.troop_advantages.mean()
        policy_entropy = optimization_metrics[7]
        value_mean = transitions.values.mean()
        value_target_mae = jnp.abs(
            transitions.values - transitions.search_values
        ).mean()
        metrics = TrainingMetrics(
            total_loss=optimization_metrics[0],
            policy_loss=optimization_metrics[1],
            value_loss=optimization_metrics[2],
            consistency_loss=optimization_metrics[3],
            prefix_loss=optimization_metrics[4],
            auxiliary_loss=optimization_metrics[5],
            chance_entropy=optimization_metrics[6],
            chance_effective_codes=jnp.exp(optimization_metrics[6]),
            grad_norm=optimization_metrics[8],
            parameter_norm=optimization_metrics[9],
            update_norm=optimization_metrics[10],
            update_to_parameter_ratio=(
                optimization_metrics[10]
                / (optimization_metrics[9] + 1e-8)
            ),
            learning_rate=jnp.asarray(self.learning_rate),
            policy_entropy=policy_entropy,
            value_mean=value_mean,
            value_target_mae=value_target_mae,
            search_entropy=search_entropy,
            search_max_probability=search_max_probability,
            search_value_delta=search_value_delta,
            invalid_action_rate=invalid_action_rate,
            half_move_rate=half_move_rate,
            episode_end_rate=episode_end_rate,
            learner_player1_fraction=learner_player1_fraction,
            option_entropy=option_entropy,
            territory_advantage=territory_advantage,
            troop_advantage=troop_advantage,
        )
        if self.axis_name is not None:
            metrics = jax.tree_util.tree_map(
                lambda value: jax.lax.pmean(value, axis_name=self.axis_name),
                metrics,
            )
        return (
            updated_state, next_states, next_obses, next_carry, next_bel,
            metrics.total_loss, mean_reward, metrics,
        )
