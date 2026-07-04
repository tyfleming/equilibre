from typing import Any, Tuple

import jax
import jax.numpy as jnp

from generals_env.rl_network import hierarchical_log_probs


class EfficientZeroSearch:
    """PUCT root search using only EfficientZero's learned latent model."""

    def __init__(self, net: Any, discount: float = 0.99, c_puct: float = 1.5):
        self.net = net
        self.discount = discount
        self.c_puct = c_puct
        self.native_action_count = net.height * net.width * 8

    def _model_rollout(
        self,
        params: Any,
        root_state: jnp.ndarray,
        first_action: jnp.ndarray,
        depth: int,
        key: jnp.ndarray,
    ) -> jnp.ndarray:
        rollout_keys = jax.random.split(key, max(depth, 1))

        def stochastic_transition(latent, action, transition_key):
            afterstate = self.net.apply(
                params, latent, action, method=self.net.afterstate_model
            )
            chance_logits = self.net.apply(
                params, afterstate, method=self.net.chance_model
            )
            chance_code = jax.random.categorical(transition_key, chance_logits)
            return self.net.apply(
                params, afterstate, chance_code, method=self.net.outcome_model
            )

        state, value_prefix = stochastic_transition(
            root_state, first_action, rollout_keys[0]
        )
        total = value_prefix
        discount = jnp.asarray(self.discount, dtype=jnp.float32)

        # Search depths are deliberately small. A static Python unroll exposes
        # each batched stage to XLA fusion and avoids a runtime while/scan loop.
        # The stages remain causally ordered because action d+1 depends on the
        # latent predicted at depth d.
        for depth_index in range(1, depth):
            policy, _ = self.net.apply(
                params, state, method=self.net.prediction_model
            )
            imagined_mask = jnp.ones(
                (self.net.height, self.net.width, 4, 2), dtype=bool
            )
            action = jnp.argmax(hierarchical_log_probs(policy, imagined_mask))
            state, prefix = stochastic_transition(
                state, action, rollout_keys[depth_index]
            )
            total = total + discount * prefix
            discount = discount * self.discount
        _, leaf_value = self.net.apply(
            params, state, method=self.net.prediction_model
        )
        return total + discount * leaf_value.squeeze(-1)

    def _hybrid_rollout(
        self,
        params: Any,
        root_state: jnp.ndarray,
        first_action: jnp.ndarray,
        depth: int,
        beam_width: int,
        action_branches: int,
        chance_branches: int,
    ) -> jnp.ndarray:
        """Vectorized fixed-width action/chance beam from one root action."""
        imagined_mask = jnp.ones(
            (self.net.height, self.net.width, 4, 2), dtype=bool
        )
        chance_width = min(chance_branches, self.net.num_chance_codes)

        afterstate = self.net.apply(
            params, root_state, first_action, method=self.net.afterstate_model
        )
        chance_logits = self.net.apply(
            params, afterstate, method=self.net.chance_model
        )
        chance_log_probs = jax.nn.log_softmax(chance_logits)
        chance_weights, chance_codes = jax.lax.top_k(
            chance_log_probs, chance_width
        )
        states, prefixes = self.net.apply(
            params,
            jnp.broadcast_to(afterstate, (chance_width, *afterstate.shape)),
            chance_codes,
            method=self.net.outcome_model,
        )
        totals = prefixes
        log_weights = chance_weights
        discount = jnp.asarray(self.discount, dtype=jnp.float32)

        for _ in range(1, depth):
            policies, _ = self.net.apply(
                params, states, method=self.net.prediction_model
            )
            action_log_probs = hierarchical_log_probs(
                policies,
                jnp.broadcast_to(imagined_mask, (states.shape[0], *imagined_mask.shape)),
            )
            action_width = min(action_branches, action_log_probs.shape[-1])
            action_weights, actions = jax.lax.top_k(
                action_log_probs, action_width
            )
            parent_count = states.shape[0]
            expanded_states = jnp.broadcast_to(
                states[:, None],
                (parent_count, action_width, *states.shape[1:]),
            ).reshape(-1, *states.shape[1:])
            flat_actions = actions.reshape(-1)
            afterstates = self.net.apply(
                params, expanded_states, flat_actions,
                method=self.net.afterstate_model,
            )
            next_chance_logits = self.net.apply(
                params, afterstates, method=self.net.chance_model
            )
            next_chance_weights, next_chance_codes = jax.lax.top_k(
                jax.nn.log_softmax(next_chance_logits), chance_width
            )
            branch_count = afterstates.shape[0]
            outcome_inputs = jnp.broadcast_to(
                afterstates[:, None],
                (branch_count, chance_width, *afterstates.shape[1:]),
            ).reshape(-1, *afterstates.shape[1:])
            next_states, next_prefixes = self.net.apply(
                params, outcome_inputs, next_chance_codes.reshape(-1),
                method=self.net.outcome_model,
            )
            candidate_totals = (
                jnp.broadcast_to(
                    totals[:, None, None],
                    (parent_count, action_width, chance_width),
                ).reshape(-1)
                + discount * next_prefixes
            )
            candidate_weights = (
                jnp.broadcast_to(
                    log_weights[:, None, None],
                    (parent_count, action_width, chance_width),
                )
                + action_weights[:, :, None]
                + next_chance_weights.reshape(
                    parent_count, action_width, chance_width
                )
            ).reshape(-1)
            _, candidate_values = self.net.apply(
                params, next_states, method=self.net.prediction_model
            )
            next_discount = discount * self.discount
            beam_scores = (
                candidate_weights + candidate_totals
                + next_discount * candidate_values.squeeze(-1)
            )
            keep = min(beam_width, beam_scores.shape[0])
            _, retained = jax.lax.top_k(beam_scores, keep)
            states = next_states[retained]
            totals = candidate_totals[retained]
            log_weights = candidate_weights[retained]
            discount = next_discount

        _, leaf_values = self.net.apply(
            params, states, method=self.net.prediction_model
        )
        returns = totals + discount * leaf_values.squeeze(-1)
        return jnp.sum(jax.nn.softmax(log_weights) * returns)

    def search(
        self,
        params: Any,
        root_state: jnp.ndarray,
        root_policy: Any,
        root_value: jnp.ndarray,
        action_mask: jnp.ndarray,
        key: jnp.ndarray,
        num_simulations: int,
        depth: int,
        num_candidates: int = 16,
        add_noise: bool = True,
        search_mode: str = "standard",
        beam_width: int = 4,
        action_branches: int = 2,
        chance_branches: int = 2,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        joint_log_probs = hierarchical_log_probs(root_policy, action_mask)
        candidate_count = min(num_candidates, joint_log_probs.shape[-1])
        root_gumbel = jax.random.gumbel(key, joint_log_probs.shape)
        _, candidates = jax.lax.top_k(
            joint_log_probs + root_gumbel, candidate_count
        )
        candidate_priors = jnp.take(joint_log_probs, candidates)
        candidate_gumbels = jnp.take(root_gumbel, candidates)

        simulation_count = max(num_simulations, 1)
        first_count = min(simulation_count, candidate_count)
        first_indices = jnp.arange(first_count)

        def evaluate(indices, key_offset):
            actions = candidates[indices]
            rollout_keys = jax.vmap(
                lambda i: jax.random.fold_in(key, i + key_offset)
            )(jnp.arange(indices.shape[0], dtype=jnp.uint32))
            if search_mode == "hybrid":
                return jax.vmap(
                    lambda action: self._hybrid_rollout(
                        params, root_state, action, depth, beam_width,
                        action_branches, chance_branches,
                    )
                )(actions)
            if search_mode != "standard":
                raise ValueError(f"Unknown search mode: {search_mode}")
            return jax.vmap(
                lambda action, rollout_key: self._model_rollout(
                    params, root_state, action, depth, rollout_key
                )
            )(actions, rollout_keys)

        # Wave one evaluates the broad Gumbel top-k concurrently.
        first_values = evaluate(first_indices, 0)
        visits = jax.ops.segment_sum(
            jnp.ones(first_count, dtype=jnp.float32), first_indices,
            candidate_count,
        )
        value_sums = jax.ops.segment_sum(
            first_values, first_indices, candidate_count,
        )

        # Wave two refines the improved top half concurrently. Keeping two
        # waves retains adaptive allocation without a simulation-length scan.
        remaining = simulation_count - first_count
        if remaining > 0:
            first_q = value_sums / jnp.maximum(visits, 1.0)
            q_min, q_max = jnp.min(first_q), jnp.max(first_q)
            normalized_q = (first_q - q_min) / (q_max - q_min + 1e-8)
            improved_scores = (
                candidate_priors + candidate_gumbels
                + self.c_puct * normalized_q
            )
            refinement_count = max((candidate_count + 1) // 2, 1)
            _, refinement_candidates = jax.lax.top_k(
                improved_scores, refinement_count
            )
            second_indices = refinement_candidates[
                jnp.arange(remaining) % refinement_count
            ]
            # Hybrid beams deterministically enumerate their branches, so a
            # repeated evaluation is identical. Reuse wave-one values while
            # retaining the Gumbel visit allocation target.
            second_values = (
                first_q[second_indices]
                if search_mode == "hybrid"
                else evaluate(second_indices, first_count)
            )
            visits += jax.ops.segment_sum(
                jnp.ones(remaining, dtype=jnp.float32), second_indices,
                candidate_count,
            )
            value_sums += jax.ops.segment_sum(
                second_values, second_indices, candidate_count,
            )
        policy = visits / jnp.maximum(jnp.sum(visits), 1.0)
        searched_value = jnp.where(
            jnp.sum(visits) > 0,
            jnp.sum(value_sums) / jnp.sum(visits),
            root_value.squeeze(-1),
        )
        return candidates, policy, searched_value
