import jax
import jax.numpy as jnp

from generals_env.efficientzero_search import EfficientZeroSearch
from generals_env.hierarchical_actions import HierarchicalOptionSpace
from generals_env.rl_trainer import GeneralsPPOTrainer
from generals_env.rl_network import HierarchicalPolicyLogits, hierarchical_log_probs


def make_trainer():
    return GeneralsPPOTrainer(
        height=8,
        width=8,
        num_mountains=18,
        num_cities=8,
        features=8,
        num_envs=1,
        steps_per_rollout=2,
        batch_size=1,
        ppo_epochs=1,
        num_particles=4,
        depth=2,
        unroll_steps=2,
    )


def test_latent_search_returns_normalized_visit_policy():
    trainer = make_trainer()
    params = trainer.init_train_state(jax.random.PRNGKey(0)).params
    obs = jnp.zeros((5, 8, 8))
    carry = jnp.zeros((8, 8, 8))
    latent, (logits, value) = trainer.net.apply(params, carry, obs)
    mask = jnp.ones((8, 8, 4, 2), dtype=bool)
    candidates, policy, searched_value = EfficientZeroSearch(trainer.net).search(
        params, latent, logits, value, mask, jax.random.PRNGKey(1), 8, 2,
        num_candidates=4,
    )

    assert policy.shape == (4,)
    assert candidates.shape == (4,)
    assert jnp.isclose(policy.sum(), 1.0)
    assert jnp.all(policy >= 0)
    assert jnp.isfinite(searched_value)
    assert jnp.unique(candidates).shape[0] == candidates.shape[0]


def test_hybrid_beam_search_returns_finite_targets():
    trainer = make_trainer()
    params = trainer.init_train_state(jax.random.PRNGKey(30)).params
    latent, (logits, value) = trainer.net.apply(
        params, jnp.zeros((8, 8, 8)), jnp.zeros((5, 8, 8))
    )
    candidates, policy, searched_value = EfficientZeroSearch(trainer.net).search(
        params, latent, logits, value,
        jnp.ones((8, 8, 4, 2), dtype=bool),
        jax.random.PRNGKey(31), num_simulations=4, depth=2,
        num_candidates=4, search_mode="hybrid", beam_width=4,
        action_branches=2, chance_branches=2,
    )
    assert candidates.shape == policy.shape == (4,)
    assert jnp.isclose(policy.sum(), 1.0)
    assert jnp.isfinite(searched_value)


def test_stochastic_dynamics_and_auxiliary_heads_are_well_formed():
    trainer = make_trainer()
    params = trainer.init_train_state(jax.random.PRNGKey(20)).params
    latent = jax.random.normal(jax.random.PRNGKey(21), (2, 8, 8, 8))
    actions = jnp.array([0, 17], dtype=jnp.int32)
    afterstate = trainer.net.apply(
        params, latent, actions, method=trainer.net.afterstate_model
    )
    chance_logits = trainer.net.apply(
        params, afterstate, method=trainer.net.chance_model
    )
    outcome0, _ = trainer.net.apply(
        params, afterstate, jnp.zeros(2, dtype=jnp.int32),
        method=trainer.net.outcome_model,
    )
    outcome1, _ = trainer.net.apply(
        params, afterstate, jnp.ones(2, dtype=jnp.int32),
        method=trainer.net.outcome_model,
    )
    general, troops, owners, opponent = trainer.net.apply(
        params, latent, method=trainer.net.auxiliary_heads
    )

    assert chance_logits.shape == (2, trainer.num_chance_codes)
    assert jnp.allclose(jax.nn.softmax(chance_logits).sum(axis=-1), 1.0)
    assert not jnp.allclose(outcome0, outcome1)
    assert general.shape == (2, 64)
    assert troops.shape == owners.shape == (2, 8, 8)
    assert opponent.shape == (2, 4)
    assert all(jnp.isfinite(x).all() for x in (general, troops, owners, opponent))


def test_option_grounding_uses_only_observation_and_legality():
    option_space = HierarchicalOptionSpace(5, 5)
    obs = jnp.zeros((5, 5, 5)).at[0, 2, 2].set(10)
    mask = jnp.zeros((5, 5, 4, 2), dtype=bool)
    mask = mask.at[2, 2, 3, :].set(True)

    action = option_space.select_action_from_observation(0, obs, mask)
    source = action // 8
    direction = (action // 2) % 4
    assert source == 12
    assert direction == 3


def test_factorized_policy_preserves_source_direction_and_half_split():
    height = width = 3
    source = 7
    direction = 2
    mask = jnp.zeros((height, width, 4, 2), dtype=bool)
    mask = mask.at[source // width, source % width, direction, :].set(True)
    policy = HierarchicalPolicyLogits(
        option=jnp.zeros(4),
        source=jnp.zeros((4, height * width)),
        direction=jnp.zeros((4, height * width, 4)),
        split=jnp.stack([
            jnp.zeros((4, height * width)),
            jnp.full((4, height * width), 10.0),
        ], axis=-1),
    )
    log_probs = hierarchical_log_probs(policy, mask)
    composite = jnp.argmax(log_probs)
    native_count = height * width * 8
    native = composite % native_count

    assert jnp.isclose(jnp.exp(log_probs).sum(), 1.0)
    assert native // 8 == source
    assert (native // 2) % 4 == direction
    assert native % 2 == 1


def test_sequence_loss_backpropagates_through_initial_carry():
    trainer = make_trainer()
    params = trainer.init_train_state(jax.random.PRNGKey(2)).params
    initial = jax.random.normal(jax.random.PRNGKey(3), (1, 2, 8, 8, 8))
    obs = jax.random.normal(jax.random.PRNGKey(4), (1, 2, 2, 5, 8, 8))
    dones = jnp.zeros((1, 2, 2))
    policy = jnp.full((1, 2, 2, 4), 0.25)
    masks = jnp.ones((1, 2, 2, 8 * 8 * 4), dtype=bool)
    candidates = jnp.zeros((1, 2, 2, 4), dtype=jnp.int32)
    values = jnp.zeros((1, 2, 2))
    options = jnp.zeros((1, 2, 2), dtype=jnp.int32)
    rewards = jnp.zeros((1, 2, 2))

    def objective(carry):
        return trainer.sequence_loss_fn(
            params, carry, obs, dones, masks, candidates,
            policy, values, options, rewards
        )[0]

    gradient = jax.grad(objective)(initial)
    assert jnp.isfinite(gradient).all()
    assert jnp.linalg.norm(gradient) > 0


def test_consistency_target_has_no_gradient():
    trainer = make_trainer()
    params = trainer.init_train_state(jax.random.PRNGKey(5)).params
    source = jax.random.normal(jax.random.PRNGKey(6), (2, 8, 8, 8))
    target = jax.random.normal(jax.random.PRNGKey(7), (2, 8, 8, 8))
    options = jnp.zeros((2,), dtype=jnp.int32)

    def consistency_loss(target_latent):
        predicted, _ = trainer.net.apply(
            params, source, options, method=trainer.net.dynamics_model
        )
        pred_proj = trainer.net.apply(params, predicted, method=trainer.net.project)
        pred_proj = trainer.net.apply(params, pred_proj, method=trainer.net.predictor)
        target_proj = trainer.net.apply(
            params, jax.lax.stop_gradient(target_latent),
            method=trainer.net.project
        )
        return -jnp.sum(pred_proj * jax.lax.stop_gradient(target_proj))

    assert jnp.all(jax.grad(consistency_loss)(target) == 0)
