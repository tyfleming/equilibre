import jax
import jax.numpy as jnp
from generals_env.rl_trainer import GeneralsPPOTrainer, TrainState
from generals_env.belief_tracker import BeliefTracker, BeliefState

def test_ez_numerical_bounds():
    print("\n--- Running BSV-EZ Numerical Bounds & Baselines Verification ---")
    height, width = 5, 5
    N = 4 * height * width * 4 * 2
    
    # Initialize trainer
    trainer = GeneralsPPOTrainer(
        height=height,
        width=width,
        num_mountains=2,
        num_cities=1,
        num_envs=2,
        steps_per_rollout=8,
        batch_size=2,
        ppo_epochs=1,
        features=16
    )
    
    key = jax.random.PRNGKey(42)
    k_init, k_data = jax.random.split(key)
    train_state = trainer.init_train_state(k_init)
    
    # -----------------------------------------------------------------
    # CHECK 1: Policy Cross Entropy Random Baseline
    # -----------------------------------------------------------------
    # A random uniform policy should output log_softmax value of -log(N)
    # So cross-entropy against any action should be exactly log(N) = log(200) ≈ 5.298
    # Let's verify our loss function matches this baseline when logits are flat.
    
    dummy_obs = jnp.zeros((1, 2, 5, height, width))
    dummy_carry = jnp.zeros((1, 2, height, width, 16))
    dummy_next_carry = jnp.zeros((1, 2, height, width, 16))
    dummy_masks = jnp.ones((1, 2, height * width * 4)) # All actions valid
    dummy_rewards = jnp.zeros((1, 2))
    dummy_options = jnp.zeros((1, 2), dtype=jnp.int32)
    dummy_search_actions = jnp.zeros((1, 2), dtype=jnp.int32)
    dummy_search_policy = jax.nn.one_hot(dummy_search_actions, 4)
    dummy_search_candidates = jnp.broadcast_to(
        jnp.arange(4), (1, 2, 4)
    )
    dummy_search_values = jnp.zeros((1, 2))
    
    # Let's call loss_fn and check policy loss
    total_loss, (pi_loss, vf_loss, rep_loss, prefix_loss) = trainer.loss_fn(
        train_state.params,
        dummy_carry,
        dummy_obs,
            dummy_search_actions,
            dummy_search_candidates,
            dummy_search_policy,
            dummy_search_values,
        dummy_masks,
        dummy_options,
        dummy_rewards,
        dummy_next_carry
    )
    
    print(f"Policy Loss on Uniform (flat) Logits: {float(pi_loss):.5f}")
    expected_baseline = jnp.log(N)
    print(f"Expected Mathematical Baseline (log({N})): {float(expected_baseline):.5f}")
    
    # Allow small numerical tolerance
    assert jnp.abs(pi_loss - expected_baseline) < 0.1, "Policy loss does not match uniform random baseline!"
    
    # -----------------------------------------------------------------
    # CHECK 2: Cosine Similarity Representation Loss Limits
    # -----------------------------------------------------------------
    # Cosine representation loss must be bounded between -1.0 and 1.0.
    # Let's check that computed representation loss is finite and inside bounds.
    print(f"Computed Representation Loss: {float(rep_loss):.5f}")
    assert -1.0 <= float(rep_loss) <= 1.0, f"Representation loss {rep_loss} is outside physical bounds [-1, 1]!"
    
    # -----------------------------------------------------------------
    # CHECK 3: Value Loss and Prefix Loss are non-negative
    # -----------------------------------------------------------------
    print(f"Computed Value Loss: {float(vf_loss):.5f}")
    print(f"Computed Prefix Loss: {float(prefix_loss):.5f}")
    assert vf_loss >= 0.0, "Value MSE loss cannot be negative!"
    assert prefix_loss >= 0.0, "Value prefix MSE loss cannot be negative!"
    
    print("✓ All BSV-EZ Numerical Bounds & Baselines Verified Successfully!")

if __name__ == "__main__":
    test_ez_numerical_bounds()
