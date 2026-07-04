import jax
import jax.numpy as jnp
from generals_env.rl_trainer import GeneralsPPOTrainer, TrainState

def test_ez_gradient_isolation():
    print("\n--- Running BSV-EZ SimSiam Stop-Gradient Isolation Verification ---")
    height, width = 5, 5
    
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
    
    # Mock transition inputs
    dummy_obs = jnp.zeros((1, 2, 5, height, width))
    dummy_carry = jnp.zeros((1, 2, height, width, 16))
    dummy_masks = jnp.ones((1, 2, height * width * 4))
    dummy_rewards = jnp.zeros((1, 2))
    dummy_options = jnp.zeros((1, 2), dtype=jnp.int32)
    dummy_search_actions = jnp.zeros((1, 2), dtype=jnp.int32)
    dummy_search_policy = jax.nn.one_hot(dummy_search_actions, 4)
    dummy_search_candidates = jnp.broadcast_to(
        jnp.arange(4), (1, 2, 4)
    )
    dummy_search_values = jnp.zeros((1, 2))
    
    # We want to check gradients with respect to next_carry_states
    next_carry_input = jax.random.normal(k_data, (1, 2, height, width, 16))
    
    # Define a helper function to compute gradients of the loss with respect to next_carry_input
    def get_grad_wrt_target(next_carry_val):
        total_loss, _ = trainer.loss_fn(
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
            next_carry_val
        )
        return total_loss
        
    # Calculate gradient with respect to target carry
    grad_fn = jax.grad(get_grad_wrt_target)
    grad_val = grad_fn(next_carry_input)
    
    # Check that gradient is exactly zero (or extremely small numerically, e.g. < 1e-12)
    max_grad_abs = jnp.max(jnp.abs(grad_val))
    print(f"Max Gradient with respect to stop_gradient target: {float(max_grad_abs):.12f}")
    
    assert max_grad_abs == 0.0 or max_grad_abs < 1e-10, (
        f"Gradient leak detected! G gradients are flowing through target branch: {max_grad_abs}"
    )
    
    print("✓ SimSiam Stop-Gradient Isolation Verified Successfully! No leaks present.")

if __name__ == "__main__":
    test_ez_gradient_isolation()
