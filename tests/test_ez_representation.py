import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from generals_env.rl_network import GeneralsRecurrentPolicyValueNet

def test_ez_representation_gradients():
    print("\n--- Running BSV-EZ Representation Gradient Tests ---")
    height, width = 6, 6
    net = GeneralsRecurrentPolicyValueNet(height=height, width=width, features=16)
    
    # 1. Initialize keys and dummy inputs
    key = jax.random.PRNGKey(42)
    k_init, k_grad = jax.random.split(key)
    
    dummy_obs = jnp.zeros((5, height, width))
    dummy_carry = jnp.zeros((height, width, net.features))
    
    # Initialize parameters
    params = net.init(k_init, dummy_carry, dummy_obs)
    
    # Mock data batch: size (2, H, W, features)
    batch_carry = jax.random.normal(k_grad, (2, height, width, net.features))
    batch_next_carry = jax.random.normal(k_grad, (2, height, width, net.features))
    batch_options = jnp.array([1, 2], dtype=jnp.int32)
    batch_rewards = jnp.array([0.5, -0.2], dtype=jnp.float32)
    
    # 2. Define auxiliary loss combining projection consistency and value prefix
    def loss_fn(p):
        # Predict next carry state and value prefix (reward)
        pred_next_carry, pred_rewards = net.apply(
            p, batch_carry, batch_options,
            method=net.dynamics_model
        )
        
        # Project predicted next carry states
        proj_pred = net.apply(
            p, pred_next_carry,
            method=net.project
        )
        
        # Project actual next carry states (with stop gradient)
        target_carry_sg = jax.lax.stop_gradient(batch_next_carry)
        proj_target = net.apply(
            p, target_carry_sg,
            method=net.project
        )
        
        # SimSiam representation loss
        proj_pred_norm = proj_pred / (jnp.linalg.norm(proj_pred, axis=-1, keepdims=True) + 1e-8)
        proj_target_norm = proj_target / (jnp.linalg.norm(proj_target, axis=-1, keepdims=True) + 1e-8)
        rep_loss = -jnp.sum(proj_pred_norm * proj_target_norm, axis=-1).mean()
        
        # Value prefix loss
        prefix_loss = 0.5 * jnp.square(pred_rewards - batch_rewards).mean()
        
        return rep_loss + prefix_loss
        
    # 3. Compute values and gradients
    loss, grads = jax.value_and_grad(loss_fn)(params)
    
    # Check that loss is finite and gradients flow successfully
    print(f"Computed Representation Loss = {float(loss):.4f}")
    assert jnp.isfinite(loss), "Representation loss is not finite!"
    
    # Verify that gradients are populated and non-zero
    flat_grads, _ = ravel_pytree(grads)
    max_grad = jnp.max(jnp.abs(flat_grads))
    print(f"Max Gradient Absolute Value = {float(max_grad):.6f}")
    assert max_grad > 0.0, "Gradients are zero! Representation learning is not backpropagating!"
    
    print("✓ BSV-EZ Representation Gradient Tests Passed Successfully!")

if __name__ == "__main__":
    test_ez_representation_gradients()
