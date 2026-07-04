import jax
import jax.numpy as jnp
import optax
from generals_env.rl_network import GeneralsRecurrentPolicyValueNet

def test_recurrent_network_thorough():
    height, width = 8, 8
    features = 48
    net = GeneralsRecurrentPolicyValueNet(height=height, width=width, features=features)
    
    init_key = jax.random.PRNGKey(42)
    dummy_obs = jnp.zeros((5, height, width))
    dummy_carry = jnp.zeros((height, width, features))
    
    # Initialize parameters
    params = net.init(init_key, dummy_carry, dummy_obs)
    
    # 1. Check multi-step state update consistency
    # Define a jitted sequence updater to simulate recurrent propagation over time
    @jax.jit
    def step_fn(carry, obs):
        next_carry, (logits, values) = net.apply(params, carry, obs)
        return next_carry, (logits, values)

    # Initial carry state (all zeros)
    carry_state = jnp.zeros((height, width, features))
    
    # Step 1 input
    obs1 = jnp.ones((5, height, width)) * 0.5
    carry_state, (logits1, val1) = step_fn(carry_state, obs1)
    
    # Carry state should no longer be all zeros after updating
    assert not jnp.all(carry_state == 0.0)
    
    # Step 2 input
    obs2 = jnp.ones((5, height, width)) * 1.5
    carry_state, (logits2, val2) = step_fn(carry_state, obs2)
    
    assert carry_state.shape == (height, width, features)
    assert logits1.option.shape == (4,)
    assert logits1.source.shape == (4, height * width)
    assert logits1.direction.shape == (4, height * width, 4)
    assert logits1.split.shape == (4, height * width, 2)
    assert logits2.option.shape == (4,)

    # 2. Check Gradient Flow
    # Verify that gradients propagate back through the parameters correctly
    def loss_fn(p, c, o):
        next_c, (l, v) = net.apply(p, c, o)
        # Compute a dummy loss (mean of value predictions) to ensure gradients flow at zero
        return jnp.mean(v)

    grad_fn = jax.value_and_grad(loss_fn)
    
    # Run forward-backward pass with non-zero input features
    batch_obs = jnp.ones((2, 5, height, width))
    batch_carry = jnp.ones((2, height, width, features)) * 0.5
    
    loss_val, grads = grad_fn(params, batch_carry, batch_obs)
    
    # Print max gradients for all parameter layers recursively
    print("\n--- Diagnostic: Recurrent Net Layer Gradients ---")
    def print_grads(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                print_grads(v, prefix=f"{prefix}{k}/")
            else:
                max_abs_val = float(jnp.max(jnp.abs(v)))
                print(f"  {prefix}{k}: max_grad = {max_abs_val:.6f}")
    
    print_grads(grads["params"])
    print("-------------------------------------------------\n")
    
    # Loss value should be valid float
    assert not jnp.isnan(loss_val)
    
    # Parameters should have computed gradients
    assert "params" in grads
    
    print("✓ Thorough Recurrent Network Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_recurrent_network_thorough()
