import jax
import jax.numpy as jnp
from generals_env.rl_network import GeneralsRecurrentPolicyValueNet

def test_recurrent_network():
    height, width = 8, 8
    features = 48
    net = GeneralsRecurrentPolicyValueNet(height=height, width=width, features=features)
    
    # 1. Initialize parameters and carry state
    init_key = jax.random.PRNGKey(42)
    dummy_obs = jnp.zeros((5, height, width))
    dummy_carry = jnp.zeros((height, width, features))
    
    # Init expects (carry_state, obs)
    params = net.init(init_key, dummy_carry, dummy_obs)
    
    # Create batch inputs
    batch_size = 4
    obs = jnp.zeros((batch_size, 5, height, width))
    carry = jnp.zeros((batch_size, height, width, features))
    
    # 2. Test forward pass update
    # JIT compile the recurrent network call to check XLA compatibility
    @jax.jit
    def forward_step(c, o):
        return net.apply(params, c, o)
        
    next_carry, (logits, values) = forward_step(carry, obs)
    
    assert next_carry.shape == (batch_size, height, width, features)
    assert logits.shape == (batch_size, height * width * 8)
    assert values.shape == (batch_size, 1)
    
    print("✓ Recurrent Network Unit Tests Passed Successfully!")

if __name__ == "__main__":
    test_recurrent_network()
