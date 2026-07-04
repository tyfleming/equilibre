import jax
import jax.numpy as jnp


def test_sequential_and_vectorized_population_mapping_match():
    values = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

    def learner(value):
        return jnp.tanh(value) + jnp.sum(value)

    sequential = jax.jit(lambda x: jax.lax.map(learner, x))(values)
    vectorized = jax.jit(jax.vmap(learner))(values)
    assert jnp.allclose(sequential, vectorized)
