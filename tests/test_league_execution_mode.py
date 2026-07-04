import jax
import jax.numpy as jnp


def test_sequential_and_vectorized_population_mapping_match():
    values = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

    def learner(value):
        return jnp.tanh(value) + jnp.sum(value)

    sequential = jax.jit(lambda x: jax.lax.map(learner, x))(values)
    vectorized = jax.jit(jax.vmap(learner))(values)
    assert jnp.allclose(sequential, vectorized)


def test_host_sequential_reuses_one_compiled_learner():
    values = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

    @jax.jit
    def learner(value):
        return jnp.tanh(value) + jnp.sum(value)

    host_sequential = jnp.stack([learner(value) for value in values])
    vectorized = jax.jit(jax.vmap(learner))(values)
    assert jnp.allclose(host_sequential, vectorized)
