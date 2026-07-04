import jax.numpy as jnp

from generals_env.rl_trainer import select_player_axis


def test_dynamic_learner_seat_selection():
    values = jnp.array([
        [[10, 11], [20, 21], [30, 31]],
        [[40, 41], [50, 51], [60, 61]],
    ])
    seats = jnp.array([[0, 1, 0], [1, 0, 1]])
    selected = select_player_axis(values, seats)
    assert selected.shape == (2, 3, 1)
    assert jnp.array_equal(
        selected[..., 0], jnp.array([[10, 21, 30], [41, 50, 61]])
    )
