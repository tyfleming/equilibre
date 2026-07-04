from pathlib import Path

import jax.numpy as jnp
import pytest

from generals_env.checkpointing import CheckpointManager
from generals_env.rl_trainer import TrainState


def state(value):
    return TrainState(
        params={"weight": jnp.array([value])},
        opt_state={"moment": jnp.array([value + 1])},
        step=value,
    )


def test_checkpoint_round_trip_and_retention(tmp_path):
    manager = CheckpointManager(str(tmp_path), keep=2)
    runtime = {"key": jnp.array([1, 2], dtype=jnp.uint32)}
    for step in (1, 2, 3):
        manager.save(step, state(step), runtime, {"height": 18})

    restored = manager.restore_latest(
        state(0), {"key": jnp.zeros(2, dtype=jnp.uint32)}, {"height": 18}
    )
    assert restored["step"] == 3
    assert restored["train_state"].step == 3
    assert jnp.array_equal(restored["train_state"].params["weight"], [3])
    assert isinstance(restored["runtime_state"]["key"], jnp.ndarray)
    assert len(list(Path(tmp_path).glob("checkpoint_*"))) == 2


def test_checkpoint_rejects_incompatible_configuration(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    manager.save(1, state(1), {"x": jnp.ones(1)}, {"features": 48})
    with pytest.raises(ValueError, match="features"):
        manager.restore_latest(
            state(0), {"x": jnp.zeros(1)}, {"features": 64}
        )
