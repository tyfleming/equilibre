import pytest

from generals_env.distributed import make_topology_plan


@pytest.mark.parametrize("processes,local_devices", [(1, 1), (1, 4), (1, 8), (2, 4), (32, 8)])
def test_topology_partitions_global_environments(processes, local_devices):
    global_devices = processes * local_devices
    plan = make_topology_plan(
        global_num_envs=global_devices * 16,
        process_count=processes,
        process_index=processes - 1,
        available_local_devices=local_devices,
    )
    assert plan.global_device_count == global_devices
    assert plan.local_num_envs == local_devices * 16
    assert plan.envs_per_device == 16
    assert plan.use_pmap == (global_devices > 1)


def test_topology_rejects_non_divisible_environment_count():
    with pytest.raises(ValueError, match="must be divisible"):
        make_topology_plan(10, 1, 0, 4)


def test_multihost_requires_all_local_devices():
    with pytest.raises(ValueError, match="all local devices"):
        make_topology_plan(16, 2, 0, 4, requested_local_devices=2)
