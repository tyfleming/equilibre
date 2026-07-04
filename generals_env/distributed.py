from dataclasses import dataclass


@dataclass(frozen=True)
class TopologyPlan:
    process_count: int
    process_index: int
    local_device_count: int
    global_device_count: int
    local_num_envs: int
    envs_per_device: int
    use_pmap: bool


def make_topology_plan(
    global_num_envs: int,
    process_count: int,
    process_index: int,
    available_local_devices: int,
    requested_local_devices: int = 0,
) -> TopologyPlan:
    """Validate and describe homogeneous data-parallel accelerator sharding."""
    local_devices = (
        available_local_devices
        if requested_local_devices == 0
        else requested_local_devices
    )
    if process_count < 1 or not 0 <= process_index < process_count:
        raise ValueError("Invalid distributed process topology")
    if not 1 <= local_devices <= available_local_devices:
        raise ValueError(
            f"Requested {local_devices} local devices, but "
            f"{available_local_devices} are available"
        )
    if process_count > 1 and requested_local_devices != 0:
        raise ValueError(
            "Multi-host runs must use all local devices (--devices 0)"
        )
    global_devices = process_count * local_devices
    if global_num_envs % global_devices:
        raise ValueError(
            f"--num_envs ({global_num_envs}) must be divisible by the global "
            f"device count ({global_devices})"
        )
    return TopologyPlan(
        process_count=process_count,
        process_index=process_index,
        local_device_count=local_devices,
        global_device_count=global_devices,
        local_num_envs=global_num_envs // process_count,
        envs_per_device=global_num_envs // global_devices,
        use_pmap=global_devices > 1,
    )
