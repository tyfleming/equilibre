"""Modal GPU launcher for Equilibre training.

Run `modal run modal_train.py --help` for the local entrypoint options.
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "equilibre-training"
VOLUME_NAME = "equilibre-training"
REMOTE_SOURCE = "/root/equilibre"
VOLUME_ROOT = "/data"

# Modal imports this entrypoint as /root/modal_train.py, while the complete
# project is mounted below /root/equilibre. Make the package importable during
# container module initialization, before the training subprocess is started.
if REMOTE_SOURCE not in sys.path:
    sys.path.insert(0, REMOTE_SOURCE)

from generals_env.modal_runner import (  # noqa: E402
    build_training_command,
    validate_modal_configuration,
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "jax[cuda12]",
        "numpy>=1.20",
        "gymnasium>=0.28.1",
        "chex>=0.1.7",
        "flax>=0.7.0",
        "optax>=0.1.5",
        "fastapi>=0.100.0",
        "uvicorn>=0.22.0",
    )
    .add_local_dir("generals_env", remote_path=f"{REMOTE_SOURCE}/generals_env")
    .add_local_file("train_rl.py", remote_path=f"{REMOTE_SOURCE}/train_rl.py")
    .add_local_file(
        "train_league.py", remote_path=f"{REMOTE_SOURCE}/train_league.py"
    )
)

app = modal.App(APP_NAME, image=image)
training_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    gpu="T4",
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    startup_timeout=20 * 60,
    retries=modal.Retries(
        max_retries=1, backoff_coefficient=2.0, initial_delay=10.0
    ),
    volumes={VOLUME_ROOT: training_volume},
)
def train(
    mode: str,
    arguments: str,
    run_name: str,
    xla_memory_fraction: float,
) -> None:
    run_dir = Path(VOLUME_ROOT) / "runs" / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    command = build_training_command(mode, arguments, str(run_dir))
    environment = os.environ.copy()
    environment["PYTHONPATH"] = REMOTE_SOURCE
    environment["PYTHONUNBUFFERED"] = "1"
    # Dedicated Modal GPUs benefit from one large allocation rather than many
    # incremental CUDA allocations. Leave headroom for CUDA/XLA workspaces.
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
    environment["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(xla_memory_fraction)
    environment["JAX_COMPILATION_CACHE_DIR"] = str(run_dir / "jax_cache")
    environment["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
    subprocess.run(["nvidia-smi", "-L"], check=True)
    print("Running:", " ".join(command), flush=True)
    try:
        subprocess.run(
            command,
            cwd=run_dir,
            env=environment,
            check=True,
        )
    finally:
        training_volume.commit()


@app.local_entrypoint()
def main(
    mode: str = "league",
    gpu: str = "L40S",
    run_name: str = "default",
    arguments: str = "",
    cpu: float = 8.0,
    memory: int = 32768,
    timeout_hours: int = 24,
    xla_memory_fraction: float = 0.90,
) -> None:
    if mode not in ("rl", "league"):
        raise ValueError("--mode must be 'rl' or 'league'")
    if not 0.5 <= xla_memory_fraction <= 0.95:
        raise ValueError("--xla-memory-fraction must be between 0.5 and 0.95")
    if not 1 <= timeout_hours <= 24:
        raise ValueError("--timeout-hours must be between 1 and 24")
    validate_modal_configuration(mode, gpu, arguments)
    train.with_options(
        gpu=gpu,
        cpu=cpu,
        memory=memory,
        timeout=timeout_hours * 60 * 60,
    ).remote(mode, arguments, run_name, xla_memory_fraction)
