"""Modal GPU launcher for Equilibre training.

Run `modal run modal_train.py --help` for the local entrypoint options.
"""

import os
import subprocess
from pathlib import Path

import modal

from generals_env.modal_runner import build_training_command


APP_NAME = "equilibre-training"
VOLUME_NAME = "equilibre-training"
REMOTE_SOURCE = "/root/equilibre"
VOLUME_ROOT = "/data"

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
    volumes={VOLUME_ROOT: training_volume},
)
def train(mode: str, arguments: str, run_name: str) -> None:
    run_dir = Path(VOLUME_ROOT) / "runs" / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    command = build_training_command(mode, arguments, str(run_dir))
    environment = os.environ.copy()
    environment["PYTHONPATH"] = REMOTE_SOURCE
    environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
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
) -> None:
    if mode not in ("rl", "league"):
        raise ValueError("--mode must be 'rl' or 'league'")
    train.with_options(gpu=gpu).remote(mode, arguments, run_name)
