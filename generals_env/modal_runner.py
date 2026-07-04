import shlex
from pathlib import Path
from typing import List


TRAINING_SCRIPTS = {
    "rl": "train_rl.py",
    "league": "train_league.py",
}


def build_training_command(
    mode: str, arguments: str, run_dir: str
) -> List[str]:
    """Build a non-shell training command with persistent output defaults."""
    if mode not in TRAINING_SCRIPTS:
        raise ValueError(f"Unknown training mode: {mode}")
    parsed = shlex.split(arguments)
    if mode == "rl" and "--save_path" not in parsed:
        parsed.extend([
            "--save_path", str(Path(run_dir) / "checkpoints" / "model.params")
        ])
    return ["python", f"/root/equilibre/{TRAINING_SCRIPTS[mode]}", *parsed]
