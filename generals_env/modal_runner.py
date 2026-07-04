import shlex
from pathlib import Path
from typing import List


TRAINING_SCRIPTS = {
    "rl": "train_rl.py",
    "league": "train_league.py",
}

SUPPORTED_MODAL_GPUS = {
    "T4", "L4", "A10", "L40S", "A100", "A100-40GB", "A100-80GB",
    "RTX-PRO-6000", "H100", "H100!", "H200", "B200",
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
    return [
        "python", "-u", f"/root/equilibre/{TRAINING_SCRIPTS[mode]}", *parsed
    ]


def validate_modal_configuration(mode: str, gpu: str, arguments: str) -> None:
    if "," in gpu:
        raise ValueError("Dynamic Modal runs accept one GPU request")
    requests = [gpu.strip()]
    for request in requests:
        gpu_type, _, count_text = request.partition(":")
        if gpu_type not in SUPPORTED_MODAL_GPUS:
            raise ValueError(f"Unsupported Modal GPU request: {request}")
        count = int(count_text or "1")
        if count < 1:
            raise ValueError("GPU count must be positive")
        if mode == "league" and count != 1:
            raise ValueError("League training currently supports one GPU")
    parsed = shlex.split(arguments)
    if requests[0].split(":", 1)[0] == "T4":
        if "--precision" in parsed:
            precision = parsed[parsed.index("--precision") + 1]
            if precision == "bfloat16":
                raise ValueError(
                    "T4 has no native BF16 tensor cores; use --precision float32"
                )
