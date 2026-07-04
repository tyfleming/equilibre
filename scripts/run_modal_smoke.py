#!/usr/bin/env python3
"""Run and verify a minimal Equilibre league smoke test on Modal.

Usage:
    uv run --extra modal python scripts/run_modal_smoke.py --setup

Omit --setup after the Modal CLI has been authenticated once.
"""

import argparse
import json
import shlex
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


VOLUME_NAME = "equilibre-training"


def run(command, cwd: Path) -> None:
    print("\n$", shlex.join([str(part) for part in command]), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def smoke_arguments() -> list[str]:
    return [
        "--height", "5",
        "--width", "5",
        "--mountains", "2",
        "--cities", "1",
        "--steps", "2",
        "--num_envs", "2",
        "--steps_per_rollout", "4",
        "--batch_size", "2",
        "--features", "8",
        "--attention", "none",
        "--precision", "bfloat16",
        "--ppo_epochs", "1",
        "--num_simulations", "2",
        "--depth", "1",
        "--num_candidates", "2",
        "--num_chance_codes", "2",
        "--search_mode", "standard",
        "--beam_width", "2",
        "--action_branches", "1",
        "--chance_branches", "1",
        "--league_agent_mode", "host_sequential",
        "--eval_interval", "99",
        "--eval_steps", "20",
        "--log_interval", "1",
        "--save_interval", "1",
        "--checkpoint_dir", "checkpoints/league_state",
        "--checkpoint_keep", "2",
        "--training_history_count", "2",
        "--main_self_play_prob", "0.2",
        "--main_exploiter_prob", "0.2",
        "--no-resume",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch and verify a small Modal GPU league smoke test"
    )
    parser.add_argument(
        "--setup", action="store_true",
        help="Run interactive `modal setup` before launching",
    )
    parser.add_argument("--gpu", default="A10", help="Modal GPU request")
    parser.add_argument("--cpu", type=float, default=8.0)
    parser.add_argument("--memory", type=int, default=32768, help="Host RAM MiB")
    parser.add_argument("--xla-memory-fraction", type=float, default=0.85)
    parser.add_argument("--timeout-hours", type=int, default=1)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    repository = Path(__file__).resolve().parents[1]
    modal_cli = shutil.which("modal")
    if modal_cli is None:
        raise SystemExit(
            "Modal CLI not found. Run this script with `uv run --extra modal`."
        )

    if args.setup:
        run([modal_cli, "setup"], repository)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"league-smoke-{args.gpu.lower()}-{timestamp}"
    training_arguments = shlex.join(smoke_arguments())
    run([
        modal_cli, "run", "modal_train.py",
        "--mode", "league",
        "--gpu", args.gpu,
        "--cpu", str(args.cpu),
        "--memory", str(args.memory),
        "--xla-memory-fraction", str(args.xla_memory_fraction),
        "--timeout-hours", str(args.timeout_hours),
        "--run-name", run_name,
        "--arguments", training_arguments,
    ], repository)

    remote_run = f"runs/{run_name}"
    run([modal_cli, "volume", "ls", VOLUME_NAME, remote_run], repository)
    run([
        modal_cli, "volume", "ls", VOLUME_NAME,
        f"{remote_run}/checkpoints",
    ], repository)

    results_root = repository / "modal-results"
    results_root.mkdir(exist_ok=True)
    local_result = results_root / run_name
    # Modal decides whether to preserve the remote directory tree by checking
    # whether LOCAL_DESTINATION already exists as a directory. Pass the existing
    # parent, not the not-yet-created run directory.
    run([
        modal_cli, "volume", "get", "--force", VOLUME_NAME, remote_run,
        str(results_root),
    ], repository)

    stats_path = local_result / "league_stats.json"
    if not stats_path.exists():
        raise RuntimeError(f"Modal run did not produce {stats_path}")
    stats = json.loads(stats_path.read_text())
    logs = stats.get("training_logs", [])
    if not logs:
        raise RuntimeError("Modal run produced no structured training logs")
    print("\nModal smoke test passed.")
    print(f"Run name: {run_name}")
    print(f"Results: {local_result}")
    print(f"Elo: {stats.get('elos', {})}")
    print(f"Latest training log: {logs[-1]}")


if __name__ == "__main__":
    main()
