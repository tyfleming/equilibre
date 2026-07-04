import pytest
import runpy

from generals_env.modal_runner import (
    build_training_command,
    validate_modal_configuration,
)


def test_rl_modal_command_adds_persistent_checkpoint():
    command = build_training_command("rl", "--steps 10", "/data/runs/test")
    assert command[:3] == ["python", "-u", "/root/equilibre/train_rl.py"]
    assert command[-2:] == [
        "--save_path", "/data/runs/test/checkpoints/model.params"
    ]


def test_explicit_checkpoint_is_preserved():
    command = build_training_command(
        "rl", "--save_path /data/custom.params", "/data/runs/test"
    )
    assert command.count("--save_path") == 1
    assert command[-1] == "/data/custom.params"


def test_league_runs_from_persistent_working_directory():
    command = build_training_command(
        "league", "--steps 10 --no-resume", "/data/runs/league"
    )
    assert command == [
        "python", "-u", "/root/equilibre/train_league.py",
        "--steps", "10", "--no-resume",
    ]


def test_modal_gpu_configuration_validation():
    validate_modal_configuration("rl", "A100:2", "--precision bfloat16")
    with pytest.raises(ValueError, match="one GPU request"):
        validate_modal_configuration("rl", "H100,A100-80GB", "")
    with pytest.raises(ValueError, match="one GPU"):
        validate_modal_configuration("league", "A100:2", "")
    with pytest.raises(ValueError, match="no native BF16"):
        validate_modal_configuration("rl", "T4", "--precision bfloat16")


def test_modal_entrypoint_imports_from_workspace():
    pytest.importorskip("modal")
    namespace = runpy.run_path("modal_train.py", run_name="modal_train_test")
    assert namespace["REMOTE_SOURCE"] == "/root/equilibre"
    assert callable(namespace["build_training_command"])
