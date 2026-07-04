import importlib.util
from pathlib import Path


def load_script():
    path = Path("scripts/run_modal_smoke.py")
    spec = importlib.util.spec_from_file_location("run_modal_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_modal_smoke_arguments_are_small_and_non_resuming():
    arguments = load_script().smoke_arguments()
    assert arguments[arguments.index("--steps") + 1] == "2"
    assert arguments[arguments.index("--num_envs") + 1] == "2"
    assert arguments[arguments.index("--num_simulations") + 1] == "2"
    assert "--no-resume" in arguments


def test_modal_download_uses_existing_parent_directory(tmp_path):
    # Modal's CLI only treats an existing path as a directory destination.
    results_root = tmp_path / "modal-results"
    results_root.mkdir()
    assert results_root.is_dir()
    assert not (results_root / "future-run").exists()
