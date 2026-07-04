import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import flax
import jax
import numpy as np


SCHEMA_VERSION = 1


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(temporary, "wb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, indent=2, sort_keys=True).encode("utf-8")


class CheckpointManager:
    """Atomic, versioned full-state checkpoints with bounded retention."""

    def __init__(self, root: str, keep: int = 3):
        if keep < 1:
            raise ValueError("checkpoint retention must be positive")
        self.root = Path(root)
        self.keep = keep
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        step: int,
        train_state: Any,
        runtime_state: Any,
        config: Dict[str, Any],
        host_state: Optional[Dict[str, Any]] = None,
        extra_files: Optional[Dict[str, str]] = None,
    ) -> Path:
        name = f"checkpoint_{step:09d}"
        final_path = self.root / name
        temporary = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.root))
        try:
            _atomic_write(
                temporary / "train_state.msgpack",
                flax.serialization.to_bytes(jax.device_get(train_state)),
            )
            _atomic_write(
                temporary / "runtime.msgpack",
                flax.serialization.to_bytes(jax.device_get(runtime_state)),
            )
            _atomic_write(temporary / "config.json", _json_bytes(config))
            _atomic_write(
                temporary / "host_state.json", _json_bytes(host_state or {})
            )
            metadata = {
                "schema_version": SCHEMA_VERSION,
                "step": int(step),
                "created_unix": time.time(),
                "python": platform.python_version(),
                "jax": jax.__version__,
                "flax": flax.__version__,
            }
            _atomic_write(temporary / "metadata.json", _json_bytes(metadata))
            for destination, source in (extra_files or {}).items():
                source_path = Path(source)
                if source_path.exists():
                    shutil.copy2(source_path, temporary / destination)
            if final_path.exists():
                shutil.rmtree(final_path)
            os.replace(temporary, final_path)
            _atomic_write(
                self.root / "latest.json",
                _json_bytes({"checkpoint": name, "step": int(step)}),
            )
            self._prune()
            return final_path
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def restore_latest(
        self,
        train_state_template: Any,
        runtime_template: Any,
        expected_config: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        pointer = self.root / "latest.json"
        if not pointer.exists():
            return None
        selected = json.loads(pointer.read_text())
        checkpoint = self.root / selected["checkpoint"]
        metadata = json.loads((checkpoint / "metadata.json").read_text())
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported checkpoint schema {metadata.get('schema_version')}"
            )
        saved_config = json.loads((checkpoint / "config.json").read_text())
        for key, expected in (expected_config or {}).items():
            actual = saved_config.get(key)
            if actual != expected:
                raise ValueError(
                    f"Checkpoint configuration mismatch for {key}: "
                    f"saved={actual!r}, requested={expected!r}"
                )
        train_state = flax.serialization.from_bytes(
            train_state_template,
            (checkpoint / "train_state.msgpack").read_bytes(),
        )
        runtime_state = flax.serialization.from_bytes(
            runtime_template,
            (checkpoint / "runtime.msgpack").read_bytes(),
        )
        restore_device_arrays = lambda value: (
            jax.device_put(value) if isinstance(value, np.ndarray) else value
        )
        train_state = jax.tree_util.tree_map(
            restore_device_arrays, train_state
        )
        runtime_state = jax.tree_util.tree_map(
            restore_device_arrays, runtime_state
        )
        return {
            "step": int(metadata["step"]),
            "train_state": train_state,
            "runtime_state": runtime_state,
            "host_state": json.loads(
                (checkpoint / "host_state.json").read_text()
            ),
            "config": saved_config,
            "path": checkpoint,
        }

    def _prune(self) -> None:
        checkpoints = sorted(
            path for path in self.root.glob("checkpoint_*") if path.is_dir()
        )
        for obsolete in checkpoints[:-self.keep]:
            shutil.rmtree(obsolete)
