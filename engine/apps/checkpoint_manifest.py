"""Read an offline export's task and model kind before loading tensors."""

import json
from pathlib import Path


def read_export_manifest(directory: Path, task: str, kind: str) -> dict:
    path = directory / "export_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or (manifest.get("task"), manifest.get("kind")) != (task, kind):
        raise ValueError(f"{path}: expected task={task!r}, kind={kind!r}")
    return manifest
