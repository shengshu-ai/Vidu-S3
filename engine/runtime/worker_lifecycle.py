"""Helpers used by the managed model supervisors."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


GPU_LOAD_GATE = "ENGINE_GPU_LOAD_GATE"


def wait_for_gpu_load(gate: Path | str | None = None) -> None:
    gate = gate or os.environ.get(GPU_LOAD_GATE)
    if not gate:
        return
    path = Path(gate)
    while not path.is_file():
        time.sleep(0.02)
    if path.read_text() != "ready":
        raise RuntimeError("Model startup was cancelled before GPU loading")


def same_shared_config(current: dict, target: dict) -> bool:
    """Reuse a runtime only when all settings outside its Backbone match."""
    return {key: value for key, value in current.items() if key != "transformer"} == {
        key: value for key, value in target.items() if key != "transformer"
    }


def stop_workers(processes, *, graceful_timeout: float) -> None:
    """Give all launchers the same shutdown deadline."""
    workers = [proc for proc in processes if proc is not None]

    def wait_until(timeout):
        deadline = time.monotonic() + timeout
        for proc in workers:
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        return [proc for proc in workers if proc.poll() is None]

    for proc in wait_until(graceful_timeout):
        proc.terminate()
    for proc in wait_until(20):
        proc.kill()
    if wait_until(5):
        raise RuntimeError("Model workers did not exit after shutdown")
