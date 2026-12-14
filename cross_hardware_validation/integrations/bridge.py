"""Opt-in vLLM worker extension. One clean process per immutable choice."""

import json
import os
from pathlib import Path

KEY = "PHASEMOE_SERVING_CONFIG"
EXTENSION = "cross_hardware_validation.integrations.bridge.Worker"


def configure(variant, selection, output, diagnostic=False):
    """Call before engine creation. vLLM workers inherit only public configuration."""
    if variant not in ("stock", "tuned", "phase", "minimal", "B", "C", "D", "E"):
        raise ValueError(variant)
    action = {"stock": "stock", "tuned": "A", "minimal": "B"}.get(variant, variant)
    if action == "phase":
        action = selection["candidate"]
        if action not in ("B", "C", "D", "E") or not selection.get("supported", True):
            raise ValueError("A validated T2 selection is required for the patched arm")
    if action == "stock":
        tile = None
    elif action == "A" or variant == "minimal":
        tile = selection["stock"]
    elif action == selection.get("candidate"):
        tile = selection["tile"]
    else:
        tile = selection["configs"][action]
    if tile is not None and (tile["BLOCK_SIZE_M"] < 2 or tile.get("SPLIT_K", 1) != 1):
        raise ValueError(f"Unsafe tile {tile}")
    path = Path(output).resolve()
    path.mkdir(parents=True, exist_ok=True)
    os.environ[KEY] = json.dumps(
        dict(variant=variant, action=action, tile=tile, output=str(path), diagnostic=diagnostic)
    )
    return EXTENSION


class Worker:
    """Registered by vLLM before weight load and CUDA graph capture."""

    def init_worker_extension(self):
        from .runtime import install

        setup = json.loads(os.environ[KEY])
        self._phase_runtime = install(self.vllm_config, setup)

    def phasemoe_mark(self, tag):
        return mark(self, tag)

    def phasemoe_status(self):
        return self._phase_runtime.status()


def mark(worker, tag):
    return worker._phase_runtime.trace.mark(tag)
