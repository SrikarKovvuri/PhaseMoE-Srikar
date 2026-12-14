"""Fresh worker per arm. Stock timing installs no operator or capture hooks."""

import json
import os
import time
from pathlib import Path

KEY = "PHASEMOE_QWEN_CONFIG"
EXTENSION = "qwen35_validation.integrations.bridge.Worker"


def remaining():
    deadline = float(os.environ.get("PHASE_DEADLINE") or "inf")
    seconds = deadline - time.time()
    if seconds <= 0:
        raise TimeoutError("PHASE_DEADLINE expired")
    return seconds


def configure(arm, selection, output, diagnostic=False, *, states=None):
    if arm not in ("A", "B", "C", "D", "E"):
        raise ValueError(arm)
    if states is not None and (arm != "A" or not diagnostic):
        raise ValueError("Reference capture requires an automatic diagnostic worker")
    tile = None if arm == "A" else selection["configs"][arm]
    eligible = selection.get("eligible_by_arm", {}).get(arm, [8])
    if arm == selection.get("candidate"):
        eligible = selection.get("eligible_sizes", eligible)
    if not set(eligible).issubset(range(4, 9)):
        raise ValueError("Unexpected serving dispatch sizes")
    if tile is not None and (tile["BLOCK_SIZE_M"] < 8 or tile.get("SPLIT_K", 1) != 1):
        raise ValueError(f"Unsafe geometry {tile}")
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ[KEY] = json.dumps(
        dict(
            arm=arm,
            eligible_sizes=sorted(set(eligible)),
            tile=tile,
            output=str(out),
            diagnostic=diagnostic,
            states=str(Path(states).resolve()) if states else None,
        )
    )
    return EXTENSION


def start_engine(
    model,
    arm,
    selection,
    output,
    diagnostic=False,
    *,
    eager=False,
    capacity=8,
    length=2048,
    memory=0.945,
    batch_tokens=2048,
    capture_sizes=None,
    states=None,
):
    """Common production settings. Eager capture runs in a separate deployment."""
    remaining()
    if states and not eager:
        raise ValueError("Detailed state extraction is eager only")
    extension = configure(arm, selection, output, diagnostic, states=states)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM

    options = dict(
        model=str(model),
        dtype="bfloat16",
        tensor_parallel_size=1,
        language_model_only=True,
        max_num_seqs=capacity,
        max_num_batched_tokens=batch_tokens,
        max_model_len=length,
        gpu_memory_utilization=memory,
        enable_prefix_caching=False,
        enforce_eager=eager,
        seed=73,
        disable_log_stats=True,
        worker_extension_cls=extension,
        moe_backend="auto" if arm == "A" else "triton",
    )
    if not eager:
        sizes = capture_sizes or [1, 2, 4, 6, 8, 16]
        options["cudagraph_capture_sizes"] = [n for n in sizes if n <= capacity]
    threads = int(os.environ.get("QWEN_LOAD_THREADS", "0"))
    if threads > 0:
        options["model_loader_extra_config"] = dict(
            enable_multithread_load=True, num_threads=threads
        )
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(**options), usage_context=UsageContext.OPENAI_API_SERVER
    )
    return llm, options


class Worker:
    def init_worker_extension(self):
        from .runtime import Runtime

        self._qwen_study = Runtime(self.vllm_config, json.loads(os.environ[KEY]))

    def phasemoe_status(self):
        if not self._qwen_study.backends:
            self._qwen_study.inventory(self.get_model())
        return self._qwen_study.status()

    def phasemoe_mark(self, tag, capture=None):
        return self._qwen_study.mark(tag, capture)
