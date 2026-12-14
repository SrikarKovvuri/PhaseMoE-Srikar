"""One immutable model deployment. Called by run.py for each diagnostic or serving arm."""

import argparse
import asyncio
import os
import subprocess
import time
from pathlib import Path

from cross_hardware_validation.integrations.bridge import configure

from .client import batch
from .common import OTHER, PRIMARY, plan, read, write


def memory():
    # Process-independent samples include the vLLM worker and reserved KV cache.
    try:
        text = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            timeout=5,
            text=True,
        )
        used, total = map(int, text.strip().split(","))
        return dict(used_mib=used, total_mib=total)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def start_engine(a, selection):
    out = a.out / "trace" / a.variant
    extension = configure(a.variant, selection, out, diagnostic=a.diagnostic)
    # EngineCore is a spawned child and receives the immutable variant configuration.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM

    controlled = selection.get("controlled") and a.variant != "stock"
    options = dict(
        model=str(a.snapshot),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        gpu_memory_utilization=0.8,
        enable_prefix_caching=False,
        enforce_eager=False,
        seed=73,
        disable_log_stats=True,
        worker_extension_cls=extension,
        moe_backend="triton" if controlled else "auto",
    )
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(**options),
        usage_context=UsageContext.OPENAI_API_SERVER,
    )
    return llm, options


def params(n, check):
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    return SamplingParams(
        temperature=0.0,
        max_tokens=n,
        ignore_eos=True,
        output_kind=RequestOutputKind.DELTA,
        logprobs=3 if check else None,
    )


def engine_record(llm, options):
    from importlib.metadata import version

    cfg = llm.vllm_config
    model = cfg.model_config.hf_config
    if (model.model_type, model.num_hidden_layers, model.num_experts) != ("olmoe", 16, 64):
        raise ValueError("The checkpoint must be the complete 16-layer OLMoE model")
    graph = cfg.compilation_config
    if str(graph.cudagraph_mode).split(".")[-1] == "NONE":
        raise ValueError("Production graph capture disabled")
    return dict(
        args=options,
        vllm=version("vllm"),
        architecture=model.architectures,
        layers=model.num_hidden_layers,
        dtype=str(cfg.model_config.dtype),
        graph_mode=str(graph.cudagraph_mode),
        capture_sizes=graph.cudagraph_capture_sizes,
        compile_mode=str(graph.mode),
        scheduler=str(cfg.scheduler_config),
        cache=str(cfg.cache_config),
        kernel=str(cfg.kernel_config),
        memory=memory(),
    )


def require_ok(trial):
    if trial["metrics"]["failures"]:
        errors = [r["error"] for r in trial["requests"] if r["error"]]
        raise ValueError(f"Request failed: {errors[0]}")


async def probe(llm, a, tag, task):
    await llm.collective_rpc("phasemoe_mark", args=(tag,))
    try:
        trial = await batch(llm, task, tag, params, check=task["family"] == "check")
    finally:
        traces = await llm.collective_rpc("phasemoe_mark", args=(None,))
    trial["variant"] = a.variant
    trial["trace"] = traces
    write(a.out / "diagnostics" / a.variant / (tag + ".json.gz"), trial)
    require_ok(trial)
    print("probe", a.variant, tag, round(trial["seconds"], 3), flush=True)


async def diagnostics(llm, a):
    for c in (1, 2, 4, 8):
        await probe(llm, a, f"check_c{c}", plan("check", c, 0, c))
    if a.variant == "stock":
        await probe(llm, a, "repeat_c2", plan("check", 2, 0, 2))
    if a.extended:
        from .boundary import locked

        for i, task in enumerate(locked()):
            await probe(llm, a, f"locked_{i}", task)
            if a.variant in ("stock", "tuned"):
                await probe(llm, a, f"repeated_{i}", task)
    # Scheduling remains live during these runs. Do not pause between arrivals.
    for family, c in PRIMARY + OTHER:
        if a.variant != "tuned" or family == "decode" or a.extended:
            task = plan(family, c, 0, max(4, 2 * c), diagnostic=True)
            await probe(llm, a, f"{family}_c{c}", task)


async def measure(llm, a, rec):
    # A fresh check inside the uninstrumented graph distinguishes capture bugs.
    gold = read(a.out / "diagnostics" / a.variant / "check_c2.json.gz")
    trial = await batch(llm, plan("check", 2, 0, 2), "recheck", params, check=True)
    require_ok(trial)
    identical = all(
        x["tokens"] == y["tokens"] for x, y in zip(trial["requests"], gold["requests"], strict=True)
    )
    rec["same_tokens_without_tracing"] = identical
    if not identical:
        write(a.out / "failures" / f"{a.name}.json", trial)
        raise ValueError("Generated tokens changed when disabling diagnostics")
    status = await llm.collective_rpc("phasemoe_status")
    rec["status"] = status
    write(a.out / "deployments" / (a.name + ".json"), rec)
    layers = {i for worker in status for i in worker["capture_layers"]}
    if not status or (a.variant != "stock" and layers != set(range(16))):
        raise RuntimeError("Missing T2 graph coverage in timing deployment")
    workload = read(a.out / "manifest.json")
    for rep in a.reps:
        for cell, task in workload["trials"][str(rep)].items():
            dst = a.out / "raw" / f"{a.variant}_{cell}_{rep}.json.gz"
            if dst.exists():
                continue
            # Every isolated trial has its own fixed short warmup at the same concurrency.
            c = task["concurrency"]
            key = f"{cell}_{rep}"
            warm = await batch(llm, plan("warm", c, rep, c), "warm_" + key, params)
            require_ok(warm)
            result = await batch(llm, task, key, params)
            result.update(
                variant=a.variant,
                deployment=a.name,
                memory=memory(),
                epoch=time.time(),
                capture_status=status,
                checked_without_tracing=identical,
            )
            write(dst, result)
            print(
                "trial",
                dst.name,
                round(result["metrics"]["tok_s"], 2),
                round(result["seconds"], 2),
                flush=True,
            )
            require_ok(result)


async def run(a):
    t0 = time.monotonic()
    selection = read(a.selection)
    llm, options = start_engine(a, selection)
    try:
        rec = engine_record(llm, options)
        rec.update(startup_s=time.monotonic() - t0, variant=a.variant, diagnostic=a.diagnostic)
        record = a.out / "deployments" / (a.name + ".json")
        write(record, rec)
        print("up", a.name, round(rec["startup_s"], 3), rec["graph_mode"], flush=True)
        require_ok(await batch(llm, plan("warm", 8, 0, 8), "warm", params))
        if a.diagnostic:
            await diagnostics(llm, a)
        else:
            await measure(llm, a, rec)
        rec["status"] = await llm.collective_rpc("phasemoe_status")
        rec["lifetime_s"] = time.monotonic() - t0
        write(record, rec)
    finally:
        llm.shutdown(timeout=10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--reps", type=int, nargs="*", default=[])
    asyncio.run(run(p.parse_args()))
