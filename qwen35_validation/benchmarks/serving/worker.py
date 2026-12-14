"""One isolated full-model deployment. Every completed cell is independently restartable."""

import argparse
import asyncio
import time
from pathlib import Path

from cross_hardware_validation.benchmarks.serving.common import digest, read, write
from cross_hardware_validation.benchmarks.serving.gates import compare
from cross_hardware_validation.benchmarks.serving.worker import memory

from ...integrations.bridge import remaining, start_engine
from ...workloads.prepare import load_inputs, manifest
from .client import numerical, stream


def ok(result):
    if result["metrics"]["failures"]:
        raise ValueError("Request failure. See the saved trial.")


async def teacher(llm, folder, checks, gold, who, step, reference=False):
    """Recompute stock prefixes as prefill and as prefill followed by a decode step."""
    for prev in range(1 + int(step > 0)):
        key = f"{who}_at{step}_prev{prev}"
        task, bank = numerical(checks, 1 + prev, gold, step - prev)
        sample = await stream(llm, task, bank, "force-" + key, check=True)
        ok(sample)
        base = folder / "teacher"
        if not reference:
            write(base / (key + ".json.gz"), dict(step=step, prev=prev, arm=who, sample=sample))
        else:
            other = read(base / (key + ".json.gz"))["sample"]
            write(
                base / (key + ".stock.json.gz"),
                dict(sample=sample, comparison=compare(sample, other)),
            )


async def gate(llm, folder, job, checks, status):
    arm, variant = job["arm"], job["variant"]
    gates = folder / "gates"
    task, bank = numerical(checks)

    async def one(tag):
        trial = await stream(llm, task, bank, "numeric-" + tag, check=True)
        write(gates / (tag + ".json.gz"), trial)
        ok(trial)
        return trial

    path = gates / (variant + ".json")
    if path.exists():
        first = read(path)
        prev = read(gates / (first["deployment"] + ".json.gz"))
        tag = (
            job["name"] + f"_retry_{time.time_ns()}"
            if job["name"] == first["deployment"]
            else job["name"]
        )
        observed = await one(tag)
        check = compare(prev, observed)
        write(gates / (tag + ".repeat.json"), check)
        if not check["exact_tokens"]:
            raise ValueError("Numerical recheck changed on a subsequent deployment")
        if arm not in ("A", "B") and set(status["capture_layers"]) != set(range(40)):
            raise ValueError("Missing T8 replay on a subsequent deployment")
        return first
    observed = await one(job["name"])
    if variant == "A":
        gold = observed
        observed = await one("stock_repeat")
    else:
        gold = read(gates / (read(gates / "A.json")["deployment"] + ".json.gz"))
    stock = compare(gold, observed)
    matched = None
    if arm == "B":
        matched = compare(observed, await one("triton_repeat"))
    if arm != "A" and (gates / "B.json").exists():
        ref = read(gates / "B.json")
        if ref["admitted"]:
            matched = compare(read(gates / (ref["deployment"] + ".json.gz")), observed)
    captured = arm in ("A", "B") or set(status["capture_layers"]) == set(range(40))
    # B establishes the unchanged same-backend numerical control. Never treat
    # agreement with B alone as agreement with automatic production A.
    admitted = captured and (stock["exact_tokens"] or bool(matched and matched["exact_tokens"]))
    if arm == "B":
        admitted = matched["exact_tokens"]
    result = dict(
        deployment=job["name"],
        admitted=admitted,
        auto=stock,
        triton=matched,
        graph_ok=captured,
        auto_exact=stock["exact_tokens"],
    )
    pending = gates / (variant + ".pending.json")
    write(pending, result)
    if not stock["exact_tokens"]:
        if folder.name == "screen":
            step = min(d["step"] for d in stock["first_differences"])
            await teacher(llm, folder, checks, gold, variant, step)
    if variant == "noise":
        for file in sorted(gates.glob("*.json")):
            if file.stem not in {"B", "C", "D", "E"}:
                continue
            diffs = read(file)["auto"]["first_differences"]
            if diffs:
                await teacher(
                    llm, folder, checks, gold, file.stem, min(d["step"] for d in diffs), True
                )
    pending.replace(path)
    print("gate", variant, "A exact", stock["exact_tokens"], "admitted", admitted, flush=True)
    return result


def shorter(task, n):
    return dict(task, requests=[dict(r, n=min(n, r["n"])) for r in task["requests"]])


async def probe(llm, task, bank, trace, tag):
    remaining()
    if (trace / (tag + ".json")).exists() and (trace / (tag + ".raw.json.gz")).exists():
        return
    await llm.collective_rpc("phasemoe_mark", args=(tag,))
    try:
        # Preserve all mixed and staggered arrivals. Shorten uniform decode for telemetry.
        replay = shorter(task, 24) if task["family"] == "decode" else task
        result = await stream(llm, replay, bank, "diagnostic-" + tag)
        ok(result)
    finally:
        await llm.collective_rpc("phasemoe_mark", args=(None,))


async def run(a):
    start = time.monotonic()
    folder = a.folder
    m = read(folder / "manifest.json")
    job = read(folder / "jobs" / (a.name + ".json"))
    data = load_inputs(a.inputs)
    if m["workloads"] != digest(manifest(data)):
        raise ValueError("Wrong input cache")
    bank = {r["id"]: r for k in ("dev", "heldout", "unseen", "check", "prefill") for r in data[k]}
    diagnostic = job["diagnostic"]
    trace = folder / ("operator" if diagnostic else "schedule") / job["variant"]
    trace.mkdir(parents=True, exist_ok=True)
    record = folder / "deployments" / (a.name + ".json")
    llm, options = start_engine(
        a.model, job["arm"], m["selection"], trace, diagnostic, **m["settings"]
    )
    try:
        cfg = llm.vllm_config
        rec = dict(
            job=job,
            startup_s=time.monotonic() - start,
            options=options,
            graph=str(cfg.compilation_config.cudagraph_mode),
            sizes=cfg.compilation_config.cudagraph_capture_sizes,
            scheduler=str(cfg.scheduler_config),
            cache=str(cfg.cache_config),
            memory=memory(),
        )
        write(record, rec)
        print("engine", a.name, "startup", round(rec["startup_s"], 2), rec["graph"], flush=True)
        # Warm the full T8 shape twice before collecting correctness evidence.
        for warm in range(2):
            task, locked = numerical(data["check"], 8)
            ok(await stream(llm, task, locked, f"warm{warm}", check=True))
        status = (await llm.collective_rpc("phasemoe_status"))[0]
        rec["startup_status"] = status
        write(record, rec)
        admitted = await gate(llm, folder, job, data["check"], status)
        if admitted["admitted"] and not diagnostic:
            if m["stage"] == "recheck":
                # The short warmup can miss GDN shapes during continuous refill.
                # Run a full matched pass once, outside all measured trials.
                for cell, task in m["trials"]["0"].items():
                    remaining()
                    warmup = await stream(llm, task, bank, "prime-" + cell)
                    ok(warmup)
                    write(folder / "priming" / f"{a.name}_{cell}.json.gz", warmup)
            for rep in job["reps"]:
                for cell, task in m["trials"][str(rep)].items():
                    remaining()
                    path = folder / "raw" / f"{job['variant']}_{cell}_{rep}.json.gz"
                    if path.exists():
                        ok(read(path))
                        continue
                    # Short shape-local warmup. Timed arrivals follow the frozen trace.
                    key = f"{cell}_r{rep}"
                    warm = shorter(task, 3)
                    warm["requests"] = [
                        dict(r, at=0) for r in warm["requests"][: task["concurrency"]]
                    ]
                    for index in (0, 1):
                        ok(await stream(llm, warm, bank, f"warm-{index}-" + key))
                    raw = await stream(llm, task, bank, key)
                    raw.update(
                        deployment=a.name,
                        variant=job["variant"],
                        arm=job["arm"],
                        auto_exact=admitted["auto_exact"],
                        memory=memory(),
                        epoch=time.time(),
                    )
                    write(path, raw)
                    ok(raw)
                    print("trial", path.name, round(raw["metrics"]["tok_s"], 1), flush=True)
        # The transient scheduler hook runs after the final timed cell. Full
        # operator telemetry is confined to a separate deployment.
        if admitted["admitted"] and job["probe"]:
            for key, task in m["trials"]["0"].items():
                await probe(llm, task, bank, trace, key)
        rec.update(
            complete=True,
            status=(await llm.collective_rpc("phasemoe_status"))[0],
            admitted=admitted["admitted"],
            lifetime_s=time.monotonic() - start,
        )
        write(record, rec)
    finally:
        llm.shutdown(timeout=10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "folder"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--name", required=True)
    asyncio.run(run(p.parse_args()))
