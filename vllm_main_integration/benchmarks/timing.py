"""Measure host and device time with all experimental switch installation outside the interval."""

import random
import time
from contextlib import nullcontext
from statistics import median

import torch

from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import errors, graph


def truth(arm):
    logits, prob, ids = arm.native_route()
    with arm.active() as fn:
        ref = fn().clone()
    return logits, prob, ids, ref, fp32_oracle(arm.x, *arm.model.weights[:2], prob, ids)


def gate(output, native_output, fp32, metadata_only):
    native_error = errors(output, native_output)
    fp32_error = errors(output, fp32)
    bitwise = torch.equal(output, native_output)
    return dict(
        passed=native_error["passed"] and fp32_error["passed"] and (bitwise or not metadata_only),
        native=native_error,
        fp32=fp32_error,
        bitwise=bitwise,
    )


class Timed:
    """Retain target output to replay the same CUDA Graph with changing input."""

    def __init__(self, fn, context=nullcontext):
        self.fn, self.context = fn, context
        start = time.perf_counter()
        with context():
            self.graph, self.output = graph(fn)
            self.graph.replay()
        torch.cuda.synchronize()
        self.warmup_capture_s = time.perf_counter() - start


def paired(arms, seed, rounds, *, eager=True, cache_fn=None):
    jobs = {
        (name, mode): (
            arm.fn if mode == "eager" else arm.graph.replay,
            arm.context if mode == "eager" else nullcontext,
        )
        for name, arm in arms.items()
        for mode in (("eager", "graph") if eager else ("graph",))
    }
    rng = random.Random(seed)
    samples = {"/".join(key): {"event": [], "wall": []} for key in jobs}
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    b.record()
    b.synchronize()
    for fn, ctx in jobs.values():
        with ctx():
            for _ in range(3):
                fn()
    torch.cuda.synchronize()
    orders = []
    round_start_epoch_s = []
    for _ in range(rounds):
        round_start_epoch_s.append(time.time())
        order = list(jobs)
        rng.shuffle(order)
        orders.append(["/".join(key) for key in order])
        for key in order:
            fn, ctx = jobs[key]
            with ctx():
                if cache_fn:
                    cache_fn()
                    torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                a.record()
                fn()
                b.record()
                b.synchronize()
                us = (time.perf_counter_ns() - t0) / 1000
                samples["/".join(key)]["wall"].append(us)
                samples["/".join(key)]["event"].append(a.elapsed_time(b) * 1000)
    return dict(
        orders=orders,
        samples_us=samples,
        round_start_epoch_s=round_start_epoch_s,
        finish_epoch_s=time.time(),
    )


def best(timing):
    return min(
        timing["samples_us"], key=lambda k: median(timing["samples_us"][k]["event"])
    ).removesuffix("/graph")
