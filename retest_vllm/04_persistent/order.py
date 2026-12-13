"""Strided FC2 worker pool with independently frozen worker count and tile order."""

from collections import defaultdict
from functools import partial
from statistics import mean, median

from retest_vllm.route_controls import records
from router_generated_schedule.measure import graph, paired


def worker_source(check, full):
    # Both arms use the same load from expert_ids and the same tile body.
    # Specializations for static and persistent remain separate JIT binaries.
    core = """    if ORDER == 0:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        pid_m = pid % live_m
        pid_n = pid // live_m
    FULL
""".replace("FULL", full)
    main = (
        check + "    live_m = tl.cdiv(live_rows, BLOCK_SIZE_M)\n"
        "    total = live_m * num_pid_n\n"
        "    if WORKERS == 0:\n"
        "        pid = tl.program_id(0)\n"
        "        if pid >= total:\n            return\n"
        + "".join("    " + ln for ln in core.splitlines(True))
        + "    else:\n        for pid in range(tl.program_id(0), total, WORKERS):\n"
        + "".join("        " + ln for ln in core.splitlines(True))
    )
    return main


def tune_workers(w, cfg, op, archive, make_variant, synthetic, stage_type):
    worker, order = 24, "row"
    for stage, options in (("workers", [12, 24, 48, 96]), ("order", ["row", "column"])):
        racing = defaultdict(list)
        for seed in range(5):
            rec = next(r for r in records(seed) if r["family"] == "cliff" and r["level"] == 8)
            x, ids, p, assignment, info = synthetic(rec, w, cfg)
            fixed = stage_type(x, w, p, assignment, cfg)
            calls = {}
            for opt in options:
                k = str(opt)
                v = make_variant(
                    op,
                    "persistent",
                    "row" if stage == "workers" else opt,
                    info["tiles"],
                    opt if stage == "workers" else worker,
                )
                calls[k] = graph(partial(fixed.fc2, v))[0].replay
            timing = paired(calls, 791 + seed, n=9, warm=3)
            for k, t in timing["samples_us"].items():
                racing[k].append(median(t["event"]))
            archive["rows"].append(dict(phase=stage, seed=seed, timing=timing))
        choice = min(racing, key=lambda k: mean(racing[k]))
        if stage == "workers":
            worker = int(choice)
        else:
            order = choice
    return worker, order
