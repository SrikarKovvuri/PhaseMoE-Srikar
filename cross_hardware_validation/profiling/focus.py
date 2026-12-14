"""Short, untimed CUPTI diagnostic. Keep native non-Triton kernels identifiable."""

from collections import defaultdict
from statistics import median

from implicit_grouping.benchmarks.arms import Experiment, catalog
from vllm_main_integration.benchmarks.profile import capture
from vllm_main_integration.benchmarks.timing import Timed
from vllm_main_integration.profiling.summarize import classify, resource_row


def backend_stages(events):
    """Preserve unidentified production symbols instead of assuming the Triton sequence."""
    names = []
    selection = False
    for event in events:
        s = event["name"].lower().replace("_", "")
        if "topkgating" in s:
            name = "selection"
            selection = True
        elif "unpermute" in s:
            name = "reduction"
        elif "moesort" in s or "routing" in s:
            name = "metadata"
        elif "gather" in s and "gemm" in s:
            name = "FC1+SwiGLU"
        elif "finalize" in s and "gemm" in s:
            name = "FC2"
        elif not selection and any(x in s for x in ("gemm", "gemv", "cutlass", "matmul")):
            name = "projection"
        else:
            name = "automatic_backend"
        names.append(name)
    return names


def stages(events, arm):
    names = classify(events, arm)
    for i, event in enumerate(events):
        s = event["name"].lower()
        if "_parallel_project" in s:
            names[i] = "projection"
        elif "_router" in s:
            names[i] = "selection+metadata" if arm == "E" else "selection"
        elif "small_batch_expert" in s:
            names[i] = "metadata"
    return names


def profile(bundle, x, specs):
    base = catalog(len(bundle.model.weights[0]), len(x))[0]
    jobs = {}
    if bundle.auto is not None:
        jobs["auto"] = bundle.auto_graph(x)
    with bundle.model.context(len(x)):
        for name, (tag, cfg) in specs.items():
            if name not in ("shipped", "A", "B", "C", "D", "E", "separate"):
                continue
            arm = Experiment(bundle.model, x, tag, cfg or base)

            def context(arm=arm, cfg=cfg):
                return arm.active(override=cfg is not None)

            jobs[name] = Timed(arm.forward, context)
    rows = capture({k: job.graph.replay for k, job in jobs.items()}, 5)
    stats = defaultdict(list)
    for row in rows:
        name = row["method"]
        events = row["events"]
        labels = stages(events, name) if name != "auto" else backend_stages(events)
        totals = defaultdict(float)
        launches = []
        for event, stage in zip(events, labels, strict=True):
            totals[stage] += event["dur"]
            launches.append(
                dict(
                    kernel=event["name"],
                    stage=stage,
                    us=event["dur"],
                    category=event["cat"],
                    **resource_row(event),
                )
            )
        row["events"] = launches
        totals["sum_us"] = sum(totals.values())
        totals["kernels"] = sum(e["category"] == "kernel" for e in launches)
        stats[name].append(totals)
    summary = {}
    for k, cases in stats.items():
        summary[k] = {s: median(r.get(s, 0) for r in cases) for s in set().union(*cases)}
    return dict(medians=summary, samples=rows)
