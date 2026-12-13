"""Production prefill formed by eight genuine, contiguous eight-position prompt segments."""

from collections import defaultdict
from statistics import mean, median

from safetensors import safe_open

from retest_vllm import common
from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.data import fingerprint
from router_generated_schedule.measure import graph, paired, reference, validate
from router_generated_schedule.model_compare import observe
from router_generated_schedule.modular import ModelBlock


def state(layer, group):
    with safe_open(
        common.HERE / "inputs" / "states.safetensors", framework="pt", device="cpu"
    ) as f:
        x = f.get_slice(f"l{layer}_s0")[8 * group : 8 * group + 8, -8:, :]
    assert x.shape == (8, 8, 2048)
    return x.reshape(64, 2048).to("cuda")


def create(x, w, cfg, change, make_variant, schedule, worker, order):
    method = Arm(x, *w, "A", cfg)
    if change:
        method.reader = make_variant(
            native._runtime()[0], schedule, "short" if schedule == "tail" else order, None, worker
        )
    return method


def tune(snapshot, w, archive, configs, make_variant, schedule, worker, order):
    block = ModelBlock(*w, snapshot=snapshot)
    ratios = defaultdict(lambda: defaultdict(list))
    with block.context(64):
        for group in (0, 1):
            x = state(0, group)
            truth = reference(x, w)
            for method in ("N0", "NX", "factory"):
                jobs = {}
                checks = {}
                for i, cfg in enumerate(configs):
                    if method == "factory":
                        g, data = observe(block.bind(x, cfg), [x], [truth], x)
                        checks[str(i)] = data[0]["passed"]
                    else:
                        a = create(x, w, cfg, method == "NX", make_variant, schedule, worker, order)
                        g, o = graph(a.full)
                        checks[str(i)] = validate(a, truth, g, o)["passed"]
                    jobs[str(i)] = g.replay
                timing = paired(jobs, 81119 + group, n=11, warm=3)
                best = min(median(v["event"]) for v in timing["samples_us"].values())
                for k, v in timing["samples_us"].items():
                    ratios[method][k].append(median(v["event"]) / best if checks[k] else 1e9)
                archive["rows"].append(
                    dict(
                        phase="prefill64_tiles",
                        group=group,
                        method=method,
                        checks=checks,
                        timing=timing,
                    )
                )
    return {method: min(v, key=lambda k: mean(v[k])) for method, v in ratios.items()}


def confirm(snapshot, group, layer, w, block, frozen, configs, make_variant, schedule, rounds):
    x = state(layer, group)
    states = (x.clone(), x.roll(1, 0))
    truths = [reference(s, w) for s in states]
    cfg = frozen["prefill64"]
    jobs = {}
    checks = {}
    factory_specs = {"factory_default": None, "factory_tuned": configs[int(cfg["factory"])]}
    arms = {
        "N0": create(
            x, w, configs[0], False, make_variant, schedule, frozen["worker"], frozen["order"]
        ),
        "NX": create(
            x, w, configs[0], True, make_variant, schedule, frozen["worker"], frozen["order"]
        ),
        "tuned_NX": create(
            x,
            w,
            configs[int(cfg["NX"])],
            True,
            make_variant,
            schedule,
            frozen["worker"],
            frozen["order"],
        ),
        "functional_default": Arm(x, *w, "native", None),
        "functional_tuned": Arm(x, *w, "native", configs[int(cfg["N0"])]),
    }
    for tag, a in arms.items():
        x.copy_(states[0])
        g, o = graph(a.full)
        ck = []
        for st, ref in zip(states, truths):
            x.copy_(st)
            ck.append(validate(a, ref, g, o))
        jobs[tag + "/eager"] = a.full
        jobs[tag + "/graph"] = g.replay
        checks[tag] = ck
    for tag, c in factory_specs.items():
        fn = block.bind(x, c)
        g, ck = observe(fn, states, truths, x)
        jobs[tag + "/eager"] = fn
        jobs[tag + "/graph"] = g.replay
        checks[tag] = ck
    x.copy_(states[0])
    times = paired(jobs, 319 + layer * 17 + group, n=rounds, warm=3)
    print(schedule, "real", "prefill64", layer, group, flush=True)
    return dict(
        kind="prefill64",
        configured_graph_sizes=sorted(block.cfg.compilation_config.cudagraph_capture_sizes),
        size_in_serving_graphs=64 in block.cfg.compilation_config.cudagraph_capture_sizes,
        layer=layer,
        group=group,
        step=0,
        x_sha256=fingerprint(states[0]),
        changed_x_sha256=fingerprint(states[1]),
        checks=checks,
        timing=times,
    )
