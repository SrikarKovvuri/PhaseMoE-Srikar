"""GPU correctness-only smoke for the unchanged vLLM reader and the joined stream path."""

import argparse
import importlib
import json
from pathlib import Path

import torch

from router_generated_schedule.measure import errors, graph, reference

from . import run

ops = importlib.import_module("retest_vllm.05_metadata.ops")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cases = run.archived()
    assert len(cases) == 9
    cfg = run.common.freeze("frozen")["8"]["native"]
    w = run.common.load_weights(a.snapshot)
    orig = run.common.load_real("old_mixed_decode", 8, 2)
    x = orig.clone()
    states = [orig, orig.roll(1, 0)]
    truths = [reference(s, w) for s in states]
    arms = {
        rt + "/" + m: ops.routed(x, w, cfg, rt, ops.Hook(m))
        for rt in ("native", "fused")
        for m in ("stock", "serial", "parallel")
    }
    arms["special/stock"] = ops.routed(x, w, cfg, "special", ops.Hook())
    results = {}
    for name, fn in arms.items():
        x.copy_(orig)
        g, out = graph(fn)
        checks = []
        for s, gold in zip(states, truths):
            x.copy_(s)
            out.fill_(float("nan"))
            g.replay()
            eager = fn()
            checks.append(
                dict(
                    eager_fp32=errors(eager, gold[3]),
                    graph_fp32=errors(out, gold[3]),
                    native=errors(eager, gold[4]),
                    replay=torch.equal(eager, out),
                )
            )
        results[name] = checks
    dev = {}
    for case in ("requested", "homogeneous"):
        ids, pb = cases[case]
        weights = w[1]
        act, _ = run.feature(5, len(ids))
        native = run.native.prepare_assignment(ids, cfg, grouped=True)
        result = act.new_empty(len(ids), 8, 2048)
        goal = run.stage_fn(act, weights, pb, result, [(native, cfg)])().clone()
        oracle = run.fp32_down(act, weights, pb, ids)
        one, other = run.splits(ids)
        out = []
        for plan in [[(one, cfg)], [(d, cfg) for _, _, d in other]]:
            f = run.stage_fn(act, weights, pb, result, plan)
            g, buf = graph(f)
            buf.fill_(float("nan"))
            g.replay()
            out.append(dict(reference=errors(buf, oracle), native=torch.equal(buf, goal)))
        dev[case] = out
    ok = all(
        r["replay"] and all(r[t]["passed"] for t in ("native", "eager_fp32", "graph_fp32"))
        for rr in results.values()
        for r in rr
    )
    ok &= all(r["native"] and r["reference"]["passed"] for rr in dev.values() for r in rr)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(
        json.dumps(dict(passed=bool(ok), routed=results, bucket=dev), indent=2) + "\n"
    )
    print(bool(ok), len(arms), "routed paths and 2 exact same-reader FC2 workloads", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
