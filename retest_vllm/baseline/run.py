"""Replicate shipped and tuned controls and insert the standalone native-layout builder."""

import argparse
import sys
from pathlib import Path

import torch

from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.check_native_calls import serving_config, trace_summary
from router_generated_schedule.data import fingerprint
from router_generated_schedule.measure import graph, paired, reference, runfile, validate
from router_generated_schedule.model_compare import observe
from router_generated_schedule.packed import build_packed_invoke
from router_generated_schedule.producers import write_schedule

from ..common import HERE, freeze, load_real, load_weights, production_controls

sys.path.insert(0, str(HERE.parent / "block_study"))
from profile_guarded import capture  # noqa: E402


class Standalone(Arm):
    def producer(self, *, prepare=True, diagnostic=False):
        logits, p, ids, _ = super().producer(prepare=False, diagnostic=diagnostic)
        a = native.allocate_assignment(ids, self.actual_cfg)
        write_schedule(ids, *a, bm=self.bm)
        return logits, p, ids, a


def new_case(x, w, snapshot, states, group, t, trace):
    five = production_controls(x, w, snapshot)
    by = freeze("frozen")[str(len(x))]
    cfg = by["native"]
    reader = build_packed_invoke() if len(x) == 8 else None
    arms = {
        "switch": Arm(x, *w, "A", cfg),
        "C": Arm(x, *w, "C", cfg),
        "split": Standalone(x, *w, "C", cfg),
        "D": Arm(x, *w, "D", cfg),
    }
    if len(x) == 8:
        arms["packed"] = Arm(x, *w, "P1_parallel", by["P1_parallel"], reader)
    truths = [reference(s, w) for s in states]
    checks, jobs, comparison = {}, {}, []
    for tag, fn in five.items():
        g, checks[tag] = observe(fn, states, truths, x)
        jobs[tag + "/graph"], jobs[tag + "/eager"] = g.replay, fn
    for tag, arm in arms.items():
        x.copy_(states[0])
        g, out = graph(arm.full)
        checks[tag] = []
        for state, truth in zip(states, truths):
            x.copy_(state)
            out.fill_(float("nan"))
            checks[tag].append(validate(arm, truth, g, out))
        x.copy_(states[0])
        jobs[tag + "/full/graph"], jobs[tag + "/full/eager"] = g.replay, arm.full
        pg, _ = graph(arm.producer)
        jobs[tag + "/producer/graph"], jobs[tag + "/producer/eager"] = pg.replay, arm.producer
    for state in states:
        x.copy_(state)
        _, cp, ci, ca = arms["split"].producer()
        _, dp, di, da = arms["D"].producer()
        assert torch.equal(ci, di) and torch.equal(cp, dp)
        fields = [torch.equal(a, b) for a, b in zip(ca, da)]
        assert all(fields)
        comparison.append(dict(identical_fields=fields, ids=ci.tolist(), probs_bitwise=True))
        # Reuse fixed buffers after poison to test both changing input and inactive tail writes.
        for arr in ca:
            arr.fill_(-8388607)
        write_schedule(ci, *ca, bm=arms["D"].bm)
        assert all(torch.equal(a, b) for a, b in zip(ca, da))
    x.copy_(states[0])
    timing = paired(jobs, 7003 + group * 77 + t, n=50, warm=5)
    row = dict(
        group=group,
        live_t=t,
        executed_t=len(x),
        matched_config=cfg,
        checks=checks,
        schedules=comparison,
        x_hash=[fingerprint(s) for s in states],
        timing=timing,
    )
    if trace:
        row["trace"] = capture(
            {k: v for k, v in jobs.items() if k.endswith("/graph") and "/producer/" not in k}
        )
        sig = trace_summary(row["trace"], expect_public=False)
        assert sig["switch/full/graph"] == sig["functional_tuned/graph"]
        assert sig["C/full/graph"][-4:] == sig["split/full/graph"][-4:] == sig["D/full/graph"][-4:]
        row["verified_pass_and_consumers"] = True
    return row


@torch.inference_mode()
def run(a):
    with runfile(a.output, "retest native and router schedules") as d:
        d.update(
            native=native.provenance(),
            padding=serving_config(a.snapshot),
            rounds=50,
            sources="See b656d8f and local baseline/run.py; pinned wheels are unmodified.",
        )
        for layer in a.layers:
            w = load_weights(a.snapshot, layer)
            if not a.old:
                from .census import census

                d.setdefault("census", []).extend(census(layer, w))
            cases = (
                (["old_decode", "old_mixed_decode"] if layer == 0 else [])
                if a.old
                else ["decode", "prefill"]
            )
            for kind in cases:
                for group in range(2, 7):
                    t = 8
                    step = 1 + (group - 2) % 4
                    states = [load_real(kind, t, group, layer, step, b) for b in (False, True)]
                    row = new_case(
                        states[0].clone(),
                        w,
                        a.snapshot,
                        states,
                        group,
                        t,
                        group == 2 and kind == cases[0],
                    )
                    captured_step = 0 if "prefill" in kind else (1 if a.old else step)
                    d["rows"].append(dict(row, layer=layer, kind=kind, step=captured_step))
                    print(layer, kind, group, flush=True)
            if a.old:
                # Exercise the genuine model factory with the serving capture's executed shape.
                # Eligible small-batch graph policy rounds three live rows to four.
                real = load_real("old_decode", 3, 2)
                alt = load_real("old_decode", 3, 2, alternate=True)
                padded = d["padding"]["rounded"]["3"]
                states = [torch.nn.functional.pad(s, (0, 0, 0, padded - 3)) for s in (real, alt)]
                row = new_case(states[0].clone(), w, a.snapshot, states, 2, 3, True)
                exact = reference(real, w)[4]
                same = torch.equal(exact, reference(states[0], w)[4][:3])
                assert same
                d["rows"].append(
                    dict(
                        row,
                        layer=layer,
                        kind="old_decode_padded",
                        step=1,
                        padded_prefix_bitwise=same,
                    )
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[0])
    p.add_argument("--old", action="store_true")
    run(p.parse_args())
