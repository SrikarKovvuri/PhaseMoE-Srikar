"""Test free occupancy buckets with vLLM's original BF16 FC2 reader, in assignment order."""

import argparse
import gc
import hashlib
import importlib
import json
from pathlib import Path
from statistics import mean, median

import torch
import torch.nn.functional as F

from retest_vllm import common
from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.measure import errors, graph, paired, reference, runfile
from router_generated_schedule.packed import build_packed_invoke
from router_generated_schedule.train import catalog

ops = importlib.import_module("retest_vllm.05_metadata.ops")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def file_digests():
    paths = [
        HERE / "run.py",
        HERE.parent / "05_metadata" / "ops.py",
        HERE.parent / "route_controls.py",
        HERE.parent / "common.py",
    ]
    return {
        str(p.relative_to(HERE.parent)): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in paths
    }


def cfgs():
    # Same family and complete candidate set for all rows/occupancy buckets.
    return [c for c in catalog(8) if c["BLOCK_SIZE_M"] == 16 and c.get("GROUP_SIZE_M", 1) == 1]


def splits(ids, bm=16):
    """Store only indices and counts; activations/weights remain in their original layout."""
    flat = ids.flatten().cpu().tolist()
    by_expert = {}
    for row, e in enumerate(flat):
        by_expert.setdefault(e, []).append(row)

    def make(experts):
        sorted_ids, owners = [], []
        for e in sorted(experts):
            data = by_expert[e]
            n = (len(data) + bm - 1) // bm
            sorted_ids.extend(data + [len(flat)] * (n * bm - len(data)))
            owners.extend([e] * n)
        return [
            torch.tensor(a, dtype=torch.int32, device=ids.device)
            for a in (sorted_ids, owners, [len(sorted_ids)])
        ]

    by_m = {}
    for e, rows in by_expert.items():
        by_m.setdefault(len(rows), []).append(e)
    return make(by_expert), [(m, len(es), make(es)) for m, es in sorted(by_m.items())]


def feature(seed, t):
    rng = torch.Generator().manual_seed(87900 + seed)
    x = torch.randn(t * 8, 1024, generator=rng).mul_(0.01).bfloat16().cuda()
    p = torch.randn(t, 64, generator=rng).softmax(-1).topk(8).values.contiguous().cuda()
    return x, p


def archived():
    import sys

    sys.path.insert(0, str(ROOT / "mixed_batch_bucketing"))
    from batches import workloads

    return {
        w.name: (
            w.route.expert_ids.to("cuda", torch.int32),
            w.route.weights.to("cuda", torch.float32),
        )
        for w in workloads()
    }


def stage_fn(act, w2, p, output, bucket_list):
    call = native._runtime()[0].invoke_fused_moe_triton_kernel

    def fn():
        for desc, cfg in bucket_list:
            ops.invoke(call, act, w2, output, p, desc, cfg)
        return output

    return fn


def one_shape(t, m, e, seed, bm):
    """Use the full parent shape and m distinct tokens for every expert in this bucket."""
    rng = torch.Generator().manual_seed(13069 + seed)
    assert m <= t and m * e <= t * 8
    tokens = torch.randperm(t, generator=rng).tolist()
    slots = [torch.randperm(8, generator=rng).tolist() for _ in range(t)]
    rows = []
    for expert in range(e):
        chosen = [tokens[(expert * m + i) % t] for i in range(m)]
        rows.append([8 * tok + slots[tok].pop() for tok in chosen])
    label = torch.randperm(64, generator=rng)[:e].tolist()
    s, o = [], []
    for expert, batch in sorted(zip(label, rows)):
        tiles = (m + bm - 1) // bm
        s.extend(batch + [t * 8] * (tiles * bm - m))
        o.extend([expert] * tiles)
    desc = [torch.tensor(v, device="cuda", dtype=torch.int32) for v in (s, o, [len(s)])]
    return t, desc


def timing_configs(act, w2, p, out, desc, seed, configs):
    graphs = {}
    for i, cfg in enumerate(configs):
        f = stage_fn(act, w2, p, out, [(desc, cfg)])
        graphs[str(i)] = graph(f)[0].replay
    return paired(graphs, seed, n=7, warm=2)


def normalized(timing):
    vals = {int(k): median(v["event"]) for k, v in timing["samples_us"].items()}
    return [vals[i] / min(vals.values()) for i in range(len(vals))]


def pick(scores):
    return min(range(len(scores[0])), key=lambda j: mean(s[j] for s in scores))


def tune(snapshot, out):
    w = common.load_weights(snapshot)
    configs = cfgs()
    previous = archived()
    keys = {(len(ids), m, e) for ids, _ in previous.values() for m, e, _ in splits(ids)[1]}
    # Before receiving held-out T8, cover every possible occupancy/multiplicity combination.
    keys.update((8, m, e) for m in range(1, 9) for e in range(1, 64 // m + 1))
    winner = {}
    with runfile(out, "Free-bucket FC2 equal candidate sweep") as d:
        d["experiment_sources"] = file_digests()
        d.update(configs=configs, pin=native.provenance())
        for t, m, e in sorted(keys):
            scores = []
            for seed in (0, 1):
                _, desc = one_shape(t, m, e, seed, 16)
                act, p = feature(seed, t)
                dst = act.new_empty(t, 8, 2048)
                tim = timing_configs(act, w[1], p, dst, desc, 760 + seed, configs)
                scores.append(normalized(tim))
                d["rows"].append(dict(scope="bucket", t=t, m=m, n=e, seed=seed, timing=tim))
            winner[f"{t}/{m}/{e}"] = pick(scores)
        whole = {}
        for name, src in list(previous.items()) + [("new_T8", None), ("route_four", None)]:
            scores = []
            for seed in range(2):
                if name == "new_T8":
                    x = common.load_real(("decode", "prefill")[seed], 8, seed)
                    p, ids = common.native_ids(x, w)
                elif name == "route_four":
                    ids = next(r["ids"] for r in records(seed) if r["case"] == "four_buckets")
                    ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
                else:
                    # Separate expert labels and original slots, same count histogram.
                    orig = src[0].cpu()
                    g = torch.Generator().manual_seed(87632 + seed)
                    ids = torch.randperm(64, generator=g)[orig.long()].roll(1, 1).int().cuda()
                desc, _ = splits(ids)
                act, p = feature(seed, len(ids))
                dst = act.new_empty(len(ids), 8, 2048)
                tim = timing_configs(act, w[1], p, dst, desc, 668 + seed, configs)
                scores.append(normalized(tim))
                d["rows"].append(dict(scope="whole", workload=name, seed=seed, timing=tim))
            whole[name] = pick(scores)
        d["choice"] = dict(bucket=winner, whole=whole, configs=configs)
        # Each complete method receives the same FC1 candidate budget after the FC2
        # bucket table is fixed. Controlled A/B/C rows below retain identical FC1.
        scores = {}
        for group, kind in [(0, "decode"), (1, "prefill")]:
            x = common.load_real(kind, 8, group)
            _, ids = common.native_ids(x, w)
            plans = bindings(d["choice"], "new_T8", ids)
            for router in ("native", "fused"):
                for label, plan in zip("ABC", plans):
                    tag = router + "/" + label
                    jobs = {
                        str(i): graph(
                            ops.routed(x, w, cfg, router, ops.Hook("buckets", buckets=plan))
                        )[0].replay
                        for i, cfg in enumerate(configs)
                    }
                    tim = paired(jobs, 18100 + group, n=7, warm=2)
                    scores.setdefault(tag, []).append(normalized(tim))
                    d["rows"].append(
                        dict(scope="complete", tag=tag, group=group, kind=kind, timing=tim)
                    )
        d["choice"]["complete"] = {tag: pick(trials) for tag, trials in scores.items()}
    return d["choice"]


def bindings(freeze, name, ids):
    desc, buckets = splits(ids)
    configs = freeze["configs"]
    base = configs[freeze["whole"][name]]
    a = [(desc, base)]
    b = [(x, base) for _, _, x in buckets]
    c = [(x, configs[freeze["bucket"][f"{len(ids)}/{m}/{n}"]]) for m, n, x in buckets]
    return a, b, c


def fp32_down(act, w, p, ids):
    flat = ids.flatten()
    oracle = act.new_empty(len(flat), 2048, dtype=torch.float32)
    for e in flat.unique().tolist():
        where = (flat == e).nonzero().flatten()
        y = F.linear(act[where].float(), w[e].float()) * p.flatten()[where, None]
        oracle.index_copy_(0, where, y)
    return oracle.view(len(ids), 8, 2048)


def stage_case(w, ids, p, seed, choices, name, rounds):
    act, _ = feature(seed, len(ids))
    out = act.new_empty((len(ids), 8, 2048))
    desc = bindings(choices, name, ids)
    cfg = desc[0][0][1]
    ds = native.prepare_assignment(ids, cfg, grouped=True)
    expected = stage_fn(act, w[1], p, out, [(ds, cfg)])().clone()
    fp = fp32_down(act, w[1], p, ids)
    fns = {}
    checks = {}
    for key, bucket in zip("ABC", desc):
        f = stage_fn(act, w[1], p, out, bucket)
        out.fill_(float("nan"))
        value = f().clone()
        g, sv = graph(f)
        out.fill_(float("nan"))
        g.replay()
        checks[key] = dict(
            native=errors(value, expected),
            reference=errors(value, fp),
            replay=torch.equal(value, sv),
            bitwise=torch.equal(value, expected),
        )
        fns[key] = f
    row = dict(
        t=len(ids),
        workload=name,
        seed=seed,
        counts=torch.bincount(ids.flatten(), minlength=64).tolist(),
        configs=[[cfg for _, cfg in entries] for entries in desc],
        checks=checks,
        timing=common.measure(fns, 11470 + seed, rounds, 3),
    )
    if name in ("requested", "homogeneous") and seed == 5:
        from profile_guarded import capture

        row["trace"] = capture(
            {f"{name}/{label}": graph(fn)[0].replay for label, fn in fns.items()}
        )
    return row


def copy_plans(original, changed):
    for a, b in zip(original, changed, strict=True):
        for (da, ca), (db, cb) in zip(a, b, strict=True):
            assert ca == cb
            for old, new in zip(da, db):
                assert old.shape == new.shape
                old.fill_(-777)
                old.copy_(new)


def real_case(w, kind, layer, group, choices, snapshot, reader, rounds):
    x0 = common.load_real(kind, 8, group, layer, 1 + (group - 2) % 4)
    # Permute complete token rows to change assignment positions without changing bucket sizes.
    states = [x0, x0.roll(1, 0)]
    x = x0.clone()
    truths = [reference(s, w) for s in states]
    plans = [bindings(choices, "new_T8", gold[2]) for gold in truths]
    active = bindings(choices, "new_T8", truths[0][2])
    cfg = common.freeze("frozen")["8"]["native"]
    funcs = common.production_controls(x, w, snapshot)
    funcs["packed"] = Arm(
        x, *w, "P1_parallel", common.freeze("frozen")["8"]["P1_parallel"], reader
    ).full
    for router in ("native", "fused"):
        funcs[router + "/stock"] = ops.routed(x, w, cfg, router, ops.Hook())
        for key, plan in zip("ABC", active):
            funcs[router + "/" + key] = ops.routed(
                x, w, cfg, router, ops.Hook("buckets", buckets=plan)
            )
            tag = router + "/" + key
            tuned_cfg = choices["configs"][choices["complete"][tag]]
            funcs["tuned/" + tag] = ops.routed(
                x, w, tuned_cfg, router, ops.Hook("buckets", buckets=plan)
            )
    checks = {}
    for label, f in funcs.items():
        x.copy_(x0)
        copy_plans(active, plans[0])
        g, output = graph(f)
        ck = []
        for s, gold, plan in zip(states, truths, plans):
            x.copy_(s)
            copy_plans(active, plan)
            output.fill_(float("nan"))
            g.replay()
            eager = f()
            result = dict(
                reference=errors(output, gold[3]),
                native=errors(output, gold[4]),
                eager_reference=errors(eager, gold[3]),
                replay=torch.equal(eager, output),
            )
            ck.append(result)
        checks[label] = ck
    x.copy_(x0)
    copy_plans(active, plans[0])
    row = dict(
        kind=kind,
        layer=layer,
        group=group,
        step=1 + (group - 2) % 4,
        checks=checks,
        counts=torch.bincount(truths[0][2].flatten(), minlength=64).tolist(),
        configs=[[cfg for _, cfg in plan] for plan in active],
        timing=common.measure(funcs, 12230 + group, rounds, 3),
    )
    # Cross-check ordered top-k and original selected-weight tolerance in both states.
    row["routes"] = {}
    for router, method in (("fused", "D"), ("packed", "P1_parallel")):
        row["routes"][router] = []
        for state, gold in zip(states, truths):
            arm = Arm(state, *w, method, cfg, reader)
            _, p, ids, _ = arm.producer()
            row["routes"][router].append(
                dict(
                    exact=torch.equal(ids, gold[2]),
                    weights=bool(torch.allclose(p, gold[1], rtol=2e-5, atol=2e-6)),
                )
            )
    return row


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "confirm"))
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "raw")
    p.add_argument("--rounds", type=int, default=50)
    a = p.parse_args()
    freeze = a.out / "frozen.json"
    if a.mode == "train":
        if freeze.exists():
            raise FileExistsError(freeze)
        path = a.out / "train.json.gz"
        choice = tune(a.snapshot, path)
        choice["train_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        freeze.write_text(json.dumps(choice, indent=2) + "\n")
        return
    choices = json.loads(freeze.read_text())
    reader = build_packed_invoke()
    with runfile(a.out / "confirm.json.gz", "Free bucket confirmation with pinned native FC2") as d:
        d["experiment_sources"] = file_digests()
        d["frozen_sha256"] = hashlib.sha256(freeze.read_bytes()).hexdigest()
        d["pin"] = native.provenance()
        d["real"] = []
        archive = archived()
        for layer in (0, 8, 15):
            w = common.load_weights(a.snapshot, layer)
            if layer == 0:
                for name, (ids, p) in archive.items():
                    for seed in range(5, 10):
                        d["rows"].append(stage_case(w, ids, p, seed, choices, name, a.rounds))
                    print("archive", name, flush=True)
                for seed in range(5, 20):
                    ids = next(r["ids"] for r in records(seed) if r["case"] == "four_buckets")
                    ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
                    _, p = feature(seed, len(ids))
                    d["rows"].append(stage_case(w, ids, p, seed, choices, "route_four", a.rounds))
            kinds = ["decode", "prefill"] + (
                ["old_decode", "old_mixed_decode", "old_prefill"] if layer == 0 else []
            )
            for kind in kinds:
                for group in range(2, 7):
                    d["real"].append(
                        real_case(w, kind, layer, group, choices, a.snapshot, reader, a.rounds)
                    )
                    print("real", kind, layer, group, flush=True)
                    gc.collect()


if __name__ == "__main__":
    main()
