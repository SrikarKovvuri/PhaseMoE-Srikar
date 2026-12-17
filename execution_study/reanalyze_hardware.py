"""Audit published PhaseMoE hardware records without importing CUDA, Torch or vLLM.

Run from the PhaseMoE root, or pass --repo PATH. Outputs default beside this script.
"""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

NAMES = {"A": "direct", "Bm": "native", "Cm": "builder", "Dm": "implicit"}
FILES = {
    "e256_t8_uniform": "e256_t8",
    "real_t2_disjoint": "real_t2_l8",
    "real_t2_shared": "real_t2_l0",
    "real_t8": "real_t8_l0",
}
CASES = {
    "e256_t8_uniform": "e256_t8_uniform",
    "e64_t2_varied": "real_t2_disjoint",
    "e64_t2_templated": "real_t2_shared",
}
SHORT = {
    "dram__bytes_read.sum": "read_bytes",
    "dram__bytes_write.sum": "write_bytes",
    "lts__t_sector_hit_rate.pct": "L2_sector_hit_pct",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active": "tensor_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": "long_scoreboard_pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct": "short_scoreboard_pct",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def times(case):
    samples = case["timing"]["samples_us"]
    orders = case["timing"]["orders"]
    require(all(sorted(o) == sorted(samples) for o in orders), "incomplete graph pair")
    result = {}
    for arm in NAMES:
        require(case["specs"][arm][1] == case["specs"]["A"][1], "tile differs")
        require(not case["launch_from_dispatch"][arm]["fallback"], "fallback")
        chk = case["checks"][arm]
        require(len(chk) == 2 and all(c["passed"] and c["exact_ids"] for c in chk), "correctness")
        if arm in ("Cm", "Dm"):
            require(
                all(c["grouped_bitwise"] and all(c["projection_bitwise"]) for c in chk),
                "changed projection",
            )
        for clock in ("event", "wall"):
            v = samples[arm + "/graph"][clock]
            require(len(v) == len(orders) and all(z > 0 and math.isfinite(z) for z in v), "time")
            result[arm, clock] = median(v)
    return result


def stages(root, case, profile, key, arm, timing):
    # L40S did not profile duplicate configurations. Check exact equality before reuse.
    tag = arm if arm in profile["medians"] else arm[0]
    require(case["specs"][tag] == case["specs"][arm], "unmatched configuration")
    traces = [s["events"] for s in profile["samples"] if s["method"] == tag]
    require(len(traces) == 5, "expected five CUPTI replays")
    ids = profile["ids"]
    n = len(ids) * 8
    active = len({j for row in ids for j in row})
    cfg = case["specs"][arm][1]
    launch = case["launch_from_dispatch"][arm]
    method = "native" if arm == "A" and launch["path"] == "grouped" else NAMES[arm]
    useful = (n if method == "direct" else active) * (2048 // cfg["BLOCK_SIZE_N"])
    require(launch["useful_per_projection"] == useful, "tile count")
    rec = dict(
        gpu=root.name,
        workload=key,
        layer=case["layer"],
        group=case["group"],
        assignments=n,
        active=active,
        method=method,
        arm=arm,
        profile_arm=tag,
        tile=f"{cfg['BLOCK_SIZE_M']}x{cfg['BLOCK_SIZE_N']}x{cfg['BLOCK_SIZE_K']}",
        warps=cfg["num_warps"],
        stages=cfg["num_stages"],
        grid=launch["grid_per_projection"][0],
        useful_per_projection=useful,
        event_us=timing[arm, "event"],
        wall_us=timing[arm, "wall"],
        timed_pairs=len(case["timing"]["orders"]),
        input_hash=profile["input"],
    )
    metadata = [e["kernel"] for e in traces[0] if e["stage"] == "metadata"]
    require(metadata, "no metadata kernel")
    rec["metadata_type"] = (
        "int_fill"
        if "FillFunctor<int>" in metadata[0]
        else "builder"
        if metadata[0] == "_separate"
        else "native_align"
        if "moe_align" in metadata[0]
        else "other"
    )
    rec["metadata_kernels"] = len(metadata)
    for g in traces:
        require([e["kernel"] for e in g if e["stage"] == "metadata"] == metadata, "metadata")
        require(all(e["us"] >= 0 for e in g), "stage timing")
    for stage in ("metadata", "FC1", "FC2", "sum_us", "kernels"):
        value = median(
            sum(e["category"] == "kernel" for e in g)
            if stage == "kernels"
            else sum(e["us"] for e in g if stage == "sum_us" or e["stage"] == stage)
            for g in traces
        )
        require(math.isclose(value, profile["medians"][tag][stage]), "CUPTI median")
        rec[stage if stage in ("kernels", "sum_us") else stage + "_us"] = value
    for fc in ("FC1", "FC2"):
        ev = [e for g in traces for e in g if e["stage"] == fc]
        require(
            len(ev) == 5 and all(e["grid"] == launch["grid_per_projection"] for e in ev),
            "projection grid",
        )
        rec[fc + "_registers"] = ev[0]["registers per thread"]
        rec[fc + "_shared_bytes"] = ev[0]["shared memory"]
    return rec


def counters(root, profiles, staged):
    base = root / "replicate/counters"
    info = read(base / "run.json")
    require(info["probe_exit"] == info["target_exit"] == 0, "NCU command failed")
    require(set(info["metrics"]) == set(SHORT), "NCU metrics changed")
    meta = read(base / "targets.json")
    launches = defaultdict(dict)
    with (base / "projections.log").open(encoding="utf8") as stream:
        for row in csv.DictReader(line for line in stream if line.startswith('"')):
            k = row["Metric Name"]
            if k not in SHORT:
                continue
            i = int(row["ID"])
            col = SHORT[k]
            require(
                col not in launches[i] and row["Kernel Name"] == "fused_moe_kernel", "NCU launch"
            )
            require(row["Metric Unit"] == ("byte" if col.endswith("bytes") else "%"), "NCU units")
            launches[i][col] = float(row["Metric Value"].replace(",", ""))
            launches[i]["grid"] = int(row["Grid Size"].split(",")[0].lstrip("("))
    require(set(launches) == set(range(18)) and len(meta) == 9, "NCU coverage")
    rows = []
    for i, target in enumerate(meta):
        key, arm = CASES[target["workload"]], target["arm"]
        cup = profiles[key]
        require(all(cup[k] == target[k] for k in ("group", "layer", "ids")), "route mismatch")
        require(target["order"] == ["FC1", "FC2"], "projection order")
        s = staged[root.name, key, arm]
        for j, name in enumerate(target["order"]):
            metric = launches[2 * i + j]
            require(
                metric["grid"] == s["grid"] and set(SHORT.values()) <= metric.keys(),
                "incomplete NCU",
            )
            rows.append(
                dict(
                    gpu=root.name,
                    workload=key,
                    arm=arm,
                    method=s["method"],
                    group=s["group"],
                    layer=s["layer"],
                    projection=name,
                    NCU_ID=2 * i + j,
                    **metric,
                )
            )
            for col in ("read_bytes", "write_bytes"):
                s[col] = s.get(col, 0) + int(metric[col])
        s["read_plus_write_bytes"] = s["read_bytes"] + s["write_bytes"]
    return rows


def instructions(root):
    folder = root / "kernel/instructions"
    out = []
    for key in ("e256_t8_uniform", "real_t2_shared", "real_t8"):
        x = read(folder / (key + ".json"))
        ids = {}
        for arm in NAMES:
            spec = x["arms"][arm]
            require(spec["tile"] == x["arms"]["A"]["tile"], "instruction tile")
            ids[arm] = [l["binary"] for l in spec["launches"] if l["name"] == "fused_moe_kernel"]
            require(len(ids[arm]) == 2, "missing instructions")
            for index, digest in enumerate(ids[arm]):
                b = x["binaries"][digest]
                ptx, sass = b["ptx"]["counts"], b["sass"]["counts"]
                require(b["cubin_sha256"] == digest, "missing cubin")
                out.append(
                    dict(
                        gpu=root.name,
                        workload=key,
                        arm=arm,
                        projection=f"FC{index + 1}",
                        cubin_sha256=digest,
                        registers=b["registers"],
                        spills=b["spills"],
                        shared_bytes=b["shared_bytes"],
                        PTX_bar_sync=ptx["bar.sync"],
                        PTX_cp_async=ptx["cp.async.cg.shared.global"],
                        SASS_HMMA=sass["HMMA.16816.F32.BF16"],
                        SASS_static_total=sum(sass.values()),
                    )
                )
        require(ids["Bm"] == ids["Cm"], "native and builder GEMMs differ")
    cute = read(folder / "cute.json")
    require(
        len(cute) == 2
        and all(
            all(
                any(s.startswith(op) for s in x["counts"])
                for op in ("wgmma.", "cp.async.bulk.tensor.")
            )
            for x in cute
        ),
        "unexpected automatic PTX",
    )
    return out


def history(gpu, family, rows):
    tracks = defaultdict(list)
    for r in rows:
        table = defaultdict(list)
        prior = None
        for i, order in enumerate(r["timing"]["orders"]):
            for item in order:
                arm = item.split("/")[0]
                if prior and arm in NAMES:
                    for clk in ("event", "wall"):
                        table[clk, prior, arm].append(r["timing"]["samples_us"][item][clk][i])
                prior = "automatic" if arm == "auto" else r["launch_from_dispatch"][arm]["path"]
        for clk, prior in sorted({(c, p) for c, p, a in table if a == "A"}):
            condition = [table[clk, prior, a] for a in NAMES]
            if all(condition):
                tracks[clk, prior].append(
                    ([median(v) for v in condition], min(map(len, condition)))
                )
    out = []
    for (clk, prior), observations in sorted(tracks.items()):
        t = [mean(o[0][i] for o in observations) for i in range(4)]
        out.append(
            dict(
                gpu=gpu,
                family=family,
                clock=clk,
                previous_path=prior,
                cases=len(observations),
                total=len(rows),
                min_per_case=min(o[1] for o in observations),
                A_us=t[0],
                native_us=t[1],
                builder_us=t[2],
                implicit_us=t[3],
                implicit_delta_us=t[2] - t[3],
            )
        )
    return out


def summarize(gpu, source, family, cases):
    results = [times(c) for c in cases]
    delta = []
    for clock in ("event", "wall"):
        cost = {a: mean(r[a, clock] for r in results) for a in NAMES}
        d = [r["Cm", clock] - r["Dm", clock] for r in results]
        delta.append(
            dict(
                gpu=gpu,
                source=source,
                family=family,
                clock=clock,
                cases=len(cases),
                active=mean(c["occupancy"][0]["active"] for c in cases),
                baseline=cases[0]["path"]["path"],
                A_us=cost["A"],
                native_us=cost["Bm"],
                builder_us=cost["Cm"],
                implicit_us=cost["Dm"],
                grouping_delta_us=cost["A"] - cost["Bm"],
                writer_delta_us=cost["Bm"] - cost["Cm"],
                implicit_delta_us=mean(d),
                implicit_min_delta_us=min(d),
                implicit_max_delta_us=max(d),
                implicit_wins_vs_builder=sum(v > 0 for v in d),
                implicit_wins_vs_A=sum(r["A", clock] > r["Dm", clock] for r in results),
            )
        )
    return delta


def analyze(repo, dest):
    directory = repo / "cross_hardware_validation/results"
    totals, ncu, summaries, sensitivity = {}, [], [], []
    profiles = {}
    for gpu in ("h100", "l40s"):
        root = directory / gpu
        data = {
            name: read(root / f"kernel/raw/{name}.json.gz")
            for name in set(FILES.values()) | {"real_t2_l15"}
        }
        for key, raw_key in FILES.items():
            p = read(root / f"kernel/profiles/{key}.json.gz")
            profiles[key] = p
            (case,) = [
                r for r in data[raw_key] if r["inputs"][0] == p["input"] and r["ids"][0] == p["ids"]
            ]
            require(
                all(case[z] == p[z] for z in ("group", "layer", "cohort")), "different workload"
            )
            timing = times(case)
            for arm in NAMES:
                totals[gpu, key, arm] = stages(root, case, p, key, arm, timing)
        ncu.extend(counters(root, profiles, totals))
        for prefix in ("real_t2", "real_t8"):
            rows = [r for name in sorted(data) if name.startswith(prefix) for r in data[name]]
            summaries.extend(summarize(gpu, "kernel", prefix, rows))
            sensitivity.extend(history(gpu, prefix, rows))
        for kind in ("uniform", "moderate", "disjoint", "identical"):
            rows = [r for r in data["e256_t8"] if r["family"] == kind]
            summaries.extend(summarize(gpu, "kernel", "e256_" + kind, rows))
            if kind == "uniform":
                sensitivity.extend(history(gpu, "uniform_kernel", rows))
            rows = read(root / f"replicate/raw/e256_{kind}.json.gz")
            summaries.extend(summarize(gpu, "replicate", "e256_" + kind, rows))
            if kind == "uniform":
                sensitivity.extend(history(gpu, "uniform_replication", rows))
    inst = instructions(directory / "h100")
    require(len(ncu) == 36 and len(summaries) == 40, "insufficient data")
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "hardware_ncu.csv", ncu)
    write_csv(dest / "hardware_stages.csv", list(totals.values()))
    write_csv(dest / "hardware_code.csv", inst)
    write_csv(dest / "hardware_deltas.csv", summaries)
    write_csv(dest / "hardware_history.csv", sensitivity)
    print("Verified 36 NCU projections, 32 CUPTI arm samples × 5 replays, 24 cubin records.")
    print(
        sum(row["cases"] for row in summaries if row["clock"] == "event"),
        "whole-block timing cases.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    analyze(args.repo, args.out)
