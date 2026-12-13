"""Analyze remixed T8 requests and archived T1 steps without modifying primary results."""

import argparse
import itertools
from collections import Counter
from pathlib import Path
from statistics import median

from .analyze import digest, interval, read, resolve, summarize, write_csv
from .native_sensitivity import NATIVES

HERE = Path(__file__).resolve().parent


def original_ids(row):
    return row["arms"][resolve(row, "default/native")]["states"][0]["expert_ids"]


def routing(primary, remix, prior, manifest):
    previous = {r["group"]: r for r in primary if (r["t"], r["kind"]) == (8, "decode")}
    rows = []
    partition = []
    for raw in sorted(remix + prior, key=lambda r: (r["kind"], r["group"])):
        g = raw["group"]
        ids = original_ids(raw)
        occupancy = Counter(x for token in ids for x in token)
        row = dict(
            kind=raw["kind"],
            group=g,
            active=len(occupancy),
            assignments=sum(occupancy.values()),
            histogram=dict(sorted(Counter(occupancy.get(e, 0) for e in range(64)).items())),
            x_sha256=raw["x_sha256"][0],
        )
        if raw["kind"] == "mixed_decode":
            indices = [8 * (2 + (g - 2 + j) % 5) + j for j in range(8)]
            partition += indices
            generated = [manifest["greedy_next_ids"][i] for i in indices]
            prev_ids = [original_ids(previous[i // 8])[i % 8] for i in indices]
            assert prev_ids == ids, "An original request's slot IDs changed under rebatching"
            row.update(
                requests=" ".join(map(str, indices)),
                generated_ids=" ".join(map(str, generated)),
                distinct_next=len(set(generated)),
                primary_active=len(set(itertools.chain.from_iterable(original_ids(previous[g])))),
                step=None,
            )
        else:
            row.update(
                requests="",
                generated_ids="",
                distinct_next=None,
                primary_active=None,
                step=1 + g % 4,
            )
        rows.append(row)
    assert sorted(partition) == list(range(16, 56))
    return rows


def five_native(raw, original, choices):
    t = 8
    candidate = choices["choices"]["8"]["candidate"].split("/")[-1]
    names = (*NATIVES, "model_equal_budget")
    rows = raw["rows"]
    assert sorted(r["group"] for r in rows) == list(range(2, 7))
    assert all((r["kind"], r["t"]) == ("mixed_decode", t) for r in rows)
    valid = {
        tag: all(v["passed"] for r in rows + original if r["t"] == t for v in r["arms"][tag])
        for tag in (*names, candidate)
    }
    model = choices["choices"]["8"]
    for n in names:
        tag = {
            "model_tuned": model["best_model_training_tag"],
            "model_equal_budget": raw["budget_training_tags"]["8"],
        }.get(n, n)
        valid[n] = valid[n] and model["correct"][tag]
    trials = []
    summary = []
    for mode, clock in itertools.product(("graph", "eager"), ("event", "wall")):
        group_rows = {n: [] for n in (*names, "strongest-of-five")}
        for r in rows:
            timing = r["timing"]
            samples = timing["samples_us"]
            assert len(timing["orders"]) == 50 and all(
                len(order) == len(samples) and set(order) == samples.keys()
                for order in timing["orders"]
            )
            new = samples[candidate + "/" + mode][clock]
            for n in names:
                old = samples[n + "/" + mode][clock]
                assert len(old) == len(new) == 50 and min(old) > 0 and min(new) > 0
                group_rows[n].append(
                    dict(
                        group=r["group"],
                        mode=mode,
                        clock=clock,
                        baseline=n,
                        candidate=candidate,
                        measured_native=n,
                        baseline_us=median(old),
                        candidate_us=median(new),
                        speedup=median(a / b for a, b in zip(old, new)),
                        delta_us=median(a - b for a, b in zip(old, new)),
                        valid=valid[n] and valid[candidate],
                    )
                )
            best = min((group_rows[n][-1] for n in names if valid[n]), key=lambda a: a["speedup"])
            group_rows["strongest-of-five"].append(dict(best, baseline="strongest-of-five"))
        for label, records in group_rows.items():
            trials.extend(records)
            ratios = [r["speedup"] for r in records]
            lo, hi = interval(ratios)
            summary.append(
                dict(
                    mode=mode,
                    clock=clock,
                    baseline=label,
                    candidate=candidate,
                    median=median(ratios),
                    low=min(ratios),
                    high=max(ratios),
                    ci_low=lo,
                    ci_high=hi,
                    delta_us=median(r["delta_us"] for r in records),
                    all_five=min(ratios) >= 1.05 and all(r["valid"] for r in records),
                )
            )
    return trials, summary


def report(routes, public, checks, model, model_rows):
    pubs = {(r["kind"], r["scope"], r["mode"], r["clock"], r["contrast"]): r for r in public}
    strong = {(r["mode"], r["clock"]): r for r in model if r["baseline"] == "strongest-of-five"}

    def public_event(kind, contrast):
        return pubs[kind, "full", "graph", "event", contrast]

    def metric(r):
        return f"{r['speedup']:.3f}× [{r['speedup_min']:.3f}, {r['speedup_max']:.3f}]"

    sel = strong["graph", "event"]
    wall = strong["graph", "wall"]
    c = public_event("mixed_decode", "C/D")
    pp = public_event("mixed_decode", "P0/P1")
    free = public_event("mixed_decode", "A/free-native")
    packed = public_event("mixed_decode", "A/free_packed")
    lines = [
        "# Decode rebatching and archived single-token replay",
        "",
        f"The frozen {sel['candidate']} reached {sel['median']:.3f}× against the strongest of "
        f"five unchanged native controls on remixed T8 decode (range {sel['low']:.3f}–"
        f"{sel['high']:.3f}×, {sel['delta_us']:+.1f} µs saved per complete block). "
        f"The 1.05× threshold in all five graph-event trials was "
        f"{'met' if sel['all_five'] else 'missed'}. With expert kernels fixed, native-layout "
        f"schedule fusion (C/D) gave {metric(c)}. Compact writer fusion (P0/P1) gave {metric(pp)}. "
        f"Against the same five native arms, synchronized graph wall time gave "
        f"{wall['median']:.3f}× [{wall['low']:.3f}, {wall['high']:.3f}].",
        "",
        "## Which requests were batched",
        "",
        "Five disjoint T8 batches each mix eight requests drawn across the five original held-out "
        "prompt templates. The same 40 activations, layer weights and frozen choices were reused. "
        "Each request kept its original ordered top-eight expert IDs after rebatching. "
        "These measurements test sensitivity to grouping the existing requests.",
        "",
        "| Group | Original active experts | Remix active experts | Distinct next-token IDs |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in routes:
        if r["kind"] == "mixed_decode":
            lines.append(
                f"| {r['group']} | {r['primary_active']} | {r['active']} | {r['distinct_next']} |"
            )
    lines += [
        "",
        "## Remixed T8 complete blocks",
        "",
        "Positive deltas give microseconds saved. "
        "A tick requires at least 1.05× in every eligible trial.",
        "",
        "| Contrast | Graph event, median [range] | Saved µs | Graph event | Graph wall | "
        "Eager event | Eager wall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    clocks = list(itertools.product(("graph", "eager"), ("event", "wall")))
    for label in (
        "A/B",
        "A/C",
        "A/D",
        "C/D",
        "A/D_parallel",
        "C_parallel/D_parallel",
        "P0/P1",
        "P0_parallel/P1_parallel",
        "production/selected",
        "strongest-of-five",
    ):
        if label == "strongest-of-five":
            val = f"{sel['median']:.3f}× [{sel['low']:.3f}, {sel['high']:.3f}]"
            delta = sel["delta_us"]
            wins = [strong[k]["all_five"] for k in clocks]
        else:
            r = public_event("mixed_decode", label)
            val, delta = metric(r), r["delta_us"]
            wins = [pubs["mixed_decode", "full", m, k, label]["win"] for m, k in clocks]
        lines.append(
            f"| {label} | {val} | {delta:+.1f} | "
            + " | ".join("✓" if w else "—" for w in wins)
            + " |"
        )
    pri = public_event("prior_decode", "production/selected")
    prior = [r for r in routes if r["kind"] == "prior_decode"]
    steps = ", ".join(str(r["step"]) for r in prior)
    lines += [
        "",
        f"Making routing and metadata free reduced A's graph-event latency by "
        f"{100*free['removal_fraction']:.1f}% with the native reader. "
        f"The A/1.05 minus free-consumer budget was {free['budget_us']:.1f} µs for the native "
        f"reader and {packed['budget_us']:.1f} µs for the packed reader.",
        "",
        "## Archived T1 replay",
        "",
        f"Five timing groups replayed steps {steps} from one earlier greedy decode sequence. "
        f"{len({r['x_sha256'] for r in prior})} unique initial layer-zero tensors produced "
        "eight active experts each. The training-selected public comparison measured "
        f"{metric(pri)} ({pri['delta_us']:+.1f} µs). The primary T1 changed-prefill input "
        "failed the selected-weight tolerance for C and C_parallel. That gate continues to "
        "disqualify the T1 alternatives from a win. Repeated steps in one sequence do not "
        "supply five independent decode requests.",
        "",
        "## Numerical checks",
        "",
    ]
    for kind in ("mixed_decode", "prior_decode"):
        rows = [r for r in checks if r["kind"] == kind]
        unique = len(rows)
        lines.append(
            f"- {kind}: {sum(r['slots_exact'] for r in rows)}/{unique} exact ordered routes, "
            f"{sum(r['prob_close'] for r in rows)}/{unique} selected-weight checks passed, "
            f"{sum(r['passed'] for r in rows)}/{unique} complete checks passed."
        )
    total = [s for r in model_rows for a in r["arms"].values() for s in a]
    lines += [
        f"- Model-stack remix: {sum(s['passed'] for s in total)}/{len(total)} full-block "
        "checks passed across original/changed inputs. The five native controls are the "
        "public and model-factory defaults, both tuned versions, and equal-budget model-factory.",
        "",
        "Each ratio and delta is computed within a randomized round and summarized by its "
        "trial median. The strongest-native sensitivity chooses the smallest median ratio "
        "across whole native arms in each trial. CSVs include all five native comparisons, "
        "the measured baseline in each group, both clocks and both modes.",
        "",
        "[Remix raw](raw/remix.json.gz) · [Model-factory remix raw](raw/model_remix.json.gz) · "
        "[Archived decode raw](raw/prior_decode.json.gz) · "
        "[Route histograms](results/supplement_routes.csv)",
        "",
        "```sh",
        "python -m router_generated_schedule.analyze_supplement",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=HERE, help="Experiment with raw/ and frozen choices"
    )
    p.add_argument("--output", type=Path, help="Destination for SUPPLEMENT.md and results/*.csv")
    args = p.parse_args()
    root = args.root
    dest = args.output or root
    files = {
        n: read(root / "raw" / (n + ".json.gz"))
        for n in ("confirm", "model_confirm", "prior_decode", "remix", "model_remix")
    }
    assert all(f["status"] == "complete" for f in files.values())
    selected = read(root / "selection.json")
    assert all(f["selection_sha256"] == digest(root / "selection.json") for f in files.values())
    for n in ("confirm", "prior_decode", "remix"):
        assert (
            files[n]["frozen_sha256"] == selected["frozen_sha256"] == digest(root / "frozen.json")
        )
    for n in ("model_confirm", "model_remix"):
        assert files[n]["model_choices_sha256"] == digest(root / "model_choices.json")
        assert files[n]["budget_choices_sha256"] == digest(root / "budget_choices.json")
    primary, remix, prior = (files[n]["rows"] for n in ("confirm", "remix", "prior_decode"))
    for dataset in (remix, prior):
        assert sorted(r["group"] for r in dataset) == list(range(2, 7))
    assert len({r["x_sha256"][0] for r in remix}) == 5
    assert {r["group"]: r["x_sha256"][0] for r in remix} == {
        r["group"]: r["x_sha256"] for r in files["model_remix"]["rows"]
    }
    routes = routing(primary, remix, prior, read(root / "inputs/layer0.json"))
    trials, public, checks = summarize(
        primary + remix + prior, selected, read(root / "raw/producer_correctness.json")
    )
    kinds = {"mixed_decode", "prior_decode"}
    public = [r for r in public if r["kind"] in kinds]
    trials = [r for r in trials if r["kind"] in kinds]
    model_trials, model = five_native(
        files["model_remix"], files["model_confirm"]["rows"], read(root / "model_choices.json")
    )
    out = dest / "results"
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("routes", routes),
        ("public", public),
        ("public_trials", trials),
        ("native", model),
        ("native_trials", model_trials),
    ):
        write_csv(out / ("supplement_" + name + ".csv"), rows)
    txt = report(routes, public, checks, model, files["model_remix"]["rows"])
    (dest / "SUPPLEMENT.md").write_text(txt, encoding="utf-8")
    print("Wrote supplemental results for five remixed T8 trials and five archived T1 replays")


if __name__ == "__main__":
    main()
