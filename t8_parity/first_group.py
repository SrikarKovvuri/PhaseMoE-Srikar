"""Post-hoc C8 arrival groups and exact output hashes. Standard library only.

python first_group.py serve.zip --prior ../t8_serving/results/paired/serving.zip --out serve
python first_group.py repeat.zip --out repeat

Each comparison uses ordered prompt token hashes plus position within a wave.
Only the replay has scheduler labels. Timing groups are inferred independently
of outputs. Cross-round tables deduplicate repeated observations of a key and
record conflicts. They are descriptive, not independent samples.
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def gap(wave, token, threshold=0.5):
    # Client starts are per-request. Restore the common clock before comparing.
    times = [r["start_ms"] + r["arrivals_ms"][token] for r in wave]
    gaps = [b-a for a, b in zip(times, times[1:])]
    biggest, second = sorted(gaps, reverse=True)[:2]
    # More than two cohorts, or delivery reordering, cannot establish a split.
    split = 8 if biggest < threshold else gaps.index(biggest)+1
    if second >= threshold or min(gaps) < 0:
        split = None
    return split, biggest, second


def read(path, prefix=""):
    with ZipFile(path) as z:
        key = "raw.jsonl" if "raw.jsonl" in z.namelist() else "samples.jsonl"
        raw = [json.loads(line) for line in z.read(key).splitlines()]
        plans = {r["arm"]: r["trials"] for r in raw if r["kind"] == "plan"}
        traces = {prefix+a: json.loads(gzip.decompress(
            z.read(f"traces/{a}/c8.raw.json.gz")))["steps"] for a in plans}
    waves, index = [], {}
    for row in raw:
        arm, kind = row["arm"], row["kind"]
        if kind not in ("timing", "replay", "repeat", "prime") or row["concurrency"] != 8:
            continue
        rep, sample = row["rep"], row["sample"]
        task = plans[arm][str(rep)]["decode_c8"]
        if (digest(task) != sample["request_digest"] or sample["metrics"]["failures"]
                or len(task["requests"]) != 32 or len(sample["requests"]) != 32):
            raise ValueError("Wrong C8 task or incomplete stream")
        arm = prefix + arm
        initials = [s for s in traces[arm] if s["phase"] == "prefill"]
        previous = 0
        for i in range(0, 32, 8):
            wave = sample["requests"][i:i+8]
            specs = task["requests"][i:i+8]
            for t, s in zip(wave, specs, strict=True):
                if (t["error"] or t["finish"] != "length" or len(t["output_hash"]) != 64
                        or t["id"] != s["id"] or t["input_tokens"] != s["input"]
                        or t["expected"] != s["n"] or len(t["arrivals_ms"]) != 128
                        or s["n"] != 128 or t["sent_ms"] != t["start_ms"]):
                    raise ValueError("Request identity, clock or stream mismatch")
            if min(t["start_ms"]+t["arrivals_ms"][0] for t in wave) <= previous:
                raise ValueError("Wave token intervals overlap")
            previous = max(t["start_ms"]+t["arrivals_ms"][-1] for t in wave)
            prompt_group = digest([s["token_hash"] for s in specs])
            split, top, second = gap(wave, 0)
            actual = None
            if kind == "replay":
                if len(initials) != 4:
                    raise ValueError("Need one identifiable initial prefill per wave")
                first = initials[i//8]
                actual = first["requests"]
                if sum(s["input"] for s in specs[:actual]) != first["live"]:
                    raise ValueError("First prefill token count disagrees with prompt order")
            waves.append(dict(arm=arm, kind=kind, rep=rep, wave=i//8, group=prompt_group,
                              split=split, largest_ms=top, second_ms=second,
                              threshold_stable=split is not None and all(
                                  gap(wave, 0, t)[0] == split for t in (0.1, 1.0)),
                              later_stable=split is not None and all(
                                  gap(wave, t)[0] == split for t in (1, 7, -1)),
                              scheduler=actual))
            bucket = index.setdefault((arm,kind,rep), {})
            for slot, t in enumerate(wave):
                if (prompt_group, slot) in bucket:
                    raise ValueError("Repeated wave in one round")
                bucket[prompt_group, slot] = (split, t["output_hash"])
    return waves, index, traces


def summary(waves):
    observed = [r for r in waves if r["scheduler"] is not None]
    return dict(waves=len(waves), inferred=Counter(str(w["split"]) for w in waves),
                min_top_ms=min(w["largest_ms"] for w in waves),
                max_top_ms=max(w["largest_ms"] for w in waves),
                max_second_ms=max(w["second_ms"] for w in waves),
                stable_threshold=sum(w["threshold_stable"] for w in waves),
                stable_later=sum(w["later_stable"] for w in waves),
                replay_checked=len(observed),
                replay_agree=sum(r["scheduler"] == r["split"] for r in observed),
                replay_actual=[r["scheduler"] for r in observed])


def distinct(index, arm):
    # Collapse rotations. Keep every observed output when an arm is unstable.
    out = defaultdict(lambda: defaultdict(set))
    for (name, kind, _), reqs in index.items():
        if name == arm and kind == "timing":
            for key, (split, value) in reqs.items():
                if split is not None:
                    out[split][key].add(value)
    return out


def compare(index, traces, left, right):
    rounds, cross = [], []
    for (arm, kind, rep), items in sorted(index.items()):
        if arm != left or (right,kind,rep) not in index:
            continue
        other = index[right,kind,rep]
        if list(items) != list(other):
            continue
        same = [k for k in items if items[k][0] is not None and items[k][0] == other[k][0]]
        equal = [k for k in items if items[k][1] == other[k][1]]
        rounds.append(dict(kind=kind, rep=rep, total=len(items), matches=len(equal),
                           same_split=len(same), same_split_matches=len(set(equal) & set(same))))
    a, b = distinct(index,left), distinct(index,right)
    for i, x in sorted(a.items()):
        for j, y in sorted(b.items()):
            if left == right and j <= i:
                continue
            keys = x.keys() & y.keys()
            if keys:
                cross.append(dict(left=left,right=right,left_split=i,right_split=j,
                                  distinct_positions=len(keys),
                                  exact=sum(len(x[k] | y[k]) == 1 for k in keys),
                                  conflicting=sum(len(x[k]) > 1 or len(y[k]) > 1 for k in keys),
                                  disjoint=sum(x[k].isdisjoint(y[k]) for k in keys)))
    return dict(paired=rounds,replay_steps_identical=traces[left] == traces[right],
                replay_steps=[len(traces[left]),len(traces[right])]), cross


def analyze(archive, prior=None):
    waves, index, traces = read(archive)
    current = sorted(traces)
    if prior:
        old, previous, recorded = read(prior, "prior_")
        waves += old
        index.update(previous)
        traces.update(recorded)
    report = dict(arms={}, comparisons={})
    tables = []
    for arm in sorted(traces):
        selected = [w for w in waves if w["arm"] == arm]
        primary = [w for w in selected if w["kind"] == "timing"]
        if Counter(w["rep"] for w in primary) != {i:4 for i in range(5)}:
            raise ValueError("Incomplete C8 timing series")
        by_split = distinct(index, arm)
        report["arms"][arm] = dict(all=summary(selected), timing=summary(primary),
            distinct_split_positions=sum(len(k) for k in by_split.values()),
            conflicting_positions=sum(len(v)>1 for k in by_split.values() for v in k.values()),
            timing_splits=[[w["split"] for w in primary if w["rep"] == i] for i in range(5)])
    for left in ("A", "prior_A", *[a for a in current if a != "A"]):
        if left not in traces:
            continue
        for right in current:
            if left not in ("A","prior_A") and left != right:
                continue
            comparison, cells = compare(index,traces,left,right)
            if left != right:
                report["comparisons"][left+"_"+right] = comparison
            tables.extend(cells)
    return report, waves, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--prior",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    result, waves, cells = analyze(args.archive, args.prior)
    if args.out:
        args.out.mkdir(exist_ok=True,parents=True)
        (args.out/"first_group.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
        for name, data in (("waves", waves), ("cross", cells)):
            with (args.out/f"first_group_{name}.csv").open("w",newline="",encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=data[0],lineterminator="\n")
                w.writeheader()
                w.writerows(data)
    else:
        print(json.dumps(dict(summary=result, cross=cells),indent=2))
