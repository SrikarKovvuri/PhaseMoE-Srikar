"""Offline audit fixtures have no model, GPU or vLLM dependency."""

from cross_hardware_validation.benchmarks.serving.audit import audit, route_changes, summarize
from cross_hardware_validation.benchmarks.serving.common import digest, metrics, plan, read, write
from cross_hardware_validation.benchmarks.serving.gates import evaluate
from cross_hardware_validation.benchmarks.serving.run import build_manifest


def trial(task, arm):
    rows = []
    for r in task["requests"]:
        n = r["n"]
        rows.append(
            dict(
                id=r["id"],
                tokens=[17] * n,
                logprobs=[{"17": -0.21}] * n,
                chunks=[1] * n,
                input_tokens=68,
                expected=n,
                arrivals_ms=list(range(n)),
                e2e_ms=n,
                error=None,
                finish="length",
            )
        )
    raw = dict(
        variant=arm,
        requests=rows,
        request_digest=digest(task),
        seconds=1,
        family=task["family"],
        concurrency=task["concurrency"],
        repetition=task["repetition"],
    )
    raw["metrics"] = metrics(raw)
    return raw


def diagnostic(root, arm, tag, c):
    task = plan("check", c, 0, c)
    if tag != "decode_c2":
        write(root / "diagnostics" / arm / (tag + ".json.gz"), trial(task, arm))
    step = dict(step=0, live=c, executed=c, phase="decode")
    active = c == 2 and arm == "phase"
    samples, rows = [], []
    for layer in range(16):
        frame = dict(**step, layer=layer)
        rows.append(
            dict(
                **frame,
                activated=active,
                eligible=c == 2,
                histogram=[64 - 8 * c, 8 * c],
            )
        )
        if layer in (0, 8, 15):
            ids = [list(range(i * 8, i * 8 + 8)) for i in range(c)]
            if active and layer == 0:
                ids[0].reverse()
            if active and layer == 8:
                ids[0][0], ids[1][0] = ids[1][0], ids[0][0]
            samples.append(dict(**frame, ids=ids))
    t = dict(
        tag=tag,
        steps=1,
        invocations=16,
        activated=16 * active,
        eligible=16 * (c == 2),
        fallback=16 * (not active),
        routes=samples,
    )
    write(root / "trace" / arm / (tag + ".json"), t)
    write(root / "trace" / arm / (tag + ".raw.json.gz"), dict(steps=[step], rows=rows))


def study(root):
    arms = ["stock", "phase"]
    manifest = build_manifest(arms, 8, 2, False, digest({}))
    status = [dict(capture_layers=list(range(16)))]
    write(root / "manifest.json", manifest)
    write(
        root / "session.json",
        dict(
            launched=[],
            status="complete",
            selection={},
            primary="phase",
        ),
    )
    for arm in arms:
        for c in (1, 2, 4, 8):
            diagnostic(root, arm, f"check_c{c}", c)
        diagnostic(root, arm, "decode_c2", 2)
        write(root / "deployments" / f"diag_{arm}.json", dict(status=status))
    diagnostic(root, "stock", "repeat_c2", 2)
    gates = {arm: evaluate(root, arm) for arm in arms}
    gates["tuned"] = dict(passed=False, reason="diagnostic child failed")
    write(root / "gates.json", gates)
    for i, (arm, reps) in enumerate(manifest["launches"]):
        name = f"timed_{i}_{arm}"
        write(
            root / "deployments" / (name + ".json"),
            dict(
                variant=arm,
                diagnostic=False,
                same_tokens_without_tracing=True,
                status=status,
            ),
        )
        for rep in reps:
            for cell, task in manifest["trials"][str(rep)].items():
                r = trial(task, arm)
                r.update(deployment=name, capture_status=status, checked_without_tracing=True)
                if arm == "phase" and cell == "decode_c2" and rep == 0:
                    r["requests"][0]["tokens"][10] = 22
                write(root / "raw" / f"{arm}_{cell}_{rep}.json.gz", r)


def test_replay_and_trial_coverage(tmp_path):
    study(tmp_path)
    result = audit(tmp_path)
    assert result["complete"] and result["trials"]["verified"] == 16
    assert result["gates"]["tuned"]["reproduced"] is None
    check = result["gates"]["phase"]["cases"]["check_c2"]
    assert check["exact_tokens"]
    samples = check["sampled_routes"]
    assert samples["comparable_rows"] == 6
    assert samples["exact"] == 3 and samples["order_only"] == 1 and samples["membership"] == 2
    divergence = result["divergence"]["phase"]["all"]
    assert divergence["requests"] == 64 and divergence["changed"] == 1
    assert divergence["earliest"]["step"] == 10


def test_preserve_inconsistent_or_partial_results(tmp_path):
    study(tmp_path)
    gates = read(tmp_path / "gates.json")
    gates["phase"]["passed"] = False
    write(tmp_path / "gates.json", gates)
    raw = tmp_path / "raw" / "stock_decode_c1_0.json.gz"
    trial_data = read(raw)
    trial_data["metrics"]["tok_s"] = 1
    write(raw, trial_data)
    (tmp_path / "raw" / "phase_decode_c1_1.json.gz").rename(tmp_path / "partial.json.gz")
    result = audit(tmp_path)
    assert not result["complete"] and not result["gates"]["phase"]["reproduced"]
    assert result["trials"]["invalid"] == {raw.name: "bad tok_s"}
    assert result["trials"]["missing"] == ["phase_decode_c1_1.json.gz"]
    assert read(raw) == trial_data and read(tmp_path / "gates.json") == gates


def test_raw_occupancy_and_unaligned_routes(tmp_path):
    study(tmp_path)
    path = tmp_path / "trace" / "phase" / "check_c2.raw.json.gz"
    data = read(path)
    data["rows"][0]["histogram"] = [64]
    write(path, data)
    result = audit(tmp_path)
    assert not result["complete"] and "wrong occupancy" in result["issues"][0]
    sample = read(tmp_path / "trace" / "phase" / "check_c2.json")["routes"]
    assert route_changes(sample, sample[:-1])["comparable_rows"] == 0


def test_repeat_controls_are_matched():
    result = summarize(
        [
            ("a", ([1], [2]), None),
            ("b", ([1], [2]), ([1], [1])),
            ("c", ([2], [2]), ([1], [2])),
        ]
    )
    assert result["changed"] == 2
    repeat = result["repeat_subset"]
    assert repeat["requests"] == 2 and repeat["paired_changed"] == 1
    assert repeat["stock_changed"] == repeat["tested_changed"] == 1
    assert repeat["paired_changed_with_stable_stock"] == 1
    assert summarize([("a", ([1], [2]), None)])["repeat_subset"]["stock_fraction"] is None
