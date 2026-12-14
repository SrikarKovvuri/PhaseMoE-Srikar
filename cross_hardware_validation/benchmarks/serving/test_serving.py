"""CPU-only contracts for request timing, numerical gates and paired reducers."""

import asyncio
import copy
import csv
from types import SimpleNamespace

import pytest

from cross_hardware_validation.benchmarks.serving.client import batch
from cross_hardware_validation.benchmarks.serving.common import (
    METRICS,
    digest,
    metrics,
    plan,
    read,
    schedule,
    write,
)
from cross_hardware_validation.benchmarks.serving.gates import compare, routes
from cross_hardware_validation.benchmarks.serving.reduce import comparisons, reduce
from cross_hardware_validation.benchmarks.serving.run import Study, build_manifest
from cross_hardware_validation.workloads.serving import SHORT, long_prompt


def test_workloads():
    assert len(set(SHORT)) == 24
    assert len({long_prompt(i) for i in range(16)}) == 16
    m = build_manifest(["stock", "phase"], 16, 3, True, "hash")
    for rep in m["trials"].values():
        assert len(rep) == 10
        for c in (1, 2, 4, 8):
            rows = rep[f"decode_c{c}"]["requests"]
            assert len(set(r["text"] for r in rows)) == len(rows) == 16
            assert all(r["n"] == 256 for r in rows)
        trace = rep["mixed_c2"]["requests"]
        times = [r["at"] for r in trace]
        assert sorted(set(times)) == times
        assert len(set(r["n"] for r in trace)) > 1


def test_alternation():
    assert schedule(["s", "t", "p"], 3) == [
        ("s", [0]),
        ("t", [0]),
        ("p", [0, 1]),
        ("t", [1]),
        ("s", [1, 2]),
        ("t", [2]),
        ("p", [2]),
    ]


def test_tpot_is_not_itl():
    r = dict(
        tokens=[1, 2, 3, 4], chunks=[2, 1, 1], expected=4, arrivals_ms=[5, 5, 7, 17], e2e_ms=20
    )
    m = metrics(dict(seconds=0.02, requests=[r]))
    assert m["tpot_p50_ms"] == 4
    assert m["itl_p50_ms"] == 2
    assert m["coalesced"] == 1
    assert m["ttft_p50_ms"] == 5
    assert m["e2e_p50_ms"] == 20
    assert m["tok_s"] == 200
    r["expected"] = 5
    with pytest.raises(ValueError):
        metrics(dict(seconds=0.02, requests=[r]))


class FakeEngine:
    def __init__(self):
        self.running = 0
        self.peak = 0
        self.paused = False

    @staticmethod
    def packet(n):
        scores = [{i: SimpleNamespace(logprob=-0.04)} for i in range(n)]
        return SimpleNamespace(
            prompt_token_ids=[1, 2, 3],
            finished=True,
            outputs=[
                SimpleNamespace(token_ids=list(range(n)), finish_reason="length", logprobs=scores)
            ],
        )

    async def generate(self, text, n, rid):
        self.running += 1
        self.peak = max(self.running, self.peak)
        await asyncio.sleep(0)
        self.running -= 1
        yield self.packet(n)

    async def pause_generation(self, mode, clear_cache):
        assert mode == "keep" and not clear_cache
        self.paused = True

    async def add_request(self, rid, text, n):
        assert self.paused
        q = asyncio.Queue()
        q.put_nowait(self.packet(n))
        return q

    async def resume_generation(self):
        self.paused = False


def test_client_and_gate():
    llm = FakeEngine()
    inputs = plan("check", 2, 0, 2)
    a = asyncio.run(batch(llm, inputs, "a", lambda n, check: n, check=True))
    assert not llm.paused and not a["metrics"]["failures"]
    assert compare(a, a)["exact_tokens"]
    b = copy.deepcopy(a)
    b["requests"][0]["tokens"][5] = 17
    assert compare(a, b)["first_differences"][0]["step"] == 5
    trace = dict(routes=[dict(step=0, ids=[[2, 3]])])
    assert routes(trace, trace)["mismatches"] == 0
    assert routes(trace, dict(routes=[]))["comparable"] == 0
    t = asyncio.run(batch(llm, plan("decode", 2, 0, 8), "b", lambda n, check: n))
    assert llm.peak == 2
    assert t["metrics"]["tokens"] == 8 * 256


def test_speedup_direction():
    a = dict.fromkeys(METRICS, 2.0)
    b = dict.fromkeys(METRICS, 1.0)
    compared = comparisons([(a, b)] * 3)
    assert compared["tok_s"] == 0.5 and compared["ttft_p95_ms"] == 2
    assert compared["itl_p50_ms_lo"] == compared["itl_p50_ms_hi"] == 2
    b["itl_p50_ms"] = 0
    assert comparisons([(a, b)])["itl_p50_ms"] is None


def test_complete_reduction(tmp_path):
    root = tmp_path / "serving"
    m = build_manifest(["stock", "phase"], 8, 1, False, "hash")
    write(root / "manifest.json", m)
    for arm in m["arms"]:
        task = m["trials"]["0"]["decode_c2"]
        rows = [
            dict(
                id=spec["id"],
                error=None,
                expected=256,
                tokens=list(range(256)),
                input_tokens=69,
                e2e_ms=260,
                arrivals_ms=list(range(1, 257)),
                chunks=[1] * 256,
            )
            for spec in task["requests"]
        ]
        trial = dict(
            request_digest=digest(task),
            variant=arm,
            family="decode",
            concurrency=2,
            repetition=0,
            requests=rows,
            seconds=1.0,
            deployment=arm,
        )
        trial.update(metrics=metrics(trial))
        write(root / "raw" / (arm + ".json.gz"), trial)
        write(
            root / "deployments" / (arm + ".json"),
            dict(status=[dict(capture_layers=list(range(16)))], same_tokens_without_tracing=True),
        )
    reduce(root)
    with (root / "ratios.csv").open() as f:
        assert float(next(csv.DictReader(f))["tok_s"]) == 1
    m["trials"]["0"]["decode_c2"]["requests"][0]["n"] = 255
    write(root / "manifest.json", m)
    with pytest.raises(AssertionError):
        reduce(root)


def test_numerical_fallback_and_resume(tmp_path, monkeypatch):
    selection = dict(
        candidate="E",
        supported=True,
        configs={"B": {}},
        stock={"n": 128},
        tile={"n": 64},
        shipped={"n": 32},
    )
    args = SimpleNamespace(
        out=tmp_path / "serving", selection=tmp_path / "selection.json", seconds=300
    )
    write(args.selection, selection)
    study = Study(args)

    def fake_diagnostic(arm):
        study.gates[arm] = dict(passed=arm in ("stock", "minimal"))
        return study.gates[arm]["passed"]

    monkeypatch.setattr(study, "diagnostic", fake_diagnostic)
    monkeypatch.setattr(study, "estimate", lambda *args: 100)
    before = study.prepare()
    study.save()
    assert before["arms"] == ["stock", "minimal"]
    assert read(args.out / "minimal_selection.json")["stock"] == selection["shipped"]
    assert study.session["minimal_geometry"] == "shipped"
    new = Study(args)
    after = new.prepare()
    assert digest(before) == digest(after)
    assert new.session["primary"] == "minimal"
    write(args.selection, dict(selection, candidate="D"))
    with pytest.raises(ValueError):
        Study(args)
