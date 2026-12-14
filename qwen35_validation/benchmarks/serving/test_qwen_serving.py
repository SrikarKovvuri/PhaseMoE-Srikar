"""CPU-only tests for the frozen manifest, stream privacy and rejection paths."""

import asyncio
import csv
from types import SimpleNamespace

import pytest

from cross_hardware_validation.benchmarks.serving.common import digest, read, write
from qwen35_validation.benchmarks.serving import client, worker
from qwen35_validation.benchmarks.serving.plan import deployments, freeze, plans, rank_screen
from qwen35_validation.benchmarks.serving.reduce import coverage, reduce
from qwen35_validation.workloads.prepare import SPLITS, load_inputs, manifest


def data():
    result = dict(metadata={})
    for key, (tag, n) in dict(SPLITS, check=("CHK", 8), prefill=("LOG", 16)).items():
        result[key] = []
        for i in range(n):
            tokens = [i] * (650 if key == "prefill" else 73)
            result[key].append(
                dict(id=f"{tag}{i:02}", n=len(tokens), tokens=tokens, token_hash=digest(tokens))
            )
    return result


def test_manifests_and_arms(tmp_path):
    cache = data()
    file = tmp_path / "inputs.json"
    write(file, cache)
    assert load_inputs(file) == cache
    assert "tokens" not in str(manifest(cache))
    screen = plans(cache, "screen")["0"]
    assert len(screen) == 24
    staggered = screen["staggered_c16"]["requests"]
    assert sum(r["at"] > 0 for r in staggered) == 15
    assert len({r["n"] for r in screen["mixed_c8"]["requests"]}) == 4
    assert all(r["input"] > 600 for r in screen["prefill_c4"]["requests"])
    confirm = plans(cache, "confirm")
    assert len(confirm) == 5
    for cells in confirm.values():
        assert sorted(cells) == ["decode_c4", "decode_c6", "decode_c8"]
        requests = cells["decode_c8"]["requests"]
        assert len({r["id"] for r in requests}) == 32
        assert all(r["n"] == 128 and r["id"].startswith("HLD") for r in requests)
    assert all(
        r["id"].startswith("NEW") for r in plans(cache, "replicate")["0"]["decode_c8"]["requests"]
    )
    jobs = deployments("confirm", ["A", "C", "E"])
    replica = deployments("replicate", ["A", "B", "D", "E"])
    assert [r["arm"] for r in replica] == list("ABDE")
    assert all(r["reps"] == list(range(5)) for r in replica)
    assert plans(cache, "recheck") == plans(cache, "replicate")
    assert [r["arm"] for r in deployments("recheck", list("ABED"))] == list("ABED")
    assert [j["arm"] for j in jobs] == list("ACECA")
    for arm in "ACE":
        assert [r for j in jobs if j["arm"] == arm for r in j["reps"]] == list(range(5))


class Fake:
    def __init__(self, token):
        self.token = token
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(vocab_size=248320)),
            compilation_config=SimpleNamespace(cudagraph_mode="FULL", cudagraph_capture_sizes=[8]),
            scheduler_config="mock",
            cache_config="mock",
        )

    async def pause_generation(self, mode, clear_cache):
        pass

    async def resume_generation(self):
        pass

    def packet(self, prompt, n):
        t = self.token
        scores = {t: SimpleNamespace(logprob=-0.1)}
        return SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            finished=True,
            outputs=[
                SimpleNamespace(token_ids=[t] * n, logprobs=[scores] * n, finish_reason="length")
            ],
        )

    async def add_request(self, rid, prompt, n):
        q = asyncio.Queue()
        q.put_nowait(self.packet(prompt, n))
        return q

    async def generate(self, prompt, n, rid):
        for i in range(n):
            yield self.packet(prompt, 1)

    async def collective_rpc(self, tag):
        assert tag == "phasemoe_status"
        return [dict(capture_layers=list(range(40)))]

    def shutdown(self, timeout):
        pass


def test_stream_and_teacher_gate(tmp_path, monkeypatch):
    original = client.stream

    async def mock(*args, **kwargs):
        return await original(*args, **kwargs, make_params=lambda n, check: n)

    monkeypatch.setattr(worker, "stream", mock)
    checks = data()["check"]
    root = tmp_path / "screen"
    status = dict(capture_layers=list(range(40)))

    def submit(arm, token):
        job = dict(arm=arm if arm != "noise" else "A", variant=arm, name=f"test_{arm}")
        return asyncio.run(worker.gate(Fake(token), root, job, checks, status))

    assert submit("A", 52000)["auto_exact"]
    b = submit("B", 52001)
    assert b["admitted"] and not b["auto_exact"]
    c = submit("C", 52001)
    assert c["triton"]["exact_tokens"] and not c["auto_exact"]
    assert not submit("D", 52002)["admitted"]
    assert submit("noise", 52000)["admitted"]
    trial = read(root / "teacher" / "C_at0_prev0.stock.json.gz")
    assert not trial["comparison"]["exact_tokens"]
    assert trial["comparison"]["tokens"] == 8
    ref = read(root / "gates" / "test_A.json.gz")
    task, bank = client.numerical(checks, 1, ref, prefix=16)
    assert task["requests"][0]["input"] == 89
    assert bank["CHK00"]["tokens"][-16:] == [52000] * 16


def test_scheduler_is_not_operator_evidence(tmp_path):
    for kind in ("schedule", "operator"):
        path = tmp_path / kind / "C"
        full = kind == "operator"
        step = dict(live=8, executed=8, phase="decode")
        rows = (
            [dict(**step, activated=True, eligible=True, active=52, shared=12)] * 40 if full else []
        )
        write(path / "decode_c8.raw.json.gz", dict(steps=[step], rows=rows))
        write(
            path / "decode_c8.json",
            dict(
                shapes={"8": 40},
                live_shapes={"8": 40},
                mode=kind,
                invocations=40,
                eligible=40,
                activated=40 if full else None,
                fallback=0 if full else None,
            ),
        )
    schedule, operator = coverage(tmp_path)
    assert schedule["activated"] is None and schedule["t8_decode"] is None
    assert operator["activated"] == 40 and operator["t8_reduction"] == 12 / 64


def test_reduce_and_guarded_resume(tmp_path, monkeypatch):
    cache = data()
    inputs = tmp_path / "private"
    write(inputs, cache)
    root = tmp_path / "screen"
    args = SimpleNamespace(
        inputs=inputs,
        folder=root,
        model=None,
        capacity=16,
        length=2048,
        memory=0.945,
        batch_tokens=2048,
        capture_sizes=[8],
    )
    m = freeze(root, "screen", cache, args, {}, ["A", "C"])
    # Limit this CPU fixture to the three selection cells.
    m["trials"]["0"] = {
        k: v for k, v in m["trials"]["0"].items() if k in ("decode_c4", "decode_c6", "decode_c8")
    }
    write(root / "manifest.json", m)

    async def mock(*args, **kwargs):
        return await client.stream(*args, **kwargs, make_params=lambda n, check: n)

    monkeypatch.setattr(worker, "stream", mock)
    monkeypatch.setattr(worker, "start_engine", lambda *args, **kwargs: (Fake(62001), {}))
    monkeypatch.setattr(worker, "memory", lambda: dict(used_mib=1200))
    for job in m["deployments"]:
        args.name = "worker_" + job["variant"]
        write(
            root / "jobs" / (args.name + ".json"),
            dict(job, name=args.name, probe=False, diagnostic=False),
        )
        asyncio.run(worker.run(args))
    assert rank_screen(root)["primary"] == "C"
    reduce(root)
    assert read(root / "audit.json")["verified"] == 9
    assert "tokens" not in read(root / "raw" / "A_decode_c8_0.json.gz")["requests"][0]
    with (root / "ratios.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 6
    args.memory = 0.98
    with pytest.raises(ValueError):
        freeze(root, "screen", cache, args, {}, ["A", "C"])
