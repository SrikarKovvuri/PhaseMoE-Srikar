"""No cloud, model loading or CUDA needed for the observation contracts."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from .analyze import DRAW, Audit, inspect_case, subset_from_ids, uniform
from .bridge import KEY, configure, remaining
from .capture import read, rebuild, verify


def test_selection(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY, "")
    selected = dict(candidate="D", configs={"D": dict(BLOCK_SIZE_M=16)}, eligible_sizes=[4, 6, 8])
    configure("D", selected, tmp_path)
    assert json.loads(os.environ[KEY])["eligible_sizes"] == [4, 6, 8]
    configure("B", {}, tmp_path)
    assert json.loads(os.environ[KEY])["tile"] is None
    with pytest.raises(ValueError):
        configure("D", selected, tmp_path, True, states=tmp_path)
    with pytest.raises(ValueError):
        configure("D", dict(selected, eligible_sizes=[16]), tmp_path)
    monkeypatch.setenv("PHASE_DEADLINE", "1")
    with pytest.raises(TimeoutError):
        remaining()


def fake_batch(torch, d):
    return SimpleNamespace(
        num_reqs=8,
        num_tokens=8,
        num_tokens_after_padding=8,
        has_prefill=False,
        num_draft_tokens=0,
        query_start_loc_np=np.arange(9),
        is_prefilling_np=np.zeros(8, bool),
        req_ids=[str(7 - i) for i in range(8)],
        num_computed_tokens_np=np.arange(8, 16) + d - 1,
        prefill_len_np=np.arange(8, 16),
        is_padding=torch.zeros(8, dtype=torch.bool),
        positions=torch.arange(8, 16) + d - 1,
        input_ids=torch.arange(8) + 100 * d,
    )


def test_uniform_subsets_include_disjoint_and_shared():
    for groups in [1, 2, 4, 8]:
        ids = np.arange(groups * 8).reshape(groups, 8)[np.arange(8) % groups]
        hist = np.bincount(np.bincount(ids.ravel(), minlength=256), minlength=9)
        np.testing.assert_allclose(subset_from_ids(ids), hist @ DRAW)
    assert uniform(1) == 0 and abs(uniform(8) - 0.1028) < 1e-4


def test_trace_inputs(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from .trace import SchedulerTrace, Trace, identify

    monkeypatch.delenv("PHASE_DEADLINE", raising=False)
    out = tmp_path / "reports"
    out.mkdir()
    states = tmp_path / "private"
    runtime = SimpleNamespace(
        setup=dict(output=str(out), eligible_sizes=[8], states=str(states)),
        routes={"0": {"renormalize": True}},
        device="cpu",
        status=lambda: dict(arm="A"),
    )
    req = {str(7 - i): dict(id=f"e{i}", category="a", length=i + 8) for i in range(8)}
    outputs = {f"e{i}": [d * 100 + i for d in range(1, 130)] for i in range(8)}
    trace = Trace(runtime, 8)
    probe = SchedulerTrace(runtime, "replay")
    graph = SimpleNamespace(cg_mode="NONE")
    batch = fake_batch(torch, 1)
    assert identify(batch) == 1
    batch.req_ids[0] = batch.req_ids[1]
    assert identify(batch) is None
    batch = fake_batch(torch, 16)
    batch.num_tokens = 7
    assert identify(batch) is None
    trace.mark("dev_g0", dict(split="dev", group=0, mapping=req))
    weights = torch.ones((8, 8), dtype=torch.float32) / 8
    ids = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    x = torch.zeros((8, 2048), dtype=torch.bfloat16)
    for d in range(1, 129):
        batch = fake_batch(torch, d)
        trace.begin_step(False, batch)
        probe.end_step(False, batch, graph)
        for layer in range(40):
            trace.begin_block(layer, x, "auto")
            trace.record_routes(layer, weights, ids)
            trace.end_block(layer, x)
        trace.end_step(False, batch, graph)
    report = read(trace.mark(None))
    raw = read(out / "dev_g0.raw.json.gz")
    verify(list(req.values()), outputs, report, raw)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(dev=[dict(r, n=r["length"], sha256=str(i)) for i, r in enumerate(req.values())])
        )
    )
    audit = Audit(out, manifest)
    audit.group(
        "dev", 0, report, raw, dict(signatures=[str(k) for k in range(8)], token_ids=outputs)
    )
    assert audit.validations == 160
    corrupt = dict(report["cases"][0], ids=[[1] * 8] * 8)
    with pytest.raises(ValueError, match="Duplicate route"):
        inspect_case(corrupt, raw["rows"][0], raw["steps"][0])
    assert len(report["cases"]) == 160 and report["cases"][0]["active"] == 64
    assert raw["steps"][5]["request_ids"] == list(outputs)
    assert read(probe.write())["eligible"] == 40 * 128
    (out / "dev_g0.accepted.json").write_text(json.dumps(dict(tag="dev_g0", split="dev")))
    assert rebuild(out, states) == 160
    assert (states / "index.jsonl").read_text() == (out / "cases.jsonl").read_text()
    payload = torch.load(
        states / report["cases"][-1]["file"], map_location="cpu", weights_only=True
    )
    assert torch.equal(payload["weights"], weights)
    outputs["e1"][15] += 1
    with pytest.raises(RuntimeError, match="prefix"):
        verify(list(req.values()), outputs, report, raw)
