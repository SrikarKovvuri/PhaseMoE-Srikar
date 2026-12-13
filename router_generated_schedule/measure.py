"""Matched graph capture, references, correctness and raw measurement utilities."""

import hashlib
import sys

import torch

from . import native
from .data import CAPTURE, HERE, ROOT, fingerprint, fp32_oracle
from .schedule_oracle import check_grouped, check_words

sys.path.insert(0, str(ROOT / "block_study"))
sys.path.insert(0, str(ROOT / "investigation"))
from common import errors  # noqa: E402
from method import paired, runfile  # noqa: E402

__all__ = ["paired", "runfile", "graph", "info", "reference", "validate"]


def graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def info(d, args):
    d.update(
        native=native.provenance(),
        capture_sha256=hashlib.sha256(CAPTURE.read_bytes()).hexdigest(),
        weight_revision="6d84c48581ece794365f2b8e9cfb043c68ade9c5",
        sources={
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(HERE.glob("*.py"))
        },
        graph_policy="Standalone, exactly live shape, no rounding by serving scheduler",
        stream=int(torch.cuda.current_stream().cuda_stream),
        rounds=args.rounds,
    )


def reference(x, weights):
    w1, w2, wr = weights
    logits = native.project(x, wr)
    p, ids = native.select(x, logits)
    stock = native.experts(x, w1, w2, p, ids, None, variant="untouched").clone()
    return logits, p, ids, fp32_oracle(x, w1, w2, p, ids), stock


def validate(arm, truth, g, out):
    gold, gp, gi, fp32, stock = truth
    logits, p, ids, assignment = arm.producer(prepare=True, diagnostic=True)
    if arm.free:
        logits = gold
    top = gold.float().sort(dim=-1, descending=True).values
    live = ids.detach().cpu().numpy()
    if arm.packed:
        check_words(live, assignment[0].cpu().numpy())
    elif assignment[0] is not None:
        check_grouped(live, *(a.cpu().numpy() for a in assignment), arm.bm)
    else:
        assert torch.equal(assignment[1].reshape_as(ids), ids)
        assert assignment[2].item() == ids.numel() * arm.bm
    wrong = torch.nonzero(gi != ids).cpu().tolist()
    r = dict(
        logits_bitwise=torch.equal(logits, gold),
        logits_close=torch.allclose(logits.float(), gold.float(), atol=0.02, rtol=0.03),
        logits_max_abs=float((logits.float() - gold.float()).abs().max()),
        rank8_9_min_gap=float((top[:, 7] - top[:, 8]).min()),
        slots_exact=not wrong,
        mismatch_locations=wrong,
        prob_close=torch.allclose(p, gp, rtol=2e-5, atol=2e-6),
        prob_bitwise=torch.equal(p, gp),
        prob_max_abs=float((p - gp).abs().max()),
        expert_ids=live.tolist(),
        route_sha256=fingerprint(ids),
        schedule="packed" if arm.packed else ("direct" if assignment[0] is None else "grouped"),
        schedule_capacity=[v.numel() if v is not None else 0 for v in assignment],
        padded_count=None if arm.packed else int(assignment[2].item()),
    )
    eager = arm.full()
    g.replay()
    r.update(
        ref_eager=errors(eager, fp32),
        ref_graph=errors(out, fp32),
        native_eager=errors(eager, stock),
        native_graph=errors(out, stock),
        output_bitwise=torch.equal(eager, stock),
        replay_bitwise=torch.equal(out, eager),
    )
    r["passed"] = (
        r["slots_exact"]
        and r["prob_close"]
        and r["logits_close"]
        and r["ref_eager"]["passed"]
        and r["ref_graph"]["passed"]
        and r["native_eager"]["passed"]
        and r["native_graph"]["passed"]
        and r["replay_bitwise"]
    )
    return r
