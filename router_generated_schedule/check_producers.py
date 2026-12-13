"""Exercise CPU oracles and replay GPU producers after changing routes and poisoning outputs."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .producers import produce, write_schedule
from .schedule_oracle import check_grouped, check_words, self_test


def buffers(t, bm):
    a = t * 8
    cap = min(a * bm, a + 64 * (bm - 1))

    def integer(shape):
        return torch.empty(shape, device="cuda", dtype=torch.int32)

    return (
        torch.empty((t, 64), device="cuda", dtype=torch.bfloat16),
        torch.empty((t, 8), device="cuda", dtype=torch.float32),
        integer((t, 8)),
        integer(cap),
        integer((cap + bm - 1) // bm),
        integer(1),
        integer(64),
    )


def route_report(native_logits, logits, native_prob, prob, native_ids, ids):
    ordered = torch.sort(native_logits.float(), dim=-1, descending=True).values
    wrong = ids != native_ids
    return {
        "logits_bitwise": torch.equal(native_logits, logits),
        "logits_max_abs": float((native_logits.float() - logits.float()).abs().max()),
        "slots_mismatched": int(wrong.sum()),
        "weights_bitwise": torch.equal(native_prob, prob),
        "min_rank_8_9_logit_gap": float((ordered[:, 7] - ordered[:, 8]).min()),
        "prob_max_abs": float((native_prob - prob).abs().max()),
        "weights_close": torch.allclose(native_prob, prob, atol=2e-6, rtol=2e-5),
        "mismatches": [
            {
                "token": int(t),
                "slot": int(s),
                "native_id": int(native_ids[t, s]),
                "candidate_id": int(ids[t, s]),
            }
            for t, s in torch.nonzero(wrong).cpu().tolist()
        ],
    }


def fixtures(t, rng):
    """Reuse each X/G pair for all variants and change the data behind each captured graph."""
    random = torch.randn(t, 2048, generator=rng), torch.randn(64, 2048, generator=rng) * 0.025
    x = torch.zeros(t, 2048)
    x[:, 0] = 1
    tied_gate = torch.zeros(64, 2048)
    edge_gate = torch.zeros_like(tied_gate)
    edge_gate[:7, 0] = torch.arange(8, 1, -1)
    # Nonadjacent expert indices exercise the ID tie break on opposite sides of a warp.
    edge_gate[8, 0] = edge_gate[42, 0] = 1
    adjacent_gate = edge_gate.clone()
    adjacent_gate[42, 0] = torch.nextafter(
        torch.tensor(1, dtype=torch.bfloat16), torch.tensor(2, dtype=torch.bfloat16)
    ).float()
    return {
        "random": random,
        "all_tied": (x, tied_gate),
        "rank8_tie": (x, edge_gate),
        "rank8_one_bf16_ulp": (x, adjacent_gate),
    }


def cpu(t):
    return t.detach().cpu().numpy()


@torch.inference_mode()
def run(native_select):
    self_test()
    rng = torch.Generator().manual_seed(5439)
    tests = []
    for t in (1, 2, 3, 4, 8):
        x = torch.randn(t, 2048, generator=rng).to("cuda", torch.bfloat16)
        gate = (torch.randn(64, 2048, generator=rng) * 0.025).to("cuda", torch.bfloat16)
        bm = 16
        logits, prob, ids, sort, own, n, words = buffers(t, bm)
        nprob, nids, scratch = torch.empty_like(prob), torch.empty_like(ids), torch.empty_like(ids)
        inputs = fixtures(t, rng)
        for variant in ("B", "C", "D", "P0", "P1") if t == 8 else ("B", "C", "D"):
            for parallel in (False,) if variant == "B" else (False, True):

                def launch():
                    produce(
                        variant,
                        x,
                        gate,
                        logits,
                        prob,
                        ids,
                        sort,
                        own,
                        n,
                        words,
                        bm=bm,
                        parallel=parallel,
                        diagnostic=True,
                    )

                launch()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    launch()
                for pattern, (source_x, source_gate) in inputs.items():
                    x.copy_(source_x)
                    gate.copy_(source_gate)
                    expected = F.linear(x, gate)
                    native_select(expected, nprob, nids, scratch)
                    for v in (ids, sort, own, n, words):
                        v.fill_(-77)
                    prob.fill_(float("nan"))
                    if variant == "B":
                        logits.copy_(expected)
                    else:
                        logits.fill_(float("nan"))
                    g.replay()
                    metrics = route_report(expected, logits, nprob, prob, nids, ids)
                    if variant in ("B", "D"):
                        check_grouped(cpu(ids), cpu(sort), cpu(own), cpu(n), bm)
                    if variant in ("P0", "P1"):
                        check_words(cpu(ids), cpu(words))
                    tests.append(
                        dict(t=t, variant=variant, parallel=parallel, pattern=pattern, **metrics)
                    )
        if t == 8:
            for row in (
                torch.arange(64).reshape(8, 8),
                torch.arange(8).repeat(8, 1),
                torch.cat(
                    (torch.zeros(8, 1, dtype=torch.int64), 1 + torch.arange(56).view(8, 7)), 1
                ),
                torch.rand(8, 64, generator=rng).topk(8).indices,
            ):
                ids.copy_(row)
                for v in (sort, own, n, words):
                    v.fill_(-77)
                write_schedule(ids, sort, own, n, bm=bm)
                write_schedule(ids, words=words, bm=bm)
                check_grouped(cpu(ids), cpu(sort), cpu(own), cpu(n), bm)
                check_words(cpu(ids), cpu(words))
    return tests


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    from vllm import _custom_ops as ops

    def select(logits, prob, ids, scratch):
        ops.topk_softmax(prob, ids, scratch, logits, False)

    rows = run(select)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    failed = [r for r in rows if r["slots_mismatched"] or not r["weights_close"]]
    print(f"{len(rows)} checks; {len(failed)} exact-route or weight failures")
    if failed:
        print(failed[:2])
        raise SystemExit(1)
