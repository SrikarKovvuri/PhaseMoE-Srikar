"""Test separate/fused output parity and singleton classification, including empty paths."""

import torch

from retest_vllm import common
from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.measure import errors, graph

from .run import MODES, verify_flags
from .tail import Stage, intercept


@torch.inference_mode()
def main():
    torch.manual_seed(114)
    x = torch.randn((8, 2048), device="cuda", dtype=torch.bfloat16)
    w = [
        torch.randn(64, 2048, k, device="cuda", dtype=torch.bfloat16).mul_(k**-0.5)
        for k in (2048, 1024)
    ]
    p = torch.randn((8, 64), device="cuda").softmax(-1).topk(8).values.contiguous()
    cfg = common.freeze("frozen")["8"]["native"]
    ids = torch.arange(64, device="cuda", dtype=torch.int32).view(8, 8)
    st = Stage(x, w, p, ids, cfg)

    def block(m):
        with intercept(ids, w[1], p, m, 16):
            return native.experts(x, *w, p, ids, cfg)

    graphs = {m: graph(lambda m=m: block(m)) for m in MODES}
    for rec in records(0):
        if rec["case"] not in ("all_shared", "four_buckets", "disjoint"):
            continue
        ids.copy_(torch.tensor(rec["ids"], dtype=torch.int32, device="cuda"))
        st.refresh()
        verify_flags(ids, st.assignment)
        ref = st.reference()
        for m, (g, y) in graphs.items():
            y.fill_(float("nan"))
            g.replay()
            assert errors(y, ref)["passed"], (m, rec["case"], errors(y, ref))
            assert torch.equal(st.run(m, 16), y)
        assert torch.equal(graphs["fused"][1], graphs["separate"][1])
    print("All-shared, four-bucket and disjoint T8 classifications and results passed.")


if __name__ == "__main__":
    main()
