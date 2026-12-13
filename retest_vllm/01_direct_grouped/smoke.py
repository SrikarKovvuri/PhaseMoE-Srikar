"""Compile both row-address patches and verify every frozen-rule branch on real-shaped input."""

from types import SimpleNamespace

import torch

from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.measure import errors

from .adaptive import schedule
from .owner import build_owner
from .run import expert


@torch.inference_mode()
def main():
    torch.manual_seed(16781)
    x = torch.randn(2, 2048, device="cuda", dtype=torch.bfloat16)
    w = [
        torch.randn(64, 2048, k, device="cuda", dtype=torch.bfloat16).mul_(k**-0.5)
        for k in (2048, 1024)
    ]
    p = torch.randn(2, 64, device="cuda").softmax(-1).topk(8).values.contiguous()
    cfg = native.get_config(2)
    reader = SimpleNamespace(owner=build_owner(), adaptive=build_owner(True), rule_mask=0b101010101)
    from router_generated_schedule.schedule_oracle import check_grouped

    for rec in records(0):
        if rec["family"] != "overlap":
            continue
        ids = torch.tensor(rec["ids"], device="cuda", dtype=torch.int32)
        stock = expert(x, w, p, ids, cfg, "stock", reader)
        for mode in ("direct", "group", "owner", "rule", "rule_group", "rule_direct"):
            y = expert(x, w, p, ids, cfg, mode, reader)
            assert errors(y, stock)["passed"], (mode, rec["level"])
        group = schedule(ids, cfg, 511)
        check_grouped(ids.cpu().numpy(), *(b.cpu().numpy() for b in group), cfg["BLOCK_SIZE_M"])
    print("Every overlap and adaptive addressing branch passed.")


if __name__ == "__main__":
    main()
