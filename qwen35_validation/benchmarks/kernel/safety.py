"""Untimed seeded overlap and padding probes on the native routed interface."""

import torch

from vllm_main_integration.benchmarks.timing import Timed

from .patch import supports


@torch.inference_mode()
def probe(bank, x, configs):
    rows = []
    for t in (4, 5, 6, 7, 8):
        inp = x[:t].cuda().contiguous()
        ids = torch.arange(t * 8, device="cuda", dtype=torch.int32).view(t, 8)
        p = torch.full((t, 8), 1 / 8, device="cuda", dtype=torch.float32)
        # Same IDs across tokens are collisions, never duplicates within a token.
        changes = [
            ("shared", ids % 8),
            ("disjoint", ids.clone()),
            ("partial", ids.clone()),
            ("empty", ids.clone()),
        ]
        changes[2][1][1::2] = -1
        changes[3][1].fill_(-1)
        for arm, tile in configs.items():
            if not supports(arm, t):
                continue
            record = {}
            with bank.using((arm, tile), t, record, padded=True) as model:
                job = Timed(lambda: model.execute(inp, ids, p))
            for label, change in changes:
                ids.copy_(change)
                with bank.using(("B", tile), t) as model:
                    direct = model.execute(inp, ids, p).clone()
                job.graph.replay()
                exact = torch.equal(job.output, direct)
                zeros = bool((job.output[ids[:, 0] < 0] == 0).all())
                rows.append(
                    dict(
                        t=t,
                        arm=arm,
                        case=label,
                        exact=exact,
                        inactive_zero=zeros,
                        activated=record.get("active"),
                        passed=exact and zeros and record["active"],
                    )
                )
    return rows
