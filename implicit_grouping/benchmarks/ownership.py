"""Untimed instrumentation of the actual row-address prefix, for both expert GEMMs."""

import argparse
import hashlib
import json
import random
import re
from contextlib import ExitStack
from pathlib import Path

import torch

from vllm_main_integration.benchmarks.overlap import realizer
from vllm_main_integration.benchmarks.variants import EXPERTS, OPS, replace

from .arms import Experiment, catalog, owner, routes, synthetic_model, target_x

# Only the owner reader ignores the direct descriptor's padded count. Substitute
# an independent zeroed count + owner table for that pointer in this probe only.
# Every (column tile, original slot) must be claimed exactly once.
COUNT_ROWS = """    column_slot = pid_n * num_valid_tokens + offs_token
    owner_plane = tl.cdiv(N, BLOCK_SIZE_N) * num_valid_tokens
    tl.atomic_add(num_tokens_post_padded_ptr + column_slot, 1, mask=token_mask)
    tl.store(num_tokens_post_padded_ptr + owner_plane + column_slot, pid_m, mask=token_mask)
"""


def cases(e, t):
    for name in routes.families(e, t):
        yield name, routes.routes(e, t, name, 7342)
    rng = random.Random(7343)
    for n in range(1, t + 1):
        expert = rng.randrange(e)
        others = [i for i in range(e) if i != expert]
        ids = []
        for j in range(t):
            row = [expert] + rng.sample(others, 7) if j < n else rng.sample(others, 8)
            rng.shuffle(row)
            ids.append(row)
        rng.shuffle(ids)
        yield f"occupancy_{n}", ids


def instrumented(model, cfg, ids, basis, probe):
    e, t = len(basis), len(ids)
    x = target_x(ids, basis)
    arm = Experiment(model, x, "owner", cfg)
    counts = []
    cols = 2048 // cfg["BLOCK_SIZE_N"]
    n = t * 8
    slots = sum(ids, [])
    expected = torch.tensor([slots.index(i) for i in slots], device="cuda", dtype=torch.int32)

    def invoke(*args, **kw):
        count = torch.zeros((2, cols, n), device="cuda", dtype=torch.int32)
        count[1].fill_(-1)
        counts.append(count)
        args[2].fill_(float("nan"))
        probe(*args[:8], count, *args[9:], **kw)

    if arm.native_route()[2].tolist() != ids:
        raise RuntimeError("BF16 route realization failed")
    with arm.active(), ExitStack() as stack:
        replace(stack, EXPERTS, "invoke_fused_moe_triton_kernel", invoke)
        result = arm.forward().clone()
    if not arm.use_owner or len(counts) != 2:
        raise AssertionError("Expected owner addressing at both projections")
    grouped = Experiment(model, x, "grouped", cfg)
    with grouped.active():
        equal = torch.equal(result, grouped.forward())
    exact = [bool((c[0] == 1).all() and (c[1] == expected).all()) for c in counts]
    if not equal or not all(exact):
        raise AssertionError((e, ids, exact, equal))
    return dict(
        ids=ids,
        owners=expected.tolist(),
        claims_per_projection=n * cols,
        fc1_exact=exact[0],
        fc2_exact=exact[1],
        output_bitwise=equal,
    )


def fallback(model, e):
    cfg = catalog(e, 2)[0]
    sample = torch.zeros(2, 8, device="cuda", dtype=torch.int32)
    examples = {
        "unknown_producer": dict(native_unique=False),
        "host_weights": dict(weights_host_resident=True),
        "map": dict(expert_map=sample),
        "too_short": dict(cfg=dict(cfg, BLOCK_SIZE_M=1)),
        "invalid_ids_mode": dict(ignore_invalid_experts=True),
        "different_k": dict(ids=sample[:, :4].contiguous()),
        "noncontiguous": dict(ids=sample[:, ::2].repeat(1, 2).T.contiguous().T),
        "different_dtype": dict(ids=sample.long()),
        "unsupported_e": dict(experts=96),
    }
    for name, changes in examples.items():
        values = dict(ids=sample, cfg=cfg, experts=e, expert_map=None, native_unique=True)
        values.update(changes)
        if owner.supported(**values):
            raise AssertionError(name)
    for t in (1, 3, 16):
        with model.context(t):
            x = torch.randn(t, 2048, device="cuda", dtype=torch.bfloat16)
            experiment = Experiment(model, x, "owner", catalog(e, t)[0])
            native = experiment.forward().clone()
            with experiment.active():
                if not torch.equal(native, experiment.forward()) or experiment.use_owner:
                    raise AssertionError(f"Unexpected owner at T={t}")
    return dict(rejected=list(examples), native_bitwise_tokens=[1, 3, 16])


def audit_warps(reader, t):
    """Inspect this reader's compiled FC1/FC2 instances, including the timed tile."""
    records = []
    for binary in reader.__globals__["fused_moe_kernel"].device_caches[0][0].values():
        ptx = binary.asm["ptx"]
        lines = [s.strip() for s in ptx.splitlines() if not s.lstrip().startswith(".loc")]
        match = next(i for i, line in enumerate(lines) if "match.any.sync.b32" in line)
        prior = [s for s in lines[:match] if re.search(r"^(?:@!?%\w+\s+)?(?:bra|ret|exit)\b", s)]
        if prior or not lines[match].startswith("match.any.sync.b32"):
            raise AssertionError(("Divergence before warp match", prior))
        if not lines[match + 1].startswith("shfl.sync.idx"):
            raise AssertionError("Unexpected broadcast")
        if not all("0xffffffff" in s for s in lines[match : match + 2]):
            raise AssertionError("Unexpected lane mask")
        records.append(
            dict(
                t=t,
                sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                registers=binary.n_regs,
                shared_bytes=binary.metadata.shared,
                prior_branches=prior,
                instructions=lines[match - 8 : match + 6],
            )
        )
    if len(records) < 2:
        raise AssertionError("Expected both FC1 and FC2")
    return records


@torch.inference_mode()
def main(a):
    model = synthetic_model(a.e)
    basis = realizer(model.weights[2])
    results = dict(fallback=fallback(model, a.e), checks=[])
    for t in a.tokens:
        reader = owner.reader(t, a.warp)
        probe = owner.build_owner(op=OPS, row_addressing=reader.row_addressing + COUNT_ROWS)
        with model.context(t):
            for cfg in (catalog(a.e, t)[0], catalog(a.e, t)[-1]):
                for name, ids in cases(a.e, t):
                    row = instrumented(model, cfg, ids, basis, probe)
                    results["checks"].append(dict(t=t, config=cfg, name=name, **row))
        if a.warp:
            results.setdefault("ptx", []).extend(audit_warps(probe, t))
        print("Verified all ownership claims", a.e, t, flush=True)
    with a.out.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e", required=True, type=int)
    p.add_argument("--tokens", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--warp", action="store_true")
    main(p.parse_args())
