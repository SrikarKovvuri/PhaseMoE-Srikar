"""Replay the historical disqualification with the original changed-input fingerprint."""

import gzip
import json

import torch

from router_generated_schedule.data import fingerprint, load_x

from .run import HERE, route_check
from .variants import Arm, custom_routes


def replay(model):
    source = HERE.parent / "router_generated_schedule/raw/confirm.json.gz"
    with gzip.open(source, "rt") as f:
        case = next(
            row
            for row in json.load(f)["rows"]
            if (row["t"], row["group"], row["kind"]) == (1, 4, "prefill")
        )
    x = load_x("prefill", 1, 4, alternate=True)
    digest = fingerprint(x)
    assert digest == case["x_sha256"][1]
    result = {}
    with model.context(1):
        for name in ("matched/C", "matched/C_parallel", "tuned/C"):
            record = case["arms"][name]
            tag = name.split("/")[1]
            cfg = record["cfg"]
            hist = record["states"][1]
            arm = Arm(model, x, tag, cfg)
            native = arm.native_route()
            check = route_check(arm, native)
            logits, prob, ids, _ = custom_routes(x, arm.gate.weight, cfg, tag, diagnostic=True)
            result[name] = dict(
                x_sha256=digest,
                native_ids=native[2].tolist(),
                candidate_ids=ids.tolist(),
                native_p=native[1].tolist(),
                candidate_p=prob.tolist(),
                probability_deltas=(prob - native[1]).tolist(),
                max_logit_delta=float((native[0].float() - logits.float()).abs().max()),
                native_logits=native[0].float().tolist(),
                candidate_logits=logits.float().tolist(),
                historical={
                    k: hist[k]
                    for k in (
                        "expert_ids",
                        "prob_max_abs",
                        "logits_max_abs",
                        "rank8_9_min_gap",
                        "slots_exact",
                        "prob_close",
                    )
                },
                historical_slots_exact=torch.equal(ids.cpu(), torch.tensor(hist["expert_ids"])),
                current_check=check,
                rollout_eligible=False,
            )
    return result
