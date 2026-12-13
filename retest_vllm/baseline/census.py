"""Count observed route regimes using the genuine vLLM GPU projection and top-k."""

from collections import Counter

import torch

from router_generated_schedule import native
from router_generated_schedule.arms import Arm

from ..common import freeze, load_real


@torch.inference_mode()
def census(layer, weights):
    rows = []
    for group in range(7):
        for kind, steps in (("prefill", [0]), ("decode", range(1, 5))):
            for step in steps:
                for t in (2, 8):
                    # Every original request contributes once to each decode step; all
                    # eight individual adjacent prefill windows are represented too.
                    if kind == "prefill":
                        from safetensors import safe_open

                        from ..common import HERE

                        with safe_open(
                            HERE / "inputs" / "states.safetensors", framework="pt", device="cpu"
                        ) as sf:
                            states = sf.get_slice(f"l{layer}_s0")[
                                group * 8 : group * 8 + 8, -t:, :
                            ].to("cuda")
                    else:
                        x = load_real(kind, 8, group, layer, step)
                        states = x.reshape(-1, t, 2048)
                    for batch, x in enumerate(states):
                        x = x.contiguous()
                        truth_logits = native.project(x, weights[2])
                        p, ids = native.select(x, truth_logits)
                        # D is grouped-only; C uses the same single-CTA projection/selection.
                        c = Arm(x, *weights, "C", freeze("frozen")[str(t)]["native"])
                        logits, cp, ci, _ = c.producer(prepare=False, diagnostic=True)
                        counts = Counter(ids.flatten().tolist())
                        pair = len(set(ids[0].tolist()) & set(ids[1].tolist())) if t == 2 else None
                        rows.append(
                            dict(
                                layer=layer,
                                group=group,
                                split="dev" if group < 2 else "heldout",
                                kind=kind,
                                step=step,
                                t=t,
                                batch=batch,
                                counts=dict(sorted(counts.items())),
                                active=len(counts),
                                singletons=sum(v == 1 for v in counts.values()),
                                overlap=pair,
                                router_slots_exact=torch.equal(ids, ci),
                                router_probs_close=torch.allclose(cp, p, atol=2e-6, rtol=2e-5),
                                router_prob_max_error=(cp - p).abs().max().item(),
                                router_logits_close=torch.allclose(
                                    logits.float(), truth_logits.float(), atol=0.02, rtol=0.03
                                ),
                            )
                        )
    return rows
