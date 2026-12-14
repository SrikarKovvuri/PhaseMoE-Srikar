"""Out-of-band telemetry from real worker executions, including graph replay."""

import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from triton.language.extra.cuda import globaltimer
from vllm.triton_utils import tl, triton

PATHS = ("other", "direct", "grouped", "owner")


@triton.jit
def _stamp(Records, layer, executed, flags, BEGIN: tl.constexpr):
    now = globaltimer()
    if BEGIN:
        tl.store(Records + layer * 4, now)
    else:
        tl.store(Records + layer * 4 + 1, now)
        tl.store(Records + layer * 4 + 2, executed)
        tl.store(Records + layer * 4 + 3, flags)


class Trace:
    """Scratch tensors have stable graph addresses and a single stream owner."""

    def __init__(self, runtime, layers, limit):
        self.runtime, self.layers = runtime, layers
        self.out = Path(runtime.setup["output"])
        self.enabled = False
        self.records = torch.empty((layers, 4), dtype=torch.int64, device=runtime.device)
        self.ids = torch.empty(
            (layers, max(1024, limit), 8), dtype=torch.int32, device=runtime.device
        )
        self.start = torch.cuda.Event(enable_timing=True)
        self.stop = torch.cuda.Event(enable_timing=True)

    def begin_layer(self, layer):
        _stamp[(1,)](self.records, layer, 0, 0, True, num_warps=1)

    def end_layer(self, frame, t):
        valid = frame.ids is not None and frame.ids.shape == (t, 8)
        flags = PATHS.index(frame.path) + 4 * frame.active + 8 * frame.eligible + 16 * valid
        _stamp[(1,)](self.records, frame.layer, t, flags, False, num_warps=1)
        if valid:
            self.ids[frame.layer, :t].copy_(frame.ids)

    def begin_step(self, dummy):
        if self.enabled and not dummy:
            self.records.zero_()
            self.start.record()

    def end_step(self, dummy, batch, desc):
        if not self.enabled or dummy:
            return
        self.stop.record()
        self.stop.synchronize()
        duration = self.start.elapsed_time(self.stop) * 1000
        records = self.records.cpu().tolist()
        live, executed = int(batch.num_tokens), int(batch.num_tokens_after_padding)
        if any(t != executed or begin <= 0 or end < begin for begin, end, t, _ in records):
            raise RuntimeError(
                f"Missing captured MoE trace for {live}/{executed} tokens, {records}"
            )
        ids = self.ids[:, :executed].cpu().numpy()
        prefill = np.asarray(batch.is_prefilling_np, dtype=bool)
        stage = "prefill" if prefill.all() else "mixed" if prefill.any() else "decode"
        step = len(self.steps)
        info = dict(
            step=step,
            live=live,
            executed=executed,
            phase=stage,
            requests=int(batch.num_reqs),
            graph=str(desc.cg_mode),
            model_us=duration,
        )
        self.steps.append(info)
        for layer, (begin, end, t, flags) in enumerate(records):
            path = PATHS[flags & 3]
            row = dict(
                step=step,
                layer=layer,
                executed=t,
                live=live,
                phase=stage,
                path=path,
                activated=bool(flags & 4),
                eligible=bool(flags & 8),
                moe_us=(end - begin) / 1000,
            )
            if flags & 16:
                visible = ids[layer, :live]
                if (visible < 0).any() or (visible >= 64).any():
                    raise ValueError(f"Invalid live IDs at {step}/{layer}")
                loads = np.bincount(visible.reshape(-1), minlength=64)
                hist = np.bincount(loads)
                active = int(np.count_nonzero(loads))
                row.update(active=active, shared=8 * live - active, histogram=hist.tolist())
                if layer in (0, 8, 15) and executed <= 8:
                    self.samples.append(
                        dict(
                            step=step,
                            layer=layer,
                            phase=stage,
                            live=live,
                            executed=t,
                            ids=visible.tolist(),
                        )
                    )
            self.rows.append(row)

    def mark(self, tag):
        if tag is not None:
            if self.enabled or not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
                raise ValueError(tag)
            self.rows, self.steps, self.samples = [], [], []
            self.tag = tag
            self.enabled = True
            return tag
        if not self.enabled or not self.steps:
            raise RuntimeError("Empty worker telemetry interval")
        self.enabled = False
        return self.write()

    def write(self):
        rows, steps = self.rows, self.steps
        model_us = sum(s["model_us"] for s in steps)
        eligible_us = sum(r["moe_us"] for r in rows if r["eligible"])
        counts = Counter(r["executed"] for r in rows)
        activated = sum(r["activated"] for r in rows)
        result = dict(
            **self.runtime.status(),
            tag=self.tag,
            steps=len(steps),
            invocations=len(rows),
            activated=activated,
            activation_rate=activated / len(rows),
            eligible=sum(r["eligible"] for r in rows),
            fallback=len(rows) - activated,
            eligible_miss=sum(r["eligible"] and not r["activated"] for r in rows),
            shapes=dict(counts),
            live_shapes=dict(Counter(r["live"] for r in rows)),
            coverage={
                "T1": counts[1],
                "T2": counts[2],
                "T3-8": sum(counts[t] for t in range(3, 9)),
                "larger": sum(n for t, n in counts.items() if t > 8),
            },
            layers=dict(Counter(r["layer"] for r in rows)),
            phase=dict(Counter(r["phase"] for r in rows)),
            paths=dict(Counter(r["path"] for r in rows)),
            graph_modes=dict(Counter(s["graph"] for s in steps)),
            model_us=model_us,
            moe_us=sum(r["moe_us"] for r in rows),
            eligible_us=eligible_us,
            eligible_time_fraction=eligible_us / model_us if model_us > 0 else None,
            observed_routes=sum("active" in r for r in rows),
            routes=self.samples,
        )
        path = self.out / (self.tag + ".json")
        with gzip.open(path.with_suffix(".raw.json.gz"), "wt") as f:
            json.dump(dict(steps=steps, rows=rows), f, allow_nan=False)
        path.write_text(json.dumps(result, allow_nan=False) + "\n")
        return str(path)
