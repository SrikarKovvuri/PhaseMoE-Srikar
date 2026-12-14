"""Replay-visible side buffers. Only diagnostic workers create these objects."""

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .bridge import remaining

LAYERS = 40
TARGET = (1, 16, 64, 128)


def counts(ids):
    loads = np.bincount(ids.reshape(-1), minlength=256)
    active = int(np.count_nonzero(loads))
    return dict(
        active=active,
        shared=int(ids.size) - active,
        maximum=int(loads.max()),
        histogram=np.bincount(loads).tolist(),
    )


def identify(batch):
    """Decode step one consumes the first token emitted from prompt prefill."""
    n = int(batch.num_reqs)
    if (
        batch.has_prefill
        or n != 8
        or int(batch.num_draft_tokens) != 0
        or int(batch.num_tokens) != 8
        or int(batch.num_tokens_after_padding) != 8
        or len(set(batch.req_ids)) != 8
        or not np.array_equal(batch.query_start_loc_np[: n + 1], np.arange(9))
    ):
        return None
    steps = batch.num_computed_tokens_np[:n] - batch.prefill_len_np[:n] + 1
    if not np.all(steps == steps[0]) or steps[0] < 1:
        return None
    return int(steps[0])


class Trace:
    def __init__(self, runtime, limit):
        self.runtime = runtime
        self.out = Path(runtime.setup["output"])
        directory = runtime.setup["states"]
        self.states = Path(directory) if directory else None
        self.enabled, self.snapshot = False, None
        self.bank = []
        self.lookup = {}
        device = runtime.device
        self.codes = torch.empty(LAYERS, dtype=torch.int32, device=device)
        self.ids = torch.empty((LAYERS, max(2048, limit), 8), dtype=torch.int32, device=device)
        if self.states:
            self.states.mkdir(parents=True, exist_ok=True)
            self.x = torch.empty((LAYERS, 8, 2048), dtype=torch.bfloat16, device=device)
            self.y = torch.empty_like(self.x)
            self.weights = torch.empty((LAYERS, 8, 8), dtype=torch.float32, device=device)

    def begin_step(self, dummy, batch):
        self.snapshot = None
        if dummy or not self.enabled:
            return
        remaining()
        self.codes.zero_()
        if self.states:
            d = identify(batch)
            if d in TARGET:
                self.snapshot = d

    def begin_block(self, layer, x, backend):
        self.path = backend, False, "automatic"
        self.valid = False
        if self.snapshot is not None:
            if x.shape != (8, 2048) or x.dtype != torch.bfloat16:
                raise ValueError("Unexpected Qwen pre-router input")
            self.x[layer].copy_(x)

    def record_routes(self, layer, weights, ids):
        n = len(ids)
        if ids.shape != (n, 8) or n > self.ids.shape[1]:
            return
        self.ids[layer, :n].copy_(ids)
        self.valid = True
        if self.snapshot is not None:
            self.weights[layer].copy_(weights)

    def end_block(self, layer, y):
        if self.snapshot is not None:
            self.y[layer].copy_(y)
        spec = (layer, int(y.shape[0]), self.valid, *self.path)
        if spec not in self.lookup:
            self.bank.append(spec)
            self.lookup[spec] = len(self.bank)
        # Positive indices identify graph-replayed writes. Zero means missing.
        self.codes[layer].fill_(self.lookup[spec])

    def mark(self, tag, capture=None):
        if tag is not None:
            if self.enabled or not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
                raise ValueError(tag)
            if self.states and not capture:
                raise ValueError("Missing synchronized request mapping")
            self.capture = capture or {}
            self.steps, self.rows, self.cases = [], [], []
            self.tag = tag
            self.enabled = True
            return tag
        if not self.enabled or not self.steps:
            raise ValueError("No observed scheduler step")
        self.snapshot = None
        self.enabled = False
        return self.write()

    def end_step(self, dummy, batch, desc):
        if dummy or not self.enabled:
            return
        executed = int(batch.num_tokens_after_padding)
        live = int(batch.num_tokens)
        n = int(batch.num_reqs)
        start = batch.query_start_loc_np[: n + 1].tolist()
        if start[-1] != live or int(batch.num_draft_tokens):
            raise ValueError("Unexpected query layout or draft tokens")
        codes = self.codes.cpu().tolist()
        if not all(codes):
            raise ValueError("Missing layer capture")
        pad = batch.is_padding[:executed].cpu().numpy()
        if pad[:live].any() or not pad[live:].all():
            raise ValueError("Unexpected padding mask")
        ids = self.ids[:, :live].cpu().numpy()
        if (ids < 0).any() or (ids >= 256).any() or (np.diff(np.sort(ids), axis=2) == 0).any():
            raise ValueError("Invalid or duplicate expert ID in a live token")
        flags = batch.is_prefilling_np[:n]
        phase = "prefill" if flags.all() else "mixed" if flags.any() else "decode"
        step = len(self.steps)
        info = dict(
            step=step,
            live=live,
            executed=executed,
            phase=phase,
            requests=n,
            graph=str(desc.cg_mode),
            starts=start,
            prefill=flags.tolist(),
            request_ids=list(batch.req_ids),
        )
        categories = defaultdict(list)
        if self.states:
            requests = [self.capture["mapping"][r] for r in batch.req_ids]
            info["request_ids"] = [r["id"] for r in requests]
            info["categories"] = [r["category"] for r in requests]
            for i, req in enumerate(requests):
                categories[req["category"]].extend(range(start[i], start[i + 1]))
            if not batch.has_prefill:
                d = identify(batch)
                if d is None:
                    raise ValueError("Synchronized group lost its eight decode rows")
                info["decode_step"] = d
                positions = batch.positions[:live].cpu().tolist()
                if positions != batch.num_computed_tokens_np[:n].tolist():
                    raise ValueError("Computed token counters disagree with positions")
                info["positions"] = positions
                info["input_ids"] = batch.input_ids[:live].cpu().tolist()
                if any(positions[i] != r["length"] + d - 1 for i, r in enumerate(requests)):
                    raise ValueError("Unexpected decode positions")
            elif phase != "prefill":
                raise ValueError("Mixed prefill/decode during synchronized capture")
        self.steps.append(info)
        for layer, code in enumerate(codes):
            owner, t, valid, path, active, reason = self.bank[code - 1]
            if not valid or t != executed or owner != layer:
                raise ValueError(f"Stale layer {layer} with descriptor {code}")
            row = dict(
                step=step,
                layer=layer,
                live=live,
                executed=t,
                phase=phase,
                path=path,
                activated=active,
                eligible=t in self.runtime.setup["eligible_sizes"],
                reason=reason,
                fallback=not active,
                **counts(ids[layer]),
            )
            if self.states:
                row["categories"] = {
                    name: counts(ids[layer, indices]) for name, indices in categories.items()
                }
            self.rows.append(row)
        if self.snapshot is not None:
            self.save_states(ids, info)

    def save_states(self, ids, info):
        x, y, w = self.x.cpu(), self.y.cpu(), self.weights.cpu()
        if not all(z.float().isfinite().all() for z in (x, y, w)) or (w < 0).any():
            raise ValueError("Invalid reference states")
        if all(r["renormalize"] for r in self.runtime.routes.values()):
            torch.testing.assert_close(w.sum(-1), torch.ones_like(w[..., 0]), rtol=1e-5, atol=1e-6)
        for layer in range(LAYERS):
            name = f"{self.tag}_s{self.snapshot:03d}_l{layer:02d}.pt"
            path = self.states / name
            # Clone slices to keep the serialized storage bounded by a single layer.
            data = dict(
                x=x[layer].clone(),
                y=y[layer].clone(),
                weights=w[layer].clone(),
                ids=torch.from_numpy(ids[layer].copy()),
            )
            torch.save(data, path)
            self.cases.append(
                dict(
                    split=self.capture["split"],
                    group=self.capture["group"],
                    step=self.snapshot,
                    layer=layer,
                    file=name,
                    request_ids=info["request_ids"],
                    input_ids=info["input_ids"],
                    ids=ids[layer].tolist(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    **counts(ids[layer]),
                )
            )

    def write(self):
        rows, steps = self.rows, self.steps
        n = len(rows)
        shapes = Counter(r["executed"] for r in rows)
        active = sum(r["activated"] for r in rows)
        result = dict(
            **self.runtime.status(),
            tag=self.tag,
            steps=len(steps),
            invocations=n,
            activated=active,
            activation_rate=active / n,
            eligible=sum(r["eligible"] for r in rows),
            mode="operator",
            fallback=n - active,
            eligible_miss=sum(r["eligible"] and not r["activated"] for r in rows),
            shapes=dict(shapes),
            live_shapes=dict(Counter(r["live"] for r in rows)),
            paths=dict(Counter(r["path"] for r in rows)),
            phase=dict(Counter(r["phase"] for r in rows)),
            layers=dict(Counter(r["layer"] for r in rows)),
            reasons=dict(Counter(r["reason"] for r in rows)),
            graph_modes=dict(Counter(s["graph"] for s in steps)),
            observed_routes=n,
        )
        path = self.out / (self.tag + ".json")
        with gzip.open(path.with_suffix(".raw.json.gz"), "wt", compresslevel=1) as f:
            json.dump(dict(steps=steps, rows=rows), f, allow_nan=False, separators=(",", ":"))
        if self.states:
            result["cases"] = self.cases
        path.write_text(json.dumps(result, allow_nan=False) + "\n")
        return str(path)


class SchedulerTrace:
    """A post-timing replay counting shapes only, never presented as active kernels."""

    def __init__(self, runtime, tag):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError(tag)
        self.runtime, self.tag = runtime, tag
        self.steps = []

    def begin_step(self, dummy, batch):
        pass

    def end_step(self, dummy, batch, desc):
        if dummy:
            return
        flags = batch.is_prefilling_np[: int(batch.num_reqs)]
        phase = "prefill" if flags.all() else "mixed" if flags.any() else "decode"
        self.steps.append(
            dict(
                step=len(self.steps),
                requests=int(batch.num_reqs),
                live=int(batch.num_tokens),
                executed=int(batch.num_tokens_after_padding),
                graph=str(desc.cg_mode),
                phase=phase,
            )
        )

    def write(self):
        if not self.steps:
            raise RuntimeError("No scheduler steps observed")

        def events(key):
            return {v: count * LAYERS for v, count in Counter(s[key] for s in self.steps).items()}

        shapes = events("executed")
        summary = dict(
            **self.runtime.status(),
            mode="scheduler",
            tag=self.tag,
            steps=len(self.steps),
            invocations=LAYERS * len(self.steps),
            shapes=shapes,
            live_shapes=events("live"),
            phase=events("phase"),
            graph_modes=dict(Counter(s["graph"] for s in self.steps)),
            eligible=sum(shapes.get(t, 0) for t in self.runtime.setup["eligible_sizes"]),
            activated=None,
            fallback=None,
            observed_routes=0,
        )
        path = Path(self.runtime.setup["output"]) / (self.tag + ".json")
        with gzip.open(path.with_suffix(".raw.json.gz"), "wt") as f:
            json.dump(dict(steps=self.steps, rows=[]), f)
        path.write_text(json.dumps(summary, allow_nan=False) + "\n")
        return str(path)
