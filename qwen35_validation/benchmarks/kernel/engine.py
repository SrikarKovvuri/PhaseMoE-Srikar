"""Paired whole-block timing with native routing, and explicit routed-only controls."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from router_generated_schedule.data import fingerprint, fp32_oracle
from router_generated_schedule.measure import errors
from vllm_main_integration.benchmarks.timing import Timed, paired

from .design import load_cases, occupancy, save, useful_tiles
from .factory import Native, load_weights
from .patch import install, supports

__all__ = ["Bank", "load_cases"]


def compare(a, b):
    return dict(**errors(a, b), bitwise=torch.equal(a, b))


def independent(model, x, p, ids, routed_only):
    y = fp32_oracle(x, *model.weights[:2], p, ids)
    if routed_only:
        return y
    a, b, gate = model.shared
    g, u = F.linear(x.float(), a.float()).chunk(2, -1)
    shared = F.linear(F.silu(g) * u, b.float()) * torch.sigmoid(F.linear(x.float(), gate.float()))
    return y + shared


def routes(expected, obs):
    eids = expected["ids"].to(device="cuda", dtype=torch.int32)
    weights = expected["weights"].to(device="cuda", dtype=torch.float32)
    return dict(
        ordered_ids_exact=torch.equal(eids, obs["ids"]),
        probabilities_exact=torch.equal(weights, obs["weights"]),
        probabilities_close=torch.allclose(weights, obs["weights"], atol=1e-6, rtol=1e-5),
        max_probability_error=float((weights - obs["weights"]).abs().max()),
    )


def observed(model, x, ids, weights):
    """Untimed observation of selected routes and post-join shared output."""
    if ids is not None:
        return dict(ids=ids, weights=weights, y=model.execute(x, ids, weights).clone())
    result = {}
    runner = model.runner
    modular, forward = runner.routed_experts.forward_modular, runner._forward_impl

    def observe(x, topk_weights, topk_ids, *args, **kwargs):
        result.update(ids=topk_ids.clone(), weights=topk_weights.clone())
        return modular(x, topk_weights, topk_ids, *args, **kwargs)

    def shared(*args, **kwargs):
        value = forward(*args, **kwargs)
        result["shared"] = value[0].clone()
        return value

    with (
        patch.object(runner.routed_experts, "forward_modular", observe),
        patch.object(runner, "_forward_impl", shared),
    ):
        result["y"] = model.block(x).clone()
    if not {"shared", "ids", "weights"}.issubset(result):
        raise RuntimeError("Missing modular route or shared output observation")
    return result


class Bank:
    @torch.inference_mode()
    def __init__(self, model, layer, out, width=512, synthetic=False):
        if width not in (512, 1024):
            raise ValueError(width)
        self.width = width
        self.layer = layer
        self.synthetic = synthetic or width != 512
        weights = load_weights(Path(model), layer, width, self.synthetic)
        self.auto = Native(model, layer, width, weights, "auto")
        self.triton = Native(model, layer, width, weights, "triton")
        self.info = dict(
            automatic=self.auto.info,
            triton=self.triton.info,
            layer=layer,
            synthetic=self.synthetic,
            width=width,
            warmups={},
        )
        self.filename = (
            Path(out)
            / "factory"
            / f"{'random' if self.synthetic else 'qwen'}_i{width}_l{layer}.json"
        )
        save(self.filename, self.info)

    @torch.inference_mode()
    def warm(self, x):
        """Only call on development activations before evaluation."""
        x = x.cuda().contiguous()
        if str(len(x)) in self.info["warmups"]:
            return
        diag = {}
        with self.auto.context(len(x)):
            backend = self.auto.info["backend"]
            if backend.startswith("FlashInfer"):
                from flashinfer import autotune

                with autotune(True):
                    self.auto.block(x)
                torch.cuda.synchronize()
                diag["autotune"] = True
                if backend == "FlashInfer CuTeDSL":
                    from flashinfer.autotuner import AutoTuner
                    from flashinfer.fused_moe.cute_dsl.sm90_tuner import DEFAULT_SM90_MOE_TACTIC

                    original = AutoTuner.choose_one

                    def choose(tuner, custom_op, *args, **kwargs):
                        result = original(tuner, custom_op, *args, **kwargs)
                        winner = result[1]
                        diag.setdefault("tactics", []).append(
                            dict(
                                op=str(custom_op),
                                selected=repr(winner),
                                tactic=DEFAULT_SM90_MOE_TACTIC
                                if winner is None or winner == -1
                                else winner,
                            )
                        )
                        return result

                    with patch.object(AutoTuner, "choose_one", choose):
                        self.auto.block(x)
            self.auto.block(x)
            diag["shared"] = self.auto.shared_mode(x)
        with self.triton.context(len(x)):
            self.triton.block(x)
        torch.cuda.synchronize()
        self.info["warmups"][str(len(x))] = diag
        save(self.filename, self.info)

    @contextmanager
    def using(self, spec, t, record=None, padded=False):
        action, tile = spec
        model = self.auto if action == "A" else self.triton
        with model.context(t):
            if action == "A" and (record is None or model.info["compute"] != "TritonExperts"):
                # Untouched production graph, including automatic Triton.
                if record is not None:
                    record.update(
                        path=model.info["backend"], tile=None, active=False, reason="automatic"
                    )
                yield model
            else:
                with install(
                    "N" if action == "A" else action,
                    tile,
                    serving=False,
                    width=self.width,
                    record=record,
                    padded=padded,
                ):
                    yield model

    @torch.inference_mode()
    def measure(
        self,
        x,
        specs,
        seed,
        rounds,
        *,
        expected=None,
        ids=None,
        weights=None,
        full=False,
        profile=None,
    ):
        if (ids is None) != (weights is None) or specs.get("A") != ("A", None):
            raise ValueError("Require A and either both supplied route tensors or neither")
        routed_only = ids is not None
        if routed_only:
            occupancy(ids.tolist())
            ids = ids.to(device="cuda", dtype=torch.int32).contiguous()
            weights = weights.to(device="cuda", dtype=torch.float32).contiguous()
        x = x.cuda().contiguous().clone()
        t = len(x)
        if x.shape != (t, 2048) or x.dtype != torch.bfloat16:
            raise ValueError((x.shape, x.dtype))
        if str(t) not in self.info["warmups"]:
            raise ValueError(f"Missing development warmup at T={t}")
        before = x.clone()
        checks, dispatch, observations = {}, {}, {}
        for name, spec in specs.items():
            record = {"fc": []} if full and spec[0] != "A" else {}
            with self.using(spec, t, record) as model:
                obs = observed(model, x, ids, weights)
                if "fc" in record:
                    obs["fc"] = record.pop("fc")
                if "path" not in record or record["active"] != supports(
                    spec[0], t, width=self.width
                ):
                    raise RuntimeError(f"Unexpected dispatch {name} at T={t}: {record}")
                record.update(backend=model.info["backend"], compute=model.info["compute"])
                if not routed_only:
                    record["shared_mode"] = model.shared_mode(x)
                observations[name] = obs
                dispatch[name] = record

        native = observations["A"]
        occ = occupancy(native["ids"].tolist())
        if expected is not None and not torch.equal(before, expected["x"].cuda()):
            raise ValueError("Capture comparison input changed")
        ref = (
            independent(self.triton, x, native["weights"], native["ids"], routed_only)
            if full
            else None
        )
        # One independent native direct reference per tile in detailed checks.
        # Use the same tile in both projections to isolate address selection.
        references = {}
        for name, spec in specs.items():
            obs = observations[name]
            path = dispatch[name]
            path["useful_tiles"] = useful_tiles(occ, path["path"], path["tile"], self.width)
            check = dict(**routes(native, obs), output=compare(obs["y"], native["y"]))
            if not routed_only:
                check["shared_exact"] = torch.equal(obs["shared"], native["shared"])
            if expected is not None:
                check["capture"] = dict(
                    **routes(expected, obs), output=compare(obs["y"], expected["y"].cuda())
                )
            if ref is not None:
                check["independent"] = compare(obs["y"], ref)
            if full and "fc" in obs:
                key = tuple(sorted(path["tile"].items()))
                if key not in references:
                    record = {"fc": []}
                    with self.using(("B", path["tile"]), t, record) as model:
                        model.execute(x, ids, weights)
                    references[key] = record["fc"]
                if len(obs["fc"]) != 2 or len(references[key]) != 2:
                    raise RuntimeError("Expected two expert projections")
                check["fc_exact"] = [
                    torch.equal(a, b) and bool(torch.isfinite(a).all())
                    for a, b in zip(obs["fc"], references[key], strict=True)
                ]
            checks[name] = check

        jobs = {}
        for name, spec in specs.items():
            with self.using(spec, t) as model:
                jobs[name] = Timed(lambda m=model: m.execute(x, ids, weights))
        if not torch.equal(x, before):
            raise RuntimeError("Model mutated input")
        if full:
            x.copy_(before.flip(0) if t > 1 else before.roll(23, dims=-1))
            for name, job in jobs.items():
                with self.using(specs[name], t) as model:
                    eager = model.execute(x, ids, weights).clone()
                job.graph.replay()
                checks[name]["changed_input"] = compare(job.output, eager)
                checks[name]["changed_result"] = not torch.equal(
                    job.output, observations[name]["y"]
                )
            x.copy_(before)
        for name, job in jobs.items():
            job.graph.replay()
            check = checks[name]
            check["replay"] = compare(job.output, observations[name]["y"])
            check["passed"] = passed(check)
        if profile is not None:
            trace(jobs, Path(profile))
        timing = paired(jobs, seed, rounds, eager=False)
        for name, job in jobs.items():
            if not torch.equal(job.output, observations[name]["y"]):
                checks[name]["post_replay"] = compare(job.output, observations[name]["y"])
                checks[name]["passed"] &= checks[name]["post_replay"]["passed"]
        return dict(
            layer=self.layer,
            t=t,
            width=self.width,
            routed_only=routed_only,
            synthetic=self.synthetic,
            seed=seed,
            rounds=rounds,
            specs=specs,
            x_sha256=fingerprint(x),
            ids_sha256=fingerprint(native["ids"]),
            weights_sha256=fingerprint(native["weights"]),
            ids=native["ids"].tolist(),
            overlap=occ["overlap"],
            active=occ["active"],
            occupancy=occ,
            dispatch=dispatch,
            checks=checks,
            passed=all(c["passed"] for c in checks.values()),
            timing=timing,
        )


def passed(check):
    def valid(r):
        return r["ordered_ids_exact"] and r["probabilities_close"] and r["output"]["passed"]

    return bool(
        valid(check)
        and ("capture" not in check or valid(check["capture"]))
        and check.get("shared_exact", True)
        and all(check.get("fc_exact", []))
        and check.get("changed_result", True)
        and all(
            check[k]["passed"] for k in ("independent", "changed_input", "replay") if k in check
        )
    )


def trace(jobs, path):
    """Capture kernels on all streams in a separate replay, outside timing."""
    import json
    import tempfile

    from torch.profiler import ProfilerActivity, profile

    with tempfile.TemporaryDirectory() as tmp:
        for name, job in jobs.items():
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                job.graph.replay()
                torch.cuda.synchronize()
            raw = Path(tmp) / "trace.json"
            prof.export_chrome_trace(str(raw))
            fields = ("grid", "block", "stream", "registers per thread", "shared memory")
            kernels = [
                dict(
                    symbol=e["name"],
                    start_us=e["ts"],
                    duration_us=e["dur"],
                    **{k: e["args"].get(k) for k in fields},
                )
                for e in json.loads(raw.read_text())["traceEvents"]
                if e.get("cat") == "kernel"
            ]
            save(path / f"{name}.json.gz", kernels)
