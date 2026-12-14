"""Capture automatic production execution alongside Triton when the two differ."""

import hashlib
import importlib.metadata as md
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.model_executor.layers.fused_moe.oracle import unquantized

from implicit_grouping.benchmarks import checks
from implicit_grouping.benchmarks.arms import OPS, Experiment
from retest_vllm.common import load_weights
from router_generated_schedule.measure import errors
from vllm_main_integration.benchmarks.factory import ModelBlock
from vllm_main_integration.benchmarks.timing import Timed, gate, paired

from .design import write

QUERY = "timestamp,uuid,name,driver_version,memory.total,memory.free,clocks.sm,clocks.mem"
QUERY += ",temperature.gpu,power.draw,power.limit,utilization.gpu"


def manifest():
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + QUERY, "--format=csv"], text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError) as exc:
        smi = str(exc)
    packages = {}
    for name in ("torch", "vllm", "triton", "transformers", "flashinfer-python"):
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = None
    p = torch.cuda.get_device_properties(0)
    return dict(
        device=p.name,
        uuid=str(getattr(p, "uuid", "unknown")),
        capability=torch.cuda.get_device_capability(),
        sms=p.multi_processor_count,
        free_total_bytes=torch.cuda.mem_get_info(),
        cuda=torch.version.cuda,
        nvidia_smi=smi,
        ncu=shutil.which("ncu"),
        packages=packages,
        fused_moe_sha256=hashlib.sha256(Path(OPS.__file__).read_bytes()).hexdigest(),
    )


def synthetic_weights(e):
    # Mirror implicit_grouping.benchmarks.arms.synthetic_model's random order and dtype.
    rng = torch.Generator(device="cuda").manual_seed(23110 + e)

    def normal(*shape):
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_(
            0, 0.015, generator=rng
        )

    return normal(e, 2048, 2048), normal(e, 2048, 1024), normal(e, 2048)


class Bundle:
    def __init__(self, snapshot, e, layer, path):
        w = load_weights(snapshot, layer) if snapshot else synthetic_weights(e)
        # Keep original-order weights for FP32 even if auto repacks them in place.
        factory = ModelBlock(*(v.clone() for v in w), snapshot=snapshot)
        factory.weights = w
        self.info = dict(automatic=factory.describe())
        self.auto = None
        self.path = path
        self.tuned = set()
        write(path, self.info)
        if "triton_moe.TritonExperts" in self.info["automatic"]["compute"]:
            self.model = factory
        else:
            self.auto = factory
            # Constrain just the secondary factory's backend search. The primary
            # factory above retains untouched dispatch and its own weight packing.
            with patch.object(
                unquantized,
                "_get_priority_backends",
                return_value=[unquantized.UnquantizedMoeBackend.TRITON],
            ):
                self.model = ModelBlock(*w, snapshot=snapshot)
            self.model.weights = w
            self.info["controlled"] = self.model.describe()
            if "triton_moe.TritonExperts" not in self.info["controlled"]["compute"]:
                raise RuntimeError(self.info)
        write(path, self.info)
        print("factory", self.info, flush=True)

    def tune_auto(self, x):
        """Autotune the automatic production backend on development inputs only."""
        t = len(x)
        with self.auto.context(t):
            if t not in self.tuned:
                if self.info["automatic"]["backend"].startswith("FlashInfer"):
                    from flashinfer import autotune

                    with autotune(True):
                        self.auto.bind(x)()
                    torch.cuda.synchronize()
                    self.info.setdefault("autotune_shapes", []).append(t)
                    if self.info["automatic"]["backend"] == "FlashInfer CuTeDSL":
                        self._observe_tactics(x)
                    write(self.path, self.info)
                self.tuned.add(t)

    def _observe_tactics(self, x):
        """Inspect the pinned CuTeDSL cache lookup after tuning, outside capture."""
        from flashinfer.autotuner import AutoTuner
        from flashinfer.fused_moe.cute_dsl.sm90_tuner import DEFAULT_SM90_MOE_TACTIC

        original = AutoTuner.choose_one
        observed = []

        def record(tuner, custom_op, *args, **kwargs):
            result = original(tuner, custom_op, *args, **kwargs)
            winner = result[1]
            observed.append(
                dict(
                    op=custom_op,
                    selected=repr(winner),
                    tactic=DEFAULT_SM90_MOE_TACTIC if winner is None or winner == -1 else winner,
                )
            )
            return result

        with patch.object(AutoTuner, "choose_one", record):
            self.auto.bind(x)()
        torch.cuda.synchronize()
        self.info.setdefault("flashinfer_tactics", {})[str(len(x))] = observed

    def auto_graph(self, x):
        if len(x) not in self.tuned:
            raise RuntimeError("Missing automatic backend development warmup")
        with self.auto.context(len(x)):
            return Timed(self.auto.bind(x))

    def measure(self, states, specs, seed, rounds, expected):
        t = len(states[0])
        if self.auto is None:
            with self.model.context(t):
                return checks.measure(self.model, states, specs, seed, rounds, expected)

        # Capture once outside measurement and interleave its graph with the
        # Triton paths. Both consumed the same unmodified checkpoint bytes.
        x = states[0].clone()
        job = self.auto_graph(x)
        references = checks.references
        refs = []

        def get_refs(*args):
            refs.extend(references(*args))
            return refs

        def together(jobs, *args, **kwargs):
            return paired(dict(auto=job, **jobs), *args, **kwargs)

        with (
            self.model.context(t),
            patch.object(checks, "references", get_refs),
            patch.object(checks, "paired", together),
        ):
            row = checks.measure(self.model, states, specs, seed, rounds, expected)
        row["specs"] = dict(auto=("automatic", None), **specs)
        row["checks"]["auto"] = []
        with self.auto.context(t):
            for value, ref in zip(states, refs, strict=True):
                _, probs, ids, gold, fp32, staged, _ = ref
                x.copy_(value)
                _, p, i = Experiment(self.auto, x, "A", row["path"]["config"]).native_route()
                output = job.fn().clone()
                job.output.fill_(float("nan"))
                job.graph.replay()
                ck = gate(job.output, gold, fp32, False)
                ck.update(
                    exact_probs=torch.equal(p, probs),
                    exact_ids=torch.equal(i, ids),
                    historical=errors(job.output, staged),
                    replay_bitwise=torch.equal(job.output, output),
                )
                ck["passed"] &= (
                    ck["exact_ids"]
                    and ck["exact_probs"]
                    and ck["historical"]["passed"]
                    and ck["replay_bitwise"]
                )
                row["checks"]["auto"].append(ck)
        return row
