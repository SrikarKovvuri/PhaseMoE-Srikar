"""Apply the optional reader diff to a temporary copy and exercise its exact two functions."""

import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from implicit_grouping.benchmarks.arms import Experiment, catalog, routes, synthetic_model, target_x
from router_generated_schedule.native import SOURCE_SHA
from vllm_main_integration.benchmarks.overlap import realizer
from vllm_main_integration.benchmarks.variants import EXPERTS, OPS, replace

HERE = Path(__file__).resolve().parent


def load(root):
    target = root / "vllm/model_executor/layers/fused_moe/fused_moe.py"
    target.parent.mkdir(parents=True)
    original = Path(OPS.__file__).read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA:
        raise RuntimeError("Unexpected upstream source")
    target.write_bytes(original)
    subprocess.run(["git", "apply", str(HERE / "owner-opt-in.patch")], cwd=root, check=True)
    # Only recompile these functions. Importing the entire module again would
    # register duplicate production operators in this process.
    source = target.read_text()
    lines = source.splitlines(True)
    code = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "fused_moe_kernel",
            "invoke_fused_moe_triton_kernel",
        ):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            code.extend(lines[first - 1 : node.end_lineno])
            code.append("\n")
    isolated = root / "patched.py"
    isolated.write_text("".join(code))
    spec = importlib.util.spec_from_file_location("_implicit_patch", isolated)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update({k: v for k, v in vars(OPS).items() if not k.startswith("__")})
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Observe:
    def __init__(self, kernel):
        self.kernel = kernel
        self.paths = []

    def __getitem__(self, grid):
        def call(*args, **kw):
            self.paths.append(kw["PHASE_T"])
            return self.kernel[grid](*args, **kw)

        return call


@torch.inference_mode()
def check(module):
    observer = Observe(module.fused_moe_kernel)
    module.fused_moe_kernel = observer
    # At E256 all target shapes use native direct. Also exercise the ordinary
    # grouped descriptor for each size, and a shape outside the new range.
    model = synthetic_model(256)
    basis = realizer(model.weights[2])
    rows = []
    for t in (1, 2, 4, 8, 16):
        with model.context(t):
            cfg = catalog(256, t)[2]
            for family in ("disjoint", "identical", "skewed"):
                x = target_x(routes.routes(256, t, family, 861), basis)
                stock = Experiment(model, x, "A", cfg)
                with stock.active():
                    gold = stock.forward().clone()
                for tag, enable in (("A", False), ("A", True), ("grouped", True)):
                    arm = Experiment(model, x, tag, cfg)
                    fn = partial(module.invoke_fused_moe_triton_kernel, phase_unique_top8=enable)
                    observer.paths.clear()
                    with arm.active(), ExitStack() as stack:
                        replace(stack, EXPERTS, "invoke_fused_moe_triton_kernel", fn)
                        eq = torch.equal(arm.forward(), gold)
                    expected = t if tag == "A" and enable and t in (2, 4, 8) else 0
                    if not eq or observer.paths != [expected, expected]:
                        raise AssertionError((t, tag, enable, observer.paths, eq))
                    rows.append(
                        dict(
                            t=t,
                            family=family,
                            tag=tag,
                            enabled=enable,
                            projection_paths=observer.paths.copy(),
                            bitwise=eq,
                        )
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE.parent / "results/patch_checks.json")
    path = parser.parse_args().out
    with tempfile.TemporaryDirectory() as directory:
        rows = check(load(Path(directory)))
    with path.open("x") as out:
        json.dump(rows, out, indent=2)
    print(len(rows), "patch checks passed")
