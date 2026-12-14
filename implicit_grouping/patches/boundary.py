"""Load a private copy of the wheel with the native dispatch patch applied, then verify it."""

import argparse
import gc
import hashlib
import importlib.metadata as md
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent


def overlay(root):
    distribution = Path(md.distribution("vllm").locate_file("")).resolve()
    package = distribution / "vllm"
    changed = {"fused_moe.py", "triton_moe.py"}
    for src in package.rglob("*"):
        if "__pycache__" in src.parts:
            continue
        dst = root / src.relative_to(distribution)
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif src.name in changed:
            shutil.copyfile(src, dst)
        else:
            dst.symlink_to(src)
    if (distribution / "vllm.libs").exists():
        (root / "vllm.libs").symlink_to(distribution / "vllm.libs")
    subprocess.run(["git", "apply", str(HERE / "native-boundary.patch")], cwd=root, check=True)
    sys.path.insert(0, str(root))


@torch.inference_mode()
def run(a, root):
    from implicit_grouping.benchmarks.arms import (
        EXPERTS,
        NATIVE_PREP,
        OPS,
        Experiment,
        catalog,
        synthetic_model,
    )
    from implicit_grouping.benchmarks.run import generated, model_for, realizer
    from router_generated_schedule.data import fp32_oracle
    from vllm_main_integration.benchmarks.timing import Timed, gate
    from vllm_main_integration.environment.verify import VERSION

    assert md.version("vllm") == VERSION
    result = dict(sources={}, checks=[])
    for mod in (OPS, EXPERTS):
        source = Path(mod.__file__).resolve()
        assert source.is_relative_to(root)
        result["sources"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    for e in (64, 128, 256):
        model = model_for(a, 0) if e == 64 else synthetic_model(e)
        basis = realizer(model.weights[2])
        for t in (1, 2, 4, 8, 16):
            states, targets = generated(e, t, "identical", 741, basis)
            x = states[0].clone()
            arm = Experiment(model, x, "A", catalog(e, t)[2])
            seen = []

            def observe(*args, **kwargs):
                desc = NATIVE_PREP(*args, **kwargs)
                seen.append((kwargs["prefer_grouped"], desc[0] is not None))
                return desc

            def upstream(*args, **kwargs):
                kwargs.pop("prefer_grouped")
                return NATIVE_PREP(*args, **kwargs)

            with model.context(t):
                with patch.object(EXPERTS, "_prepare_expert_assignment", observe):
                    timed = Timed(arm.forward, arm.active)
                enabled = e == 32 * t
                assert seen and all(s == (enabled, e <= 32 * t) for s in seen), (e, t, seen)
                comparator = Experiment(model, x, "grouped" if enabled else "A", arm.cfg)
                for state, target in zip(states, targets):
                    x.copy_(state)
                    _, p, ids = arm.native_route()
                    assert ids.tolist() == target
                    ref = fp32_oracle(x, *model.weights[:2], p, ids)
                    with patch.object(EXPERTS, "_prepare_expert_assignment", upstream):
                        with arm.active():
                            stock = arm.forward().clone()
                        with comparator.active():
                            gold = comparator.forward().clone()
                    timed.output.fill_(float("nan"))
                    timed.graph.replay()
                    ck = gate(timed.output, stock, ref, False)
                    assert ck["passed"] and torch.equal(timed.output, gold)
                    result["checks"].append(
                        dict(
                            e=e,
                            t=t,
                            enabled=enabled,
                            grouped=seen[0][1],
                            ids=target,
                            comparator_bitwise=True,
                            check=ck,
                        )
                    )
            print(e, t, seen[0], flush=True)
        del model, arm, comparator, timed
        gc.collect()
        torch.cuda.empty_cache()
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="phasemoe-boundary-") as temp:
        overlay(Path(temp))
        run(args, Path(temp))
