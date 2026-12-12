"""Compare pinned vLLM MoE kernels to B1/B2 on identical changing supplied routes."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "block_study"))
from baselines import cfg_for, set_input
from block_runtime import ROOT, Block, inputs, route_for, weights
from common import errors, independent_reference
from method import graph, init_call, load, paired, runfile
from vllm_backend import SHA256, PublishedExperts, format_weights, load_published
from workloads import fingerprint

HERE = Path(__file__).resolve().parent


def kernel_sequence(fn):
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


class PublicAPI:
    def __init__(self, x, w, r):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        self.fn, self.x, self.w, self.r = fused_experts, x, w, r

    def run(self):
        self.out = self.fn(self.x, *self.w, self.r.weights, self.r.expert_ids.int())
        return self.out


@torch.inference_mode()
def run(args):
    module = load_published(args.wheel)
    if args.policy and not args.include_research:
        raise ValueError("--policy requires --include-research")
    policy = load(args.policy) if args.policy else None
    narrow = load(args.narrow_direct) if args.narrow_direct else None
    if args.config_dir:
        module.config_dir = args.config_dir.resolve()
        os.environ["VLLM_TUNED_CONFIG_FOLDER"] = str(module.config_dir)
    trained = load(ROOT / "block_study/raw/tune.json.gz")
    with runfile(args.output, "published vLLM BF16 kernels versus grouped PhaseMoE") as data:
        data["upstream_fused_moe_sha256"] = SHA256
        data["arguments"] = sys.argv[1:]
        data["policy"] = policy
        data["source_lf_sha256"].update(
            {
                str(p.relative_to(ROOT)): hashlib.sha256(
                    p.read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest()
                for p in HERE.glob("*.py")
            }
        )
        data["torch_wheel"] = "vllm==0.11.2"
        data["units"] = "microseconds per supplied-routing full expert block"
        w = weights()
        fixed_weights = []
        data["one_time_weight_conversion_us"] = init_call(
            lambda: fixed_weights.extend(format_weights(w))
        )
        data["persistent_weight_conversion_bytes"] = sum(
            t.numel() * t.element_size() for t in fixed_weights
        )
        for seed in args.seeds:
            for t in args.tokens:
                print("starting", t, seed, flush=True)
                cfg = cfg_for(trained, t)
                xs = [inputs(t, s) for s in (seed, seed + 97)]
                rs = [route_for(t, "random", s).to("cuda") for s in (seed, seed + 97)]
                x, r = xs[0].clone(), route_for(t, "random", seed).to("cuda")
                if args.include_research:
                    from comparison import plans

                    methods = plans(
                        x, w, r, cfg, load(ROOT / "direct_indexed/frozen.json"), t <= 32
                    )
                else:
                    methods = {"B": Block(x, w, r, cfg)}
                if narrow is not None:
                    from direct_indexed.backend import prepare

                    candidate = narrow[str(t)]
                    if not candidate["qualified"]:
                        raise ValueError(f"Unqualified narrow-tile configuration at T={t}")
                    methods["N"] = prepare(x, w, r, cfg, "D5", tuning=candidate["tuning"])
                for name, staged in [("upstream", False), ("staged", True)]:
                    methods[name] = PublishedExperts(module, x, fixed_weights, r, staged=staged)
                if args.public_api:
                    methods["public_api"] = PublicAPI(x, fixed_weights, r)
                funcs, first = {}, {}
                for name, plan in methods.items():
                    first[name] = init_call(plan.run)
                    funcs[name] = plan.run
                    funcs["graph_" + name] = graph(plan.run)
                if policy:
                    from adaptive_execution.policy import choose

                    for prefix, mode in (("", "eager"), ("graph_", "graph")):

                        def dispatch(pre=prefix, rule=policy[mode]["rule"]):
                            return funcs[pre + choose(t, rule)]()

                        funcs[prefix + "P"] = dispatch

                def change(j):
                    set_input(x, r, xs, rs, j % 2)

                checks = []
                for j in (0, 1):
                    change(j)
                    ref = independent_reference(x, w, r, rounded=True)
                    math = independent_reference(x, w, r)
                    row = {}
                    for name, plan in methods.items():
                        funcs["graph_" + name]()
                        row[name] = {
                            "staged_reference": errors(plan.out, ref),
                            "math_reference": errors(plan.out, math),
                            "bitwise_equal_to_B": torch.equal(plan.out, methods["B"].out),
                            "fraction_different_from_B": float(
                                (plan.out != methods["B"].out).float().mean()
                            ),
                        }
                        if name == "public_api" and not torch.equal(
                            plan.out, methods["upstream"].out
                        ):
                            raise RuntimeError(
                                "Upstream harness differs from the public vLLM entry point"
                            )
                        if (
                            name not in ("upstream", "public_api")
                            and not row[name]["staged_reference"]["passed"]
                        ):
                            raise RuntimeError((name, t, seed, j, row[name]))
                    if policy:
                        for prefix, mode in (("", "eager"), ("graph_", "graph")):
                            funcs[prefix + "P"]()
                            selected = choose(t, policy[mode]["rule"])
                            passed = errors(methods[selected].out, ref)
                            if not passed["passed"]:
                                raise RuntimeError(("policy", mode, t, j, passed))
                            row[prefix + "P"] = {"selected": selected, "staged_reference": passed}
                    checks.append(row)
                times = paired(funcs, seed + t, n=args.repetitions, warm=5, before=change)
                upstream = methods["upstream"]
                kernels = (
                    {name: kernel_sequence(plan.run) for name, plan in methods.items()}
                    if seed == args.seeds[0]
                    else {}
                )
                data["rows"].append(
                    dict(
                        t=t,
                        seed=seed,
                        routing="alternating synthetic uniform top-8",
                        route_sha256=[fingerprint(r.to("cpu")) for r in rs],
                        baseline_cfg=cfg.__dict__,
                        published_cfg=upstream.config,
                        config_origin=upstream.config_origin,
                        first_calls_us=first,
                        checks=checks,
                        timing=times,
                        kernel_sequence=kernels,
                    )
                )
                print("completed", t, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--wheel",
        type=Path,
        required=True,
        help="target directory containing the pinned vLLM wheel",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", nargs="+", type=int, default=[1, 8, 32, 128, 512])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 11, 22])
    p.add_argument("--repetitions", type=int, default=24)
    p.add_argument(
        "--include-research",
        action="store_true",
        help="Include frozen F and small-shape D5 in the same rounds",
    )
    p.add_argument(
        "--public-api",
        action="store_true",
        help="Also validate and time the full vLLM installation's fused_experts",
    )
    p.add_argument(
        "--config-dir", type=Path, help="Frozen native-format vLLM config directory from tune.py"
    )
    p.add_argument(
        "--policy", type=Path, help="Include the trained host dispatcher in each paired round"
    )
    p.add_argument(
        "--narrow-direct",
        type=Path,
        help="Compare an independently qualified direct tile from this file",
    )
    run(p.parse_args())
