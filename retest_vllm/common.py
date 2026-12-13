"""Shared real inputs, five frozen vLLM controls, and paired full-interval timing."""

import json
from contextlib import ExitStack
from functools import cache
from pathlib import Path

import torch
from safetensors import safe_open

from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.data import HERE as ORIGINAL
from router_generated_schedule.data import load_x
from router_generated_schedule.measure import graph, paired
from router_generated_schedule.modular import ModelBlock

HERE = Path(__file__).resolve().parent
_context = ExitStack()
_factory = None
_identity = None


@cache
def freeze(name):
    return json.loads((ORIGINAL / (name + ".json")).read_text())["choices"]


def load_weights(snapshot, layer=0, device="cuda"):
    """Merge gate/up once into the native resident weight layout for the requested layer."""
    snapshot = Path(snapshot)
    config = json.loads((snapshot / "config.json").read_text())
    assert [
        config[k]
        for k in (
            "num_experts",
            "num_experts_per_tok",
            "hidden_size",
            "intermediate_size",
            "norm_topk_prob",
        )
    ] == [64, 8, 2048, 1024, False]
    if not 0 <= layer < config["num_hidden_layers"]:
        raise ValueError(layer)
    table = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(*shape):
        return torch.empty(shape, device=device, dtype=torch.bfloat16)

    w1, w2, router = tensor(64, 2048, 2048), tensor(64, 2048, 1024), tensor(64, 2048)
    prefix = f"model.layers.{layer}.mlp."
    dest = {prefix + "gate.weight": router}
    for e in range(64):
        pre = prefix + f"experts.{e}."
        dest[pre + "gate_proj.weight"] = w1[e, :1024]
        dest[pre + "up_proj.weight"] = w1[e, 1024:]
        dest[pre + "down_proj.weight"] = w2[e]
    for shard in sorted({table[key] for key in dest}):
        with safe_open(snapshot / shard, framework="pt", device="cpu") as f:
            for key, out in dest.items():
                if table[key] == shard:
                    val = f.get_tensor(key)
                    assert val.shape == out.shape and val.dtype == out.dtype
                    out.copy_(val)
    return w1, w2, router


def load_real(kind, t, group, layer=0, step=1, alternate=False, device="cuda"):
    if kind.startswith("old_"):
        if layer != 0:
            raise ValueError("Old captures use layer 0")
        return load_x(kind[4:], t, group, alternate=alternate, device=device)
    if not 0 <= group < 7 or not 1 <= step <= 4 or not 1 <= t <= 8:
        raise ValueError((kind, t, group, step))
    with safe_open(HERE / "inputs" / "states.safetensors", framework="pt", device="cpu") as f:
        start = 8 * group
        if kind == "prefill":
            state = f.get_slice(f"l{layer}_s0")[start + int(alternate), -t:, :]
        elif kind == "decode":
            state = f.get_slice(f"l{layer}_s{step}")[start : start + 8, 0, :]
            state = state.roll(int(alternate), 0)[:t]
        else:
            raise ValueError(kind)
    return state.contiguous().to(device)


def production_controls(x, weights, snapshot):
    """Bind once per case. Keep the model context outside all measured calls.

    Returned closures remain valid until the next binding. Public/default and factory/default
    preserve their separate allocation policies. Call with the actual executed input shape.
    """
    global _factory, _identity
    t = str(len(x))
    _context.close()
    identity = tuple(v.data_ptr() for v in weights)
    if identity != _identity:
        _factory = ModelBlock(*weights, snapshot=snapshot)
        _identity = identity
    _context.enter_context(_factory.context(len(x)))
    return {
        "functional_default": Arm(x, *weights, "native", None).full,
        "functional_tuned": Arm(x, *weights, "native", freeze("frozen")[t]["native"]).full,
        "model_default": _factory.bind(x),
        "model_tuned": _factory.bind(x, freeze("model_choices")[t]["modular_tuned_cfg"]),
        "model_equal_budget": _factory.bind(x, freeze("budget_choices")[t]["config"]),
    }


def measure(fns, seed, rounds=50, warm=5):
    """Warm, capture, interleave both modes, record GPU events and synchronized host time."""
    jobs = {}
    for key, fn in fns.items():
        jobs[key + "/eager"] = fn
        jobs[key + "/graph"] = graph(fn)[0].replay
    return paired(jobs, seed, n=rounds, warm=warm)


def native_ids(x, weights):
    return native.select(x, native.project(x, weights[2]))
