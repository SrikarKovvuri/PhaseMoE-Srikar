"""CPU-only contract checks. No GPU, installed vLLM, FlashInfer or Triton needed.

Run pytest -q test_candidate.py with VLLM_T8_SOURCE pointing at patched sources.
This exercises extracted Python policy expressions and mocks the two GPU calls.
The separate pytest in the patch exercises numerical behavior on a real H100.
"""

import ast
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

SOURCE = Path(os.getenv("VLLM_T8_SOURCE", Path(__file__).parent / "candidate"))
MOE = SOURCE / "vllm/model_executor/layers/fused_moe"
FLAG = "VLLM_USE_SM90_IMPLICIT_T8"


def read(path):
    return ast.parse(path.read_bytes())


class FusedTopKRouter:
    eplb_state = None


def policy():
    ns = dict(
        envs=NS(VLLM_USE_SM90_IMPLICIT_T8=True),
        FusedTopKRouter=FusedTopKRouter, router=FusedTopKRouter(),
        runner_cls=None, routed_experts_cls=None, expert_substitution=None,
        num_fused_shared_experts=0, quant_config=None, lora_config=None, has_bias=False,
        vllm_config=NS(speculative_config=None, parallel_config=NS(world_size=1)),
        moe_config=NS(moe_backend="auto"),
        moe_parallel_config=NS(enable_eplb=False, use_ep=False, ep_size=1,
                               sp_size=1, pcp_size=1, dp_size=1, tp_size=1),
    )
    predicate = next(
        node.value for node in ast.walk(read(MOE / "layer.py"))
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "moe_config.use_sm90_implicit_t8"
    )
    return ns, compile(ast.Expression(predicate), "layer.py", "eval")


def test_default_off(monkeypatch):
    tree = read(SOURCE / "vllm/envs.py")
    flag = next(v for d in ast.walk(tree) if isinstance(d, ast.Dict)
                for k, v in zip(d.keys, d.values) if getattr(k, "value", None) == FLAG)
    get = eval(compile(ast.Expression(flag), "envs.py", "eval"), {"os": os})
    monkeypatch.delenv(FLAG, raising=False)
    assert get() is False
    monkeypatch.setenv(FLAG, "1")
    assert get() is True


@pytest.mark.parametrize("key,value", [
    ("envs." + FLAG, False),
    ("router", object()), ("router", type("Other", (FusedTopKRouter,), {})()),
    ("router.eplb_state", object()), ("runner_cls", object()),
    ("routed_experts_cls", object()), ("moe_config.moe_backend", "triton"),
    ("expert_substitution", object()), ("num_fused_shared_experts", 1),
    ("quant_config", object()), ("lora_config", object()), ("has_bias", True),
    ("vllm_config.speculative_config", object()),
    ("vllm_config.parallel_config.world_size", 2),
    ("moe_parallel_config.enable_eplb", True), ("moe_parallel_config.use_ep", True),
    *(("moe_parallel_config." + key + "_size", 2) for key in ["ep", "dp", "tp", "sp", "pcp"]),
])
def test_policy(key, value):
    ns, cond = policy()
    assert eval(cond, ns) is True
    fields = key.split(".")
    if len(fields) == 1:
        ns[key] = value
    else:
        target = ns[fields[0]]
        for field in fields[1:-1]:
            target = getattr(target, field)
        setattr(target, fields[-1], value)
    assert eval(cond, ns) is False


class Tensor:
    device = "cuda:0"
    is_cuda = True
    contiguous = True

    def __init__(self, shape, dtype="bf16"):
        self.shape, self.dtype = shape, dtype

    def is_contiguous(self):
        return self.contiguous

    def to(self, dtype):
        return Tensor(self.shape, dtype)


@pytest.fixture
def dispatch(monkeypatch):
    tree = read(MOE / "experts/flashinfer_cutedsl_sm90_moe.py")
    node = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "apply")
    calls = []
    module = NS(implicit_t8=lambda *args: calls.append(("t8", args[4].dtype)))
    monkeypatch.setitem(sys.modules, "experts.sm90_implicit_t8", module)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.core",
                        NS(ActivationType=NS(Swiglu=1)))
    expert_cls = type("Experts", (), {})
    ns = dict(
        __package__="experts",
        FlashInferCuteDSLSm90Experts=expert_cls,
        MoEActivation=NS(SILU=0), _KERNEL_ACTIVATION={0: "Swiglu", 1: "Swiglu"},
        flashinfer_cute_dsl_fused_moe_bf16=lambda **kw: calls.append(("stock", kw)),
        torch=NS(int32="i32", int64="i64", bfloat16="bf16", float32="f32",
                 ones_like=lambda t, dtype: Tensor(t.shape, dtype)),
    )
    exec("from __future__ import annotations\n" + ast.unparse(node), ns)
    obj = expert_cls()
    obj.moe_config = NS(use_sm90_implicit_t8=True)
    obj.topk, obj.local_num_experts, obj.local_expert_offset = 8, 256, 0
    obj.activation_config, obj.post_gemm2_hook = NS(clamp_limit=None), None
    obj._activation_kwargs = lambda op: {}
    kwargs = dict(
        output=Tensor((8, 2048)), hidden_states=Tensor((8, 2048)),
        w1=Tensor((256, 1024, 2048)), w2=Tensor((256, 2048, 512)),
        topk_ids=Tensor((8, 8), "i32"), topk_weights=Tensor((8, 8), "f32"),
        activation=0, global_num_experts=256, expert_map=None,
        a1q_scale=None, a2_scale=None, workspace13=None, workspace2=None,
        expert_tokens_meta=None, apply_router_weight_on_input=False,
    )

    def run():
        calls.clear()
        ns["apply"](obj, **kwargs)
        assert len(calls) == 1
        return calls[0]
    return run, obj, kwargs


@pytest.mark.parametrize("alter,value", [
    ("self.topk", 4), ("self.local_num_experts", 128), ("self.local_expert_offset", 1),
    ("self.post_gemm2_hook", object()), ("cfg.use_sm90_implicit_t8", False),
    ("act.clamp_limit", 6.), ("activation", 1), ("global_num_experts", 512),
    ("expert_map", object()), ("apply_router_weight_on_input", True),
    ("hidden_states.is_cuda", False), ("topk_ids.dtype", "i16"),
    ("topk_weights.dtype", "bf16"), ("topk_ids.shape", (64,)),
    ("topk_weights.shape", (8, 7)), ("w1.shape", (256, 2048, 1024)),
    ("w2.shape", (256, 2048, 1024)), ("output.dtype", "fp16"),
    ("w1.device", "cuda:1"), ("output.shape", (8, 8, 2048)),
    *(("hidden_states.shape", (n, 2048)) for n in [0, 1, 7, 9, 16]),
    *((name + ".contiguous", False)
      for name in ["hidden_states", "w1", "w2", "topk_ids", "topk_weights", "output"]),
])
def test_apply_dispatch(dispatch, alter, value):
    run, obj, kwargs = dispatch
    assert run() == ("t8", "i32")
    kwargs["topk_ids"].dtype = "i64"
    assert run() == ("t8", "i32")
    if "." in alter:
        target, field = alter.split(".")
        all_args = dict(kwargs, self=obj, cfg=obj.moe_config, act=obj.activation_config)
        setattr(all_args[target], field, value)
    else:
        kwargs[alter] = value
    tag, call = run()
    assert tag == "stock"
    assert call["moe_output"] is kwargs["output"]
    assert call["use_fused_finalize"] is False
    assert call["token_selected_experts"].dtype == "i32"


def test_packed_and_ballot_invariants():
    # Pure arithmetic oracle. Does not execute PTX or emulate MLIR lowering.
    tree = read(MOE / "experts/sm90_implicit_t8.py")
    physical = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and ast.unparse(n.targets[0]) == "physical"
                    and isinstance(n.value, ast.BinOp))
    index = compile(ast.Expression(physical), "sm90_implicit_t8.py", "eval")
    slots = [eval(index, {"j": j}) for j in range(64)]
    assert sorted(slots) == list(range(64))
    for j in range(32):
        i = (j // 8) * 16 + j % 8
        assert (slots[i], slots[i + 8]) == (j, j + 32)
    r = random.Random(73)
    for live in range(9):
        for pool in [8, 24, 256]:
            for _ in range(32):
                ids = sum((r.sample(range(pool), 8) for _ in range(live)), [])
                ids.extend([-1] * (64 - len(ids)))
                seen = []
                for e in set(ids) - {-1}:
                    mask = sum(1 << i for i, val in enumerate(ids) if val == e)
                    lo, hi = mask & 0xffffffff, mask >> 32
                    first = ((lo or hi) & -(lo or hi)).bit_length() - 1 + (0 if lo else 32)
                    assert first == ids.index(e)
                    for row in range(8):
                        byte = ((lo if row < 4 else hi) >> (row % 4 * 8)) & 255
                        if byte:
                            assert byte.bit_count() == 1
                            idx = row * 8 + byte.bit_length() - 1
                            assert ids[idx] == e
                            seen.append(idx)
                assert sorted(seen) == list(range(live * 8))
