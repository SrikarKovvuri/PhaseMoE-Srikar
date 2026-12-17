"""Exercise the actual pinned vLLM dispatch code with shape-only CPU doubles.

python test_native_t8.py --source /path/to/unpatched/vllm
No GPU, Torch installation, network or modifications of the source checkout.
"""
import argparse
import ast
import hashlib
import inspect
import itertools
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

PIN = "6b5f9435bee7b3a2ec187fb79251f28711980432"
ROOT = Path("vllm/model_executor/layers/fused_moe")
EXPERTS = "experts/triton_moe.py"
FILES = {
    "fused_moe.py": "db2ccc479c660d7c1f2448e4763359b2acf047928c756cddaba962475f93738e",
    EXPERTS: "e16252daeb17ec1e8503bd4548622c1cdab9827f2b38003cc7d9ca2bd4064c20",
    "modular_kernel.py": "043474444976f1cdc8a0ad74505ae1a2649b549218a329f269e1873044d27e57",
}
SOURCE = os.getenv("VLLM_T8_SOURCE")
PATCH = Path(__file__).resolve().with_name("native_t8.patch")


def verified_source(root):
    codes = {}
    for name, expected in FILES.items():
        data = (Path(root) / ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Use unpatched vLLM {PIN}. Source digest differs for {name}.")
        codes[name] = data.decode("utf8")
    return codes


def patched_copy(original):
    with tempfile.TemporaryDirectory(prefix="phasemoe_dispatch_") as tmp:
        for name, body in original.items():
            path = Path(tmp) / ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body.encode())
        for args in (["--check"], []):
            subprocess.run(["git", "apply", *args, str(PATCH)], cwd=tmp, check=True)
        return {name: (Path(tmp) / ROOT / name).read_text(encoding="utf8") for name in FILES}


class Tensor:
    """Metadata only. Truth tests, item(), reductions and iteration are unavailable."""
    def __init__(self, shape, dtype, device, contiguous=True, host=False):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.is_cuda = device.type == "cuda"
        self._contiguous = contiguous
        self._vllm_is_uva_offloaded = host

    def __bool__(self):
        raise AssertionError("Host read of a device value")

    def size(self, index=None):
        return self.shape if index is None else self.shape[index]

    def numel(self):
        return math.prod(self.shape)

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self._contiguous

    def stride(self, i):
        if i != -1:
            raise AssertionError("unexpected stride")
        return 1

    def view(self, n):
        if n != -1:
            raise AssertionError("unexpected view")
        return ("view", self.numel())


class Platform:
    def __init__(self, cuda=True, integrated=False, mask=False):
        self.cuda, self.integrated, self.mask = cuda, integrated, mask

    def is_cuda(self):
        return self.cuda

    def is_integrated_gpu(self, index):
        if index not in (0, 3):
            raise AssertionError("device selection")
        return self.integrated

    def get_padding(self, n):
        return Tensor((n,), "bool", NS(type="cuda", index=3)) if self.mask else None


def compiled(codes):
    # Use the exact _prepare_expert_assignment implementation. The caller executes
    # from the start of TritonExperts.apply through assignment preparation only.
    def function(name, module, owner=None):
        nodes = ast.parse(codes[module]).body
        if owner:
            cls, = [n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner]
            nodes = cls.body
        fn, = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name]
        return fn

    caller = function("apply", EXPERTS, "TritonExperts")
    pos, = [
        i for i, n in enumerate(caller.body)
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name) and n.value.func.id == "_prepare_expert_assignment"
    ]
    caller.body = caller.body[:pos + 1] + ast.parse(
        "return sorted_token_ids, expert_ids, num_tokens_post_padded, config"
    ).body
    sizes, = [n for n in ast.walk(ast.parse(codes["modular_kernel.py"]))
              if isinstance(n, ast.FunctionDef) and n.name == "moe_problem_size"]
    nodes = ast.parse("from __future__ import annotations").body + [
        function("_weights_host_resident", "fused_moe.py"),
        function("_prepare_expert_assignment", "fused_moe.py"),
        sizes, caller,
    ]
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    return compile(tree, f"vllm-{PIN}-dispatch", "exec")


def environment(program, platform, block_m):
    torch = NS(**{s: s for s in ("float32", "float16", "bfloat16", "float8_e4m3fn",
                                  "float8_e4m3fnuz", "int8", "int32")})
    torch.full = lambda shape, value, dtype, device: (shape, value, dtype, device.index)

    def align(ids, block, experts, mapping, *, ignore_invalid_experts):
        return ("sorted", ids.shape, (block, experts, mapping, ignore_invalid_experts))

    cfg = {"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
           "num_warps": 4, "num_stages": 3}
    scope = dict(torch=torch, tl=torch, current_platform=platform,
                 get_moe_padding_mask=platform.get_padding, moe_align_block_size=align,
                 _resize_cache=lambda *args: None, MoEActivation=NS(SILU="silu"),
                 kInt8StaticTensorSym="int8_key",
                 try_get_optimal_moe_config=lambda *args, **kwargs: cfg.copy())
    exec(program, scope)
    return scope


def dispatch(program, *, t=8, k=8, e=256, h=2048, width=512, global_e=256, up=1024,
             bm=16, activation="silu", hidden="bfloat16", w1="bfloat16", w2="bfloat16",
             ids="int32", scores="float32", map_=None, quant=None, wquant=None,
             emulation=False, block=None, lora=None, router_input=False, defer=False,
             hook=False, contiguous=True, host1=False, host2=False, subclass=False,
             clamp=None, bias1=None, bias2=None, scale1=None, scale2=None, cuda=True,
             device="cuda", integrated=False, mask=False, separate_device=False,
             score_k=None, **parallel):
    platform = Platform(cuda=cuda, integrated=integrated, mask=mask)
    scope = environment(program, platform, bm)
    par = dict(tp_size=1, dp_size=1, ep_size=1, sp_size=1, pcp_size=1,
               use_ep=False, enable_eplb=False)
    if parallel.keys() - par.keys():
        raise AssertionError("unknown fallback control")
    par.update(parallel)

    class TritonExperts:
        moe_problem_size = scope["moe_problem_size"]

    scope["TritonExperts"] = TritonExperts
    cls = type("Derived", (TritonExperts,), {}) if subclass else TritonExperts
    obj = cls()
    obj.__dict__.update(
        activation_key=None, expects_unquantized_inputs=False,
        quant_config=NS(config_name=lambda dtype: None, use_int4_w4a16=False, use_int8_w8a16=False),
        moe_config=NS(moe_parallel_config=NS(**par)), activation_config=NS(clamp_limit=clamp),
        quant_dtype=quant, weight_quant_dtype=wquant, per_act_token_quant=False,
        quantization_emulation=emulation, block_shape=block, w1_bias=bias1, w2_bias=bias2,
        _lora_context=lora, _uses_post_gemm2_hook=lambda t: hook,
        defer_finalize=defer, adjust_N_for_activation=lambda n, act: n // 2,
    )
    dev = NS(type=device, index=3)
    dev2 = NS(type=device, index=0) if separate_device else dev
    return scope["apply"](
        self=obj, output=None, hidden_states=Tensor((t, h), hidden, dev),
        w1=Tensor((e, up, h), w1, dev, host=host1),
        w2=Tensor((e, h, width), w2, dev2, host=host2),
        topk_ids=Tensor((t, k), ids, dev, contiguous=contiguous),
        topk_weights=Tensor((t, score_k or k), scores, dev),
        activation=activation, global_num_experts=global_e, expert_map=map_,
        a1q_scale=scale1, a2_scale=scale2, workspace13=None, workspace2=None,
        expert_tokens_meta=None, apply_router_weight_on_input=router_input,
    )


class TestDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SOURCE:
            raise unittest.SkipTest("set VLLM_T8_SOURCE to unpatched pinned source")
        codes = verified_source(SOURCE)
        cls.stock = compiled(codes)
        cls.patch = compiled(patched_copy(codes))

    def test_grouping_only_changes_dispatch(self):
        for global_e, m in itertools.product((256, -1), (16, 32, 64)):
            with self.subTest(global_e=global_e, tile=m):
                old = dispatch(self.stock, global_e=global_e, bm=m)
                new = dispatch(self.patch, global_e=global_e, bm=m)
                self.assertEqual(old[:3], (None, ("view", 64), ((1,), 64*m, "int32", 3)))
                self.assertEqual(new[:3], ("sorted", (8, 8), (m, 256, None, False)))
                self.assertEqual(old[3], new[3])

    def test_boundary_and_fallback(self):
        changes = [
            {"t": 1}, {"t": 4}, {"t": 7}, {"t": 9}, {"t": 16},
            {"k": 4}, {"k": 7}, {"k": 9}, {"e": 255}, {"e": 512, "global_e": 512},
            {"global_e": 512}, {"h": 3072}, {"up": 2048, "width": 1024},
            {"up": 2048}, {"width": 1024}, {"activation": "gelu"}, {"clamp": 6.0},
            {"hidden": "float16"}, {"hidden": "float32"}, {"w1": "float16"},
            {"w2": "float16"}, {"ids": "int64"}, {"scores": "bfloat16"}, {"score_k": 7},
            {"mask": True}, {"contiguous": False}, {"map_": "mapped"},
            {"map_": "mapped", "quant": "fp8"}, {"quant": "fp8"}, {"wquant": "int8"},
            {"emulation": True}, {"block": [128, 128]}, {"lora": "present"},
            {"router_input": True}, {"defer": True}, {"hook": True},
            {"host1": True}, {"host2": True}, {"subclass": True},
            {"bias1": "bias"}, {"bias2": "bias"}, {"scale1": 1}, {"scale2": 1},
            {"cuda": False}, {"device": "cpu"}, {"integrated": True}, {"separate_device": True},
            {"tp_size": 2}, {"dp_size": 2}, {"ep_size": 2}, {"sp_size": 2}, {"pcp_size": 2},
            {"use_ep": True}, {"enable_eplb": True},
        ]
        for args in changes:
            with self.subTest(args=args):
                self.assertEqual(dispatch(self.stock, **args), dispatch(self.patch, **args))

    def test_mask_keeps_direct_and_remapping_preserves_handling(self):
        self.assertIsNone(dispatch(self.patch, mask=True)[0])
        self.assertEqual(dispatch(self.patch, map_="remap")[2], (16, 256, "remap", True))
        self.assertEqual(dispatch(self.patch, map_="remap", quant="fp8")[2],
                         (16, 256, "remap", False))

    def test_default_helper_matches_stock(self):
        # Compare the exact legacy API against the old helper for all combinations.
        for integrated in (True, False):
            platform = Platform(integrated=integrated)
            a, b = [environment(program, platform, 16)["_prepare_expert_assignment"]
                    for program in (self.stock, self.patch)]
            flag = inspect.signature(b).parameters["prefer_grouped"]
            self.assertIs(flag.default, False)
            self.assertEqual(flag.kind, inspect.Parameter.KEYWORD_ONLY)
            cases = itertools.product((1, 7, 8, 9), (4, 8), (128, 256, 512),
                                      (None, "mapped"), (None, [0, 0], [0, 128]),
                                      (False, True), (False, True),
                                      ("none", "int4", "int8"))
            for t,k,e,mapping,block,ignore,host,quant in cases:
                ids = Tensor((t,k), "int32", NS(type="cuda", index=None))
                args = (ids, {"BLOCK_SIZE_M": 16}, t, k, e, mapping)
                flags = dict(ignore_invalid_experts=ignore, weights_host_resident=host,
                             use_int4_w4a16=quant=="int4", use_int8_w8a16=quant=="int8",
                             block_shape=block)
                self.assertEqual(a(*args, **flags), b(*args, **flags))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, required=not SOURCE)
    args = parser.parse_args()
    SOURCE = args.source
    unittest.main(argv=["test_native_t8"], verbosity=2)

