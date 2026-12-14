"""Factory-local experiments. Restore all hooks before the next CUDA graph."""

from contextlib import ExitStack, contextmanager
from importlib import import_module

import torch
import triton

from router_generated_schedule.producers import _separate
from vllm_main_integration.benchmarks.factory import ModelBlock
from vllm_main_integration.benchmarks.variants import (
    EXPERTS,
    NATIVE_INVOKE,
    NATIVE_PREP,
    OPS,
    Arm,
    choices,
    direct,
    replace,
    standalone,
)

owner = import_module("implicit_grouping.01_owner_reproduction.owner")
routes = import_module("implicit_grouping.02_configuration_sweep.routes")


def target_x(ids, basis):
    """Solve for ordered logits, validating the realized BF16 IDs in the caller."""
    logits = torch.full((len(ids), len(basis)), -2.0, dtype=torch.float64)
    scores = torch.arange(8, 0, -1, dtype=torch.float64) / 4 + 1
    logits.scatter_(1, torch.as_tensor(ids, dtype=torch.long), scores.expand(len(ids), -1))
    return (logits @ basis).bfloat16().cuda()


def synthetic_model(e):
    rng = torch.Generator(device="cuda").manual_seed(23110 + e)

    def matrix(*shape):
        weight = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        return weight.normal_(0, 0.015, generator=rng)

    weights = matrix(e, 2048, 2048), matrix(e, 2048, 1024), matrix(e, 2048)
    model = ModelBlock(*weights)
    model.weights = weights
    if "triton_moe.TritonExperts" not in model.describe()["compute"]:
        raise RuntimeError(model.describe())
    return model


def catalog(e, t):
    base = dict(OPS.try_get_optimal_moe_config((e, 2048, 2048), (e, 2048, 1024), 8, None, t))
    configs = [base]
    for cfg in choices(t)[1:]:
        if cfg not in configs:
            configs.append(cfg)
    return configs


def grouped(ids, cfg, e):
    return OPS.moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], e, None)


def builder(ids, cfg, e):
    """Widen only the Phase 1 writer's expert axis for the two larger synthetic banks."""
    bm = cfg["BLOCK_SIZE_M"]
    if e not in (64, 128, 256) or not 1 <= len(ids) <= min(8, bm) or ids.shape[1] != 8:
        raise ValueError("Unsupported PhaseMoE builder shape")
    if e == 64:
        return standalone(ids, cfg)
    n = ids.numel()
    cap = n * bm
    schedule = tuple(ids.new_empty(size) for size in (cap, n, 1))
    _separate[(1,)](
        ids,
        *schedule,
        ids,
        len(ids),
        bm,
        cap,
        triton.next_power_of_2(cap),
        n,
        triton.next_power_of_2(n),
        1,
        e,
        num_warps=4,
    )
    return schedule


class Experiment(Arm):
    """All interventions run only on the local BF16, unquantized OLMoE factory."""

    def __init__(self, model, x, tag, cfg):
        self.reader_tag = tag.removeprefix("parallel_")
        if tag.startswith("parallel_"):
            # C_parallel emits only logits, probabilities and IDs. Its ordinary
            # builder is bypassed by prepare() for both direct and owner readers.
            if model.weights[0].shape[0] != 64 or len(x) != 2:
                raise ValueError("The custom router comparison is limited to E64/T2")
            tag = "C_parallel"
        super().__init__(model, x, tag, cfg)
        self.e = model.weights[0].shape[0]
        self.use_owner = False

    def refresh_grouped(self, ids):
        if self.tag != "free":
            return
        desc = grouped(ids, self.cfg, self.e)
        if self.frozen is None:
            self.frozen = desc
        else:
            for target, source in zip(self.frozen, desc):
                target.copy_(source)

    def prepare(self, ids, config, num_tokens, top_k, experts, expert_map, **kw):
        if experts != self.e or top_k != 8 or num_tokens != len(self.x):
            raise RuntimeError("Unexpected assignment interface")
        if self.tag == "free":
            return self.frozen
        if self.tag == "grouped":
            return grouped(ids, config, experts)
        if self.tag == "builder":
            return builder(ids, config, experts)
        if self.reader_tag == "direct":
            return direct(ids, config)
        if self.reader_tag in ("owner", "warp"):
            self.use_owner = owner.supported(
                ids, config, experts, expert_map, native_unique=True, **kw
            )
            if self.tag == "warp":
                self.use_owner &= ids.numel() <= 32 and torch.cuda.get_device_capability(
                    ids.device
                ) == (8, 9)
            if self.use_owner:
                return direct(ids, config)
            return NATIVE_PREP(ids, config, num_tokens, top_k, experts, expert_map, **kw)
        return super().prepare(ids, config, num_tokens, top_k, experts, expert_map, **kw)

    def invoke(self, *args, **kw):
        if not self.use_owner:
            return NATIVE_INVOKE(*args, **kw)
        if (
            args[6] is not None
            or args[1].dtype != torch.bfloat16
            or kw.get("A_is_sorted")
            or kw.get("C_is_sorted")
        ):
            raise RuntimeError("Unsupported owner projection")
        return owner.reader(len(self.x), self.tag == "warp")(*args, **kw)

    @contextmanager
    def active(self, **kwargs):
        with super().active(**kwargs) as fn, ExitStack() as stack:
            if self.reader_tag in ("owner", "warp"):
                replace(stack, EXPERTS, "invoke_fused_moe_triton_kernel", self.invoke)
            yield fn


def dispatch(arm):
    """Observe the actual factory call, including geometry, independently of timings."""
    seen = []

    def record(*args, **kwargs):
        desc = NATIVE_PREP(*args, **kwargs)
        seen.append(
            dict(
                path="direct" if desc[0] is None else "grouped",
                config=args[1],
                experts=args[4],
                id_shape=list(args[0].shape),
            )
        )
        return desc

    with ExitStack() as stack:
        replace(stack, EXPERTS, "_prepare_expert_assignment", record)
        out = arm.forward().clone()
    if len(seen) != 1:
        raise AssertionError(seen)
    return out, seen[0]
