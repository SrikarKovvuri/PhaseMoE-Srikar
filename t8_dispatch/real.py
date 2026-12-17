"""Pretrained Qwen MoE replay. No changes to production selection outside the harness."""
from contextlib import contextmanager, ExitStack
import gc
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import time
import traceback
from unittest.mock import patch

import torch

from qwen35_validation.benchmarks.kernel import engine
from qwen35_validation.benchmarks.kernel.design import catalog, occupancy, load_cases
from qwen35_validation.benchmarks.kernel.run import load
from execution_study.prior_art import sglang_prior as sg
from t8_dispatch.kernel import linear

PTX = set()
ORIGINAL = engine.install
METHODS = ("B", "C", "D", "E", "sg", "stripe_direct", "stripe_sg", "stripe", "singleton")
LAYERS = (19, 0, 39, 9, 29)
STEPS = (1, 16, 64, 128)


def spec(method, tile):
    if method in ("B", "C", "D", "E"):
        return method, tile
    return "C", dict(tile, _method=method)


@contextmanager
def extended(action, tile, **kw):
    if tile is None or "_method" not in tile:
        with ORIGINAL(action, tile, **kw):
            yield
        return
    from vllm.model_executor.layers.fused_moe.experts import triton_moe as ops

    cfg = dict(tile)
    key = cfg.pop("_method")
    if key == "patch":
        from t8_dispatch.port import patched
        with patched(kw.get("record")):
            yield
        return
    grouped = key in ("stripe_sg", "sg")
    if kw["serving"] or kw.get("padded") or kw["width"] != 512:
        raise ValueError("Only unpadded research replays are supported")

    def project(x, w, y, act_scale, weight_scale, probs, ids, experts, count,
                weighted, fanout, actual_cfg, **opts):
        down = w.shape[1] == 2048
        if (act_scale is not None or weight_scale is not None or weighted != down
                or fanout != (1 if down else 8) or actual_cfg != cfg
                or any(opts.get(flag) for flag in ("use_fp8_w8a8", "use_int8_w8a8", "use_int8_w8a16",
                                                    "use_int4_w4a16", "A_is_sorted", "C_is_sorted"))
                or opts.get("B_bias") is not None or opts.get("block_shape") is not None):
            raise ValueError("Unexpected unquantized BF16 projection")
        result = linear(key, x, w, y, probs, (ids, experts, count), down, cfg)
        tag = (key,down,repr(cfg))
        if kw.get("record") is not None and tag not in PTX and hasattr(result, "asm"):
            PTX.add(tag)
            asm = result.asm["ptx"]
            emit("compiled", key=key, down=down, config=cfg, regs=result.n_regs,
                 shared=result.metadata.shared,
                 ops={s:asm.count(s) for s in ["mma.sync.", "wgmma.mma_async", "cp.async.", "vote.sync.ballot"]})
        return result

    def align(ids, bm, e, expert_map):
        if expert_map is not None or bm != 16 or e != 256 or ids.shape != (8, 8):
            raise ValueError("Unsupported alignment configuration")
        return sg.prepare(ids, cfg, e)

    with ExitStack() as stack:
        if grouped:
            stack.enter_context(patch.object(ops, "moe_align_block_size", align))
        if key != "sg":
            stack.enter_context(patch.object(ops, "invoke_fused_moe_triton_kernel", project))
        # Preserve the original FC captures, reference tiles and final reduction.
        stack.enter_context(ORIGINAL("C" if grouped else "B", cfg, **kw))
        yield
        record = kw.get("record")
        if record is not None and record["active"]:
            record["path"] = {"stripe": "owner", "singleton": "owner"}.get(key, record["path"])
            record["implementation"] = key


def emit(kind, **values):
    with open("raw.jsonl", "a") as fp:
        print(json.dumps(dict(kind=kind, epoch=time.time(), **values), allow_nan=False), file=fp)


def telemetry():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
         "--format=csv,noheader"], text=True).strip()


def run():
    import vllm, triton, flashinfer
    states = load_cases(Path("/states"))
    splits = sorted({r["split"] for r in states})
    resume = Path(__file__).with_name("resume.json")
    repeat = Path(__file__).with_name("frozen.json")
    target = "heldout" if repeat.exists() else ("unseen" if "unseen" in splits else "heldout")
    emit("start", device=telemetry(), versions=[str(v.__version__) for v in (torch, triton, vllm, flashinfer)],
         splits=splits, target=target, sg=sg.PIN, sg_path=sg.select(64, 16, 256))
    print("Starting", splits, target, flush=True)
    engine.install = extended
    seed = 98097 if repeat.exists() else 83737
    dev_split = "dev" if "dev" in splits else target
    excluded = set() if dev_split == "dev" else {0}
    # Never tune and confirm on the same request group.
    def select(layer, split, group, step):
        return next(r for r in states if (r["layer"], r["split"], r["group"], r["step"])
                    == (layer, split, group, step))
    def case(row):
        state = load(row)
        assert state["x"].shape == (8, 2048) and state["ids"].shape == (8, 8)
        occupancy(state["ids"].tolist())
        return state
    device_reference = os.environ.get("T8_DEVICE_REFERENCE") == "1"
    if device_reference and "L40S" not in torch.cuda.get_device_name():
        raise ValueError("Same-device replay was only designed for L40S")
    def measure(stage, row, specs, rounds, **more):
        nonlocal seed
        seed += 1
        state = case(row)
        data = bank.measure(state["x"], specs, seed, rounds, expected=state, full=True)
        if device_reference:
            # The H100 capture and even unmodified L40S vLLM differ in gating.
            # Retain every original check and separately require exact equality to
            # automatic L40S stock, the FP32 test and both projection checks.
            data["including_h100_capture"] = data["passed"]
            for ck in data["checks"].values():
                ck["including_h100_capture"] = ck["passed"]
                ck["passed"] = (engine.passed({k:v for k,v in ck.items() if k!="capture"})
                                and ck["probabilities_exact"] and ck["output"]["bitwise"]
                                and ck.get("post_replay", {"bitwise":True})["bitwise"])
            data["passed"] = all(c["passed"] for c in data["checks"].values())
        emit(stage, split=row["split"], step=row["step"], group=row["group"],
             capture_hash=row["sha256"], data=data, **more)
        fail = [k for k, ck in data["checks"].items() if not ck["passed"]]
        if fail:
            print("failed checks", fail, flush=True)
        return {k: median(data["timing"]["samples_us"][k+"/graph"]["event"])
                for k in specs if k not in fail}
    use_patch = Path(__file__).with_name("methods.json").exists()
    for layer in LAYERS:
        if time.time() > float(os.environ.get("PHASE_DEADLINE", "inf"))-12:
            emit("partial", next_layer=layer)
            return
        bank = engine.Bank(Path("/weights/model"), layer, Path("out"))
        bank.warm(case(select(layer, dev_split, 0, 64))["x"])
        stock = catalog()[0]
        assert stock["BLOCK_SIZE_M"] == 16
        emit("factory", info=bank.info, stock=stock, device=telemetry())
        print("layer", layer, "stock", stock, flush=True)
        if layer == LAYERS[0] and resume.exists():
            source = json.loads(resume.read_text())
            if stock != source["tiles"][0] or not device_reference:
                raise RuntimeError("L40S stock mismatch")
            freeze = source["choices"]
            emit("freeze", choices=freeze, tiles=source["tiles"], prior=source["sha256"], scores=source["scores"])
            specs = {"A": ("A", None), "A2": ("A", None), "N": ("N", None),
                     "Cm": ("C", stock), "Em": ("E", stock), "patch": spec("patch",stock),
                     **{k: spec(k,cfg) for k,cfg in freeze.items()}}
            specs["stripe_sg_at_stripe"] = spec("stripe_sg", freeze["stripe"])
            specs["E_at_stripe"] = spec("E", freeze["stripe"])
        elif layer == LAYERS[0] and repeat.exists():
            source = json.loads(repeat.read_text())
            freeze = source["choices"]
            if stock != source["tiles"][0]:
                raise RuntimeError("The deployment tile has changed")
            emit("freeze", choices=freeze, tiles=source["tiles"], prior=source["sha256"])
            specs = {"A": ("A", None), "A2": ("A", None), "N": ("N", None),
                     "Cm": ("C", stock), "Em": ("E", stock),
                     **{k: spec(k,cfg) for k,cfg in freeze.items()}}
            # Keep shape and pipeline fixed to isolate the contribution of ownership.
            for name in ("E","D","stripe_sg","stripe_direct"):
                specs[name+"_at_stripe"] = spec(name, freeze["stripe"])
            specs["stripe_at_E"] = spec("stripe", freeze["E"])
            # Limit repeat-only controls to one layer. These bypass gate and shared expert.
            state = case(select(layer, dev_split, 0, 16))
            for label, ids in (("disjoint", torch.arange(64).view(8,8)),
                               ("shared", torch.arange(8).repeat(8,1))):
                seed += 1
                diagnostic = bank.measure(state["x"], specs, seed, 35, ids=ids,
                                          weights=state["weights"], full=True)
                emit("diagnostic", label=label, data=diagnostic)
        elif layer == LAYERS[0]:
            tiles = [stock]
            for n,k,w,s in [(64,64,4,3),(64,128,4,3),(128,64,8,3),(128,128,4,3),
                            (64,64,2,3),(64,128,2,3),(32,128,2,3),(128,64,4,4),(64,128,4,4)]:
                cfg = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=1,
                           num_warps=w, num_stages=s)
                if cfg not in tiles:
                    tiles.append(cfg)
            dev = [select(layer, dev_split, 0, s) for s in (1, 64, 128)]
            valid = list(METHODS)
            # Smoke each integration independently. Log and exclude failures.
            probes = ["sg", "stripe", "singleton", "stripe_sg", "stripe_direct"]
            if use_patch:
                probes.append("patch")
            for key in probes:
                try:
                    chk = measure("probe", dev[0], {"A": ("A", None), key: spec(key, tiles[1])}, 3)
                    if key in chk:
                        continue
                except Exception:
                    emit("unsupported", key=key, trace=traceback.format_exc())
                    traceback.print_exc()
                if key == "patch":
                    use_patch = False
                else:
                    valid.remove(key)
            scores = {k: [] for k in valid}
            for i, cfg in enumerate(tiles):
                specs = {"A": ("A", None), "N": ("N", None), **{k: spec(k,cfg) for k in valid}}
                try:
                    rows = [measure("tune", d, specs, 13, tile_index=i) for d in dev]
                except Exception:
                    emit("unsupported_tile", tile=cfg, trace=traceback.format_exc())
                    traceback.print_exc()
                    continue
                for key in valid:
                    if all(key in r and "N" in r for r in rows):
                        scores[key].append((mean(r[key]/r["N"] for r in rows),i))
                print("dev", i, flush=True)
            freeze = {k: tiles[min(v)[1]] for k,v in scores.items() if v}
            emit("freeze", choices=freeze, scores=scores, tiles=tiles)
            specs = {"A": ("A", None), "A2": ("A", None), "N": ("N", None),
                     "Cm": ("C", stock), "Em": ("E", stock),
                     **{k: spec(k,cfg) for k,cfg in freeze.items()}}
            if use_patch:
                specs["patch"] = spec("patch", stock)
            if "stripe" in freeze and "E" in freeze:
                specs["stripe_at_E"] = spec("stripe", freeze["E"])
                specs["E_at_stripe"] = spec("E", freeze["stripe"])
            print("freeze", freeze, flush=True)
        records = [r for r in states if r["layer"] == layer and r["split"] == target
                   and r["group"] not in excluded and r["step"] in STEPS]
        assert records
        for r in sorted(records, key=lambda r: (r["group"], r["step"])):
            if time.time() > float(os.environ.get("PHASE_DEADLINE", "inf"))-2:
                emit("partial", layer=layer)
                return
            measure("test", r, specs, 35 if repeat.exists() else 25)
            if device_reference and r["group"] == 0:
                # Also replay exactly the original H100 capture's routes. The
                # routed-only comparison deliberately excludes gate and shared.
                state = case(r)
                seed += 1
                diag = bank.measure(state["x"], specs, seed, 13, ids=state["ids"],
                                    weights=state["weights"], full=True)
                emit("fixed", group=r["group"], step=r["step"], data=diag)
        print("evaluated", layer, len(records), flush=True)
        del bank
        gc.collect()
        torch.cuda.empty_cache()
    emit("complete", device=telemetry())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        run()
    if torch.distributed.is_initialized():
        from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()

