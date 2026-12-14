"""Local integration smoke only. Truncate a copy to one layer and check EngineCore RPCs.

The fixture cannot measure full OLMoE quality or serving performance. All temporary
weights and generated output live under the temporary directory for this process.
"""

import argparse
import asyncio
import json
import shutil
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

from cross_hardware_validation.benchmarks.serving.client import batch
from cross_hardware_validation.benchmarks.serving.common import plan, read
from cross_hardware_validation.benchmarks.serving.gates import compare, outputs, routes, trace
from cross_hardware_validation.benchmarks.serving.worker import (
    params,
    probe,
    require_ok,
    start_engine,
)


def subset(src, dst):
    dst.mkdir()
    for name in ("generation_config", "tokenizer", "tokenizer_config", "special_tokens_map"):
        shutil.copyfile(src / (name + ".json"), dst / (name + ".json"))
    config = read(src / "config.json")
    config["num_hidden_layers"] = 1
    (dst / "config.json").write_text(json.dumps(config))
    weights = read(src / "model.safetensors.index.json")["weight_map"]
    pieces = {}
    layout = {}
    offset = 0
    for filename in sorted(set(weights.values())):
        with (src / filename).open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            tensors = json.loads(f.read(size))
            for name, spec in tensors.items():
                if name == "__metadata__" or (
                    "layers." in name and not name.startswith("model.layers.0.")
                ):
                    continue
                begin, end = spec["data_offsets"]
                pieces[name] = (filename, 8 + size + begin, end - begin)
                layout[name] = dict(spec, data_offsets=[offset, offset + end - begin])
                offset += end - begin
    header = json.dumps(layout).encode()
    header += b" " * (-len(header) % 8)
    with (dst / "model.safetensors").open("xb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        for filename, at, size in pieces.values():
            with (src / filename).open("rb") as f:
                f.seek(at)
                data = f.read(size)
                assert len(data) == size
                out.write(data)
    print("One-layer smoke fixture only", len(pieces), flush=True)


async def run(src, root, action, compare_stock):
    snapshot = root / "one-layer"
    subset(src, snapshot)
    args = SimpleNamespace(
        snapshot=snapshot, out=root / "serving", variant="phase", diagnostic=True
    )
    cfg = dict(
        BLOCK_SIZE_M=16,
        BLOCK_SIZE_N=64,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=1,
        SPLIT_K=1,
        num_warps=4,
        num_stages=2,
    )
    selection = dict(candidate=action, tile=cfg, supported=True)
    llm, _ = start_engine(args, selection)
    try:
        print("Graphs", llm.vllm_config.compilation_config.cudagraph_mode, flush=True)
        for c in (1, 2, 4, 8):
            tag = f"check_c{c}"
            await probe(llm, args, tag, plan("check", c, 0, c))
            report = trace(args.out, "phase", tag)
            print(
                tag,
                report["shapes"],
                report["paths"],
                report["graph_modes"],
                report["activated"],
                flush=True,
            )
            assert report["invocations"] == report["steps"] and report["observed_routes"] > 0
            if c == 2:
                assert report["activated"] > 0 and report["eligible_time_fraction"] > 0
        print("capture evidence", await llm.collective_rpc("phasemoe_status"), flush=True)
    finally:
        llm.shutdown(timeout=10)
    if not compare_stock:
        return
    # Every start spawns a new EngineCore. Keep the temporary fixture identical.
    args.variant = "stock"
    llm, _ = start_engine(args, selection)
    try:
        for c in (1, 2, 4, 8):
            tag = f"check_c{c}"
            await probe(llm, args, tag, plan("check", c, 0, c))
            check = compare(outputs(args.out, "stock", tag), outputs(args.out, "phase", tag))
            samples = routes(trace(args.out, "stock", tag), trace(args.out, "phase", tag))
            print(tag, "vs stock", check, samples, flush=True)
            assert check["exact_tokens"] and samples["mismatches"] == 0
    finally:
        llm.shutdown(timeout=10)
    args.variant = "phase"
    args.diagnostic = False
    llm, _ = start_engine(args, selection)
    try:
        actual = await batch(llm, plan("check", 2, 0, 2), "timing", params, check=True)
        require_ok(actual)
        check = compare(outputs(args.out, "phase", "check_c2"), actual)
        status = await llm.collective_rpc("phasemoe_status")
        print("untraced vs diagnostic", check, status, flush=True)
        assert check["exact_tokens"] and status[0]["capture_layers"] == [0]
        assert not status[0]["diagnostic"]
    finally:
        llm.shutdown(timeout=10)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--candidate", choices=list("BCDE"), default="E")
    p.add_argument("--compare", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="phasemoe-one-layer-") as temp:
        asyncio.run(run(a.snapshot, Path(temp), a.candidate, a.compare))
