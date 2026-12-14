"""Untimed inspection of the exact Triton code objects returned by expert launches."""

import hashlib
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch


def pt_instructions(ptx):
    ops, examples = Counter(), {}
    for line in ptx.splitlines():
        line = line.split("//")[0].strip()
        m = re.match(r"(?:@!?%\w+\s+)?([a-z]\w*(?:\.[\w:]+)+)\s", line)
        if m and m[1].startswith(("mma.", "wgmma.", "tcgen", "cp.", "ld", "st.", "bar.")):
            ops[m[1]] += 1
            examples.setdefault(m[1], line[:250])
    return dict(counts=dict(ops), examples=examples)


def sass_instructions(text):
    ops, examples = Counter(), {}
    for line in text.splitlines():
        m = re.match(r"\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?[A-Z0-9]+\s+)?([A-Z][A-Z0-9_.]+)", line)
        if m:
            ops[m[1]] += 1
            if m[1].startswith(("HMMA", "HGMMA", "LD", "ST", "UTMA", "BAR", "WARPGROUP")):
                examples.setdefault(m[1], line.strip()[:250])
    return dict(counts=dict(ops), examples=examples)


def inspect(kernel):
    raw = kernel.asm["cubin"]
    ptx = kernel.asm["ptx"]
    info = dict(
        name=kernel.name,
        cubin_sha256=hashlib.sha256(raw).hexdigest(),
        ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
        target=next((s for s in ptx.splitlines() if ".target " in s), None),
        ptx=pt_instructions(ptx),
        registers=getattr(kernel, "n_regs", None),
        spills=getattr(kernel, "n_spills", None),
        shared_bytes=getattr(kernel.metadata, "shared", None),
        warps=kernel.metadata.num_warps,
    )
    exe = shutil.which("nvdisasm")
    if exe:
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "kernel.cubin"
            file.write_bytes(raw)
            try:
                out = subprocess.run([exe, "-c", str(file)], timeout=3, capture_output=True)
                if out.returncode == 0:
                    info["sass"] = sass_instructions(out.stdout.decode(errors="replace"))
                else:
                    info["error"] = out.stderr.decode(errors="replace")[:300]
            except subprocess.TimeoutExpired:
                info["error"] = "nvdisasm timed out"
    return info


def production_dumps(directory):
    """Compilation can include losing tactics. Keep names for matching to CUPTI symbols."""
    artifacts = []
    for file in sorted(directory.rglob("*.ptx")):
        ptx = file.read_text(errors="replace")
        symbols = re.findall(r"\.entry\s+(\w+)\s*\(", ptx)
        matches = re.findall(
            r"\b(?:wgmma\.mma_async|mma\.sync|ldmatrix|cp\.async|ld\.global)[\w.:]*", ptx
        )
        artifacts.append(
            dict(
                name=file.name,
                symbols=symbols,
                sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                counts=dict(Counter(matches)),
            )
        )
    return artifacts


def collect(bundle, x, specs):
    import torch
    from triton.runtime.jit import JITFunction

    from implicit_grouping.benchmarks.arms import Experiment, catalog

    base = catalog(len(bundle.model.weights[0]), len(x))[0]
    original = JITFunction.run
    objects = {}
    report = dict(automatic=bundle.info["automatic"], arms={}, binaries={})

    def run(fn, *args, **kwargs):
        result = original(fn, *args, **kwargs)
        if result is not None and hasattr(result, "asm") and "cubin" in result.asm:
            key = hashlib.sha256(result.asm["cubin"]).hexdigest()
            objects[key] = result
            switches = {
                arg: str(kwargs[arg])
                for arg in (
                    "SWAP_AB",
                    "USE_TD",
                    "USE_TMA_A",
                    "USE_TMA_B",
                    "use_naive_block_assignment",
                )
                if arg in kwargs
            }
            launches.append(dict(name=result.name, binary=key, switches=switches))
        return result

    with bundle.model.context(len(x)):
        for name, (tag, cfg) in specs.items():
            launches = []
            arm = Experiment(bundle.model, x, tag, cfg or base)
            with arm.active(override=cfg is not None), patch.object(JITFunction, "run", run):
                arm.forward()
                torch.cuda.synchronize()
            report["arms"][name] = dict(tile=cfg or base, launches=launches, implicit=arm.use_owner)
    for key, kernel in objects.items():
        try:
            report["binaries"][key] = inspect(kernel)
        except Exception as exc:
            report["binaries"][key] = dict(name=kernel.name, error=repr(exc))
    return report
