"""Compare the patched module to the measured implementation on a local CUDA device.

Use the real Triton package in place of the vLLM import shim. No vLLM backend
selection, stock expert code or model weights are exercised here.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from t8_parity.fused import execute

FILE = "vllm/model_executor/layers/fused_moe/experts/sm90_implicit_t8.py"


def load(source):
    path = source / FILE
    expected = json.loads((HERE/"manifest.json").read_text())["patched"][FILE]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected source hash")
    spec = importlib.util.spec_from_file_location("sm90_implicit_t8", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"vllm.triton_utils": SimpleNamespace(triton=triton,tl=tl),
                                  spec.name: module}):
        spec.loader.exec_module(module)
    return module.implicit_t8


@torch.inference_mode()
def run(candidate):
    torch.manual_seed(42096)
    config = tuple(json.loads((HERE.parent/"selection.json").read_text())["config"])
    def rand(*dims):
        return torch.empty(dims, dtype=torch.bfloat16,device="cuda").normal_(0.,.03)
    x, w1, w2 = rand(8,2048), rand(256,1024,2048), rand(256,2048,512)
    ids = torch.arange(64,device="cuda",dtype=torch.int32).view(8,8)
    p = torch.rand(8,8,device="cuda")
    ours, port = torch.empty_like(x), torch.empty_like(x)
    def fire():
        execute(x,w1,w2,p,ids,ours,config)
        candidate(x,w1,w2,p,ids,port)
    fire()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        fire()
    for i in range(64):
        x.normal_()
        ids.copy_(torch.rand((8,256),device="cuda").topk(8).indices)
        if i==0:
            ids.copy_(torch.arange(64,device="cuda").view(8,8))
        elif i==1:
            ids.copy_(torch.arange(8,device="cuda").expand(8,8))
        elif i<=10:
            ids[i-2:] = -1
        elif i%3:
            ids[torch.rand((8,8),device="cuda")<.25] = -1
        p.copy_(torch.randn_like(p).softmax(-1))
        p[ids<0] = float("nan")
        ours.fill_(float("nan"))
        port.fill_(float("nan"))
        graph.replay()
        if not torch.isfinite(port).all() or not torch.equal(port.view(torch.int16),ours.view(torch.int16)):
            raise ValueError("Patch diverged on case "+str(i))
        if torch.count_nonzero(port[(ids<0).all(dim=1)]):
            raise ValueError("Inactive rows must be zero")
    print(json.dumps(dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                          triton=triton.__version__,config=config,seed=42096,
                          exact_replays=64,output_elements=64*8*2048,import_shim=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    args = p.parse_args()
    candidate = load(args.source)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(candidate)
