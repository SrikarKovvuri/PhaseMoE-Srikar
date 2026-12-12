"""Cache a pinned OLMoE checkpoint and replay actual greedy decoding on CPU."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

MODEL = "allenai/OLMoE-1B-7B-0924"
REV = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
PROMPT = "The main difference between a CPU and a GPU is"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path)
    source.add_argument("--snapshot", type=Path, help="Local snapshot from download_ranges.py")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--tensor-output", type=Path, help="Save first/last MoE BF16 inputs and outputs losslessly"
    )
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument(
        "--stream-layers",
        action="store_true",
        help="Keep only the current original BF16 decoder layer resident",
    )
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    if not a.download_only and (not a.output or a.output.exists() or a.steps < 1):
        p.error("Supply a fresh --output and positive --steps")
    if a.tensor_output and (a.tensor_output.exists() or a.tensor_output == a.output):
        p.error("--tensor-output must be a fresh file separate from --output")
    snapshot = a.snapshot or snapshot_download(
        MODEL,
        revision=REV,
        cache_dir=a.cache,
        allow_patterns=["model-*.safetensors", "*.json"],
        local_files_only=not a.download_only,
        max_workers=3,
    )
    if a.download_only:
        print("Snapshot:", snapshot)
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if a.stream_layers:
        from streaming import load_streamed

        model = load_streamed(snapshot)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            snapshot,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
            local_files_only=True,
        ).eval()
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    length = input_ids.shape[1]
    original = input_ids.tolist()
    cache = None
    rows = []
    block_io = {}
    if a.tensor_output:
        for layer in (0, len(model.model.layers) - 1):

            def capture(_module, args, result, index=layer):
                if step:
                    prefix = f"step_{step}_layer_{index}"
                    block_io[prefix + "_input"] = args[0][:, -1].contiguous().clone()
                    block_io[prefix + "_output"] = result[0][:, -1].contiguous().clone()

            model.model.layers[layer].mlp.register_forward_hook(capture)
    with torch.inference_mode():
        for step in range(a.steps + 1):
            start = time.perf_counter()
            outputs = model.model(
                input_ids,
                past_key_values=cache,
                use_cache=True,
                output_router_logits=True,
                return_dict=True,
            )
            logits = model.lm_head(outputs.last_hidden_state[:, -1]).float()
            next_id = logits.argmax(dim=-1, keepdim=True)
            if step:
                layers = []
                for layer, router_logits in enumerate(outputs.router_logits):
                    prob = router_logits.float().softmax(-1)
                    weights, ids = prob.topk(8, dim=-1)
                    if model.config.norm_topk_prob:
                        weights = weights / weights.sum(-1, keepdim=True)
                    layers.append(
                        {
                            "layer": layer,
                            "expert_ids": ids.tolist(),
                            "weights": weights.tolist(),
                            "weights_as_used_by_transformers": weights.to(torch.bfloat16)
                            .float()
                            .tolist(),
                        }
                    )
                rows.append(
                    {
                        "decode_step": step,
                        "kv_prefix_tokens": length + step - 1,
                        "input_token": int(input_ids.item()),
                        "next_token": int(next_id.item()),
                        "layers": layers,
                    }
                )
            cache = outputs.past_key_values
            input_ids = next_id
            phase = "decode" if step else "prefill"
            elapsed = time.perf_counter() - start
            print(
                f"{phase} step {step} finished in {elapsed:.1f}s",
                flush=True,
            )
    record = {
        "model": MODEL,
        "revision": REV,
        "device": "cpu",
        "dtype": "bfloat16",
        "one_layer_at_a_time": a.stream_layers,
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "prompt": PROMPT,
        "prompt_input_ids": original,
        "generation": "greedy, exact preceding model output",
        "weights": "FP32 top-k router weights for PhaseMoE; transformers also stores a BF16 copy",
        "top_k": 8,
        "num_experts": 64,
        "post_topk_normalization": model.config.norm_topk_prob,
        "rows": rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.tensor_output:
        from safetensors.torch import save

        payload = save(block_io)
        a.tensor_output.parent.mkdir(parents=True, exist_ok=True)
        with a.tensor_output.open("xb") as stream:
            stream.write(payload)
        record["block_io"] = {
            "file": a.tensor_output.name,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "input": "MoE module input after RMSNorm",
            "output": "native BF16 MoE return before residual",
        }
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
